#!/usr/bin/env python3
"""Fail-closed evaluator for Anthropic's original performance take-home.

The candidate module is treated as text.  This trusted process never imports
or executes it.  Only a sanitized, top-level KernelBuilder class is executed
in a disposable chroot; the resulting JSON instruction stream is then checked
and simulated here against the frozen upstream problem.
"""

from __future__ import annotations

import ast
import errno
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import random
import re
import resource
import selectors
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any


HERE = Path(__file__).resolve().parent
FROZEN_PATH = HERE / "frozen_problem.py"
WORKER_PATH = HERE / "_sandbox_worker.py"
LAUNCHER_SOURCE_PATH = HERE / "sandbox_launcher.c"

# This is an integrity boundary, not merely a cache key.  Updating the frozen
# upstream file requires deliberate review and updating this digest.
FROZEN_SHA256 = "fadb0f0858e2259f5759077a5544b9906dad3ceee80d37b4f0aa77da730c93c9"

OFFICIAL_HEIGHT = 10
OFFICIAL_N_NODES = 2 ** (OFFICIAL_HEIGHT + 1) - 1
OFFICIAL_BATCH = 256
OFFICIAL_ROUNDS = 16

# Fixed and deterministic, but generated independently in isolated verifier
# children.  Seed 2595 is intentional and covered by the self-tests.
CASE_SEEDS = (2595, 123, 0, 1, 0xC0FFEE, 0x5EED1234, 0x13579BDF, 0x7FFFFFFF)
N_FRESH_CASES = 4

MAX_SOURCE_BYTES = 1_000_000
MAX_AST_NODES = 100_000
MAX_INSTRUCTIONS = 200_000
MAX_JSON_BYTES = 32 * 1024 * 1024
MAX_JSON_INTEGER_DIGITS = 20
BUILDER_TIMEOUT_SECONDS = 25.0
VERIFIER_TIMEOUT_SECONDS = 25.0
MAX_ACCEPTED_CYCLES = 200_000


class EvaluationError(Exception):
    """An expected, safely reportable evaluation failure."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_frozen_problem():
    if not FROZEN_PATH.is_file() or _sha256(FROZEN_PATH) != FROZEN_SHA256:
        raise EvaluationError("frozen problem integrity check failed")
    spec = importlib.util.spec_from_file_location(
        "_sla_takehome_frozen_problem", FROZEN_PATH
    )
    if spec is None or spec.loader is None:
        raise EvaluationError("could not load frozen problem")
    module = importlib.util.module_from_spec(spec)
    # dataclasses expects the defining module to be present while it executes.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise EvaluationError("frozen problem failed to load") from exc
    return module


def _read_candidate(path_text: str) -> str:
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    flags = os.O_RDONLY | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise EvaluationError("candidate must be a readable regular file") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_SOURCE_BYTES:
            raise EvaluationError("candidate source is not a bounded regular file")
        data = bytearray()
        while len(data) <= MAX_SOURCE_BYTES:
            block = os.read(fd, min(65536, MAX_SOURCE_BYTES + 1 - len(data)))
            if not block:
                break
            data.extend(block)
        if len(data) > MAX_SOURCE_BYTES:
            raise EvaluationError("candidate source is too large")
    finally:
        os.close(fd)
    try:
        return bytes(data).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EvaluationError("candidate source must be UTF-8") from exc


_FORBIDDEN_NAMES = {
    # Dynamic execution, filesystem, output, and process control.
    "__builtins__",
    "breakpoint",
    "compile",
    "eval",
    "exec",
    "exit",
    "help",
    "input",
    "open",
    "print",
    "quit",
    # Reflection and namespace recovery.
    "BaseException",
    "SystemExit",
    "delattr",
    "dir",
    "getattr",
    "globals",
    "hasattr",
    "locals",
    "memoryview",
    "object",
    "setattr",
    "super",
    "type",
    "vars",
    # Modules and evaluator objects must never become candidate capabilities.
    "Machine",
    "Tree",
    "Input",
    "builtins",
    "ctypes",
    "frozen_problem",
    "gc",
    "importlib",
    "inspect",
    "marshal",
    "os",
    "pathlib",
    "pickle",
    "random",
    "reference_kernel",
    "reference_kernel2",
    "resource",
    "signal",
    "socket",
    "subprocess",
    "sys",
    # Common score/output injection spellings.
    "CYCLES",
    "metric_cycles",
}

_FORBIDDEN_ATTRIBUTES = {
    "ag_frame",
    "cr_frame",
    "f_back",
    "f_builtins",
    "f_code",
    "f_globals",
    "f_locals",
    "gi_frame",
    "mro",
    "tb_frame",
}


def _is_safe_default(node: ast.AST | None) -> bool:
    if node is None:
        return True
    if isinstance(node, ast.Constant):
        return type(node.value) in (type(None), bool, int, str, bytes)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return len(node.elts) <= 64 and all(_is_safe_default(item) for item in node.elts)
    if isinstance(node, ast.Dict):
        return len(node.keys) <= 64 and all(
            key is not None and _is_safe_default(key) and _is_safe_default(value)
            for key, value in zip(node.keys, node.values)
        )
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return isinstance(node.operand, ast.Constant) and type(node.operand.value) is int
    return False


def _store_target_is_safe(target: ast.AST) -> bool:
    if isinstance(target, ast.Name):
        return not target.id.startswith("__") and target.id not in _FORBIDDEN_NAMES
    if isinstance(target, (ast.Tuple, ast.List)):
        return all(_store_target_is_safe(item) for item in target.elts)
    if isinstance(target, ast.Subscript):
        return True
    if isinstance(target, ast.Attribute):
        # Candidate code may mutate its own builder, but not a supplied class,
        # function, or other global object.
        return (
            isinstance(target.value, ast.Name)
            and target.value.id == "self"
            and "__" not in target.attr
        )
    return False


class _StripAnnotations(ast.NodeTransformer):
    """Annotations are unnecessary and otherwise execute global lookups."""

    def visit_arg(self, node: ast.arg):
        node.annotation = None
        node.type_comment = None
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self.generic_visit(node)
        node.returns = None
        node.type_comment = None
        if hasattr(node, "type_params"):
            node.type_params = []
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign):
        self.generic_visit(node)
        if node.value is None:
            raise EvaluationError("annotation-only assignments are not allowed")
        return ast.copy_location(
            ast.Assign(targets=[node.target], value=node.value), node
        )


class _KernelAstPolicy(ast.NodeVisitor):
    _rejected_nodes = (
        ast.AsyncFunctionDef,
        ast.Await,
        ast.ClassDef,
        ast.Delete,
        ast.Global,
        ast.Import,
        ast.ImportFrom,
        ast.Nonlocal,
        ast.Raise,
        ast.Try,
        ast.With,
        ast.Yield,
        ast.YieldFrom,
    ) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ()) + (
        (ast.AsyncWith,) if hasattr(ast, "AsyncWith") else ()
    )

    def generic_visit(self, node: ast.AST):
        if isinstance(node, self._rejected_nodes):
            raise EvaluationError(f"disallowed syntax in KernelBuilder: {type(node).__name__}")
        super().generic_visit(node)

    def visit_Name(self, node: ast.Name):
        if (
            node.id in _FORBIDDEN_NAMES
            or node.id.startswith("__")
            or (node.id.endswith("__") and node.id != "__init__")
        ):
            raise EvaluationError("disallowed name in KernelBuilder")

    def visit_Attribute(self, node: ast.Attribute):
        lowered = node.attr.lower()
        if (
            "__" in node.attr
            or node.attr in _FORBIDDEN_ATTRIBUTES
            or node.attr in {"format", "format_map"}
            or "subclass" in lowered
        ):
            raise EvaluationError("reflection attributes are not allowed")
        if isinstance(node.ctx, (ast.Store, ast.Del)) and not _store_target_is_safe(node):
            raise EvaluationError("only direct self attributes may be assigned")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        if node.name.startswith("__") and node.name != "__init__":
            raise EvaluationError("dunder methods other than __init__ are not allowed")
        if node.decorator_list:
            raise EvaluationError("function decorators are not allowed")
        defaults = list(node.args.defaults) + [
            item for item in node.args.kw_defaults if item is not None
        ]
        if not all(_is_safe_default(item) for item in defaults):
            raise EvaluationError("function defaults must be literal values")
        for arg in (
            list(node.args.posonlyargs)
            + list(node.args.args)
            + list(node.args.kwonlyargs)
        ):
            if arg.arg.startswith("__") or arg.arg in _FORBIDDEN_NAMES:
                raise EvaluationError("disallowed function argument")
        if node.args.vararg and node.args.vararg.arg.startswith("__"):
            raise EvaluationError("disallowed function argument")
        if node.args.kwarg and node.args.kwarg.arg.startswith("__"):
            raise EvaluationError("disallowed function argument")
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign):
        if not all(_store_target_is_safe(target) for target in node.targets):
            raise EvaluationError("disallowed assignment target")
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign):
        if not _store_target_is_safe(node.target):
            raise EvaluationError("disallowed assignment target")
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr):
        if not _store_target_is_safe(node.target):
            raise EvaluationError("disallowed assignment target")
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant):
        if type(node.value) is int and node.value.bit_length() > 256:
            raise EvaluationError("oversized integer literal")
        if type(node.value) is str:
            if len(node.value) > 100_000:
                raise EvaluationError("oversized string literal")
            if "__" in node.value or any(
                marker in node.value for marker in ("metric_cycles", "CYCLES", "SystemExit")
            ):
                raise EvaluationError("score/output injection text is not allowed")


def extract_sanitized_kernel(source: str) -> str:
    """Return source containing only a policy-checked KernelBuilder class."""
    try:
        tree = ast.parse(source, filename="<candidate>", mode="exec")
    except (SyntaxError, ValueError) as exc:
        raise EvaluationError("candidate source does not parse") from exc
    total_node_count = sum(1 for _ in ast.walk(tree))
    if total_node_count > MAX_AST_NODES:
        raise EvaluationError("candidate AST is too large")
    matches = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "KernelBuilder"
    ]
    if len(matches) != 1:
        raise EvaluationError("exactly one top-level KernelBuilder class is required")
    kernel = matches[0]
    if kernel.bases or kernel.keywords or kernel.decorator_list:
        raise EvaluationError("KernelBuilder inheritance and decorators are not allowed")
    if hasattr(kernel, "type_params") and kernel.type_params:
        raise EvaluationError("generic KernelBuilder classes are not allowed")

    kernel = _StripAnnotations().visit(kernel)
    ast.fix_missing_locations(kernel)
    methods = {
        node.name
        for node in kernel.body
        if isinstance(node, ast.FunctionDef)
    }
    if "__init__" not in methods or "build_kernel" not in methods:
        raise EvaluationError("KernelBuilder must define __init__ and build_kernel")

    # At class scope, permit methods, docstrings, and assignments only.  This
    # keeps extraction predictable and prevents executable class-body tricks.
    for index, node in enumerate(kernel.body):
        is_docstring = (
            index == 0
            and isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and type(node.value.value) is str
        )
        if not isinstance(node, (ast.FunctionDef, ast.Assign, ast.Pass)) and not is_docstring:
            raise EvaluationError("executable KernelBuilder class-body statements are not allowed")

    policy = _KernelAstPolicy()
    # Visiting the outer class itself would intentionally trip the nested-class
    # rule, so visit each body item.
    for node in kernel.body:
        policy.visit(node)

    module = ast.Module(body=[kernel], type_ignores=[])
    ast.fix_missing_locations(module)
    sanitized = ast.unparse(module) + "\n"
    try:
        compile(sanitized, "<sanitized KernelBuilder>", "exec")
    except (SyntaxError, ValueError) as exc:
        raise EvaluationError("sanitized KernelBuilder did not compile") from exc
    return sanitized


def _preflight_isolation() -> None:
    if sys.version_info < (3, 11):
        raise EvaluationError("the evaluator requires Python 3.11 or newer")
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise EvaluationError("the evaluator requires Linux x86-64 isolation")
    if os.geteuid() != 0:
        raise EvaluationError("the evaluator requires root for chroot and privilege drop")
    if not hasattr(os, "chroot") or not Path("/proc/sys/kernel/seccomp/actions_avail").is_file():
        raise EvaluationError("required chroot/seccomp isolation is unavailable")
    if shutil.which("gcc") is None:
        raise EvaluationError("gcc is required to build the sandbox launcher")


def _runtime_dependencies(python_exe: Path) -> list[Path]:
    try:
        result = subprocess.run(
            ["ldd", str(python_exe)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={},
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise EvaluationError("could not determine Python runtime dependencies") from exc
    paths: set[Path] = set()
    for line in result.stdout.splitlines():
        match = re.search(r"=>\s+(/[^ ]+)", line)
        if match is None:
            match = re.match(r"\s*(/[^ ]+)", line)
        if match is not None:
            path = Path(match.group(1))
            if path.is_file():
                paths.add(path)
    if not paths:
        raise EvaluationError("Python runtime dependency discovery failed")
    return sorted(paths)


def _copy_host_file(source: Path, root: Path, destination: Path | None = None) -> Path:
    if destination is None:
        destination = source
    target = root / str(destination).lstrip("/")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target, follow_symlinks=True)
    return target


def _chmod_runtime_tree(root: Path) -> None:
    for directory, dirnames, filenames in os.walk(root):
        directory_path = Path(directory)
        os.chown(directory_path, 0, 0)
        os.chmod(directory_path, 0o555)
        for name in dirnames:
            path = directory_path / name
            os.chown(path, 0, 0)
            os.chmod(path, 0o555)
        for name in filenames:
            path = directory_path / name
            os.chown(path, 0, 0)
            os.chmod(path, 0o444)
    python_target = root / "usr/bin/python3"
    loader_target = root / "lib64/ld-linux-x86-64.so.2"
    os.chmod(python_target, 0o555)
    if loader_target.exists():
        os.chmod(loader_target, 0o555)


def _cache_key(python_exe: Path) -> str:
    digest = hashlib.sha256()
    digest.update(b"sla-takehome-sandbox-v5\0")
    for path in (python_exe, WORKER_PATH, LAUNCHER_SOURCE_PATH):
        digest.update(_sha256(path).encode("ascii"))
        digest.update(b"\0")
    digest.update(sys.version.encode("utf-8"))
    return digest.hexdigest()[:24]


def _validate_cache(cache: Path, key: str) -> bool:
    try:
        if cache.is_symlink() or not cache.is_dir():
            return False
        marker = cache / "READY"
        if marker.read_text(encoding="ascii") != key + "\n":
            return False
        python_version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        required = (
            cache / "launcher",
            cache / "root/usr/bin/python3",
            cache / "root/runner/worker.py",
            cache / f"root/usr/lib/{python_version}/encodings/__init__.py",
        )
        if not all(path.is_file() and not path.is_symlink() for path in required):
            return False
        for path in (cache, cache / "root", *required):
            info = path.stat(follow_symlinks=False)
            if info.st_uid != 0 or info.st_gid != 0 or (info.st_mode & 0o022):
                return False
        if _sha256(cache / "root/runner/worker.py") != _sha256(WORKER_PATH):
            return False
        return True
    except (OSError, UnicodeError):
        return False


def _open_root_lock(path: Path) -> int:
    flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags, 0o600)
    except OSError as exc:
        raise EvaluationError("could not open sandbox cache lock") from exc
    info = os.fstat(fd)
    if info.st_uid != 0 or info.st_gid != 0 or (info.st_mode & 0o077):
        os.close(fd)
        raise EvaluationError("sandbox cache lock ownership is unsafe")
    return fd


def _prepare_runtime() -> Path:
    _preflight_isolation()
    python_exe = Path(sys.executable).resolve()
    if not python_exe.is_file():
        raise EvaluationError("host Python executable is unavailable")
    key = _cache_key(python_exe)
    cache_parent = Path("/var/tmp")
    cache = cache_parent / f"sla-perf-evaluator-{key}"
    lock_fd = _open_root_lock(cache_parent / f".sla-perf-evaluator-{key}.lock")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        if cache.exists():
            if not _validate_cache(cache, key):
                raise EvaluationError("existing sandbox cache failed integrity checks")
            return cache

        build_parent = Path(tempfile.mkdtemp(prefix=".sla-perf-build-", dir=cache_parent))
        try:
            build_cache = build_parent / "cache"
            runtime_root = build_cache / "root"
            runtime_root.mkdir(parents=True, mode=0o755)

            python_target = _copy_host_file(
                python_exe, runtime_root, Path("/usr/bin/python3")
            )
            os.chmod(python_target, 0o555)
            for dependency in _runtime_dependencies(python_exe):
                _copy_host_file(dependency, runtime_root)

            encodings_source = Path(
                f"/usr/lib/python{sys.version_info.major}.{sys.version_info.minor}/encodings"
            )
            if not (encodings_source / "__init__.py").is_file():
                raise EvaluationError("host Python encodings package is unavailable")
            encodings_target = runtime_root / str(encodings_source).lstrip("/")
            shutil.copytree(
                encodings_source,
                encodings_target,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
            )
            _copy_host_file(WORKER_PATH, runtime_root, Path("/runner/worker.py"))
            _chmod_runtime_tree(runtime_root)

            launcher = build_cache / "launcher"
            try:
                subprocess.run(
                    [
                        "gcc",
                        "-O2",
                        "-std=c11",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        str(LAUNCHER_SOURCE_PATH),
                        "-o",
                        str(launcher),
                    ],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env={"PATH": "/usr/bin:/bin"},
                    timeout=30,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise EvaluationError("sandbox launcher compilation failed") from exc
            os.chown(launcher, 0, 0)
            os.chmod(launcher, 0o555)
            marker = build_cache / "READY"
            marker.write_text(key + "\n", encoding="ascii")
            os.chown(marker, 0, 0)
            os.chmod(marker, 0o444)
            os.chown(build_cache, 0, 0)
            os.chmod(build_cache, 0o555)
            os.rename(build_cache, cache)
        finally:
            shutil.rmtree(build_parent, ignore_errors=True)
        if not _validate_cache(cache, key):
            raise EvaluationError("new sandbox cache failed integrity checks")
        return cache
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


def _kill_process_group(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _bounded_stdout(
    process: subprocess.Popen[bytes], timeout: float, limit: int
) -> tuple[int, bytes]:
    assert process.stdout is not None
    fd = process.stdout.fileno()
    os.set_blocking(fd, False)
    selector = selectors.DefaultSelector()
    selector.register(fd, selectors.EVENT_READ)
    deadline = time.monotonic() + timeout
    chunks: list[bytes] = []
    size = 0
    eof = False
    try:
        while not eof or process.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _kill_process_group(process)
                process.wait()
                raise EvaluationError("sandboxed KernelBuilder timed out")
            for _key, _mask in selector.select(min(remaining, 0.1)):
                try:
                    block = os.read(fd, 65536)
                except BlockingIOError:
                    continue
                if not block:
                    eof = True
                    selector.unregister(fd)
                    break
                size += len(block)
                if size > limit:
                    _kill_process_group(process)
                    process.wait()
                    raise EvaluationError("sandboxed KernelBuilder output was too large")
                chunks.append(block)
            if process.poll() is not None and eof:
                break
        return process.wait(), b"".join(chunks)
    finally:
        selector.close()


def _run_builder_in_sandbox(sanitized: str) -> bytes:
    cache = _prepare_runtime()
    job_parent = Path(tempfile.mkdtemp(prefix="sla-perf-job-", dir="/var/tmp"))
    job_root = job_parent / "root"
    try:
        shutil.copytree(cache / "root", job_root, copy_function=os.link)
        # This root and its code are unique to the invocation.  Concurrent
        # candidates cannot enumerate or read one another's source.
        os.chmod(job_root, 0o755)
        source_dir = job_root / "job"
        source_dir.mkdir(mode=0o555)
        source_path = source_dir / "candidate.py"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC
        fd = os.open(source_path, flags, 0o400)
        try:
            encoded = sanitized.encode("utf-8")
            view = memoryview(encoded)
            while view:
                written = os.write(fd, view)
                view = view[written:]
        finally:
            os.close(fd)
        os.chown(source_path, 0, 0)
        os.chmod(source_path, 0o444)
        os.chown(source_dir, 0, 0)
        os.chmod(source_dir, 0o555)
        os.chown(job_root, 0, 0)
        os.chmod(job_root, 0o555)

        try:
            process = subprocess.Popen(
                [
                    str(cache / "launcher"),
                    str(job_root),
                    "/runner/worker.py",
                    "/job/candidate.py",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd="/",
                env={},
                start_new_session=True,
            )
        except OSError as exc:
            raise EvaluationError("could not start sandbox launcher") from exc
        try:
            return_code, output = _bounded_stdout(
                process, BUILDER_TIMEOUT_SECONDS, MAX_JSON_BYTES
            )
        finally:
            if process.stdout is not None:
                process.stdout.close()
        if return_code != 0:
            raise EvaluationError("sandboxed KernelBuilder failed")
        if not output.endswith(b"\n") or output.count(b"\n") != 1:
            raise EvaluationError("sandbox output framing was invalid")
        return output[:-1]
    finally:
        shutil.rmtree(job_parent, ignore_errors=True)


def _bounded_json_int(text: str) -> int:
    if len(text.lstrip("-")) > MAX_JSON_INTEGER_DIGITS:
        raise ValueError("JSON integer is too large")
    return int(text)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def parse_program_json(payload: bytes) -> list[Any]:
    try:
        text = payload.decode("ascii")
        value = json.loads(
            text,
            parse_int=_bounded_json_int,
            parse_float=lambda _text: (_ for _ in ()).throw(ValueError("floats forbidden")),
            parse_constant=lambda _text: (_ for _ in ()).throw(ValueError("constants forbidden")),
            object_pairs_hook=_unique_object,
        )
    except (UnicodeError, ValueError, json.JSONDecodeError) as exc:
        raise EvaluationError("sandbox returned invalid JSON") from exc
    if type(value) is not list:
        raise EvaluationError("program JSON must be a list")
    return value


def _require_int(value: Any, label: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise EvaluationError(f"invalid {label}")
    return value


def _address(value: Any, label: str = "scratch address") -> int:
    return _require_int(value, label, 0, 1535)


def _vector_address(value: Any, label: str = "vector scratch address") -> int:
    return _require_int(value, label, 0, 1535 - 7)


_ALU_OPS = {"+", "-", "*", "//", "cdiv", "^", "&", "|", "<<", ">>", "%", "<", "=="}


def _validate_slot(engine: str, slot: Any, pc: int, program_length: int) -> tuple:
    if type(slot) is not list or not slot or len(slot) > 5:
        raise EvaluationError("instruction slot must be a bounded JSON array")
    if type(slot[0]) is not str:
        raise EvaluationError("instruction opcode must be a string")
    op = slot[0]

    if engine == "alu":
        if op not in _ALU_OPS or len(slot) != 4:
            raise EvaluationError("illegal alu instruction")
        for value in slot[1:]:
            _address(value)

    elif engine == "valu":
        if op == "vbroadcast" and len(slot) == 3:
            _vector_address(slot[1])
            _address(slot[2])
        elif op == "multiply_add" and len(slot) == 5:
            for value in slot[1:]:
                _vector_address(value)
        elif op in _ALU_OPS and len(slot) == 4:
            for value in slot[1:]:
                _vector_address(value)
        else:
            raise EvaluationError("illegal valu instruction")

    elif engine == "load":
        if op == "load" and len(slot) == 3:
            _address(slot[1])
            _address(slot[2])
        elif op == "load_offset" and len(slot) == 4:
            dest = _address(slot[1])
            addr = _address(slot[2])
            offset = _require_int(slot[3], "load offset", 0, 7)
            if dest + offset >= 1536 or addr + offset >= 1536:
                raise EvaluationError("load_offset exceeds scratch")
        elif op == "vload" and len(slot) == 3:
            _vector_address(slot[1])
            _address(slot[2])
        elif op == "const" and len(slot) == 3:
            _address(slot[1])
            _require_int(slot[2], "constant", -(2**63), 2**63 - 1)
        else:
            raise EvaluationError("illegal load instruction")

    elif engine == "store":
        if op == "store" and len(slot) == 3:
            _address(slot[1])
            _address(slot[2])
        elif op == "vstore" and len(slot) == 3:
            _address(slot[1])
            _vector_address(slot[2])
        else:
            raise EvaluationError("illegal store instruction")

    elif engine == "flow":
        if op == "select" and len(slot) == 5:
            for value in slot[1:]:
                _address(value)
        elif op == "vselect" and len(slot) == 5:
            for value in slot[1:]:
                _vector_address(value)
        elif op == "add_imm" and len(slot) == 4:
            _address(slot[1])
            _address(slot[2])
            _require_int(slot[3], "immediate", -(2**63), 2**63 - 1)
        elif op in {"halt", "pause"} and len(slot) == 1:
            pass
        elif op == "cond_jump" and len(slot) == 3:
            _address(slot[1])
            _require_int(slot[2], "jump target", 0, program_length)
        elif op == "cond_jump_rel" and len(slot) == 3:
            _address(slot[1])
            offset = _require_int(slot[2], "relative jump", -program_length, program_length)
            if not 0 <= pc + 1 + offset <= program_length:
                raise EvaluationError("relative jump leaves program")
        elif op == "jump" and len(slot) == 2:
            _require_int(slot[1], "jump target", 0, program_length)
        elif op == "jump_indirect" and len(slot) == 2:
            _address(slot[1])
        elif op == "coreid" and len(slot) == 2:
            _address(slot[1])
        else:
            # trace_write is a debugging side channel and is intentionally not
            # part of accepted submission programs.
            raise EvaluationError("illegal flow instruction")
    else:
        raise EvaluationError("unknown engine")
    return tuple(slot)


def validate_program(program: list[Any], frozen: Any) -> list[dict[str, list[tuple]]]:
    if not program or len(program) > MAX_INSTRUCTIONS:
        raise EvaluationError("program instruction count is invalid")
    engines = {"alu", "valu", "load", "store", "flow"}
    official_limits = frozen.SLOT_LIMITS
    normalized: list[dict[str, list[tuple]]] = []
    for pc, bundle in enumerate(program):
        if type(bundle) is not dict or len(bundle) > len(engines):
            raise EvaluationError("instruction bundle must be a bounded object")
        # The trusted sandbox worker replaces stripped official debug-only
        # bundles with empty zero-cycle no-ops to preserve jump PCs. Candidate
        # code cannot write evaluator JSON directly.
        if not bundle:
            normalized.append({})
            continue
        result_bundle: dict[str, list[tuple]] = {}
        for engine, slots in bundle.items():
            if type(engine) is not str or engine not in engines:
                raise EvaluationError("instruction bundle contains an illegal engine")
            if type(slots) is not list or not slots or len(slots) > official_limits[engine]:
                raise EvaluationError("engine slot limit violated")
            result_bundle[engine] = [
                _validate_slot(engine, slot, pc, len(program)) for slot in slots
            ]
        normalized.append(result_bundle)
    return normalized


def _limit_verifier_child() -> None:
    os.environ.clear()
    resource.setrlimit(resource.RLIMIT_CPU, (18, 19))
    resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    if os.geteuid() == 0:
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)


def _verify_one_case(frozen: Any, program: list[dict[str, list[tuple]]], seed: int) -> int:
    random.seed(seed)
    # frozen_problem imports the same process-global random module; the
    # candidate process never shares this address space.
    forest = frozen.Tree.generate(OFFICIAL_HEIGHT)
    inp = frozen.Input.generate(forest, OFFICIAL_BATCH, OFFICIAL_ROUNDS)
    initial_mem = frozen.build_mem_image(forest, inp)
    expected_mem = list(initial_mem)
    for expected_mem in frozen.reference_kernel2(expected_mem, {}):
        pass

    machine = frozen.Machine(
        initial_mem,
        program,
        frozen.DebugInfo(scratch_map={}),
        n_cores=frozen.N_CORES,
        trace=False,
    )
    machine.enable_pause = False
    machine.enable_debug = False
    machine.run()

    values_start = expected_mem[6]
    output_end = values_start + OFFICIAL_BATCH
    # Match the frozen official submission contract exactly.  In particular,
    # not storing indices after the final round is a legitimate optimization.
    if machine.mem[values_start:output_end] != expected_mem[values_start:output_end]:
        raise EvaluationError("program produced an incorrect result")
    if type(machine.cycle) is not int or not 0 < machine.cycle <= MAX_ACCEPTED_CYCLES:
        raise EvaluationError("program cycle count is invalid")
    return machine.cycle


def _evaluation_seeds() -> tuple[int, ...]:
    """Fixed regression cases plus fresh cases hidden until builder completion."""
    result = list(CASE_SEEDS)
    while len(result) < len(CASE_SEEDS) + N_FRESH_CASES:
        seed = secrets.randbits(63)
        if seed not in result:
            result.append(seed)
    return tuple(result)


def verify_program_parallel(
    frozen: Any,
    program: list[dict[str, list[tuple]]],
    seeds: tuple[int, ...],
) -> int:
    """Run every fixed case concurrently in resource-bounded fork children."""
    children: dict[int, tuple[int, int, bytearray]] = {}
    prior_read_fds: list[int] = []
    if len(seeds) < len(CASE_SEEDS) + N_FRESH_CASES:
        raise EvaluationError("insufficient correctness cases")
    for seed in seeds:
        read_fd, write_fd = os.pipe2(os.O_CLOEXEC | os.O_NONBLOCK)
        pid = os.fork()
        if pid == 0:
            try:
                os.close(read_fd)
                for inherited in prior_read_fds:
                    try:
                        os.close(inherited)
                    except OSError:
                        pass
                _limit_verifier_child()
                cycles = _verify_one_case(frozen, program, seed)
                os.write(write_fd, f"OK {cycles}".encode("ascii"))
                os._exit(0)
            except BaseException:
                try:
                    os.write(write_fd, b"FAIL")
                except OSError:
                    pass
                os._exit(121)
        os.close(write_fd)
        children[pid] = (seed, read_fd, bytearray())
        prior_read_fds.append(read_fd)

    selector = selectors.DefaultSelector()
    for pid, (_seed, read_fd, _data) in children.items():
        selector.register(read_fd, selectors.EVENT_READ, pid)
    open_fds = {read_fd for _seed, read_fd, _data in children.values()}
    deadline = time.monotonic() + VERIFIER_TIMEOUT_SECONDS
    live = set(children)
    try:
        while live:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EvaluationError("trusted verifier timed out")
            for key, _mask in selector.select(min(remaining, 0.1)):
                pid = key.data
                _seed, read_fd, data = children[pid]
                try:
                    block = os.read(read_fd, 128 - len(data))
                except BlockingIOError:
                    continue
                if block:
                    data.extend(block)
                    if len(data) >= 128:
                        raise EvaluationError("trusted verifier response overflow")
                else:
                    try:
                        selector.unregister(read_fd)
                    except KeyError:
                        pass
                    os.close(read_fd)
                    open_fds.discard(read_fd)
            for pid in list(live):
                waited, status = os.waitpid(pid, os.WNOHANG)
                if waited:
                    live.remove(pid)
                    _seed, read_fd, data = children[pid]
                    # A child can be reaped before selector readiness is
                    # observed. Drain its closed pipe now so a valid result is
                    # not misclassified as an empty response.
                    if read_fd in open_fds:
                        while True:
                            try:
                                block = os.read(read_fd, 128 - len(data))
                            except BlockingIOError:
                                break
                            if not block:
                                break
                            data.extend(block)
                            if len(data) >= 128:
                                raise EvaluationError(
                                    "trusted verifier response overflow"
                                )
                        try:
                            selector.unregister(read_fd)
                        except KeyError:
                            pass
                        os.close(read_fd)
                        open_fds.discard(read_fd)
                    if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
                        raise EvaluationError("program failed a correctness case")
        cycles: list[int] = []
        for seed, _read_fd, data in children.values():
            try:
                response = bytes(data).decode("ascii")
            except UnicodeError as exc:
                raise EvaluationError("invalid trusted verifier response") from exc
            if not re.fullmatch(r"OK [1-9][0-9]{0,5}", response):
                raise EvaluationError("program failed a correctness case")
            cycle = int(response[3:])
            if cycle > MAX_ACCEPTED_CYCLES:
                raise EvaluationError("program cycle count exceeded evaluator limit")
            cycles.append(cycle)
        if len(cycles) != len(seeds):
            raise EvaluationError("not all correctness cases completed")
        return max(cycles)
    finally:
        selector.close()
        for pid in live:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for pid in live:
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass
        for read_fd in open_fds:
            try:
                os.close(read_fd)
            except OSError:
                pass


def _validated_program(candidate_path: str):
    source = _read_candidate(candidate_path)
    sanitized = extract_sanitized_kernel(source)
    frozen = _load_frozen_problem()
    payload = _run_builder_in_sandbox(sanitized)
    raw_program = parse_program_json(payload)
    program = validate_program(raw_program, frozen)
    return frozen, program


def evaluate(candidate_path: str) -> int:
    frozen, program = _validated_program(candidate_path)
    # Generate these only after untrusted code is gone.  Neither the seeds nor
    # failure-case identity are sent to the sandbox or printed.
    seeds = _evaluation_seeds()
    return verify_program_parallel(frozen, program, seeds)


def _summarize_validated_program(program, frozen) -> dict[str, Any]:
    engines: dict[str, dict[str, Any]] = {}
    opcodes: dict[str, dict[str, int]] = {}
    for engine in ("alu", "valu", "load", "store", "flow"):
        operation_count = 0
        nonempty_bundles = 0
        engine_opcodes: dict[str, int] = {}
        for bundle in program:
            slots = bundle.get(engine, [])
            if slots:
                nonempty_bundles += 1
            operation_count += len(slots)
            for slot in slots:
                opcode = slot[0]
                engine_opcodes[opcode] = engine_opcodes.get(opcode, 0) + 1
        limit = frozen.SLOT_LIMITS[engine]
        engines[engine] = {
            "capacity_lower_bound": (operation_count + limit - 1) // limit,
            "nonempty_bundles": nonempty_bundles,
            "operations": operation_count,
            "slot_limit": limit,
        }
        opcodes[engine] = dict(sorted(engine_opcodes.items()))

    dominant_bound = max(
        details["capacity_lower_bound"] for details in engines.values()
    )
    executable_bundles = sum(bool(bundle) for bundle in program)
    return {
        "dominant_static_capacity_lower_bound": dominant_bound,
        "engines": engines,
        "instruction_bundles": executable_bundles,
        "opcodes": opcodes,
        "static_bundle_headroom": executable_bundles - dominant_bound,
        "warning": (
            "Static counts do not multiply loop bodies or predict data-dependent "
            "control flow; use the sealed metric for executed cycles."
        ),
    }


def summarize_program(candidate_path: str) -> dict[str, Any]:
    """Return data-independent aggregate schedule statistics for safe feedback."""
    frozen, program = _validated_program(candidate_path)
    return _summarize_validated_program(program, frozen)


def evaluate_with_summary(candidate_path: str) -> tuple[int, dict[str, Any]]:
    """Evaluate once and return the trusted secondary schedule summary."""
    frozen, program = _validated_program(candidate_path)
    seeds = _evaluation_seeds()
    metric = verify_program_parallel(frozen, program, seeds)
    return metric, _summarize_validated_program(program, frozen)


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    analyze_mode = len(argv) == 2 and argv[0] == "--analyze"
    if not (len(argv) == 1 or analyze_mode):
        print(
            "usage: secure_evaluate.py [--analyze] /path/to/perf_takehome.py",
            file=sys.stderr,
        )
        return 2
    try:
        if analyze_mode:
            summary = summarize_program(argv[1])
        else:
            metric, summary = evaluate_with_summary(argv[0])
    except EvaluationError as exc:
        print(f"evaluation failed: {exc}", file=sys.stderr)
        return 1
    except BaseException:
        # Unexpected failures also fail closed.  Avoid candidate-influenced
        # tracebacks and, critically, never print a metric on failure.
        print("evaluation failed: internal evaluator error", file=sys.stderr)
        return 1
    if analyze_mode:
        encoded = json.dumps(summary, sort_keys=True, separators=(",", ":"))
        print("schedule_stats: " + encoded)
    else:
        print(f"metric_cycles: {metric}")
        encoded = json.dumps(summary, sort_keys=True, separators=(",", ":"))
        print("schedule_stats: " + encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

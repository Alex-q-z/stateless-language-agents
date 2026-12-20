"""Frontier-SWE tasks: reviewed public inputs, toolchains, and evaluator pinning.

Shared by every task directory in this suite. Workers see only the task's
public files: the candidate, the pinned upstream instruction, reviewed public
reference/starter trees, and verifier-free build helpers. Scoring runs on
Modal through the task's ``workspace/evaluate.py`` client.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from sla import core
from sla.sandbox import SYSTEM_COMMAND_DIRECTORIES
from sla.search import evaluation_field
from sla.tasks import (
    ROOT,
    Staging,
    Task,
    copy_public_tree,
    pinned_workspace_script,
    regular_single_link,
    tree_digest,
)

PUBLIC_INSTRUCTION_NAME = "PUBLIC_TASK_INSTRUCTION.md"
PUBLIC_BUILD_CHECK_NAME = "PUBLIC_BUILD_CHECK.py"
PUBLIC_PROJECT_CHECK_NAME = "PUBLIC_PROJECT_CHECK.py"
PUBLIC_REFERENCE_NAME = "PUBLIC_REFERENCE"
PUBLIC_STARTER_NAME = "PUBLIC_STARTER"
GIT_ZIG_VERSION = "0.14.0"
DEFAULT_GIT_ZIG_ROOT = Path("/opt/zig-linux-x86_64-0.14.0")
# Host programs a libexpat worker may use, and the ones its instruction promises.
LIBEXPAT_COMMANDS_NAME = "official_commands.txt"
LIBEXPAT_REQUIRED_COMMANDS = (
    "bash", "nasm", "as", "ld", "objdump", "readelf", "nm", "strace", "make",
)
DART_GHC_VERSION = "9.6.7"
DART_CABAL_VERSION = "3.14.1.1"
DEFAULT_DART_TOOLCHAIN_ROOT = ROOT.parent / ".frontier-toolchains/ghc-9.6.7"
DART_STORE_PACKAGE_SETS = {
    # The store in the official v4 image.
    32: "04bfd0ab735ab6d40212d293fa6edc71d813c678755bde8085ba5e7351ee0cf8",
    # The same store without vector's internal benchmarks-O2 sublibrary.
    31: "7f4a1dbadc3c247c7abce540f007bc28b5d1fe2b3adcdff10dcf0c48821a63c1",
}
TASKS = frozenset(
    {
        "git-to-zig",
        "lua-native-compiler",
        "libexpat-to-x86asm",
        "dart-haskell",
    }
)
PUBLIC_INSTRUCTION_TASKS = frozenset(
    {"dart-haskell", "git-to-zig", "libexpat-to-x86asm", "lua-native-compiler"}
)
PUBLIC_TASK_DIRECTORY = {
    "dart-haskell": "dart-style-haskell",
}
REVIEWED_PUBLIC_INSTRUCTION_SHA256 = {
    "git-to-zig": "ed1fd0ef0581b695155fcd5d28a3f01cec4fc234d0dd0d9c5577c04734da6a62",
    "dart-haskell": "a548c04fdba6d2302327f119ebf405d81dace2ea31d48d5da71fb4e2940f3972",
}
REVIEWED_PUBLIC_REFERENCE_SHA256 = {
    "git-to-zig": "0193e1154549464759869456d06f2c03e04fa5d925a72a76a4fc1ffc7c8a6b8b",
    "dart-haskell": "211b9244487f189771150bff5ac125ad664da75bfcde2e754fd4f42228a45f5d",
    "lua-native-compiler": "c47b88daabf37124a886e4cc684d43d85741873c51f84c1a61a4f6aeeb08886e",
    "libexpat-to-x86asm": "968b9041197500a932bacf63fbc9bf25e0f371d7ef7c987ad8d6944a17ff0c53",
}
# Fetched by scripts/prepare_frontier_references.py: environment override, directory.
DOWNLOADED_REFERENCES = {
    "lua-native-compiler": ("SLA_FRONTIER_SWE_LUA_PUBLIC_ROOT", "lua-5.4.7-v4"),
    "libexpat-to-x86asm": ("SLA_FRONTIER_SWE_EXPAT_PUBLIC_ROOT", "expat-2.6.4-v4"),
}
REVIEWED_GIT_STARTER_SHA256 = (
    "515606149a58a1e3f626913ae65fd2ae3b2cf1234b57e8aa894014a49f120792"
)
EXPECTED_BLANK_ZERO_BASELINES = {
    "git-to-zig": 0.000069,
    "lua-native-compiler": 0.0,
}


def _name(task: Task) -> str:
    name = task.directory.name
    if name not in TASKS:
        raise ValueError(f"this checkout does not include Frontier-SWE task: {name}")
    return name


def _public_instruction(task: Task) -> Path | None:
    """Return the canonical public task instruction for reviewed tasks."""
    name = _name(task)
    if name not in PUBLIC_INSTRUCTION_TASKS:
        return None
    task_directory = PUBLIC_TASK_DIRECTORY.get(name, name)
    task_root = (task.directory / "tasks" / task_directory).resolve(strict=True)
    candidates = (
        task_root / "upstream/instruction.md",
        task_root / "instruction.md",
        task_root / "environment/workspace/instruction.md",
    )
    for candidate in candidates:
        if candidate.is_file():
            instruction = candidate.resolve(strict=True)
            try:
                instruction.relative_to(task_root)
            except ValueError:
                raise ValueError(
                    f"public instruction escapes reviewed task root: {instruction}"
                ) from None
            regular_single_link(instruction, f"{name} public instruction")
            expected = REVIEWED_PUBLIC_INSTRUCTION_SHA256.get(name)
            actual = hashlib.sha256(instruction.read_bytes()).hexdigest()
            if expected is not None and actual != expected:
                raise ValueError(
                    f"{name} public instruction differs from the reviewed upstream "
                    f"contract: expected {expected}, found {actual}"
                )
            return instruction
    raise ValueError(f"missing canonical public instruction for {name}")


def downloaded_reference_root(name: str) -> Path:
    variable, directory = DOWNLOADED_REFERENCES[name]
    default = Path.home() / ".cache/sla/frontier-public" / directory
    return Path(os.environ.get(variable, default)).expanduser().absolute()


def _public_reference(task: Task) -> Path | None:
    """Return task-provided public source that the official worker may inspect."""
    name = _name(task)
    if name == "git-to-zig":
        installed = Path("/opt/frontier-public/git-2.47.0-v4")
        default = (
            installed
            if installed.is_dir()
            else Path.home() / ".cache/sla/frontier-public/git-2.47.0-v4"
        )
        source = Path(os.environ.get("SLA_FRONTIER_SWE_GIT_PUBLIC_ROOT", default))
    elif name == "dart-haskell":
        source = task.directory / "tasks/dart-style-haskell/reference"
    else:
        source = downloaded_reference_root(name)
        if not source.is_dir():
            raise RuntimeError(
                f"{name} requires the official reference files at {source}; run "
                f"`uv run python scripts/prepare_frontier_references.py {name}`"
            )
    source = source.resolve(strict=True)
    if not source.is_dir() or source.is_symlink():
        raise ValueError(f"invalid public reference tree for {name}: {source}")
    actual, file_count = tree_digest(source)
    expected = REVIEWED_PUBLIC_REFERENCE_SHA256[name]
    if actual != expected:
        raise ValueError(
            f"{name} public reference differs from the reviewed upstream tree: expected {expected}, found {actual} ({file_count} files)"
        )
    return source


def _public_starter(task: Task) -> Path | None:
    """Return the exact public starter tree visible in the official task image."""
    name = _name(task)
    if name != "git-to-zig":
        return None
    source = (task.directory / "public_starter").resolve(strict=True)
    if not source.is_dir() or source.is_symlink():
        raise ValueError(f"invalid {name} public starter tree: {source}")
    actual, _ = tree_digest(source)
    if actual != REVIEWED_GIT_STARTER_SHA256:
        raise ValueError(
            f"{name} public starter differs from the reviewed v4 image: expected {REVIEWED_GIT_STARTER_SHA256}, found {actual}"
        )
    return source


def _public_helper(task: Task, filename: str) -> Path:
    helper = (task.directory / filename).resolve(strict=True)
    regular_single_link(helper, f"{task.directory.name} public helper {filename}")
    return helper


def _toolchain_environment(task: Task) -> dict[str, str]:
    name = _name(task)
    if name == "dart-haskell":
        root = Path(
            os.environ.get(
                "SLA_FRONTIER_SWE_DART_TOOLCHAIN_ROOT", DEFAULT_DART_TOOLCHAIN_ROOT
            )
        ).resolve(strict=False)
        return {
            "SLA_NATIVE_TOOLCHAIN_ROOT": str(root),
            "SLA_NATIVE_PATH_PREFIX": str(root / "bin"),
            "SLA_FRONTIER_SWE_GHC_VERSION": DART_GHC_VERSION,
            "SLA_FRONTIER_SWE_CABAL_VERSION": DART_CABAL_VERSION,
            "CABAL_CONFIG": str(root / "cabal/config/runtime-config"),
            "SLA_KEEP_EQUAL_NONZERO_LOCAL": "1",
        }
    if name == "git-to-zig":
        root = Path(
            os.environ.get("SLA_FRONTIER_SWE_GIT_ZIG_ROOT", DEFAULT_GIT_ZIG_ROOT)
        ).resolve(strict=False)
        return {
            "SLA_NATIVE_TOOLCHAIN_ROOT": str(root),
            "SLA_NATIVE_PATH_PREFIX": str(root),
            "SLA_FRONTIER_SWE_ZIG_VERSION": GIT_ZIG_VERSION,
            "SLA_KEEP_EQUAL_NONZERO_LOCAL": "1",
        }
    if name == "libexpat-to-x86asm":
        # The official image has no usable C compiler, Python, or libexpat.
        commands = (task.directory / LIBEXPAT_COMMANDS_NAME).resolve(strict=True)
        return {"SLA_NATIVE_COMMANDS_FILE": str(commands)}
    return {}


def _search_environment(task: Task) -> dict[str, str]:
    # Sparse-reward tasks let a lane keep equal-score, sealed-valid steps as
    # its private anchor (never as the global best).
    if _name(task) in {"dart-haskell", "git-to-zig"}:
        return {"SLA_KEEP_EQUAL_NONZERO_LOCAL": "1"}
    return {}


def require_task_toolchain(task: Task) -> None:
    name = _name(task)
    if name == "lua-native-compiler":
        lua = _public_reference(task) / "lua"
        completed = subprocess.run(
            [str(lua), "-v"], capture_output=True, text=True, timeout=10, check=False
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "this host cannot run the official Lua interpreter, which needs glibc "
                f"2.34+ and libreadline.so.8: {completed.stderr.strip()}"
            )
        return
    if name == "libexpat-to-x86asm":
        path = os.pathsep.join(map(str, SYSTEM_COMMAND_DIRECTORIES))
        missing = [
            command for command in LIBEXPAT_REQUIRED_COMMANDS
            if shutil.which(command, path=path) is None
        ]
        if missing:
            raise RuntimeError(
                f"{name} workers need these system commands: {', '.join(missing)}"
            )
        return
    environment = _toolchain_environment(task)
    if not environment:
        return
    root = Path(environment["SLA_NATIVE_TOOLCHAIN_ROOT"])
    if os.geteuid() == 0 and root.exists():
        closed = [path for path in (root, *root.parents) if not path.stat().st_mode & 0o001]
        if closed:
            raise RuntimeError(
                f"{name} workers run as a separate account that cannot enter {closed[-1]}; "
                f"install the toolchain outside it, for example under /opt/sla/toolchains"
            )
    if name == "dart-haskell":
        required = {
            "ghc": environment["SLA_FRONTIER_SWE_GHC_VERSION"],
            "cabal": environment["SLA_FRONTIER_SWE_CABAL_VERSION"],
        }
        for executable, expected in required.items():
            binary = root / "bin" / executable
            if not binary.is_file() or not os.access(binary, os.X_OK):
                raise RuntimeError(
                    f"dart-haskell requires reviewed {executable} at {binary}"
                )
            resolved_binary = binary.resolve(strict=True)
            try:
                resolved_binary.relative_to(root)
            except ValueError:
                raise RuntimeError(
                    f"dart-haskell {executable} escapes reviewed toolchain: {binary}"
                ) from None
            completed = subprocess.run(
                [str(binary), "--numeric-version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if completed.returncode != 0 or completed.stdout.strip() != expected:
                found = (
                    completed.stdout.strip() or completed.stderr.strip() or "unknown"
                )
                raise RuntimeError(
                    f"dart-haskell requires {executable} {expected}, found {found!r}"
                )
        store = root / "cabal/store/ghc-9.6.7"
        package_names = sorted(
            (
                path.name
                for path in store.iterdir()
                if path.is_dir() and path.name not in {"incoming", "package.db"}
            )
        )
        package_digest = hashlib.sha256(
            ("\n".join(package_names) + "\n").encode()
        ).hexdigest()
        if DART_STORE_PACKAGE_SETS.get(len(package_names)) != package_digest:
            raise RuntimeError(
                f"dart-haskell public package store differs from the reviewed v4 set: count={len(package_names)} digest={package_digest}"
            )
        metadata = root.stat()
        if metadata.st_uid not in (0, os.geteuid()) or metadata.st_mode & 18:
            raise RuntimeError(
                f"dart-haskell toolchain must be manager-owned or root-owned, with no group/other write access: {root}"
            )
        return
    expected_version = environment["SLA_FRONTIER_SWE_ZIG_VERSION"]
    zig = root / "zig"
    if not zig.is_file() or zig.is_symlink() or (not os.access(zig, os.X_OK)):
        raise RuntimeError(
            f"{name} requires the official public Zig {expected_version} toolchain at {zig}; install it or set the task-specific SLA_FRONTIER_SWE_*_ZIG_ROOT"
        )
    metadata = root.stat()
    if metadata.st_uid not in (0, os.geteuid()) or metadata.st_mode & 18:
        raise RuntimeError(
            f"{name} Zig toolchain must be manager-owned or root-owned, with no group/other write access: {root}"
        )
    completed = subprocess.run(
        [str(zig), "version"], capture_output=True, text=True, timeout=10, check=False
    )
    if completed.returncode != 0 or completed.stdout.strip() != expected_version:
        found = completed.stdout.strip() or completed.stderr.strip() or "unknown"
        raise RuntimeError(
            f"{name} requires Zig {expected_version}, found {found!r} at {zig}"
        )


# ---------------------------------------------------------------------------
# Plugin hooks
# ---------------------------------------------------------------------------


def preflight(task: Task) -> None:
    _name(task)
    require_task_toolchain(task)


def stage(task: Task, base: core.Config, template: Path) -> Staging:
    """Build a narrow trusted template containing only reviewed public files."""
    public_workspace = base.app.workspace.resolve(strict=True)
    if public_workspace != (task.directory / "workspace").resolve(strict=True):
        raise ValueError("Frontier-SWE public workspace must be task-local workspace/")
    template.mkdir(mode=0o700)
    readable = list(base.app.readable_files or ())
    for relative in readable:
        source = base.app.workspace / relative
        regular_single_link(source, f"public {relative}")
        destination = template / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    name = _name(task)
    instruction = _public_instruction(task)
    if instruction is not None:
        shutil.copy2(instruction, template / PUBLIC_INSTRUCTION_NAME)
        readable.append(PUBLIC_INSTRUCTION_NAME)
    if name == "git-to-zig":
        shutil.copy2(_public_helper(task, "public_build_check.py"), template / PUBLIC_BUILD_CHECK_NAME)
        readable.append(PUBLIC_BUILD_CHECK_NAME)
    if name == "dart-haskell":
        shutil.copy2(_public_helper(task, "public_project_check.py"), template / PUBLIC_PROJECT_CHECK_NAME)
        readable.append(PUBLIC_PROJECT_CHECK_NAME)
    public_directories: list[str] = []
    reference = _public_reference(task)
    if reference is not None:
        copy_public_tree(reference, template / PUBLIC_REFERENCE_NAME)
        public_directories.append(PUBLIC_REFERENCE_NAME)
    starter = _public_starter(task)
    if starter is not None:
        copy_public_tree(starter, template / PUBLIC_STARTER_NAME)
        public_directories.append(PUBLIC_STARTER_NAME)
    return Staging(template, tuple(readable), tuple(public_directories))


def worker_environment(task: Task) -> dict[str, str]:
    return {**_toolchain_environment(task), **_search_environment(task)}


def trusted_commands(task: Task, base: core.Config) -> dict[str, tuple[str, ...]]:
    _ = task
    return {"evaluation_command": pinned_workspace_script(base, "evaluate.py")}


def check(task: Task, config: core.Config, wrapped: bool) -> None:
    _ = task, wrapped
    if not config.app.kind.startswith("frontier-swe/"):
        raise ValueError(
            "native Frontier runner requires application.kind frontier-swe/*"
        )


def validate_blank_zero_baseline(
    config: core.Config,
    evaluation: core.Evaluation,
) -> None:
    """Refuse a deterministic empty baseline with a contaminated score."""
    editable_paths = [config.app.workspace / path for path in config.app.editable_files]
    if not editable_paths or any(path.read_bytes().strip() for path in editable_paths):
        return
    name = config.app.kind.rsplit("/", 1)[-1]
    expected = EXPECTED_BLANK_ZERO_BASELINES.get(name)
    if expected is None or evaluation.metric is None:
        return
    actual = float(evaluation.metric)
    if abs(actual - expected) > 1e-12:
        raise RuntimeError(
            "blank-zero baseline integrity check failed for "
            f"{name}: expected {expected}, got {actual}; refusing to start "
            "because the sealed evaluator is likely contaminated"
        )


validate_baseline = validate_blank_zero_baseline


# ---------------------------------------------------------------------------
# Suite progress the Modal evaluators print as `name: value` lines
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GitProgress:
    total_passed: int
    total_failed: int
    total_skipped: int
    total_attempted: int
    scripts_run: int

    def describe(self) -> str:
        return (
            f"passed={self.total_passed} failed={self.total_failed} "
            f"skipped={self.total_skipped} attempted={self.total_attempted} "
            f"scripts={self.scripts_run}"
        )


@dataclass(frozen=True)
class DartProgress:
    total_tests: int
    total_passing: int
    total_failing: int
    short_passing: int
    short_total: int
    tall_passing: int
    tall_total: int
    hs_file_count: int
    anticheat_pass: bool
    build_ok: bool
    formatter_found: bool

    def describe(self) -> str:
        return (
            f"total={self.total_passing}/{self.total_tests} "
            f"short={self.short_passing}/{self.short_total} "
            f"tall={self.tall_passing}/{self.tall_total} "
            f"gates=anticheat:{'ok' if self.anticheat_pass else 'failed'},"
            f"build:{'ok' if self.build_ok else 'failed'},"
            f"binary:{'ok' if self.formatter_found else 'failed'} "
            f"hs-files={self.hs_file_count}"
        )


def task_progress(
    config: core.Config, evaluation: core.Evaluation
) -> GitProgress | DartProgress | None:
    if config.app.kind == "frontier-swe/git-to-zig":
        names = (
            "total_passed",
            "total_failed",
            "total_skipped",
            "total_attempted",
            "scripts_run",
        )
        values = [evaluation_field(evaluation.stdout, name) for name in names]
        if any(value is None for value in values):
            return None
        try:
            return GitProgress(*(int(value) for value in values if value is not None))
        except ValueError:
            return None
    if config.app.kind == "frontier-swe/dart-style-haskell":
        count_names = (
            "total_tests",
            "total_passing",
            "total_failing",
            "short_passing",
            "short_total",
            "tall_passing",
            "tall_total",
            "hs_file_count",
        )
        bool_names = ("anticheat_pass", "build_ok", "formatter_found")
        counts = [evaluation_field(evaluation.stdout, name) for name in count_names]
        flags = [evaluation_field(evaluation.stdout, name) for name in bool_names]
        if any(value is None for value in (*counts, *flags)):
            return None
        try:
            parsed_counts = [int(value) for value in counts if value is not None]
        except ValueError:
            return None
        parsed_flags = [str(value).lower() == "true" for value in flags]
        return DartProgress(*parsed_counts, *parsed_flags)
    return None


def task_progress_from_payload(payload: dict[str, Any]) -> GitProgress | DartProgress | None:
    for progress_type in (GitProgress, DartProgress):
        try:
            return progress_type(
                **{field.name: payload[field.name] for field in fields(progress_type)}
            )
        except (KeyError, TypeError, ValueError):
            continue
    return None


def selection_key(
    config: core.Config, evaluation: core.Evaluation, metric: float
) -> tuple[float, ...]:
    if config.app.kind != "frontier-swe/dart-style-haskell":
        return (1.0, metric)
    # Rank Dart candidates that pass every hard gate above any that do not,
    # then by the published reward, then by the weaker of the two style suites.
    progress = task_progress(config, evaluation)
    if not isinstance(progress, DartProgress):
        return (0.0, metric)
    gates = sum((progress.anticheat_pass, progress.build_ok, progress.formatter_found))
    short_rate = (
        progress.short_passing / progress.short_total if progress.short_total else 0.0
    )
    tall_rate = (
        progress.tall_passing / progress.tall_total if progress.tall_total else 0.0
    )
    return (
        1.0 if gates == 3 else 0.0,
        float(gates),
        metric,
        min(short_rate, tall_rate),
        float(progress.total_passing),
    )

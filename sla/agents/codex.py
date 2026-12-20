"""Native Codex workers with Landlock and rootless namespace isolation.

Ordinary users use bubblewrap mount/PID/IPC namespaces with Landlock and
seccomp. Existing root managers retain the separate worker UID backend.
"""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import os
import pwd
import re
import select
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable

from sla import core
from sla import search as swarm
from sla import sandbox
from sla.agents.cli_profiles import DISABLED_CODEX_FEATURES
from sla.sandbox import require_worker_environment_identity


LANDLOCK_SOURCE = Path(__file__).resolve().parents[1] / "landlock_exec.c"
ADVISOR_RESET_EXEC = Path(__file__).resolve().with_name("codex_home_reset_exec.py")
PROFILE = Path(__file__).resolve().with_name("profiles") / "codex.toml"
REQUIRED_CODEX = "codex"
REQUIRED_MODEL = "gpt-5.5"
ALLOWED_WORKER_MODELS = (REQUIRED_MODEL, "gpt-5.6-terra")
LANDLOCK_CREATE_RULESET = 444
LANDLOCK_CREATE_RULESET_VERSION = 1
DEFAULT_ISOLATION_USER = swarm.DEFAULT_ISOLATION_USER
DEFAULT_ALLOWED_DOMAINS = (
    "chatgpt.com",
    "openai.com",
    "oaistatic.com",
    "oaiusercontent.com",
)
NATIVE_DISABLED_CODEX_FEATURES = (
    "apps",
    "browser_use",
    "browser_use_external",
    "browser_use_full_cdp_access",
    "computer_use",
    "image_generation",
    "in_app_browser",
    "multi_agent",
    "plugins",
    # The unified exec backend intermittently fails to create its helper
    # process inside the outer Landlock worker, leaving otherwise healthy
    # attempts blocked until the 30-minute agent timeout.  Keep the stable
    # shell_tool backend enabled for workers instead.
    "unified_exec",
)


def landlock_abi() -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    return int(
        libc.syscall(
            LANDLOCK_CREATE_RULESET,
            0,
            0,
            LANDLOCK_CREATE_RULESET_VERSION,
        )
    )


def compile_landlock_helper() -> Path:
    if not LANDLOCK_SOURCE.is_file():
        raise RuntimeError(f"Landlock launcher source is missing: {LANDLOCK_SOURCE}")
    digest = hashlib.sha256(LANDLOCK_SOURCE.read_bytes()).hexdigest()[:20]
    cache = Path("/var/tmp") if os.geteuid() == 0 else sandbox.user_cache_directory()
    target = cache / f"sla-landlock-exec-{digest}"
    if target.is_file() and not target.is_symlink() and os.access(target, os.X_OK):
        metadata = target.stat()
        if metadata.st_uid == os.geteuid() and not metadata.st_mode & 0o022:
            return target
    descriptor, temporary_name = tempfile.mkstemp(prefix=".sla-landlock-", dir=cache)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        completed = subprocess.run(
            [
                "gcc",
                "-O2",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                str(LANDLOCK_SOURCE),
                "-o",
                str(temporary),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "failed to compile Landlock launcher: "
                + (completed.stderr.strip() or completed.stdout.strip())
            )
        os.chmod(temporary, 0o755)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


class DomainAllowlistProxy:
    """Minimal CONNECT/HTTP proxy restricted to reviewed model-service domains."""

    _HEAD_LIMIT = 64 * 1024
    _CONNECT_TIMEOUT = 30.0

    def __init__(self, domains: tuple[str, ...] = DEFAULT_ALLOWED_DOMAINS) -> None:
        cleaned: list[str] = []
        for domain in domains:
            value = domain.strip().lower()
            if value.startswith("*."):
                value = value[2:]
            if value and value not in cleaned:
                cleaned.append(value)
        if not cleaned:
            raise ValueError("at least one proxy domain is required")
        self._domains = tuple(cleaned)
        self._listener: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stopping = threading.Event()
        self.port: int | None = None

    def start(self) -> int:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener = listener
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            listener.listen(128)
            self.port = int(listener.getsockname()[1])
            thread = threading.Thread(
                target=self._serve,
                name="sla-landlock-proxy",
                daemon=True,
            )
            thread.start()
            self._thread = thread
        except BaseException:
            self.stop()
            raise
        return self.port

    def stop(self) -> None:
        self._stopping.set()
        if self._listener is not None:
            try:
                self._listener.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self._listener.close()
            except OSError:
                pass
            self._listener = None
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def _serve(self) -> None:
        listener = self._listener
        if listener is None:
            return
        while not self._stopping.is_set():
            try:
                connection, _address = listener.accept()
            except OSError:
                break
            threading.Thread(
                target=self._handle,
                args=(connection,),
                daemon=True,
            ).start()

    def _handle(self, connection: socket.socket) -> None:
        try:
            head = self._read_head(connection)
            if head is None:
                return
            request_line, rest = head.split(b"\r\n", 1)
            parts = request_line.decode("latin-1", "replace").split(" ")
            if len(parts) != 3:
                connection.sendall(b"HTTP/1.1 400 Bad Request\r\n\r\n")
                return
            method, target, version = parts
            if method.upper() == "CONNECT":
                self._tunnel(connection, target)
            else:
                self._forward_http(connection, method, target, version, rest)
        except (OSError, ValueError):
            pass
        finally:
            try:
                connection.close()
            except OSError:
                pass

    def _read_head(self, connection: socket.socket) -> bytes | None:
        connection.settimeout(self._CONNECT_TIMEOUT)
        head = b""
        while b"\r\n\r\n" not in head:
            if len(head) > self._HEAD_LIMIT:
                return None
            chunk = connection.recv(8192)
            if not chunk:
                return None
            head += chunk
        return head

    @staticmethod
    def _split_host_port(authority: str, default_port: int) -> tuple[str, int]:
        if authority.startswith("["):
            host, _, rest = authority[1:].partition("]")
            port = int(rest[1:]) if rest.startswith(":") else default_port
            return host, port
        host, separator, port_text = authority.rpartition(":")
        if separator and port_text.isdigit():
            return host, int(port_text)
        return authority, default_port

    def _dial(self, authority: str, default_port: int) -> socket.socket:
        host, port = self._split_host_port(authority, default_port)
        normalized = host.rstrip(".").lower()
        if not any(
            normalized == domain or normalized.endswith("." + domain)
            for domain in self._domains
        ):
            raise OSError("proxy destination denied")
        return socket.create_connection((host, port), timeout=self._CONNECT_TIMEOUT)

    def _tunnel(self, connection: socket.socket, target: str) -> None:
        try:
            upstream = self._dial(target, 443)
        except OSError:
            connection.sendall(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
            return
        with upstream:
            connection.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            self._relay(connection, upstream)

    def _forward_http(
        self,
        connection: socket.socket,
        method: str,
        target: str,
        version: str,
        rest: bytes,
    ) -> None:
        if "://" not in target:
            connection.sendall(b"HTTP/1.1 400 Bad Request\r\n\r\n")
            return
        authority_and_path = target.split("://", 1)[1]
        authority, slash, path = authority_and_path.partition("/")
        try:
            upstream = self._dial(authority, 80)
        except OSError:
            connection.sendall(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
            return
        with upstream:
            origin = f"{method} {slash + path or '/'} {version}".encode("latin-1")
            upstream.sendall(origin + b"\r\n" + rest)
            self._relay(connection, upstream)

    @staticmethod
    def _relay(first: socket.socket, second: socket.socket) -> None:
        first.settimeout(None)
        second.settimeout(None)
        sockets = [first, second]
        peer = {first: second, second: first}
        while True:
            readable, _, errored = select.select(sockets, [], sockets, 300)
            if errored or not readable:
                return
            for source in readable:
                try:
                    data = source.recv(65536)
                    if not data:
                        return
                    peer[source].sendall(data)
                except OSError:
                    return


@dataclass
class NativeCodexRuntime:
    root: Path
    state_root: Path
    advisor_home: Path
    advisor_auth_seed: Path
    advisor_config_seed: Path
    worker_homes: tuple[Path, ...]
    worker_temps: tuple[Path, ...]
    worker_auth_seed: Path
    worker_config_seed: Path
    helper: Path
    proxy: DomainAllowlistProxy
    proxy_port: int
    user_name: str
    uid: int
    gid: int
    bubblewrap: Path | None = None
    execution_path: str = ""
    executable_read_paths: tuple[Path, ...] = ()

    def close(self) -> None:
        self.proxy.stop()
        # Both trees contain copied subscription credentials. They are runtime
        # state, not run artifacts; the manifest is copied into the run before
        # this cleanup and intentionally contains no credential material.
        for directory in (self.state_root, self.root):
            swarm._remove_workspace_tree(directory, isolation_user=self.user_name)


def _profile_text(*, worker: bool) -> str:
    disabled = NATIVE_DISABLED_CODEX_FEATURES if worker else (
        *NATIVE_DISABLED_CODEX_FEATURES,
        "shell_tool",
    )
    lines = [
        'web_search = "disabled"',
        'approval_policy = "never"',
        f'sandbox_mode = "{"danger-full-access" if worker else "read-only"}"',
        "",
        "[features]",
    ]
    lines.extend(f"{feature} = false" for feature in disabled)
    return "\n".join(lines) + "\n"


def _chown_tree(path: Path, uid: int, gid: int) -> None:
    if (uid, gid) == (os.geteuid(), os.getegid()):
        return
    os.chown(path, uid, gid)
    for root, directories, files in os.walk(path):
        os.chown(root, uid, gid)
        for name in directories:
            os.chown(Path(root) / name, uid, gid)
        for name in files:
            os.chown(Path(root) / name, uid, gid)


def prepare_advisor(root: Path, auth_source: Path) -> tuple[Path, Path, Path]:
    advisor_home = root / "advisor"
    advisor_home.mkdir(mode=0o700)
    advisor_auth_seed = root / "advisor-auth.seed.json"
    advisor_config_seed = root / "advisor-config.seed.toml"
    shutil.copy2(auth_source, advisor_auth_seed)
    advisor_config_seed.write_text(
        _profile_text(worker=False),
        encoding="utf-8",
    )
    for path in (advisor_auth_seed, advisor_config_seed):
        os.chmod(path, 0o600)
    shutil.copy2(advisor_config_seed, advisor_home / "config.toml")
    shutil.copy2(advisor_auth_seed, advisor_home / "auth.json")
    os.chmod(advisor_home / "config.toml", 0o600)
    os.chmod(advisor_home / "auth.json", 0o600)
    return advisor_home, advisor_auth_seed, advisor_config_seed


def wrap_advisor(config: core.Config, runtime: Any) -> core.AgentConfig:
    advisor_command = (
        sys.executable,
        str(ADVISOR_RESET_EXEC),
        "--home",
        str(runtime.advisor_home),
        "--auth-seed",
        str(runtime.advisor_auth_seed),
        "--config-seed",
        str(runtime.advisor_config_seed),
        "--",
        *config.advisor.command,
    )
    return replace(
        config.advisor,
        command=advisor_command,
        environment={
            **config.advisor.environment,
            "CODEX_HOME": str(runtime.advisor_home),
            "HOME": str(runtime.advisor_home),
            "PATH": getattr(runtime, "execution_path", "") or f"{Path(sys.prefix) / 'bin'}:/usr/local/bin:/usr/bin:/bin",
            "SLA_AGENT_ROLE": "advisor",
            "SLA_SANITIZE_SUBPROCESS_ENV": "1",
        },
    )


def prepare_native_codex_runtime(
    *,
    workers: int,
    source_home: Path,
    runtime_root: Path,
    name: str,
    isolation_user: str = DEFAULT_ISOLATION_USER,
) -> NativeCodexRuntime:
    if workers < 1:
        raise ValueError("workers must be positive")
    if sys.platform != "linux" or landlock_abi() < 4:
        raise RuntimeError("native Codex workers require Linux Landlock ABI 4+")
    user, bubblewrap = sandbox.worker_identity(isolation_user, DEFAULT_ISOLATION_USER)
    isolation_user = user.pw_name
    execution_path, executable_read_paths = ("", ())
    if bubblewrap is not None:
        execution_path, executable_read_paths = sandbox.command_installation("codex")

    source_home = source_home.expanduser().resolve()
    auth_source = source_home / "auth.json"
    if not auth_source.is_file() or auth_source.is_symlink():
        raise ValueError(f"Codex auth is missing or unsafe: {auth_source}")
    require_fresh_codex_login(auth_source)
    codex_binary = Path("/usr/local/bin/codex")
    if bubblewrap is None and (not codex_binary.is_file() or not os.access(codex_binary, os.X_OK)):
        raise RuntimeError(
            "shared /usr/local/bin/codex executable is unavailable; install "
            "@openai/codex system-wide or link a globally traversable Codex "
            "executable to /usr/local/bin/codex"
        )

    helper = compile_landlock_helper()
    runtime_root = runtime_root.expanduser().resolve()
    runtime_root.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-")[:96]
    root = Path(
        tempfile.mkdtemp(
            prefix=f"{safe_name or 'sla-codex'}-native-",
            dir=str(runtime_root),
        )
    ).resolve()
    with ExitStack() as cleanup:
        cleanup.callback(swarm._remove_workspace_tree, root, isolation_user=isolation_user)
        os.chmod(root, 0o700 if bubblewrap else 0o711)

        advisor_home, advisor_auth_seed, advisor_config_seed = prepare_advisor(root, auth_source)

        worker_auth_seed = root / "worker-auth.seed.json"
        worker_config_seed = root / "worker-config.seed.toml"
        shutil.copy2(auth_source, worker_auth_seed)
        worker_config_seed.write_text(_profile_text(worker=True), encoding="utf-8")
        os.chmod(worker_auth_seed, 0o600)
        os.chmod(worker_config_seed, 0o600)

        run_key = hashlib.sha256(os.fsencode(str(root))).hexdigest()[:20]
        state_parent = sandbox.agent_state_directory()
        state_root = state_parent / run_key
        state_root.parent.mkdir(mode=0o711, parents=True, exist_ok=True)
        os.chmod(state_root.parent, 0o700 if bubblewrap else 0o711)
        state_root.mkdir(mode=0o711)
        cleanup.callback(swarm._remove_workspace_tree, state_root, isolation_user=isolation_user)
        os.chmod(state_root, 0o700 if bubblewrap else 0o711)

        worker_homes: list[Path] = []
        worker_temps: list[Path] = []
        for worker_id in range(workers):
            home = state_root / f"worker{worker_id}"
            home.mkdir(mode=0o700)
            shutil.copy2(worker_config_seed, home / "config.toml")
            shutil.copy2(worker_auth_seed, home / "auth.json")
            os.chmod(home / "auth.json", 0o600)
            temporary = state_root / f"tmp-worker{worker_id}"
            temporary.mkdir(mode=0o700)
            _chown_tree(home, user.pw_uid, user.pw_gid)
            _chown_tree(temporary, user.pw_uid, user.pw_gid)
            worker_homes.append(home)
            worker_temps.append(temporary)

        proxy = DomainAllowlistProxy()
        cleanup.callback(proxy.stop)
        proxy_port = proxy.start()
        manifest = {
            "version": 1,
            "mode": "native-codex-external-landlock",
            "landlock_abi": landlock_abi(),
            "landlock_helper": str(helper),
            "landlock_source_sha256": hashlib.sha256(LANDLOCK_SOURCE.read_bytes()).hexdigest(),
            "advisor_home": str(advisor_home),
            "advisor_reset_exec": str(ADVISOR_RESET_EXEC),
            "advisor_reset_exec_sha256": hashlib.sha256(
                ADVISOR_RESET_EXEC.read_bytes()
            ).hexdigest(),
            "advisor_context_policy": "fresh-session-per-call",
            "state_root": str(state_root),
            "worker_homes": [str(path) for path in worker_homes],
            "worker_temps": [str(path) for path in worker_temps],
            "isolation_user": isolation_user,
            "uid": user.pw_uid,
            "gid": user.pw_gid,
            "allowed_domains": list(DEFAULT_ALLOWED_DOMAINS),
            "proxy_port": proxy_port,
            "disabled_worker_features": list(NATIVE_DISABLED_CODEX_FEATURES),
            "inner_codex_sandbox": "danger-full-access",
            "outer_sandbox": "bubblewrap+landlock+seccomp" if bubblewrap else "landlock+seccomp",
            "rootless": bubblewrap is not None,
            "udp_and_raw_sockets": "denied",
            "io_uring_setup": "denied",
            "new_session_escape": "denied",
        }
        manifest_path = root / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.chmod(manifest_path, 0o600)
        runtime = NativeCodexRuntime(
            root=root,
            state_root=state_root,
            advisor_home=advisor_home,
            advisor_auth_seed=advisor_auth_seed,
            advisor_config_seed=advisor_config_seed,
            worker_homes=tuple(worker_homes),
            worker_temps=tuple(worker_temps),
            worker_auth_seed=worker_auth_seed,
            worker_config_seed=worker_config_seed,
            helper=helper,
            proxy=proxy,
            proxy_port=proxy_port,
            user_name=isolation_user,
            uid=user.pw_uid,
            gid=user.pw_gid,
            bubblewrap=bubblewrap,
            execution_path=execution_path,
            executable_read_paths=executable_read_paths,
        )
        cleanup.pop_all()
        return runtime


def _unique_existing(paths: list[Path], *, exclude: list[Path]) -> list[Path]:
    excluded = {path.resolve() for path in exclude}
    seen: set[Path] = set()
    result: list[Path] = []
    for path in paths:
        if not path.exists():
            continue
        resolved = path.resolve()
        if resolved in excluded or resolved in seen:
            continue
        seen.add(resolved)
        result.append(resolved)
    return result


def _reviewed_worker_toolchain(config: core.Config) -> tuple[Path | None, str]:
    """Validate a manager-selected public toolchain before exposing it read-only."""
    raw_root = config.worker.environment.get("SLA_NATIVE_TOOLCHAIN_ROOT", "").strip()
    raw_prefix = config.worker.environment.get("SLA_NATIVE_PATH_PREFIX", "").strip()
    if not raw_root and not raw_prefix:
        return None, ""
    if not raw_root or not raw_prefix:
        raise ValueError("native toolchain root and PATH prefix must be configured together")
    root = Path(raw_root)
    prefix = Path(raw_prefix)
    if not root.is_absolute() or not prefix.is_absolute():
        raise ValueError("native toolchain paths must be absolute")
    root = root.resolve(strict=True)
    prefix = prefix.resolve(strict=True)
    if prefix != root and root not in prefix.parents:
        raise ValueError("native PATH prefix must be inside the reviewed toolchain root")
    metadata = root.stat()
    if not root.is_dir() or metadata.st_uid not in (0, os.geteuid()) or metadata.st_mode & 0o022:
        raise ValueError(
            f"native toolchain must be owned by root or the manager and not writable by other users: {root}"
        )
    return root, str(prefix)


def _native_public_directories(config: core.Config) -> tuple[str, ...]:
    raw = config.worker.environment.get("SLA_NATIVE_PUBLIC_DIRECTORIES", "")
    result: list[str] = []
    for relative in raw.split(":"):
        if not relative:
            continue
        path = Path(relative)
        if path.is_absolute() or len(path.parts) != 1 or relative in {".", "..", ".git"}:
            raise ValueError(f"unsafe native public directory name: {relative!r}")
        if relative in result:
            raise ValueError(f"duplicate native public directory: {relative}")
        result.append(relative)
    return tuple(result)


def _set_public_tree_read_only(root: Path) -> None:
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"native public tree must be a real directory: {root}")
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"native public tree contains a symlink: {path}")
        executable = path.is_dir() or path.stat().st_mode & 0o111
        os.chmod(path, 0o555 if executable else 0o444)
    os.chmod(root, 0o555)


def _remove_public_tree(root: Path) -> None:
    """Remove protected directories without modifying their hardlinked files."""
    swarm._remove_workspace_tree(root)


def _copy_native_public_tree(source: Path, destination: Path) -> None:
    """Hard-link a public tree, retrying transient shared-filesystem misses."""
    last_error: OSError | shutil.Error | None = None
    for attempt in range(5):
        if destination.is_dir() and not destination.is_symlink():
            _remove_public_tree(destination)
        else:
            destination.unlink(missing_ok=True)
        try:
            shutil.copytree(source, destination, copy_function=os.link)
            return
        except (OSError, shutil.Error) as error:
            last_error = error
            if attempt == 4:
                break
            time.sleep(0.25 * (attempt + 1))
    assert last_error is not None
    raise last_error


def _public_tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    if not root.is_dir() or root.is_symlink():
        return "missing"
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            return "symlink"
        if path.is_dir():
            digest.update(b"D\0" + relative.encode() + b"\0")
        elif path.is_file():
            digest.update(b"F\0" + relative.encode() + b"\0")
            digest.update(path.read_bytes())
        else:
            return "special"
    return digest.hexdigest()


def apply_native_codex_runtime(
    configs: list[core.Config],
    runtime: NativeCodexRuntime,
) -> list[core.Config]:
    if len(configs) != len(runtime.worker_homes):
        raise ValueError("native runtime worker-home count does not match configs")
    if not ADVISOR_RESET_EXEC.is_file() or ADVISOR_RESET_EXEC.is_symlink():
        raise RuntimeError(f"trusted advisor reset wrapper is unavailable: {ADVISOR_RESET_EXEC}")

    result: list[core.Config] = []
    for worker_id, (config, home, temporary) in enumerate(
        zip(configs, runtime.worker_homes, runtime.worker_temps, strict=True)
    ):
        toolchain_root, toolchain_path = _reviewed_worker_toolchain(config)
        public_directories = _native_public_directories(config)
        workspace = config.app.workspace.resolve()
        os.chmod(workspace, 0o700 if getattr(runtime, "bubblewrap", None) else 0o777)
        for path in workspace.iterdir():
            if path.is_file() and not path.is_symlink():
                os.chmod(
                    path,
                    0o666 if path.name in config.app.editable_files else 0o444,
                )
        for relative in public_directories:
            _set_public_tree_read_only(workspace / relative)
        rw_paths = [workspace, home.resolve(), temporary.resolve()]
        system_paths, restricted_path = sandbox.worker_toolset(
            runtime, config.worker.environment.get("SLA_NATIVE_COMMANDS_FILE", ""), "codex"
        )
        ro_paths = _unique_existing(
            [
                *system_paths,
                Path("/etc"),
                Path("/proc"),
                Path("/sys"),
                Path("/dev/urandom"),
                Path("/dev/random"),
                *([toolchain_root] if toolchain_root is not None else []),
            ],
            exclude=rw_paths,
        )
        command = sandbox.worker_command(
            runtime, readable=ro_paths, writable=rw_paths,
            protected=[
                workspace / relative
                for relative in (*public_directories, *(config.app.readable_files or ()))
                if relative not in config.app.editable_files
            ],
            command=list(config.worker.command), cwd=workspace,
        )
        proxy = f"http://127.0.0.1:{runtime.proxy_port}"
        worker_env = {
            **config.worker.environment,
            "CODEX_HOME": str(home),
            "HOME": str(home),
            "USER": runtime.user_name,
            "LOGNAME": runtime.user_name,
            "TMPDIR": str(temporary),
            "PATH": restricted_path or ":".join(
                part
                for part in (
                    toolchain_path,
                    getattr(runtime, "execution_path", ""),
                    str(Path(sys.prefix) / "bin"),
                    "/usr/local/bin",
                    "/usr/bin",
                    "/bin",
                )
                if part
            ),
            "HTTP_PROXY": proxy,
            "HTTPS_PROXY": proxy,
            "ALL_PROXY": proxy,
            "http_proxy": proxy,
            "https_proxy": proxy,
            "all_proxy": proxy,
            "NO_PROXY": "",
            "no_proxy": "",
            "SLA_NATIVE_TOOLS": "1",
            "SLA_NATIVE_ROOTLESS": "1" if getattr(runtime, "bubblewrap", None) else "0",
            "SLA_ACCEPT_CHANGED_ON_NONZERO": "1",
            "SLA_SANITIZE_SUBPROCESS_ENV": "1",
        }
        worker_env.pop("SLA_NATIVE_COMMANDS_FILE", None)  # manager-side path
        result.append(
            replace(
                config,
                advisor=wrap_advisor(config, runtime),
                worker=replace(
                    config.worker,
                    command=tuple(command),
                    environment=worker_env,
                ),
            )
        )
    return result


def _run_as_worker(
    config: core.Config,
    arguments: list[str],
    *,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    user = pwd.getpwnam(config.worker.environment["USER"])
    prefix: list[str] = []
    if user.pw_uid != os.geteuid():
        if os.geteuid() != 0:
            raise PermissionError("cannot switch to another worker UID without root")
        setpriv = shutil.which("setpriv")
        if not setpriv:
            raise RuntimeError("setpriv is unavailable")
        prefix = [setpriv, "--reuid", str(user.pw_uid), "--regid", str(user.pw_gid),
                  "--init-groups", "--"]
    environment = os.environ.copy()
    environment.update(config.worker.environment)
    return subprocess.run(
        [*prefix, *arguments],
        cwd=config.app.workspace,
        env=environment,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _workspace_relative_path(config: core.Config, path: Path) -> Path:
    workspace = config.app.workspace.resolve()
    try:
        relative = path.absolute().relative_to(workspace)
    except ValueError as exc:
        raise ValueError(f"worker path escapes workspace: {path}") from exc
    if not relative.parts or ".." in relative.parts:
        raise ValueError("worker path must be strictly inside the workspace")
    return relative


def _remove_workspace_path(config: core.Config, path: Path) -> None:
    """Remove mixed manager/worker state without following links out of the lane."""
    _workspace_relative_path(config, path)
    swarm._remove_workspace_tree(
        path,
        isolation_user=config.worker.environment.get("USER", DEFAULT_ISOLATION_USER),
    )


def _write_workspace_text_as_worker(
    config: core.Config,
    path: Path,
    content: str,
    *,
    append: bool = False,
) -> None:
    """Write worker-owned state without relying on root override semantics."""
    relative = _workspace_relative_path(config, path)
    mode = "a" if append else "w"
    script = (
        "from pathlib import Path; import sys; "
        "handle = Path(sys.argv[1]).open(sys.argv[2], encoding='utf-8'); "
        "handle.write(sys.stdin.read()); handle.close()"
    )
    written = _run_as_worker(
        config,
        [sys.executable, "-I", "-S", "-c", script, str(relative), mode],
        input_text=content,
    )
    if written.returncode != 0:
        raise RuntimeError(
            f"failed to write worker-owned path {relative}: {written.stderr}"
        )


def require_fresh_codex_login(auth_source: Path) -> None:
    """Reject an expired ChatGPT login before copying it to the agents.

    Each copy would refresh it independently, but a refresh token works only once
    and the new one never reaches the source, which leaves the user logged out.
    """
    try:
        token = json.loads(auth_source.read_text(encoding="utf-8"))["tokens"]["access_token"]
        claims = token.split(".")[1]
        claims += "=" * (-len(claims) % 4)
        expires = int(json.loads(base64.urlsafe_b64decode(claims))["exp"])
    except (KeyError, IndexError, TypeError, ValueError):
        return  # API-key login, or a token without a readable expiry.
    when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(expires))
    if expires <= time.time() + 3600:
        raise RuntimeError(f"Codex login expired or expires within an hour ({when}); run `codex login`")
    print(f"Codex login valid until {when}; run `codex login` first if this run may last longer", flush=True)


def _sanitized_auth_payload(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    tokens = payload.get("tokens")
    if not isinstance(tokens, dict):
        return None
    required_tokens = ("access_token", "account_id", "id_token", "refresh_token")
    if any(not isinstance(tokens.get(key), str) or not tokens[key] for key in required_tokens):
        return None
    auth_mode = payload.get("auth_mode")
    last_refresh = payload.get("last_refresh")
    api_key = payload.get("OPENAI_API_KEY")
    if not isinstance(auth_mode, str) or len(auth_mode) > 32:
        return None
    if not isinstance(last_refresh, str) or not re.fullmatch(
        r"[0-9T:Z+.-]{1,64}", last_refresh
    ):
        return None
    if api_key is not None and (not isinstance(api_key, str) or len(api_key) > 512):
        return None
    return {
        "auth_mode": auth_mode,
        "OPENAI_API_KEY": api_key,
        "tokens": {key: tokens[key] for key in required_tokens},
        "last_refresh": last_refresh,
    }


def reset_native_worker_state(runtime: NativeCodexRuntime, worker_id: int) -> None:
    """Clear every cross-attempt worker artifact while preserving valid refreshed auth."""
    home = runtime.worker_homes[worker_id]
    temporary = runtime.worker_temps[worker_id]
    if getattr(runtime, "bubblewrap", None) is not None:
        for directory in (home, temporary):
            if directory.is_symlink():
                raise ValueError(f"worker state must not be a symlink: {directory}")
            directory.chmod(0o700)
    refreshed = _sanitized_auth_payload(home / "auth.json")
    for directory in (home, temporary):
        for child in list(directory.iterdir()):
            swarm._remove_workspace_tree(child, isolation_user=runtime.user_name)
    shutil.copy2(runtime.worker_config_seed, home / "config.toml")
    if refreshed is None:
        shutil.copy2(runtime.worker_auth_seed, home / "auth.json")
    else:
        (home / "auth.json").write_text(
            json.dumps(refreshed, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    os.chmod(home / "config.toml", 0o600)
    os.chmod(home / "auth.json", 0o600)
    _chown_tree(home, runtime.uid, runtime.gid)
    _chown_tree(temporary, runtime.uid, runtime.gid)


def _restore_workspace_access(config: core.Config) -> None:
    """Recover a lane's mode before inspecting worker-controlled entries.

    A same-UID worker can chmod its own workspace even though it cannot replace
    the lane from its read-only parent. Anchor every component without following
    symlinks, and chmod only the manager's or the configured worker's directory.
    """
    workspace = Path(os.path.abspath(config.app.workspace))
    mode = 0o700 if config.worker.environment.get("SLA_NATIVE_ROOTLESS") == "1" else 0o777
    anchor = os.open(workspace.anchor, os.O_PATH | os.O_DIRECTORY)
    try:
        for component in workspace.parts[1:]:
            child = os.open(
                component, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=anchor,
            )
            os.close(anchor)
            anchor = child
        owner = os.fstat(anchor).st_uid
        worker = None
        if owner != os.geteuid():
            name = config.worker.environment.get("USER", "").strip()
            if not name:
                raise PermissionError(
                    f"cannot restore another owner's workspace without a configured worker: {workspace}"
                )
            worker = pwd.getpwnam(name)
            if os.geteuid() != 0 or owner != worker.pw_uid:
                raise PermissionError(
                    f"workspace owner is neither the manager nor configured worker: {workspace}"
                )
        anchored_path = f"/proc/self/fd/{anchor}"
        try:
            os.chmod(anchored_path, mode)
        except PermissionError:
            if worker is None:
                raise
            setpriv = shutil.which("setpriv")
            if not setpriv:
                raise RuntimeError("setpriv is required to restore worker-owned workspace access")
            result = subprocess.run(
                [setpriv, "--reuid", str(worker.pw_uid), "--regid", str(worker.pw_gid),
                 "--init-groups", "--", sys.executable, "-I", "-S", "-c",
                 "import os, sys; os.chmod(sys.argv[1], int(sys.argv[2]))",
                 anchored_path, str(mode)],
                pass_fds=(anchor,), capture_output=True, text=True, timeout=30,
                check=False,
            )
            if result.returncode != 0:
                raise RuntimeError(f"failed to restore workspace access: {result.stderr}")
    finally:
        os.close(anchor)


def restore_worker_outputs(config: core.Config) -> None:
    """Let the manager read what a finished worker wrote.

    A worker that replaces an editable file atomically can leave it mode 0600.
    Root cannot read that on a root-squashed network filesystem, so the worker
    account, which owns the file, reopens it.
    """
    _restore_workspace_access(config)
    for relative in config.app.editable_files:
        try:
            metadata = (config.app.workspace / relative).lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(metadata.st_mode) and metadata.st_uid != os.geteuid():
            result = _run_as_worker(config, ["/bin/chmod", "0666", "--", relative])
            if result.returncode != 0:
                raise RuntimeError(f"cannot read worker output {relative}: {result.stderr.strip()}")


def prepare_native_worker_workspace(config: core.Config, public_template: Path) -> None:
    """Restore public files, remove cross-attempt scratch, and refresh git baseline."""
    _restore_workspace_access(config)
    workspace = config.app.workspace
    public_directories = _native_public_directories(config)
    allowed = set(config.app.readable_files or ()) | set(public_directories) | {".git"}
    for child in list(workspace.iterdir()):
        if child.name in allowed:
            continue
        # Worker scratch trees can inherit 0555 modes and, on root-squashed
        # network filesystems, root cannot override their worker ownership.
        _remove_workspace_path(config, child)
    for relative in config.app.readable_files or ():
        if relative in config.app.editable_files:
            continue
        destination = workspace / relative
        # The worker can replace a public file through the writable lane
        # directory. Remove that inode instead of chmod/copying through it.
        _remove_workspace_path(config, destination)
        shutil.copy2(public_template / relative, destination)
    for relative in public_directories:
        destination = workspace / relative
        _remove_workspace_path(config, destination)
        _copy_native_public_tree(public_template / relative, destination)
        _set_public_tree_read_only(destination)

    for relative in config.app.readable_files or ():
        path = workspace / relative
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise ValueError(f"native workspace file must be regular and unlinked: {path}")
        mode = 0o666 if relative in config.app.editable_files else 0o444
        try:
            os.chmod(path, mode)
        except PermissionError:
            # A prior worker may have atomically replaced an editable inode.
            # Snapshot restore normally handles this first, but preparation is
            # also used on existing lanes before their first native attempt.
            if relative not in config.app.editable_files:
                raise
            core.restore(config, {relative: path.read_bytes()})
            os.chmod(path, mode)
    git_dir = workspace / ".git"
    # Never execute git with worker-controlled repository metadata from a
    # preceding attempt: filters, hooks, and aliases are code-execution
    # surfaces. Recreate the tiny public repository from trusted state.
    _remove_workspace_path(config, git_dir)
    # In legacy mode the workspace directory normally stays root-owned
    # while .git below is created by the worker, so git sees a worktree
    # root and repository with different owners and refuses it as
    # "dubious ownership" unless that exact path is trusted. Some hosts
    # pre-disable this globally via /etc/gitconfig `safe.directory=*`; do
    # not rely on that being present everywhere. Trust it once in the
    # worker's own isolated global config, which this same workspace path
    # keeps valid across every future attempt.
    trusted_paths = _run_as_worker(
        config, ["git", "config", "--global", "--get-all", "safe.directory"]
    )
    # Exit 1 with no output means the key simply isn't set yet -- that's the
    # normal first-attempt case, not a failure. Any other nonzero exit (e.g.
    # a corrupted global gitconfig) is a real problem worth surfacing now
    # rather than letting it resurface confusingly from the --add call below.
    if trusted_paths.returncode not in (0, 1):
        raise RuntimeError(
            f"failed to read worker git trust config: {trusted_paths.stderr}"
        )
    if str(workspace) not in trusted_paths.stdout.splitlines():
        trusted = _run_as_worker(
            config,
            ["git", "config", "--global", "--add", "safe.directory", str(workspace)],
        )
        if trusted.returncode != 0:
            raise RuntimeError(f"failed to trust worker git repo: {trusted.stderr}")
    initialized = _run_as_worker(config, ["git", "init", "-q"])
    if initialized.returncode != 0:
        raise RuntimeError(f"failed to initialize worker git repo: {initialized.stderr}")
    exclude_entries = "".join(f"/{relative}/\n" for relative in public_directories)
    if exclude_entries:
        exclude = workspace / ".git/info/exclude"
        _write_workspace_text_as_worker(config, exclude, exclude_entries, append=True)
    for key, value in (
        ("user.name", "SLA Worker"),
        ("user.email", "sla-worker@invalid"),
    ):
        configured = _run_as_worker(config, ["git", "config", key, value])
        if configured.returncode != 0:
            raise RuntimeError(f"failed to configure worker git repo: {configured.stderr}")
    staged = _run_as_worker(config, ["git", "add", "--", *sorted(config.app.readable_files or ())])
    if staged.returncode != 0:
        raise RuntimeError(f"failed to stage worker baseline: {staged.stderr}")
    committed = _run_as_worker(
        config,
        ["git", "commit", "-q", "--allow-empty", "-m", "SLA lane baseline"],
    )
    if committed.returncode != 0:
        raise RuntimeError(f"failed to commit worker baseline: {committed.stderr}")


def run_landlocked_worker_attempt(
    *,
    state: swarm.WorkerState,
    public_template: Path,
    runtime: NativeCodexRuntime,
    **kwargs: Any,
) -> swarm.WorkerAttempt:
    """Run one fresh native Codex attempt and reject public-file mutation."""
    _restore_workspace_access(state.config)
    reset_native_worker_state(runtime, state.worker_id)
    for relative in state.config.app.editable_files:
        path = state.config.app.workspace / relative
        try:
            metadata = path.lstat()
        except FileNotFoundError:
            continue
        if (
            path.is_symlink()
            or not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
        ):
            _remove_workspace_path(state.config, path)
    core.restore(state.config, state.snapshot)
    prepare_native_worker_workspace(state.config, public_template)
    protected = {
        relative: hashlib.sha256(
            (state.config.app.workspace / relative).read_bytes()
        ).hexdigest()
        for relative in state.config.app.readable_files or ()
        if relative not in state.config.app.editable_files
    }
    protected_directories = {
        relative: _public_tree_digest(state.config.app.workspace / relative)
        for relative in _native_public_directories(state.config)
    }
    attempt = swarm.run_worker_attempt(
        state=state, after_worker=lambda: restore_worker_outputs(state.config), **kwargs
    )
    changed_public = [
        relative
        for relative, expected in protected.items()
        if not (state.config.app.workspace / relative).is_file()
        or hashlib.sha256(
            (state.config.app.workspace / relative).read_bytes()
        ).hexdigest()
        != expected
    ]
    changed_public.extend(
        relative
        for relative, expected in protected_directories.items()
        if _public_tree_digest(state.config.app.workspace / relative) != expected
    )
    if not changed_public:
        return attempt

    core.restore(state.config, state.snapshot)
    prepare_native_worker_workspace(state.config, public_template)
    worker = replace(
        attempt.worker,
        returncode=1,
        stderr=(
            f"{attempt.worker.stderr}\n"
            "native worker modified protected public files: "
            + ", ".join(changed_public)
        ).strip(),
    )
    return replace(
        attempt,
        worker=worker,
        candidate_snapshot=None,
        evaluation=core.Evaluation(
            False,
            None,
            stderr="protected public task files changed",
            returncode=1,
        ),
    )


# ---------------------------------------------------------------------------
# Reviewed command profile
# ---------------------------------------------------------------------------


def _command_option(command: tuple[str, ...], *names: str) -> str | None:
    for index, part in enumerate(command):
        if part in names and index + 1 < len(command):
            return command[index + 1]
        for name in names:
            prefix = name + "="
            if part.startswith(prefix):
                return part.split("=", 1)[1]
    return None


def _with_model(agent: core.AgentConfig, model: str) -> core.AgentConfig:
    """Return an otherwise identical Codex agent command using ``model``."""
    if model not in ALLOWED_WORKER_MODELS:
        raise ValueError(f"unsupported Codex worker model: {model!r}")
    command = list(agent.command or ())
    matches = 0
    for index, part in enumerate(command[:-1]):
        if part in {"--model", "-m"}:
            command[index + 1] = model
            matches += 1
    if matches != 1:
        raise ValueError("reviewed Codex command must contain exactly one model option")
    return replace(agent, command=tuple(command))


def _inner_codex_command(agent: core.AgentConfig) -> tuple[str, ...]:
    if not agent.command:
        raise ValueError("agent must use the Codex CLI harness command")
    indices = [
        index for index, part in enumerate(agent.command) if part == REQUIRED_CODEX
    ]
    if not indices:
        return agent.command
    return agent.command[indices[-1] :]


def _require_codex_command(
    agent: core.AgentConfig,
    *,
    role: str,
    expected_model: str = REQUIRED_MODEL,
) -> None:
    command = _inner_codex_command(agent)
    if not command or command[0] != REQUIRED_CODEX:
        raise ValueError(f"[{role}].command must start with {REQUIRED_CODEX!r}")
    if "exec" not in command:
        raise ValueError(f"[{role}].command must run `codex exec`")
    if expected_model not in ALLOWED_WORKER_MODELS:
        raise ValueError(f"unsupported expected Codex model: {expected_model!r}")
    if _command_option(command, "--model", "-m") != expected_model:
        raise ValueError(f"[{role}].command must use model {expected_model!r}")
    if "--search" in command:
        raise ValueError(f"[{role}].command must not enable web search")
    if any(part == "--add-dir" or part.startswith("--add-dir=") for part in command):
        raise ValueError(f"[{role}].command must not add extra readable directories")
    if "--ephemeral" not in command:
        raise ValueError(f"[{role}].command must be ephemeral")
    if "--json" not in command:
        raise ValueError(f"[{role}].command must use --json for exact token accounting")
    if "--strict-config" not in command:
        raise ValueError(f"[{role}].command must use --strict-config")
    if "--ignore-rules" not in command:
        raise ValueError(f"[{role}].command must use --ignore-rules")
    required_disabled = (
        DISABLED_CODEX_FEATURES if role == "advisor" else NATIVE_DISABLED_CODEX_FEATURES
    )
    for feature in required_disabled:
        if not any(
            part == f"features.{feature}=false"
            or (
                part == "--disable"
                and index + 1 < len(command)
                and command[index + 1] == feature
            )
            for index, part in enumerate(command)
        ):
            raise ValueError(f"[{role}].command must disable Codex feature {feature!r}")
    if "--skip-git-repo-check" not in command:
        raise ValueError(
            f"[{role}].command must skip git repo checks for isolated workspaces"
        )
    bypass = "--dangerously-bypass-approvals-and-sandbox" in command
    if role == "advisor":
        if bypass:
            raise ValueError("[advisor] must not bypass its read-only Codex sandbox")
        if _command_option(command, "--ask-for-approval", "-a") != "never":
            raise ValueError("[advisor].command must use --ask-for-approval never")
        if _command_option(command, "--sandbox", "-s") != "read-only":
            raise ValueError("[advisor].command must use --sandbox read-only")
        if (
            agent.environment.get("SLA_AGENT_ROLE") == "advisor"
            and agent.environment.get("SLA_SANITIZE_SUBPROCESS_ENV") != "1"
        ):
            raise ValueError(
                "[advisor] native command must sanitize manager environment"
            )
    else:
        remote = agent.environment.get("SLA_PUMPKIN_SUBSCRIPTION") == "1"
        if remote:
            if bypass or _command_option(command, "--sandbox", "-s") != "workspace-write":
                raise ValueError("the subscription client requires workspace-write")
        elif not bypass:
            raise ValueError(
                "[worker].command must disable the inner sandbox after being wrapped "
                "by the required external Landlock boundary"
            )
        if not remote and _command_option(command, "--sandbox", "-s") is not None:
            raise ValueError("[worker].command must not request a second Codex sandbox")
        # Workers keep the stable shell tool, but deliberately disable its
        # unified-exec backend because that helper can fail to spawn inside
        # the outer Landlock boundary and strand the attempt until timeout.
        for native_feature in ("shell_tool",):
            if any(
                part == f"features.{native_feature}=false"
                or (
                    part == "--disable"
                    and index + 1 < len(command)
                    and command[index + 1] == native_feature
                )
                for index, part in enumerate(command)
            ):
                raise ValueError(f"[worker] must retain native {native_feature}")
        if agent.environment.get("SLA_NATIVE_TOOLS") == "1":
            if not agent.command or "sla-landlock-exec-" not in " ".join(
                agent.command
            ):
                raise ValueError(
                    "[worker] native command is not wrapped by SLA Landlock"
                )
            require_worker_environment_identity(
                agent.environment, DEFAULT_ISOLATION_USER
            )
            if agent.environment.get("SLA_SANITIZE_SUBPROCESS_ENV") != "1":
                raise ValueError(
                    "[worker] native command must sanitize manager environment"
                )


@dataclass(frozen=True)
class CodexBackend:
    """Codex CLI agents inside the native Landlock runtime."""

    name: str = "codex"
    label: str = "codex-gpt55"
    profile: Path = PROFILE
    manifest_name: str = "codex_harness_manifest.json"
    max_workers: int = 15
    advisor_model: str = REQUIRED_MODEL
    worker_model: str = REQUIRED_MODEL

    def preflight(self) -> None:
        return None

    def default_home_source(self) -> Path:
        return Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))

    def select_model(self, config: core.Config) -> core.Config:
        """Use this backend's models in the commands taken from the profile."""
        return replace(
            config,
            advisor=_with_model(config.advisor, self.advisor_model),
            worker=_with_model(config.worker, self.worker_model),
        )

    def check_agents(self, config: core.Config) -> None:
        _require_codex_command(
            config.advisor, role="advisor", expected_model=self.advisor_model
        )
        _require_codex_command(
            config.worker, role="worker", expected_model=self.worker_model
        )

    def prepare_runtime(
        self, *, workers: int, home_source: Path, runtime_root: Path, name: str
    ) -> NativeCodexRuntime:
        return prepare_native_codex_runtime(
            workers=workers,
            source_home=home_source,
            runtime_root=runtime_root,
            name=name,
        )

    def apply_runtime(
        self, configs: list[core.Config], runtime: NativeCodexRuntime
    ) -> list[core.Config]:
        return apply_native_codex_runtime(configs, runtime)

    def attempt_runner(
        self, runtime: NativeCodexRuntime, public_template: Path
    ) -> Callable[..., swarm.WorkerAttempt]:
        runner = partial(
            run_landlocked_worker_attempt,
            public_template=public_template,
            runtime=runtime,
        )
        runner.__name__ = "run_landlocked_worker_attempt"  # type: ignore[attr-defined]
        return runner


BACKEND = CodexBackend()

"""Native Claude Code workers contained by the SLA Landlock boundary.

Claude's built-in permission bypass is enabled only after the trusted manager
drops the worker to an unprivileged account and applies the same filesystem,
TCP, and seccomp policy used by the native Codex profile.  Advisers retain no
tools and receive a freshly rebuilt Claude home on every round.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable

from sla import core
from sla import search as swarm
from sla import sandbox
from sla.agents.cli_profiles import (
    CLAUDE_COMMAND,
    CLAUDE_MODEL,
    FORBIDDEN_API_ENVIRONMENT,
    require_no_api_environment,
)
from sla.agents.claude_oauth_broker import sync_claude_credentials
from sla.sandbox import require_worker_environment_identity
from sla.agents.codex import (
    DEFAULT_ISOLATION_USER,
    LANDLOCK_SOURCE,
    DomainAllowlistProxy,
    _chown_tree,
    _remove_workspace_path,
    _restore_workspace_access,
    restore_worker_outputs,
    _native_public_directories,
    _reviewed_worker_toolchain,
    _unique_existing,
    compile_landlock_helper,
    landlock_abi,
    prepare_native_worker_workspace,
)


PROFILE = Path(__file__).resolve().with_name("profiles") / "claude.toml"
ALLOWED_WORKER_MODELS = (CLAUDE_MODEL,)
ADVISOR_RESET_EXEC = Path(__file__).resolve().with_name("claude_home_reset_exec.py")
STREAM_AUDIT_EXEC = Path(__file__).resolve().with_name("claude_stream_audit_exec.py")
DEFAULT_ALLOWED_DOMAINS = ("anthropic.com", "claude.ai")
NATIVE_CLAUDE_WORKER_TOOLS = ("Bash", "Edit", "Glob", "Grep", "Read", "Write")


def _write_private_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.chmod(path, 0o600)


@dataclass
class NativeClaudeRuntime:
    root: Path
    state_root: Path
    advisor_home: Path
    advisor_credentials_seed: Path
    advisor_mcp_seed: Path
    credential_source: Path
    worker_homes: tuple[Path, ...]
    worker_temps: tuple[Path, ...]
    worker_credentials_seed: Path
    worker_mcp_seed: Path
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
        for directory in (self.state_root, self.root):
            swarm._remove_workspace_tree(directory, isolation_user=self.user_name)


def prepare_native_claude_runtime(
    *,
    workers: int,
    source_home: Path,
    runtime_root: Path,
    name: str,
    isolation_user: str = DEFAULT_ISOLATION_USER,
    advisor_model: str = CLAUDE_MODEL,
    worker_model: str = CLAUDE_MODEL,
) -> NativeClaudeRuntime:
    require_no_api_environment()
    if workers < 1:
        raise ValueError("workers must be positive")
    if sys.platform != "linux" or landlock_abi() < 4:
        raise RuntimeError("native Claude workers require Linux Landlock ABI 4+")
    user, bubblewrap = sandbox.worker_identity(isolation_user, DEFAULT_ISOLATION_USER)
    isolation_user = user.pw_name
    execution_path, executable_read_paths = ("", ())
    if bubblewrap is not None:
        execution_path, executable_read_paths = sandbox.command_installation(CLAUDE_COMMAND)

    source_home = source_home.expanduser().resolve()
    credential_source = source_home / ".credentials.json"
    try:
        credentials = sync_claude_credentials(credential_source)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    claude_binary = shutil.which(CLAUDE_COMMAND)
    if not claude_binary or not os.access(claude_binary, os.X_OK):
        raise RuntimeError("shared Claude Code executable is unavailable")

    helper = compile_landlock_helper()
    runtime_root = runtime_root.expanduser().resolve()
    runtime_root.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-")[:96]
    root = Path(
        tempfile.mkdtemp(
            prefix=f"{safe_name or 'sla-claude'}-native-",
            dir=str(runtime_root),
        )
    ).resolve()
    with ExitStack() as cleanup:
        cleanup.callback(swarm._remove_workspace_tree, root, isolation_user=isolation_user)
        os.chmod(root, 0o700 if bubblewrap else 0o711)

        advisor_home = root / "advisor"
        advisor_home.mkdir(mode=0o700)
        advisor_credentials_seed = root / "advisor-credentials.seed.json"
        worker_credentials_seed = root / "worker-credentials.seed.json"
        advisor_mcp_seed = root / "advisor-mcp.seed.json"
        worker_mcp_seed = root / "worker-mcp.seed.json"
        for path in (advisor_credentials_seed, worker_credentials_seed):
            _write_private_json(path, credentials)
        for path in (advisor_mcp_seed, worker_mcp_seed):
            _write_private_json(path, {"mcpServers": {}})
        shutil.copy2(advisor_credentials_seed, advisor_home / ".credentials.json")
        shutil.copy2(advisor_mcp_seed, advisor_home / "empty-mcp.json")
        for path in advisor_home.iterdir():
            os.chmod(path, 0o600)

        run_key = hashlib.sha256(os.fsencode(str(root))).hexdigest()[:20]
        state_root = sandbox.agent_state_directory() / run_key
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
            shutil.copy2(worker_credentials_seed, home / ".credentials.json")
            shutil.copy2(worker_mcp_seed, home / "empty-mcp.json")
            temporary = state_root / f"tmp-worker{worker_id}"
            temporary.mkdir(mode=0o700)
            _chown_tree(home, user.pw_uid, user.pw_gid)
            _chown_tree(temporary, user.pw_uid, user.pw_gid)
            worker_homes.append(home)
            worker_temps.append(temporary)

        proxy = DomainAllowlistProxy(DEFAULT_ALLOWED_DOMAINS)
        cleanup.callback(proxy.stop)
        proxy_port = proxy.start()
        manifest = {
            "version": 1,
            "mode": "native-claude-external-landlock",
            "model": CLAUDE_MODEL,
            "advisor_model": advisor_model,
            "worker_model": worker_model,
            "landlock_abi": landlock_abi(),
            "landlock_helper": str(helper),
            "landlock_source_sha256": hashlib.sha256(LANDLOCK_SOURCE.read_bytes()).hexdigest(),
            "advisor_home": str(advisor_home),
            "advisor_reset_exec": str(ADVISOR_RESET_EXEC),
            "advisor_reset_exec_sha256": hashlib.sha256(
                ADVISOR_RESET_EXEC.read_bytes()
            ).hexdigest(),
            "worker_stream_audit_exec": str(STREAM_AUDIT_EXEC),
            "worker_stream_audit_exec_sha256": hashlib.sha256(
                STREAM_AUDIT_EXEC.read_bytes()
            ).hexdigest(),
            "state_root": str(state_root),
            "worker_homes": [str(path) for path in worker_homes],
            "worker_temps": [str(path) for path in worker_temps],
            "isolation_user": isolation_user,
            "uid": user.pw_uid,
            "gid": user.pw_gid,
            "allowed_domains": list(DEFAULT_ALLOWED_DOMAINS),
            "proxy_port": proxy_port,
            "native_worker_tools": list(NATIVE_CLAUDE_WORKER_TOOLS),
            "inner_claude_permissions": "bypassPermissions",
            "outer_sandbox": "bubblewrap+landlock+seccomp" if bubblewrap else "landlock+seccomp",
            "rootless": bubblewrap is not None,
            "stateless_worker_home": True,
            "stateless_advisor_home": True,
            "forbidden_api_environment": list(FORBIDDEN_API_ENVIRONMENT),
            "udp_and_raw_sockets": "denied",
            "io_uring_setup": "denied",
            "new_session_escape": "denied",
        }
        manifest_path = root / "manifest.json"
        _write_private_json(manifest_path, manifest)
        runtime = NativeClaudeRuntime(
            root=root,
            state_root=state_root,
            advisor_home=advisor_home,
            advisor_credentials_seed=advisor_credentials_seed,
            advisor_mcp_seed=advisor_mcp_seed,
            credential_source=credential_source,
            worker_homes=tuple(worker_homes),
            worker_temps=tuple(worker_temps),
            worker_credentials_seed=worker_credentials_seed,
            worker_mcp_seed=worker_mcp_seed,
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


def apply_native_claude_runtime(
    configs: list[core.Config], runtime: NativeClaudeRuntime
) -> list[core.Config]:
    require_no_api_environment()
    if len(configs) != len(runtime.worker_homes):
        raise ValueError("native runtime worker-home count does not match configs")
    if not ADVISOR_RESET_EXEC.is_file() or ADVISOR_RESET_EXEC.is_symlink():
        raise RuntimeError(f"trusted adviser reset wrapper is unavailable: {ADVISOR_RESET_EXEC}")
    if not STREAM_AUDIT_EXEC.is_file() or STREAM_AUDIT_EXEC.is_symlink():
        raise RuntimeError(f"trusted Claude stream audit wrapper is unavailable: {STREAM_AUDIT_EXEC}")

    result: list[core.Config] = []
    for config, home, temporary in zip(
        configs, runtime.worker_homes, runtime.worker_temps, strict=True
    ):
        toolchain_root, toolchain_path = _reviewed_worker_toolchain(config)
        public_directories = _native_public_directories(config)
        workspace = config.app.workspace.resolve()
        os.chmod(workspace, 0o700 if getattr(runtime, "bubblewrap", None) else 0o777)
        for path in workspace.iterdir():
            if path.is_file() and not path.is_symlink():
                os.chmod(path, 0o666 if path.name in config.app.editable_files else 0o444)
        rw_paths = [workspace, home.resolve(), temporary.resolve()]
        system_paths, restricted_path = sandbox.worker_toolset(
            runtime, config.worker.environment.get("SLA_NATIVE_COMMANDS_FILE", ""), CLAUDE_COMMAND
        )
        ro_paths = _unique_existing(
            [
                *system_paths,
                Path("/etc"),
                Path("/proc"),
                Path("/sys"),
                *([toolchain_root] if toolchain_root is not None else []),
                Path("/dev/urandom"),
                Path("/dev/random"),
            ],
            exclude=rw_paths,
        )
        worker_inner = (
            *config.worker.command,
            "--mcp-config",
            str(home / "empty-mcp.json"),
        )
        command = sandbox.worker_command(
            runtime, readable=ro_paths, writable=rw_paths,
            protected=[
                workspace / relative
                for relative in (*public_directories, *(config.app.readable_files or ()))
                if relative not in config.app.editable_files
            ],
            command=list(worker_inner), cwd=workspace,
        )
        advisor_inner = (
            *config.advisor.command,
            "--mcp-config",
            str(runtime.advisor_home / "empty-mcp.json"),
        )
        advisor_command = (
            sys.executable,
            str(ADVISOR_RESET_EXEC),
            "--home",
            str(runtime.advisor_home),
            "--credentials-seed",
            str(runtime.advisor_credentials_seed),
            "--credentials-source",
            str(runtime.credential_source),
            "--mcp-seed",
            str(runtime.advisor_mcp_seed),
            "--",
            *advisor_inner,
        )
        proxy = f"http://127.0.0.1:{runtime.proxy_port}"
        cleared_api = {name: "" for name in FORBIDDEN_API_ENVIRONMENT}
        worker_env = {
            **config.worker.environment,
            **cleared_api,
            "CLAUDE_CONFIG_DIR": str(home),
            "HOME": str(home),
            "USER": runtime.user_name,
            "LOGNAME": runtime.user_name,
            "TMPDIR": str(temporary),
            "PATH": restricted_path or ":".join(part for part in (toolchain_path, getattr(runtime, "execution_path", ""), f"{Path(sys.prefix) / 'bin'}:/usr/local/bin:/usr/bin:/bin") if part),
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
        audited_worker_command = (
            sys.executable,
            str(STREAM_AUDIT_EXEC),
            "--",
            *command,
        )
        result.append(
            replace(
                config,
                advisor=replace(
                    config.advisor,
                    command=advisor_command,
                    environment={
                        **config.advisor.environment,
                        **cleared_api,
                        "CLAUDE_CONFIG_DIR": str(runtime.advisor_home),
                        "HOME": str(runtime.advisor_home),
                        "SLA_AGENT_ROLE": "advisor",
                        "PATH": getattr(runtime, "execution_path", "") or f"{Path(sys.prefix) / 'bin'}:/usr/local/bin:/usr/bin:/bin",
                    },
                ),
                worker=replace(
                    config.worker,
                    command=audited_worker_command,
                    environment=worker_env,
                ),
            )
        )
    return result


def reset_native_claude_worker_state(
    runtime: NativeClaudeRuntime, worker_id: int
) -> None:
    home = runtime.worker_homes[worker_id]
    temporary = runtime.worker_temps[worker_id]
    credentials = sync_claude_credentials(
        runtime.credential_source,
        (runtime.worker_credentials_seed, runtime.advisor_credentials_seed),
    )
    for directory in (home, temporary):
        if getattr(runtime, "bubblewrap", None) is not None:
            if directory.is_symlink():
                raise ValueError(f"worker state must not be a symlink: {directory}")
            directory.chmod(0o700)
        for child in list(directory.iterdir()):
            swarm._remove_workspace_tree(child, isolation_user=runtime.user_name)
    _write_private_json(home / ".credentials.json", credentials)
    shutil.copy2(runtime.worker_mcp_seed, home / "empty-mcp.json")
    for path in home.iterdir():
        os.chmod(path, 0o600)
    _chown_tree(home, runtime.uid, runtime.gid)
    _chown_tree(temporary, runtime.uid, runtime.gid)


def run_landlocked_claude_worker_attempt(
    *,
    state: swarm.WorkerState,
    public_template: Path,
    runtime: NativeClaudeRuntime,
    **kwargs: Any,
) -> swarm.WorkerAttempt:
    _restore_workspace_access(state.config)
    reset_native_claude_worker_state(runtime, state.worker_id)
    for relative in state.config.app.editable_files:
        path = state.config.app.workspace / relative
        try:
            metadata = path.lstat()
        except FileNotFoundError:
            continue
        if path.is_symlink() or not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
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


def _option(command: tuple[str, ...], *names: str) -> str | None:
    for index, part in enumerate(command):
        if part in names and index + 1 < len(command):
            return command[index + 1]
        for name in names:
            if part.startswith(name + "="):
                return part.split("=", 1)[1]
    return None


def _inner_claude_command(agent: core.AgentConfig) -> tuple[str, ...]:
    if not agent.command:
        raise ValueError("agent must use the Claude Code CLI harness command")
    indices = [
        index for index, part in enumerate(agent.command) if part == CLAUDE_COMMAND
    ]
    return agent.command[indices[-1] :] if indices else agent.command


def _require_claude_command(
    agent: core.AgentConfig,
    *,
    role: str,
    expected_model: str = CLAUDE_MODEL,
) -> None:
    command = _inner_claude_command(agent)
    if not command or command[0] != CLAUDE_COMMAND:
        raise ValueError(f"[{role}].command must start with {CLAUDE_COMMAND!r}")
    if "--print" not in command and "-p" not in command:
        raise ValueError(f"[{role}].command must use --print")
    if expected_model not in ALLOWED_WORKER_MODELS:
        raise ValueError(f"unsupported expected Claude model: {expected_model!r}")
    if _option(command, "--model") != expected_model:
        raise ValueError(f"[{role}].command must use model {expected_model!r}")
    if _option(command, "--effort") != "high":
        raise ValueError(f"[{role}].command must use --effort high")
    output_format = _option(command, "--output-format")
    if role == "advisor":
        wrapped_stream_json = (
            output_format == "stream-json"
            and "--verbose" in command
            and agent.command is not None
            and "claude_stream_audit_exec.py" in " ".join(agent.command)
        )
        if output_format != "text" and not wrapped_stream_json:
            raise ValueError(
                "[advisor].command must return plain text proposals or use the "
                "trusted stream-json usage wrapper"
            )
    if role == "worker" and (
        output_format != "stream-json" or "--verbose" not in command
    ):
        raise ValueError(
            "[worker].command must expose verbose stream-json for auditing"
        )
    configured_tools = _option(command, "--tools")
    if role == "advisor" and configured_tools != "":
        raise ValueError("[advisor].command must disable every tool")
    if role == "worker" and (
        configured_tools is None
        or set(configured_tools.split(",")) != set(NATIVE_CLAUDE_WORKER_TOOLS)
    ):
        raise ValueError(
            "[worker].command must expose exactly the native local coding tools"
        )
    if _option(command, "--setting-sources") != "":
        raise ValueError(f"[{role}].command must ignore user/project/local settings")
    for flag in (
        "--disable-slash-commands",
        "--no-session-persistence",
        "--strict-mcp-config",
        "--no-chrome",
        "--safe-mode",
    ):
        if flag not in command:
            raise ValueError(f"[{role}].command must use {flag}")
    for forbidden in (
        "--allow-dangerously-skip-permissions",
        "--fallback-model",
        "--max-budget-usd",
        "--add-dir",
        "--plugin-dir",
        "--plugin-url",
        "--chrome",
        "--continue",
        "-c",
        "--resume",
        "-r",
    ):
        if forbidden in command:
            raise ValueError(f"[{role}].command must not use {forbidden}")
    bypass = "--dangerously-skip-permissions" in command
    if role == "advisor":
        if bypass:
            raise ValueError("[advisor] must not bypass Claude permissions")
        if _option(command, "--permission-mode") != "dontAsk":
            raise ValueError("[advisor].command must use --permission-mode dontAsk")
    else:
        if not bypass:
            raise ValueError(
                "[worker] must bypass only its inner permission layer after being "
                "wrapped by the required external Landlock boundary"
            )
        if _option(command, "--permission-mode") is not None:
            raise ValueError("[worker].command must not set a second permission mode")
        if _option(command, "--allowedTools", "--allowed-tools") is not None:
            raise ValueError("[worker] tool exposure must be pinned by --tools only")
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


@dataclass(frozen=True)
class ClaudeBackend:
    """Claude Code CLI agents on a claude.ai subscription, inside Landlock."""

    name: str = "claude"
    label: str = "claude-code-opus48"
    profile: Path = PROFILE
    manifest_name: str = "claude_code_harness_manifest.json"
    max_workers: int = 6
    advisor_model: str = CLAUDE_MODEL
    worker_model: str = CLAUDE_MODEL

    def preflight(self) -> None:
        # Runs bill the logged-in claude.ai subscription; never let an API key
        # or third-party provider setting in the manager environment take over.
        for name in FORBIDDEN_API_ENVIRONMENT:
            if os.environ.pop(name, None) is not None:
                print(f"[claude] ignoring {name} from the environment", flush=True)
        require_no_api_environment()
        print("Claude auth: first-party claude.ai subscription (API env forbidden)", flush=True)

    def default_home_source(self) -> Path:
        return Path(os.environ.get("CLAUDE_CONFIG_DIR", str(Path.home() / ".claude")))

    def check_agents(self, config: core.Config) -> None:
        _require_claude_command(config.advisor, role="advisor")
        _require_claude_command(
            config.worker, role="worker", expected_model=self.worker_model
        )

    def prepare_runtime(
        self, *, workers: int, home_source: Path, runtime_root: Path, name: str
    ) -> NativeClaudeRuntime:
        return prepare_native_claude_runtime(
            workers=workers,
            source_home=home_source,
            runtime_root=runtime_root,
            name=name,
            advisor_model=self.advisor_model,
            worker_model=self.worker_model,
        )

    def apply_runtime(
        self, configs: list[core.Config], runtime: NativeClaudeRuntime
    ) -> list[core.Config]:
        return apply_native_claude_runtime(configs, runtime)

    def attempt_runner(
        self, runtime: NativeClaudeRuntime, public_template: Path
    ) -> Callable[..., swarm.WorkerAttempt]:
        runner = partial(
            run_landlocked_claude_worker_attempt,
            public_template=public_template,
            runtime=runtime,
        )
        runner.__name__ = "run_landlocked_claude_worker_attempt"  # type: ignore[attr-defined]
        return runner


BACKEND = ClaudeBackend()

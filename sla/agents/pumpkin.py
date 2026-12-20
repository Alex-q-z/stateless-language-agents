"""Local Pumpkin workers for the sealed Anthropic task, with the native advisor."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from sla import core, search
from sla.agents import codex, pumpkin_exec


@dataclass
class PumpkinRuntime:
    root: Path
    advisor_home: Path
    advisor_auth_seed: Path
    advisor_config_seed: Path
    user_name: str = codex.DEFAULT_ISOLATION_USER
    execution_path: str = "/opt/sla-codex-0.172.0/bin:/usr/local/bin:/usr/bin:/bin"

    def close(self) -> None:
        shutil.rmtree(self.root)


@dataclass(frozen=True, kw_only=True)
class PumpkinBackend(codex.CodexBackend):
    config_path: Path
    label: str = "codex-gpt55-pumpkin"

    def preflight(self) -> None:
        pumpkin_exec.check_install(self.config_path, subscription=isinstance(self, SubscriptionBackend))
        settings = core.read_toml(self.config_path)
        for socket in (settings.get("containerd", {}).get("socket", ""),
                       settings.get("buildkit", {}).get("host", "").removeprefix("unix://")):
            if not Path(socket).is_socket():
                raise RuntimeError(f"expected local containerd and BuildKit sockets, missing: {socket}")
        if codex.landlock_abi() < 4:
            raise RuntimeError("Pumpkin workers require Landlock ABI 4+")

    def prepare_runtime(
        self, *, workers: int, home_source: Path, runtime_root: Path, name: str
    ) -> PumpkinRuntime:
        url, key = pumpkin_exec.model_route(self.config_path)
        if not shutil.which("codex", path=PumpkinRuntime.execution_path):
            raise RuntimeError("install codex on the manager PATH for the advisor")
        runtime_root.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=runtime_root.resolve(), prefix="pumpkin-"))
        try:
            # Reuse the reviewed reset wrapper without copying any login. The
            # advisor CLI reads the same upstream key directly on the manager.
            empty = root / "empty.json"
            empty.write_text("{}")
            runtime = PumpkinRuntime(root, *codex.prepare_advisor(root, empty))
            seed = runtime.advisor_config_seed
            seed.write_text(
                'model_provider = "sla"\n' + seed.read_text() + f"""
[model_providers.sla]
name = "SLA"
base_url = {json.dumps(url)}
wire_api = "responses"
requires_openai_auth = false

[model_providers.sla.auth]
command = "/usr/bin/cat"
args = [{json.dumps(str(key))}]
"""
            )
            (root / "manifest.json").write_text(json.dumps({
                "mode": "pumpkin-containerd",
                "pumpkin": pumpkin_exec.PIN.read_text().strip(),
                "worker_sandbox": "containerd+landlock+seccomp",
                "advisor_auth": "pumpkin-upstream",
                "worker_auth": "pumpkin-model-route",
                "advisor_context_policy": "fresh-session-per-call",
                "workers": workers,
                "records": str(pumpkin_exec.RECORDS),
            }, indent=2) + "\n")
            return runtime
        except BaseException:
            shutil.rmtree(root)
            raise

    def select_model(self, config: core.Config) -> core.Config:
        return config  # Pumpkin modes choose the model in apply_runtime.

    def apply_runtime(
        self, configs: list[core.Config], runtime: PumpkinRuntime
    ) -> list[core.Config]:
        result = []
        for config in configs:
            if config.app.kind != "anthropic-performance-takehome-sealed":
                raise ValueError("Pumpkin currently supports only the sealed take-home")
            worker = config.worker
            command = (
                sys.executable, "-I", str(Path(pumpkin_exec.__file__).resolve()),
                str(self.config_path), str(worker.timeout_seconds),
                *pumpkin_exec.LANDLOCK, *worker.command,
            )
            wrapped = replace(
                worker,
                command=command,
                # Allow the driver to start, collect output and tear down after
                # the original CLI deadline, enforced inside the container.
                timeout_seconds=worker.timeout_seconds + 180,
                environment={
                    **worker.environment,
                    "USER": runtime.user_name,
                    "HOME": str(Path.home()),
                    "PATH": "/usr/local/bin:/usr/bin:/bin",
                    "SLA_NATIVE_TOOLS": "1",
                    "SLA_SANDBOX_WORKSPACE": "/workspace",
                    "SLA_SANITIZE_SUBPROCESS_ENV": "1",
                    "SLA_ACCEPT_CHANGED_ON_NONZERO": "1",
                },
            )
            result.append(replace(config, advisor=codex.wrap_advisor(config, runtime), worker=wrapped))
        return result

    def attempt_runner(self, runtime: PumpkinRuntime, public_template: Path):
        # Workers never see the host lane. Each invocation stages only the
        # current candidate and the two pinned references in a fresh container.
        return search.run_worker_attempt


@dataclass(frozen=True, kw_only=True)
class SubscriptionBackend(PumpkinBackend):
    """Authenticate with the installed Codex CLI. Only its executor runs in Pumpkin."""

    effort: str = "high"
    label: str = "codex-gpt56-terra-pumpkin"
    worker_model: str = "gpt-5.6-terra"
    advisor_model: str = "gpt-5.6-terra"

    def prepare_runtime(self, *, workers, home_source, runtime_root, name):
        import pwd
        account = pwd.getpwnam(codex.DEFAULT_ISOLATION_USER)
        if not account.pw_uid or not Path("/workspace").is_dir() or not shutil.which("ctr"):
            raise RuntimeError("missing subscription worker prerequisites")
        auth = home_source.expanduser().resolve() / "auth.json"
        if not auth.is_file() or auth.is_symlink():
            raise ValueError("supply the subscribed Codex CLI home with --home-source")
        runtime_root.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=runtime_root.resolve(), prefix="subscription-"))
        try:
            runtime = PumpkinRuntime(root, *codex.prepare_advisor(root, auth))
            (root / "manifest.json").write_text(json.dumps({
                "mode": "pumpkin-containerd-exec-server",
                "reasoning_effort": self.effort,
                "pumpkin": pumpkin_exec.PIN.read_text().strip(),
                "worker_sandbox": "containerd+landlock+seccomp",
                "client": "Codex subscription on manager, workspace-write with auto_review",
                "workers": workers,
                "records": str(pumpkin_exec.RECORDS),
            }, indent=2) + "\n")
            return runtime
        except BaseException:
            shutil.rmtree(root)
            raise

    def configure_agent(self, agent, model):
        agent = codex._with_model(agent, model)
        command = list(agent.command)
        flags = [i for i, part in enumerate(command) if part.startswith("model_reasoning_effort=")]
        if len(flags) != 1 or self.effort not in ("medium", "high"):
            raise ValueError("expected one reviewed reasoning effort")
        command[flags[0]] = f'model_reasoning_effort="{self.effort}"'
        return replace(agent, command=tuple(command))

    def check_agents(self, config):
        if config.worker.environment.get("SLA_PUMPKIN_SUBSCRIPTION") != "1":
            return codex.BACKEND.check_agents(config)
        codex._require_codex_command(config.advisor, role="advisor", expected_model=self.advisor_model)
        codex._require_codex_command(config.worker, role="worker", expected_model=self.worker_model)

    def apply_runtime(self, configs, runtime):
        result = []
        for lane in super().apply_runtime(configs, runtime):
            worker = self.configure_agent(lane.worker, self.worker_model)
            idx = worker.command.index(pumpkin_exec.LANDLOCK[0])
            cli = list(worker.command[idx + len(pumpkin_exec.LANDLOCK):])
            pos = cli.index("--dangerously-bypass-approvals-and-sandbox")
            cli[pos:pos + 1] = ["--sandbox", "workspace-write"]
            command = (*worker.command[:idx], "--subscription", str(runtime.advisor_auth_seed),
                       *pumpkin_exec.EXEC_SERVER, *cli)
            result.append(replace(
                lane,
                advisor=self.configure_agent(lane.advisor, self.advisor_model),
                worker=replace(worker, command=command, environment={
                    **worker.environment, "SLA_PUMPKIN_SUBSCRIPTION": "1",
                }),
            ))
        return result

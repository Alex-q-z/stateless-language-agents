"""Native command contracts remain valid when the checkout/user changes."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from sla import core
from sla import search as swarm
from sla.agents import claude_stream_audit_exec as claude_audit
from sla import sandbox, tasks
from sla.agents import claude, codex


ROOT = Path(__file__).resolve().parents[1]


def takehome_config(backend):
    return tasks.build_config(
        tasks.load_task("anthropic-takehome"),
        core.read_toml(backend.PROFILE),
        name="native",
        runs_dir=ROOT / "runs",
        iterations=1,
    )


@pytest.mark.parametrize("runner", [codex, claude])
def test_native_command_accepts_current_rootless_identity(runner, monkeypatch):
    config = takehome_config(runner)
    monkeypatch.setattr(sandbox.os, "geteuid", lambda: 1001)
    monkeypatch.setattr(
        sandbox.pwd,
        "getpwuid",
        lambda uid: SimpleNamespace(pw_name="researcher"),
    )
    worker = replace(
        config.worker,
        command=("/private/sla-landlock-exec-fixture", *config.worker.command),
        environment={
            "USER": "researcher",
            "SLA_NATIVE_ROOTLESS": "1",
            "SLA_NATIVE_TOOLS": "1",
            "SLA_SANITIZE_SUBPROCESS_ENV": "1",
        },
    )
    validate = (
        runner._require_codex_command
        if runner is codex
        else runner._require_claude_command
    )
    validate(worker, role="worker")
    with pytest.raises(ValueError, match="researcher"):
        validate(
            replace(worker, environment={**worker.environment, "USER": "someone-else"}),
            role="worker",
        )
    with pytest.raises(ValueError, match="Landlock"):
        validate(replace(worker, command=config.worker.command), role="worker")


@pytest.mark.parametrize("rootless", [True, False])
def test_worker_identity_does_not_confuse_root_and_rootless_modes(
    rootless, monkeypatch
):
    monkeypatch.setattr(
        sandbox.pwd,
        "getpwuid",
        lambda uid: SimpleNamespace(pw_name="researcher"),
    )
    expected = "researcher" if rootless else "slaagent"
    environment = {"SLA_NATIVE_ROOTLESS": "1" if rootless else "0", "USER": expected}
    sandbox.require_worker_environment_identity(environment, "slaagent")
    environment["USER"] = "slaagent" if rootless else "researcher"
    with pytest.raises(ValueError):
        sandbox.require_worker_environment_identity(environment, "slaagent")


@pytest.mark.parametrize("relative", ["benchmarks/anthropic-takehome/evaluator/secure_evaluate.py", ".env"])
def test_transcript_boundary_tracks_relocated_checkout(relative):
    result = core.AgentResult(text=f"cat {ROOT / relative}", stderr="", returncode=0)
    assert swarm.subprocess_worker_transcript_violation(result)
    public = core.AgentResult(text="cat problem.py", stderr="", returncode=0)
    assert swarm.subprocess_worker_transcript_violation(public) is None
    assert claude_audit.bash_policy_violation(f"cat {ROOT / relative}")
    assert claude_audit.bash_policy_violation("cat problem.py") is None


def test_native_configs_resolve_python_without_original_checkout():
    import sys

    config = takehome_config(claude)
    assert config.advisor.command[:2] == (
        sys.executable,
        str(ROOT / "sla/agents/claude_stream_audit_exec.py"),
    )

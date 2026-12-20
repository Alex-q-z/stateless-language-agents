"""Manager boundary tests without root, network or a model."""

import json
from pathlib import Path

import pytest

from sla import run
from sla.agents import pumpkin_exec as bridge


def test_pumpkin_opt_in():
    args = ["--task", "anthropic-takehome", "--backend"]
    assert run.build_parser().parse_args([*args, "codex"]).pumpkin_config is None
    assert run.main([*args, "claude", "--pumpkin-config", "unused"]) == 1


def test_route(tmp_path):
    config = tmp_path / "config.toml"
    key = tmp_path / "key"
    text = (bridge.WORKFLOW / "containerd.toml").read_text() + """
[upstreams.test]
url = "https://example.org/v1"
key_file = "key"
[[upstreams.test.models]]
name = "gpt-5.5"
upstream_name = "gpt-5.5"
"""
    config.write_text(text)
    with pytest.raises(ValueError, match="key file"):
        bridge.model_route(config)
    key.write_text("fixture")
    assert bridge.model_route(config) == ("https://example.org/v1", key)
    for invalid in (
        text.replace("https://", "http://"),
        text.replace("containerd]", "modal]"),
        text + "\n[controllers.remote]\n",
        text.replace('upstream_name = "gpt-5.5"', 'upstream_name = "another"'),
    ):
        config.write_text(invalid)
        with pytest.raises(ValueError):
            bridge.model_route(config)


def test_staging_allowlist(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    task = tmp_path / "task"
    task.mkdir()
    for name in ("auth.json", "private", "problem.py", "Readme.md", bridge.CANDIDATE):
        Path(name).write_text(name)
    with pytest.raises(ValueError, match="Landlocked"):
        bridge.stage(task, ["codex"], "", 30)
    prompt = 'a "quote"\nfail("oops")\n你好'
    bridge.stage(task, [*bridge.LANDLOCK, "codex", "--model", "gpt-5.5"], prompt, 30)
    assert {p.name for p in (task / "image").iterdir()} == {
        "entry.py", "relay.py", "Dockerfile", "landlock_exec.c", "problem.py", "Readme.md",
    }
    src = (task / "inputs.star").read_text()
    assert f"PROMPT = {json.dumps(prompt, ensure_ascii=False)}\n" in src
    assert "auth.json" not in src and "private" not in src


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "missing", "large", "failed", "ok", "checkpoint"])
def test_collect(tmp_path, monkeypatch, kind):
    monkeypatch.chdir(tmp_path)
    lane = Path(bridge.CANDIDATE)
    lane.write_text("before")
    record = tmp_path / "record"
    exported = record / "agents/worker/out" / bridge.CANDIDATE
    exported.parent.mkdir(parents=True)
    code = 1 if kind == "checkpoint" else 0
    (record / "outcome.json").write_text(json.dumps({
        "state": "failed" if kind == "failed" else "finished",
        "verdict": {"kind": "returned"},
        "agents": [{"role": "worker", "work_end": {"kind": "agent_exited", "status": {"code": code}}}],
    }))
    if kind == "symlink":
        exported.symlink_to(lane.resolve())
    elif kind == "hardlink":
        exported.hardlink_to(lane)
    elif kind == "large":
        exported.write_bytes(b"a" * 1_000_001)
    elif kind != "missing":
        exported.write_text("after")
    if kind in ("ok", "checkpoint"):
        assert bridge.collect(record) == code
        assert lane.read_text() == "after"
    else:
        with pytest.raises((OSError, ValueError, RuntimeError)):
            bridge.collect(record)
        assert lane.read_text() == "before"


@pytest.mark.parametrize("effort", ["medium", "high"])
def test_subscription_contract(tmp_path, monkeypatch, effort):
    from sla import tasks
    from sla.agents.pumpkin import PumpkinRuntime, SubscriptionBackend

    task = tasks.load_task("anthropic-takehome")
    backend = SubscriptionBackend(config_path=bridge.WORKFLOW / "containerd.toml", effort=effort)
    runtime = PumpkinRuntime(tmp_path, tmp_path, tmp_path / "auth.json", tmp_path)
    configs, _ = run.build_configs(
        task, backend, runtime, workers=1, workspace_root=tmp_path / "lanes",
        runs_dir=tmp_path, name="contract", iterations=1,
    )
    lane, = configs
    assert "gpt-5.6-terra" in lane.advisor.command
    assert "gpt-5.6-terra" in lane.worker.command
    for cli in [lane.advisor.command, lane.worker.command]:
        assert [a for a in cli if a.startswith("model_reasoning_effort=")] == [f'model_reasoning_effort="{effort}"']
    assert "workspace-write" in lane.worker.command
    assert "--dangerously-bypass-approvals-and-sandbox" not in lane.worker.command
    monkeypatch.chdir(lane.app.workspace)
    start = lane.worker.command.index(bridge.EXEC_SERVER[0])
    guest = tmp_path / "guest"
    guest.mkdir()
    bridge.stage(guest, list(lane.worker.command[start:]), "", 20, subscription=True)
    inputs = (guest / "inputs.star").read_text()
    assert "exec-server" in inputs and "auth.json" not in inputs
    assert "--connect-port" not in inputs
    assert f'EFFORT = "{effort}"' in inputs

"""Exercise real task staging without credentials, models, or remote evaluation."""

from __future__ import annotations

import hashlib
import os
import pwd
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from sla import run, tasks
from sla.agents import load_backend
from sla.agents.cli_profiles import FORBIDDEN_API_ENVIRONMENT


ROOT = Path(__file__).resolve().parents[1]
TASKS = (
    "takehome",
    "git-to-zig",
    "lua-native-compiler",
    "libexpat-to-x86asm",
    "dart-haskell",
)


def tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest.update(b"F\0" + path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def fake_runtime(root: Path, workers: int) -> SimpleNamespace:
    """Supply runtime paths; real command wrappers are assembled, never invoked."""
    root.mkdir()
    paths = {}
    for name in ("advisor_home", "helper", "bubblewrap", "advisor_auth_seed",
                 "advisor_config_seed", "advisor_credentials_seed",
                 "advisor_mcp_seed", "credential_source"):
        path = root / ("sla-landlock-exec-test" if name == "helper" else name)
        if name == "advisor_home":
            path.mkdir()
        else:
            path.write_text("{}\n")
        paths[name] = path
    homes, temps = [], []
    for worker in range(workers):
        home, temporary = root / f"home{worker}", root / f"tmp{worker}"
        home.mkdir()
        temporary.mkdir()
        homes.append(home)
        temps.append(temporary)
    return SimpleNamespace(
        root=root, worker_homes=tuple(homes), worker_temps=tuple(temps),
        proxy_port=43210, user_name=pwd.getpwuid(os.geteuid()).pw_name,
        uid=os.getuid(), gid=os.getgid(),
        **paths,
    )


@pytest.fixture
def public_environment(tmp_path, monkeypatch):
    # These downloaded host assets are deliberately not required by source tests.
    # Keep real asset validation/copying, but pin a small synthetic Git reference.
    git_reference = tmp_path / "git-reference"
    git_reference.mkdir()
    (git_reference / "README").write_text("Public reference fixture.\n")
    monkeypatch.setenv("SLA_FRONTIER_SWE_GIT_PUBLIC_ROOT", str(git_reference))
    frontier = tasks.load_task("frontier-swe/git-to-zig").plugin
    monkeypatch.setitem(frontier.REVIEWED_PUBLIC_REFERENCE_SHA256,
                        "git-to-zig", tree_digest(git_reference))
    for name, (variable, _) in frontier.DOWNLOADED_REFERENCES.items():
        reference = tmp_path / name
        reference.mkdir()
        (reference / "tool").write_text("#!/bin/sh\n")
        (reference / "tool").chmod(0o755)
        monkeypatch.setenv(variable, str(reference))
        monkeypatch.setitem(frontier.REVIEWED_PUBLIC_REFERENCE_SHA256, name, tree_digest(reference))
    for variable in ("SLA_FRONTIER_SWE_GIT_ZIG_ROOT", "SLA_FRONTIER_SWE_DART_TOOLCHAIN_ROOT"):
        toolchain = tmp_path / variable.lower()
        (toolchain / "bin").mkdir(parents=True)
        toolchain.chmod(0o755)
        monkeypatch.setenv(variable, str(toolchain))
    for variable in FORBIDDEN_API_ENVIRONMENT:
        monkeypatch.delenv(variable, raising=False)


def test_model_override_reaches_both_roles(tmp_path):
    backend = replace(
        load_backend("codex"), advisor_model="gpt-5.6-terra", worker_model="gpt-5.6-terra"
    )
    configs, _ = run.build_configs(
        tasks.load_task("anthropic-takehome"), backend, fake_runtime(tmp_path / "runtime", 1),
        workers=1, workspace_root=tmp_path / "workspaces", runs_dir=tmp_path / "runs",
        name="model", iterations=1,
    )
    for agent in (configs[0].advisor, configs[0].worker):
        assert "gpt-5.6-terra" in agent.command and "gpt-5.5" not in agent.command


@pytest.mark.parametrize("backend", ("codex", "claude"))
@pytest.mark.parametrize("task", TASKS)
def test_minimal_commands_stage_isolated_public_workspaces(
    task, backend, tmp_path, public_environment,
):
    spec = tasks.load_task("anthropic-takehome" if task == "takehome" else f"frontier-swe/{task}")
    runtime = fake_runtime(tmp_path / "runtime", workers=3)
    configs, staging = run.build_configs(
        spec,
        load_backend(backend),
        runtime,
        workers=3,
        workspace_root=tmp_path / "workspaces",
        runs_dir=tmp_path / "runs",
        name="minimal-staging",
        iterations=1,
    )
    template = staging.template
    if task == "takehome":
        assert template == ROOT / "benchmarks/anthropic-takehome/original_performance_takehome"
        expected_entries = {"perf_takehome.py", "problem.py", "Readme.md"}
        candidate_name = "perf_takehome.py"
        expected_candidate = (template / candidate_name).read_bytes()
        prompts = ROOT / "benchmarks/anthropic-takehome/prompts"
        evaluator = ROOT / "benchmarks/anthropic-takehome/evaluator/secure_evaluate.py"
    else:
        expected_entries = {"candidate.bundle", "PUBLIC_TASK_INSTRUCTION.md"}
        if task == "git-to-zig":
            expected_entries |= {"PUBLIC_BUILD_CHECK.py", "PUBLIC_REFERENCE", "PUBLIC_STARTER"}
        if task == "dart-haskell":
            expected_entries |= {"PUBLIC_PROJECT_CHECK.py", "PUBLIC_REFERENCE"}
        if task in {"lua-native-compiler", "libexpat-to-x86asm"}:
            expected_entries |= {"PUBLIC_REFERENCE"}
        candidate_name, expected_candidate = "candidate.bundle", b""
        prompts = ROOT / "benchmarks/frontier-swe" / task / "prompts"
        evaluator = prompts.parent / "workspace/evaluate.py"
        assert template == runtime.root / "public-template"
        assert {path.name for path in template.iterdir()} == expected_entries

    assert len(configs) == 3
    assert len({config.worker.environment["HOME"] for config in configs}) == 3
    for worker_id, config in enumerate(configs):
        workspace = config.app.workspace
        assert workspace == tmp_path / "workspaces" / f"worker{worker_id}"
        assert {path.name for path in workspace.iterdir()} == expected_entries
        assert config.app.editable_files == (candidate_name,)
        assert config.advisor.prompt_file == prompts / "advisor.md"
        assert config.worker.prompt_file == prompts / "worker.md"
        candidate = workspace / candidate_name
        assert candidate.read_bytes() == expected_candidate
        assert candidate.stat().st_nlink == 1
        assert not any(path.is_symlink() for path in workspace.rglob("*"))
        assert str(evaluator) in config.app.evaluation_command
        assert evaluator.is_file() and not evaluator.is_relative_to(workspace)
        assert "__PYTHON__" not in " ".join(config.advisor.command)
        assert "__REPO_ROOT__" not in " ".join(config.advisor.command)
        assert config.worker.environment["SLA_NATIVE_TOOLS"] == "1"
        assert str(runtime.helper) in config.worker.command
        assert str(runtime.bubblewrap) in config.worker.command
        assert config.worker.environment["HOME"] == str(runtime.worker_homes[worker_id])
        if task in {"lua-native-compiler", "libexpat-to-x86asm"}:
            assert (workspace / "PUBLIC_REFERENCE/tool").stat().st_mode & 0o777 == 0o555
        command = config.worker.command
        granted = {command[i + 1] for i, part in enumerate(command) if part == "--ro"}
        assert ("/usr" in granted) == (task != "libexpat-to-x86asm")
        assert "SLA_NATIVE_COMMANDS_FILE" not in config.worker.environment
        for relative in expected_entries - {candidate_name}:
            exposed = workspace / relative
            canonical = template / relative
            if exposed.is_file():
                assert exposed.read_bytes() == canonical.read_bytes()
                assert exposed.stat().st_mode & 0o222 == 0
            else:
                assert tree_digest(exposed) == tree_digest(canonical)
            # The rootless wrapper protects all public assets with read-only mounts.
            command = config.worker.command
            assert any(command[index:index + 3] == ("--ro-bind", str(exposed), str(exposed))
                       for index in range(len(command) - 2))

    # A worker update cannot change another lane, the reset template, or the repo seed.
    (configs[0].app.workspace / candidate_name).write_text("worker checkpoint\n")
    assert (configs[1].app.workspace / candidate_name).read_bytes() == expected_candidate
    assert (template / candidate_name).read_bytes() == expected_candidate
    if task != "takehome":
        assert (evaluator.parent / candidate_name).read_bytes() == b""


def test_private_worker_output_is_reopened_by_its_owner(tmp_path, monkeypatch):
    import os

    from sla.agents import codex

    (tmp_path / "solution.json").write_text("{}")
    (tmp_path / "solution.json").chmod(0o600)
    config = SimpleNamespace(app=SimpleNamespace(
        workspace=tmp_path, editable_files=("solution.json", "missing.json")))
    calls = []
    monkeypatch.setattr(codex, "_restore_workspace_access", lambda config: None)
    monkeypatch.setattr(codex, "_run_as_worker", lambda config, command: (
        calls.append(command) or SimpleNamespace(returncode=0, stderr="")))
    codex.restore_worker_outputs(config)
    assert calls == []  # already owned by the manager
    owner = os.geteuid()
    monkeypatch.setattr(codex.os, "geteuid", lambda: owner + 1)
    codex.restore_worker_outputs(config)
    assert calls == [["/bin/chmod", "0666", "--", "solution.json"]]

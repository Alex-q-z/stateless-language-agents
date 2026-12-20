"""Check every documented experiment from a clean, relocated source tree."""

from __future__ import annotations

import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def documented_commands():
    block = (ROOT / "commands.md").read_text().split("```bash\n", 1)[1].split("```", 1)[0]
    for line in block.replace("\\\n", " ").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        words = shlex.split(line)
        index = words.index("-m")
        yield words[index + 1], words[index + 2:]


COMMANDS = list(documented_commands())


@pytest.fixture(scope="module")
def checkout(tmp_path_factory):
    destination = tmp_path_factory.mktemp("minimal checkout")
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
    ).decode().split("\0")
    for name in paths:
        if not name:
            continue
        source = ROOT / name
        if not source.is_file():
            continue
        assert not source.is_symlink(), f"source checkout depends on a symlink: {name}"
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    lwe = destination / 'benchmarks/frontier-cs/lwe-structured-recovery/workspace'
    for name in ('problem.md', 'add_solution.py'):
        (lwe / name).write_text('Public asset fixture\n')
    return destination


VERIFY_COMMAND = r"""
import importlib
import json
from pathlib import Path
import sys

checkout = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(checkout))
module = importlib.import_module(sys.argv[2])
assert module.__name__ == 'sla.run'
args = module.build_parser().parse_args(json.loads(sys.argv[3]))
assert args.workers is None and args.steps is None
from sla import core, tasks
from sla.agents import load_backend
task = tasks.load_task(args.task)
assert (task.workers, task.steps) == (3, 3)
backend = load_backend(args.backend)
config = tasks.build_config(
    task, core.read_toml(backend.profile), name='verify',
    runs_dir=checkout / 'runs', iterations=task.iterations,
)
core.validate_config(config)
for path in (config.app.workspace, config.advisor.prompt_file, config.worker.prompt_file, task.spec_path):
    assert path.is_relative_to(checkout), path
if task.id == 'anthropic-takehome':
    task.plugin.require_pinned_template()
    assert task.max_total_tokens == 1_000_000_000
elif task.id.endswith('lwe-structured-recovery'):
    assert task.max_total_tokens == 200_000_000
    assert not task.blank_editables
    assert json.loads((config.app.workspace / 'solution.json').read_text()) == {'schema_version': 1, 'solutions': []}
elif task.id.startswith('sol-execbench/'):
    task.plugin.preflight(task)
    assert not task.blank_editables
    assert task.max_total_tokens == 500_000_000
    assert 'def custom_kernel' in (config.app.workspace / 'submission.py').read_text()
else:
    assert task.blank_editables
    assert task.max_total_tokens == 700_000_000
    assert (config.app.workspace / 'candidate.bundle').read_bytes() == b''
for name, imported in tuple(sys.modules.items()):
    if name.split('.')[0] == 'sla' or name.startswith('sla_task_'):
        path = getattr(imported, '__file__', None)
        if path:
            assert Path(path).resolve().is_relative_to(checkout), (name, path)
print('verified')
"""


@pytest.mark.parametrize("module,arguments", COMMANDS)
def test_documented_command_resolves_from_relocated_checkout(checkout, module, arguments):
    result = subprocess.run(
        [sys.executable, "-I", "-c", VERIFY_COMMAND, str(checkout), module, json.dumps(arguments)],
        cwd=checkout,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "verified"


def test_entry_point_help_from_another_working_directory(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "sla.run", "--help"], cwd=tmp_path,
        capture_output=True, text=True, timeout=30,
        env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--max-total-tokens" in result.stdout


def test_only_requested_task_configs_are_present():
    tasks = {path.parent.name for path in (ROOT / "benchmarks/frontier-swe").glob("*/task.toml")}
    assert tasks == {"git-to-zig", "lua-native-compiler", "libexpat-to-x86asm", "dart-haskell"}
    assert {path.parent.name for path in (ROOT / "benchmarks/frontier-cs").glob("*/task.toml")} == {"lwe-structured-recovery"}
    assert len(COMMANDS) == 17

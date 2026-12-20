import shutil
from types import SimpleNamespace

import pytest

from sla import run, tasks
from sla.agents import load_backend
from test_minimal_staging import ROOT, fake_runtime


def test_lwe_staging_and_zero_seed(tmp_path, monkeypatch):
    task_dir = tmp_path / 'frontier-cs' / 'lwe-structured-recovery'
    shutil.copytree(ROOT / 'benchmarks/frontier-cs/lwe-structured-recovery', task_dir,
                    ignore=shutil.ignore_patterns('task', 'public', 'problem.md', 'add_solution.py', '__pycache__', 'workspaces-*'))
    workspace = task_dir / 'workspace'
    (workspace / 'public').mkdir()
    (workspace / 'public/catalog.jsonl').write_text('{}\n')
    (workspace / 'problem.md').write_text('Public task\n')
    (workspace / 'add_solution.py').write_text('# Public ledger helper\n')
    monkeypatch.setattr(tasks, 'BENCHMARKS', tmp_path)
    spec = tasks.load_task(task_dir)
    assert (spec.iterations, spec.max_total_tokens, spec.hours, spec.blank_editables) == (
        5000, 200_000_000, 720.0, False)
    configs, staging = run.build_configs(
        spec, load_backend('codex'), fake_runtime(tmp_path / 'runtime', 3),
        workers=3, workspace_root=tmp_path / 'workers', runs_dir=tmp_path / 'runs',
        name='lwe', iterations=1,
    )
    validate = spec.hook('validate_baseline')
    assert len(configs) == 3
    for config in configs:
        assert config.app.editable_files == ('solution.json',)
        assert (config.app.workspace / 'solution.json').read_bytes() == b'{"schema_version":1,"solutions":[]}\n'
        assert (config.app.workspace / 'public/catalog.jsonl').is_file()
        assert not (config.app.workspace / 'evaluate.py').exists()
        assert str(task_dir / 'workspace/evaluate.py') in config.app.evaluation_command
        validate(config, SimpleNamespace(metric=0.0))
        with pytest.raises(RuntimeError, match='zero-score'):
            validate(config, SimpleNamespace(metric=28.0))
    (configs[0].app.workspace / 'solution.json').write_text('{"solutions":[{}]}')
    with pytest.raises(RuntimeError, match='empty'):
        validate(configs[0], SimpleNamespace(metric=0.0))
    assert (staging.template / 'solution.json').read_bytes() == (workspace / 'solution.json').read_bytes()

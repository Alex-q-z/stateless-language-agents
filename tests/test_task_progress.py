"""Task plugins parse evaluator progress into prompt text and tie-breaking keys."""

from dataclasses import asdict
from pathlib import Path

import pytest

from sla import core, search, tasks

ROOT = Path(__file__).resolve().parents[1]

TAKEHOME_STDOUT = (
    "metric_cycles: 147734\n"
    'schedule_stats: {"dominant_static_capacity_lower_bound":9899,"engines":'
    '{"alu":{"capacity_lower_bound":9899,"operations":118784},'
    '"flow":{"capacity_lower_bound":8194,"operations":8194},'
    '"load":{"capacity_lower_bound":6282,"operations":12564},'
    '"store":{"capacity_lower_bound":4096,"operations":8192},'
    '"valu":{"capacity_lower_bound":0,"operations":0}},'
    '"instruction_bundles":147734,"static_bundle_headroom":137835}\n'
)
GIT_STDOUT = (
    "frontier_reward: 0.25\ntotal_passed: 120\ntotal_failed: 30\n"
    "total_skipped: 4\ntotal_attempted: 154\nscripts_run: 12\n"
)
DART_STDOUT = (
    "frontier_reward: 0.4\ntotal_tests: 200\ntotal_passing: 80\ntotal_failing: 120\n"
    "short_passing: 50\nshort_total: 100\ntall_passing: 30\ntall_total: 100\n"
    "hs_file_count: 9\nanticheat_pass: true\nbuild_ok: true\nformatter_found: true\n"
)
SOL_STDOUT = (
    "## ✅ Passed 2/2 tests:\n```\n✅ bs=4 sq=256 skv=256\n```\n\n## Benchmarks:\n```\n"
    "Geometric mean: ⏱ 488.6 µs\n\nSOL score: 0.5875\nSOL cost: 412.5\n\n"
    "  bs=4 sq=256 skv=256: ⏱ 61.2 ± 0.4 µs  (runs=100)\n"
    "  bs=1 sq=4096 skv=4096: ⏱ 3901.7 ± 9.1 µs  (runs=20)\n```\n"
)


def config_for(task_id: str) -> core.Config:
    task = tasks.load_task(task_id)
    profile = core.read_toml(ROOT / "sla/agents/profiles/codex.toml")
    return tasks.build_config(task, profile, name="progress", runs_dir=ROOT / "runs", iterations=1)


@pytest.mark.parametrize(
    "task_id,stdout,metric,text,key",
    [
        (
            "anthropic-takehome",
            TAKEHOME_STDOUT,
            147734.0,
            "floors=load:6282,valu:0,alu:9899,flow:8194,store:4096 ops=147734 headroom=137835",
            (-147734.0, -9899.0, -8194.0, -6282.0, -4096.0, -0.0, -147734.0),
        ),
        (
            "frontier-swe/git-to-zig",
            GIT_STDOUT,
            0.25,
            "passed=120 failed=30 skipped=4 attempted=154 scripts=12",
            (1.0, 0.25),
        ),
        (
            "frontier-swe/dart-haskell",
            DART_STDOUT,
            0.4,
            "total=80/200 short=50/100 tall=30/100 "
            "gates=anticheat:ok,build:ok,binary:ok hs-files=9",
            (1.0, 3.0, 0.4, 0.3, 80.0),
        ),
        ("frontier-swe/lua-native-compiler", GIT_STDOUT, 0.3, "unavailable", (1.0, 0.3)),
        (
            "sol-execbench/attn-bwd",
            SOL_STDOUT,
            412.5,
            "µs [bs=4 sq=256 skv=256] 61.2, [bs=1 sq=4096 skv=4096] 3901.7",
            (1.0, -412.5),
        ),
    ],
)
def test_task_progress_text_and_selection_key(task_id, stdout, metric, text, key):
    config = config_for(task_id)
    evaluation = core.Evaluation(True, metric, stdout=stdout)
    progress = search.evaluation_task_progress(config, evaluation)
    assert search.format_task_progress(progress) == text
    assert search.evaluation_selection_key(config, evaluation) == key
    if progress is not None:
        assert search.task_progress_from_payload(config, asdict(progress)) == progress


def test_missing_progress_keeps_published_metric_primary():
    takehome = config_for("anthropic-takehome")
    plain = core.Evaluation(True, 1000.0, stdout="metric_cycles: 1000\n")
    assert search.evaluation_selection_key(takehome, plain) == (-1000.0,)
    dart = config_for("frontier-swe/dart-haskell")
    assert search.evaluation_selection_key(dart, core.Evaluation(True, 0.5)) == (0.0, 0.5)
    assert search.evaluation_selection_key(dart, core.Evaluation(False, None)) is None

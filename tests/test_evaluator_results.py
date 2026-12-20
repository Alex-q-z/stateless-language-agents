"""Spawned Modal results must stay inline: above 8 KiB they need a blocked network."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

FRONTIER = Path(__file__).resolve().parents[1] / "benchmarks/frontier-swe"
SPAWNED = sorted(
    path.parents[1].name for path in FRONTIER.glob("*/workspace/evaluate.py")
    if ".spawn(" in path.read_text()
)


@pytest.mark.parametrize("task", SPAWNED)
def test_large_logs_are_shortened_without_changing_scores(task):
    tree = ast.parse((FRONTIER / task / "modal_eval.py").read_text())
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "serialize_result"
    )
    namespace: dict = {}
    exec(compile(ast.Module([function], []), task, "exec"), namespace)
    detail = {"reward": 0.25, "subscores": [{"subtask": f"s{i}", "score": i} for i in range(10)]}
    payload = {
        "success": True, "reward": 0.25, "reward_detail": detail,
        "stdout_tail": "\u2603" * 12000, "stderr_tail": "e" * 12000, "verifier_log_tail": "v" * 12000,
    }
    encoded = namespace["serialize_result"](payload)
    assert len(encoded.encode()) <= 6 * 1024
    result = json.loads(encoded)
    assert (result["success"], result["reward"], result["reward_detail"]) == (True, 0.25, detail)


def test_every_spawned_evaluator_serializes_its_results():
    assert SPAWNED == ["dart-haskell", "git-to-zig", "lua-native-compiler"]
    for task in SPAWNED:
        assert "return json.dumps(" not in (FRONTIER / task / "modal_eval.py").read_text()

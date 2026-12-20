"""NVIDIA SOL-ExecBench kernels: Modal B200 evaluator pinning and per-shape progress.

Shared by every task directory in this suite. Workers see only their lane's
``submission.py``; the task contract lives in the prompts. Scoring runs on a
deployed Modal B200 evaluator through the task's ``workspace/evaluate.py``
client, which prints ``SOL cost: X`` = (1 - mean per-shape SOL score) * 1000.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sla import core
from sla.tasks import Staging, Task, pinned_workspace_script, regular_single_link

HERE = Path(__file__).resolve().parent
TASKS = frozenset({"add-rmsnorm", "attn-bwd", "moe-sort"})
EDITABLE = "submission.py"
# One benchmark line per shape, e.g. "  bs=6 h=2048: ⏱ 2.91 ± 0.04 µs  (runs=100)".
SHAPE_LINE = re.compile(r"(?m)^\s*((?:[a-z]+=\d+ ?)+):\s*⏱\s*([0-9]+(?:\.[0-9]+)?)\b")
PASSED_LINE = re.compile(r"(?m)^## \S+ Passed (\d+)/(\d+) tests:")


def _name(task: Task) -> str:
    name = task.directory.name
    if name not in TASKS:
        raise ValueError(f"this checkout does not include SOL-ExecBench task: {name}")
    return name


def _starter(task: Task) -> Path:
    return task.directory / "workspace" / EDITABLE


# ---------------------------------------------------------------------------
# Plugin hooks
# ---------------------------------------------------------------------------


def preflight(task: Task) -> None:
    _name(task)
    for path in (_starter(task), task.directory / "workspace/evaluate.py"):
        regular_single_link(path, f"{task.id} {path.name}")


def stage(task: Task, base: core.Config, template: Path) -> Staging:
    # Lanes start from the pure-PyTorch starting kernel and nothing else.
    _ = template
    if base.app.workspace.resolve() != (task.directory / "workspace").resolve():
        raise ValueError("SOL-ExecBench public workspace must be task-local workspace/")
    return Staging(template=base.app.workspace, readable_files=(EDITABLE,))


def trusted_commands(task: Task, base: core.Config) -> dict[str, tuple[str, ...]]:
    _ = task
    return {"evaluation_command": pinned_workspace_script(base, "evaluate.py")}


def check(task: Task, config: core.Config, wrapped: bool) -> None:
    _ = wrapped
    if config.app.kind != f"sol-execbench/{_name(task)}":
        raise ValueError(f"[application].kind must be sol-execbench/{_name(task)}")
    if config.app.editable_files != (EDITABLE,) or config.app.readable_files != (EDITABLE,):
        raise ValueError("SOL-ExecBench lanes expose exactly one editable submission.py")
    if config.app.direction != "minimize":
        raise ValueError("SOL-ExecBench minimizes SOL cost")


def validate_baseline(config: core.Config, evaluation: core.Evaluation) -> None:
    """The unmodified starting kernel must pass every test and score in range."""
    candidate = config.app.workspace / EDITABLE
    starter = HERE / config.app.kind.rsplit("/", 1)[-1] / "workspace" / EDITABLE
    if candidate.read_bytes() != starter.read_bytes():
        return
    passed = PASSED_LINE.search(evaluation.stdout)
    if passed is None or passed.group(1) != passed.group(2):
        raise RuntimeError(
            f"SOL-ExecBench baseline did not pass every correctness test ({candidate})"
        )
    if evaluation.metric is None or not 0.0 <= float(evaluation.metric) <= 1000.0:
        raise RuntimeError(
            f"SOL-ExecBench baseline SOL cost out of range: {evaluation.metric}"
        )


# ---------------------------------------------------------------------------
# Per-shape latency, shown to the advisor and workers as task progress
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShapeLatency:
    shapes: tuple[tuple[str, float], ...]

    def describe(self) -> str:
        return "µs " + ", ".join(f"[{label}] {us:g}" for label, us in self.shapes)


def task_progress(config: core.Config, evaluation: core.Evaluation) -> ShapeLatency | None:
    _ = config
    shapes = tuple(
        (match.group(1).strip(), float(match.group(2)))
        for match in SHAPE_LINE.finditer(evaluation.stdout)
    )
    return ShapeLatency(shapes) if shapes else None


def task_progress_from_payload(payload: dict[str, Any]) -> ShapeLatency | None:
    try:
        shapes = tuple((str(label), float(us)) for label, us in payload["shapes"])
    except (KeyError, TypeError, ValueError):
        return None
    return ShapeLatency(shapes) if shapes else None

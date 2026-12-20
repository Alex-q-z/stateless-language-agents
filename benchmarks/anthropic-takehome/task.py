"""Anthropic performance take-home: pinned task assets and sealed evaluator contract."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from sla import core
from sla.tasks import Staging, Task

HERE = Path(__file__).resolve().parent
SECURE_EVALUATOR = HERE / "evaluator/secure_evaluate.py"
PINNED_WORKSPACE = HERE / "original_performance_takehome"
PINNED_SEED = HERE / "perf_takehome.py"
ADVISOR_PROMPT = HERE / "prompts/advisor.md"
WORKER_PROMPT = HERE / "prompts/worker.md"
REQUIRED_READABLE_FILES = ("perf_takehome.py", "problem.py", "Readme.md")
EXPECTED_PINNED_BASELINE_CYCLES = 147_734.0

PINNED_FILES = {
    ".gitignore": "5227ca275d1bdbc64db8277658fa373fb2b63c559e3fe2c67afd89e6df64d7de",
    "Readme.md": "398566c82976fb1cd72b4d63d718936e34ca98d122f6ffff6093915331dba0d6",
    "perf_takehome.py": "af14cbb2e8666aaba375aa6875e731b176875cb89b6f870473ae05cda979c15d",
    "problem.py": "fadb0f0858e2259f5759077a5544b9906dad3ceee80d37b4f0aa77da730c93c9",
    "tests/frozen_problem.py": "fadb0f0858e2259f5759077a5544b9906dad3ceee80d37b4f0aa77da730c93c9",
    "tests/submission_tests.py": "11c57cc999da93acb41201191073cd657ddffa87635359b3157c6e177c18ea0a",
    "watch_trace.html": "eff04f921d3758329041b29f77d703fbec35f888c1e487575a54b56766d15bfe",
    "watch_trace.py": "05fbe7690434048897961f2c9f4bc572302f8f78f499b35a4229b8bf8776da03",
}

EVALUATION_SENTINEL = ("__SLA_SECURE_EVALUATOR__",)
ANALYSIS_SENTINEL = ("__SLA_SECURE_ANALYZER__", "{candidate}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_pinned_template() -> None:
    """Fail before a run if the reset source differs from the reviewed snapshot."""
    for relative, expected in PINNED_FILES.items():
        path = PINNED_WORKSPACE / relative
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"pinned task file is missing or not regular: {path}")
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(
                f"pinned task file changed: {relative} (sha256 {actual}, expected {expected})"
            )
    if _sha256(PINNED_SEED) != PINNED_FILES["perf_takehome.py"]:
        raise ValueError(f"{PINNED_SEED} no longer matches the pinned seed")


def _sealed_evaluation_command() -> tuple[str, ...]:
    return (sys.executable, "-I", str(SECURE_EVALUATOR), "perf_takehome.py")


def _sealed_analysis_command() -> tuple[str, ...]:
    return (sys.executable, "-I", str(SECURE_EVALUATOR), "--analyze", "{candidate}")


def preflight(task: Task) -> None:
    if not SECURE_EVALUATOR.is_file():
        raise ValueError(f"secure evaluator is missing: {SECURE_EVALUATOR}")
    require_pinned_template()
    app = task.spec["application"]
    if (task.directory / app["workspace"]).resolve() != PINNED_WORKSPACE.resolve():
        raise ValueError(f"[application].workspace must be {PINNED_WORKSPACE}")
    if (
        tuple(app["evaluation_command"]) != EVALUATION_SENTINEL
        or tuple(app.get("analysis_command", ())) != ANALYSIS_SENTINEL
    ):
        raise ValueError("task.toml must use the sealed evaluator sentinels")


def stage(task: Task, base: core.Config, template: Path) -> Staging:
    # Workers start from the pinned upstream checkout itself, reduced to the
    # public readable files.
    _ = task, template
    return Staging(template=PINNED_WORKSPACE, readable_files=REQUIRED_READABLE_FILES)


def trusted_commands(task: Task, base: core.Config) -> dict[str, tuple[str, ...]]:
    _ = task, base
    return {
        "evaluation_command": _sealed_evaluation_command(),
        "analysis_command": _sealed_analysis_command(),
    }


def check(task: Task, config: core.Config, wrapped: bool) -> None:
    _ = task, wrapped
    if config.app.editable_files != ("perf_takehome.py",):
        raise ValueError(
            "[application].editable_files must be exactly ['perf_takehome.py'] "
            "for the sealed take-home runner"
        )
    if config.app.readable_files != REQUIRED_READABLE_FILES:
        raise ValueError(
            "[application].readable_files must be exactly "
            f"{list(REQUIRED_READABLE_FILES)!r}, got "
            f"{config.app.readable_files!r}"
        )
    if config.app.kind != "anthropic-performance-takehome-sealed":
        raise ValueError(
            "[application].kind must be anthropic-performance-takehome-sealed"
        )
    if (
        config.app.metric_pattern != r"^metric_cycles:\s*([0-9]+)\s*$"
        or config.app.metric_group != 1
        or config.app.direction != "minimize"
        or config.improvement_tolerance != 0.0
    ):
        raise ValueError(
            "metric contract must be the pinned cycle-minimization contract"
        )
    if config.app.evaluation_command != _sealed_evaluation_command():
        raise ValueError(
            "application evaluation command does not match the sealed contract"
        )
    if config.app.analysis_command != _sealed_analysis_command():
        raise ValueError(
            "application analysis command does not match the sealed contract"
        )
    if (
        config.app.worker_analysis_budget != 4
        or config.app.worker_evaluation_budget != 2
    ):
        raise ValueError("worker feedback budgets do not match the sealed contract")
    if config.advisor.prompt_file.resolve() != ADVISOR_PROMPT.resolve():
        raise ValueError(f"[advisor].prompt_file must be {ADVISOR_PROMPT}")
    if config.worker.prompt_file.resolve() != WORKER_PROMPT.resolve():
        raise ValueError(f"[worker].prompt_file must be {WORKER_PROMPT}")


def validate_pinned_takehome_baseline(
    config: core.Config,
    evaluation: core.Evaluation,
) -> None:
    """Reject an unexpected score for the byte-identical pinned starter."""
    for relative in config.app.editable_files:
        candidate = config.app.workspace / relative
        pinned = PINNED_WORKSPACE / relative
        if candidate.read_bytes() != pinned.read_bytes():
            return
    if evaluation.metric is None:
        return
    actual = float(evaluation.metric)
    if actual != EXPECTED_PINNED_BASELINE_CYCLES:
        raise RuntimeError(
            "pinned take-home baseline integrity check failed: expected "
            f"{EXPECTED_PINNED_BASELINE_CYCLES:g}, got {actual:g}"
        )


validate_baseline = validate_pinned_takehome_baseline


# ---------------------------------------------------------------------------
# Schedule progress: the sealed evaluator prints `schedule_stats: {...}`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TakehomeScheduleProgress:
    instruction_bundles: int
    dominant_capacity_floor: int
    static_bundle_headroom: int
    load_floor: int
    valu_floor: int
    alu_floor: int
    flow_floor: int
    store_floor: int
    total_operations: int

    @property
    def pressure_vector(self) -> tuple[int, ...]:
        """Largest engine floors first, independent of which engine binds."""
        return tuple(
            sorted(
                (
                    self.load_floor,
                    self.valu_floor,
                    self.alu_floor,
                    self.flow_floor,
                    self.store_floor,
                ),
                reverse=True,
            )
        )

    def describe(self) -> str:
        return (
            f"floors=load:{self.load_floor},valu:{self.valu_floor},"
            f"alu:{self.alu_floor},flow:{self.flow_floor},"
            f"store:{self.store_floor} "
            f"ops={self.total_operations} "
            f"headroom={self.static_bundle_headroom}"
        )


def task_progress(
    config: core.Config, evaluation: core.Evaluation
) -> TakehomeScheduleProgress | None:
    _ = config
    match = re.search(r"(?m)^schedule_stats:\s*(\{.*\})\s*$", evaluation.stdout)
    if not match:
        return None
    try:
        payload = json.loads(match.group(1))
        engines = payload["engines"]
        floors = {
            engine: int(engines[engine]["capacity_lower_bound"])
            for engine in ("load", "valu", "alu", "flow", "store")
        }
        operations = sum(
            int(engines[engine]["operations"])
            for engine in ("load", "valu", "alu", "flow", "store")
        )
        progress = TakehomeScheduleProgress(
            instruction_bundles=int(payload["instruction_bundles"]),
            dominant_capacity_floor=int(
                payload["dominant_static_capacity_lower_bound"]
            ),
            static_bundle_headroom=int(payload["static_bundle_headroom"]),
            load_floor=floors["load"],
            valu_floor=floors["valu"],
            alu_floor=floors["alu"],
            flow_floor=floors["flow"],
            store_floor=floors["store"],
            total_operations=operations,
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if any(value < 0 for value in asdict(progress).values()):
        return None
    return progress


def task_progress_from_payload(payload: dict[str, Any]) -> TakehomeScheduleProgress | None:
    try:
        return TakehomeScheduleProgress(
            **{field.name: payload[field.name] for field in fields(TakehomeScheduleProgress)}
        )
    except (KeyError, TypeError, ValueError):
        return None


def selection_key(
    config: core.Config, evaluation: core.Evaluation, metric: float
) -> tuple[float, ...]:
    progress = task_progress(config, evaluation)
    if progress is None:
        return (metric,)
    # Published cycles remain the primary objective.  At exactly equal
    # cycles, prefer candidates that reduce the largest static engine
    # capacity floors, then total operation pressure.  This gives a
    # structurally useful plateau step a bounded path to become the new
    # private/global anchor without allowing a worse cycle score through.
    return (
        metric,
        *(-float(value) for value in progress.pressure_vector),
        -float(progress.total_operations),
    )

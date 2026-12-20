"""Frontier-CS 2 Structured-LWE (#210): public instances and the pinned local evaluator.

Workers edit a cumulative ``solution.json`` witness ledger and may read the
public problem statement, the ledger helper, and the public ``public/`` tree
(catalog and stable Python facade). The official evaluator stays under
``task/``, outside every worker sandbox; ``scripts/prepare_lwe.py`` stages it.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from sla import core
from sla.tasks import (
    Staging,
    Task,
    copy_public_tree,
    pinned_workspace_script,
    regular_single_link,
)

PUBLIC_DIRECTORY = "public"


def preflight(task: Task) -> None:
    for relative in ("task/evaluator.py", "workspace/public", "workspace/problem.md"):
        if not (task.directory / relative).exists():
            raise RuntimeError(
                f"missing Structured-LWE asset {relative}; run scripts/prepare_lwe.py first"
            )


def stage(task: Task, base: core.Config, template: Path) -> Staging:
    if base.app.workspace.resolve(strict=True) != (task.directory / "workspace").resolve(strict=True):
        raise ValueError("Structured-LWE public workspace must be task-local workspace/")
    template.mkdir(mode=0o700)
    for relative in base.app.readable_files or ():
        source = base.app.workspace / relative
        regular_single_link(source, f"public {relative}")
        shutil.copy2(source, template / relative)
    copy_public_tree(base.app.workspace / PUBLIC_DIRECTORY, template / PUBLIC_DIRECTORY)
    return Staging(template, tuple(base.app.readable_files or ()), (PUBLIC_DIRECTORY,))


def trusted_commands(task: Task, base: core.Config) -> dict[str, tuple[str, ...]]:
    _ = task
    return {"evaluation_command": pinned_workspace_script(base, "evaluate.py")}


def check(task: Task, config: core.Config, wrapped: bool) -> None:
    _ = task, wrapped
    if config.app.kind != "frontier-cs/lwe-structured-recovery":
        raise ValueError("[application].kind must be frontier-cs/lwe-structured-recovery")


def validate_blank_zero_baseline(
    config: core.Config,
    evaluation: core.Evaluation,
) -> None:
    """Start only from the pinned empty ledger, which must score exactly zero."""
    ledger = json.loads((config.app.workspace / "solution.json").read_text())
    if ledger.get("solutions") != [] or evaluation.metric != 0.0:
        raise RuntimeError("LWE requires an empty, zero-score starting ledger")


validate_baseline = validate_blank_zero_baseline

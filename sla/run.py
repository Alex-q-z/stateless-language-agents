"""Run SLA on one benchmark task with one coding-agent backend.

    uv run python -m sla.run --task anthropic-takehome --backend codex
    uv run --extra frontier-swe python -m sla.run --task frontier-swe/git-to-zig --backend claude

The task directory supplies prompts, the workspace, the evaluator, and run
settings (task.toml plus an optional task.py plugin); the backend supplies the
reviewed CLI commands and the sandboxed runtime. Defaults are the paper's
protocol: one advisor and 3 workers, 3 worker steps per advisor round.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from sla import core, search, tasks
from sla.agents import BACKENDS, load_backend
from sla.agents.codex import ALLOWED_WORKER_MODELS as CODEX_MODELS

ROOT = tasks.ROOT
DEFAULT_RUNS_DIR = ROOT / "runs"
DEFAULT_RUNTIME_ROOT = ROOT / "runtime"
HARNESS_VERSION = "sla-v1"
ADVISOR_PROPOSAL_ATTEMPTS = 2


def require_native_contract(
    config: core.Config, *, public_root: Path, wrapped: bool
) -> None:
    """Check the public workspace surface every native worker lane must have."""
    if not config.app.readable_files:
        raise ValueError("native task configs must declare readable_files")
    if not set(config.app.editable_files).issubset(config.app.readable_files):
        raise ValueError("every editable file must also be in readable_files")
    root = config.app.workspace if wrapped else public_root
    for relative in config.app.readable_files:
        tasks.regular_single_link(root / relative, f"public {relative}")
    for relative in config.worker.environment.get(
        "SLA_NATIVE_PUBLIC_DIRECTORIES", ""
    ).split(":"):
        if not relative:
            continue
        if Path(relative).is_absolute() or len(Path(relative).parts) != 1:
            raise ValueError(f"unsafe native public directory name: {relative!r}")
        directory = root / relative
        if not directory.is_dir() or directory.is_symlink():
            raise ValueError(f"missing native public directory: {directory}")
    if config.worker.environment.get("SLA_REQUIRE_NATIVE_LANDLOCK") != "1":
        raise ValueError("worker config must require native Landlock")
    if wrapped:
        if config.worker.environment.get("SLA_NATIVE_TOOLS") != "1":
            raise ValueError("worker was not wrapped by the native runtime")
        if "sla-landlock-exec-" not in " ".join(config.worker.command):
            raise ValueError("worker command is missing the Landlock launcher")


def strip_workspace(config: core.Config, public_directories: tuple[str, ...]) -> None:
    """Leave only the public readable files and public directories in a lane."""
    allowed = set(config.app.readable_files or ()) | set(public_directories)
    for child in list(config.app.workspace.iterdir()):
        if child.name in allowed:
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink(missing_ok=True)


def build_configs(
    task: tasks.Task,
    backend: Any,
    runtime: Any,
    *,
    workers: int,
    workspace_root: Path,
    runs_dir: Path,
    name: str,
    iterations: int,
) -> tuple[list[core.Config], tasks.Staging]:
    profile = core.read_toml(backend.profile)
    base = tasks.build_config(
        task,
        profile,
        name=name,
        runs_dir=runs_dir,
        iterations=iterations,
        backend=backend.name,
    )
    if hasattr(backend, "select_model"):
        base = backend.select_model(base)
    core.validate_config(base)

    stage = task.hook("stage")
    staging = (
        stage(task, base, runtime.root / "public-template")
        if stage is not None
        else tasks.Staging(base.app.workspace, base.app.readable_files or ())
    )
    trusted = task.hook("trusted_commands")
    app_overrides = trusted(task, base) if trusted is not None else {}
    environment = task.hook("worker_environment")
    worker = replace(
        base.worker,
        environment={
            **base.worker.environment,
            **(environment(task) if environment is not None else {}),
            **(
                {"SLA_NATIVE_PUBLIC_DIRECTORIES": ":".join(staging.public_directories)}
                if staging.public_directories
                else {}
            ),
        },
    )
    configs = search.build_worker_configs(
        base,
        workspace_root=workspace_root,
        runs_dir=runs_dir,
        workers=workers,
        name=name,
        iterations=iterations,
        isolation_user=runtime.user_name,
        blank_editables=task.blank_editables,
    )
    configs = [
        replace(
            config,
            worker=worker,
            app=replace(
                config.app,
                readable_files=staging.readable_files,
                **app_overrides,
            ),
        )
        for config in configs
    ]
    check = task.hook("check")
    for config in configs:
        for relative in staging.readable_files:
            if relative in config.app.editable_files:
                continue
            destination = config.app.workspace / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(staging.template / relative, destination)
        for relative in staging.public_directories:
            tasks.link_public_tree(
                staging.template / relative, config.app.workspace / relative
            )
        strip_workspace(config, staging.public_directories)
        require_native_contract(config, public_root=staging.template, wrapped=False)
        if check is not None:
            check(task, config, False)
        backend.check_agents(config)
        core.validate_config(config)
    configs = backend.apply_runtime(configs, runtime)
    for config in configs:
        require_native_contract(config, public_root=staging.template, wrapped=True)
        if check is not None:
            check(task, config, True)
        backend.check_agents(config)
        core.validate_config(config)
    return configs, staging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sla.run",
        description="Run SLA (stateless advisor + parallel workers) on one benchmark task.",
    )
    parser.add_argument(
        "--task",
        required=True,
        help="task directory, e.g. anthropic-takehome or frontier-swe/git-to-zig "
        "(relative to benchmarks/)",
    )
    parser.add_argument("--backend", required=True, choices=BACKENDS)
    parser.add_argument(
        "--model", choices=CODEX_MODELS,
        help="Codex model for the advisor and workers (default: gpt-5.5, as in the paper)",
    )
    parser.add_argument(
        "--pumpkin-config", type=Path,
        help="run Anthropic take-home Codex workers in local Pumpkin using this TOML",
    )
    parser.add_argument(
        "--pumpkin-subscription", action="store_true",
        help="use Codex GPT-5.6 Terra with the local Pumpkin execution service",
    )
    parser.add_argument(
        "--pumpkin-effort", choices=("medium", "high"),
        help="reasoning effort for both subscription roles (default: high)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="number of parallel workers W (default: task.toml [run].workers, else 3)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="local trials per worker per advisor epoch "
        "(default: task.toml [run].steps, else 3)",
    )
    parser.add_argument(
        "--iterations", type=int, default=None, help="advisor rounds (default: task.toml)"
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=None,
        help="run-level token cap, checked at work boundaries (default: task.toml)",
    )
    parser.add_argument(
        "--hours", type=float, default=None, help="wall-clock cap (default: task.toml)"
    )
    parser.add_argument(
        "--max-consecutive-errors",
        type=int,
        default=2,
        help="pause a lane for the rest of a round after this many consecutive errors",
    )
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    parser.add_argument("--workspace-root", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument(
        "--runtime-root",
        default=None,
        help="directory for isolated agent homes (default: runtime/<backend>)",
    )
    parser.add_argument(
        "--home-source",
        default=None,
        help="CLI home whose credentials are copied into the isolated homes "
        "(default: $CODEX_HOME or ~/.codex; $CLAUDE_CONFIG_DIR or ~/.claude)",
    )
    parser.add_argument("--resume-from-run", default=None)
    parser.add_argument("--resume-after-round", type=int, default=0)
    parser.add_argument(
        "--capture-model-inputs",
        action="store_true",
        help="also write every advisor and worker prompt into the run directory",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    runtime = None
    try:
        task = tasks.load_task(args.task)
        backend = load_backend(args.backend)
        if args.pumpkin_effort and not args.pumpkin_subscription:
            raise ValueError("--pumpkin-effort requires --pumpkin-subscription")
        if args.pumpkin_subscription:
            if args.pumpkin_config or (task.id, args.backend) != ("anthropic-takehome", "codex"):
                raise ValueError("--pumpkin-subscription requires anthropic-takehome and codex without --pumpkin-config")
            from sla.agents.pumpkin import SubscriptionBackend
            backend = SubscriptionBackend(
                config_path=ROOT / "pumpkin/containerd.toml",
                effort=args.pumpkin_effort or "high",
            )
        elif args.pumpkin_config is not None:
            if (task.id, args.backend) != ("anthropic-takehome", "codex"):
                raise ValueError("--pumpkin-config requires anthropic-takehome and codex")
            if args.home_source:
                raise ValueError("Pumpkin uses the configured model upstream for both roles, omit --home-source")
            from sla.agents.pumpkin import PumpkinBackend
            backend = PumpkinBackend(config_path=args.pumpkin_config.resolve())
        if args.model:
            if args.backend != "codex" or args.pumpkin_config or args.pumpkin_subscription:
                raise ValueError("--model requires --backend codex without Pumpkin")
            if args.model != backend.worker_model:
                backend = replace(
                    backend, label=f"codex-{args.model}",
                    advisor_model=args.model, worker_model=args.model,
                )
        iterations = args.iterations if args.iterations is not None else task.iterations
        max_total_tokens = (
            args.max_total_tokens
            if args.max_total_tokens is not None
            else task.max_total_tokens
        )
        hours = args.hours if args.hours is not None else task.hours
        if args.workers is None:
            args.workers = task.workers
        if args.steps is None:
            args.steps = task.steps
        if not 1 <= args.workers <= backend.max_workers:
            raise ValueError(f"--workers must be from 1 to {backend.max_workers}")
        if args.steps < 1 or iterations < 1 or hours <= 0:
            raise ValueError("steps, iterations, and hours must be positive")
        if max_total_tokens is not None and max_total_tokens <= 0:
            raise ValueError("--max-total-tokens must be > 0 when provided")
        if args.resume_after_round < 0:
            raise ValueError("--resume-after-round must be >= 0")
        if args.resume_after_round and not args.resume_from_run:
            raise ValueError("--resume-after-round requires --resume-from-run")
        layout = f"sla-{backend.label}-w{args.workers}-s{args.steps}"
        name = args.name or f"{task.slug}-{layout}"
        workspace_root = Path(args.workspace_root or task.directory / f"workspaces-{layout}")
        runs_dir = Path(args.runs_dir)

        backend.preflight()
        preflight = task.hook("preflight")
        if preflight is not None:
            preflight(task)
        runtime = backend.prepare_runtime(
            workers=args.workers,
            home_source=Path(args.home_source or backend.default_home_source()),
            runtime_root=Path(args.runtime_root or DEFAULT_RUNTIME_ROOT / backend.name),
            name=name,
        )
        print(
            f"SLA {task.id} with {backend.name}: advisor={backend.advisor_model}, "
            f"worker={backend.worker_model}, workers={args.workers}, steps={args.steps}, "
            f"iterations={iterations}, hours={hours:g}, max_total_tokens={max_total_tokens}",
            flush=True,
        )
        print(f"isolated runtime: {runtime.root}", flush=True)
        configs, staging = build_configs(
            task,
            backend,
            runtime,
            workers=args.workers,
            workspace_root=workspace_root,
            runs_dir=runs_dir,
            name=name,
            iterations=iterations,
        )
        manifest_source = runtime.root / "manifest.json"

        def persist_run_configuration(run_dir: Path) -> None:
            shutil.copy2(manifest_source, run_dir / backend.manifest_name)
            (run_dir / "run_manifest.json").write_text(
                json.dumps(
                    {
                        "harness_version": HARNESS_VERSION,
                        "task": task.id,
                        "backend": backend.name,
                        **({"worker_sandbox": "pumpkin"} if args.pumpkin_config or args.pumpkin_subscription else {}),
                        **({"reasoning_effort": backend.effort, "worker_execution": "pumpkin-exec-server"}
                           if args.pumpkin_subscription else {}),
                        "advisor_model": backend.advisor_model,
                        "worker_model": backend.worker_model,
                        "workers": args.workers,
                        "worker_steps_per_advisor": args.steps,
                        "iterations": iterations,
                        "max_total_tokens": max_total_tokens,
                        "hours": hours,
                        "blank_editables": task.blank_editables,
                        "parallel_workers": True,
                        "advisor_proposal_attempts": ADVISOR_PROPOSAL_ATTEMPTS,
                        "advisor_context": "fresh-session-per-round",
                        "worker_context": "fresh-isolated-session",
                        "resume_from_run": args.resume_from_run,
                        "resume_after_round": args.resume_after_round,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )

        run_dir = search.evolve_swarm(
            configs,
            parallel_workers=True,
            worker_steps_per_advisor=args.steps,
            max_consecutive_errors=args.max_consecutive_errors,
            max_wall_seconds=hours * 3600,
            resume_from_run=Path(args.resume_from_run) if args.resume_from_run else None,
            resume_after_round=args.resume_after_round,
            worker_attempt_runner=backend.attempt_runner(runtime, staging.template),
            advisor_proposal_attempts=ADVISOR_PROPOSAL_ATTEMPTS,
            max_total_tokens=max_total_tokens,
            capture_model_inputs=args.capture_model_inputs,
            run_initialized_hook=persist_run_configuration,
            baseline_validator=task.hook("validate_baseline"),
        )
        shutil.copy2(manifest_source, run_dir / backend.manifest_name)
        print(f"run complete: {run_dir}")
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"sla: error: {exc}", file=sys.stderr)
        return 1
    finally:
        if runtime is not None:
            runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())

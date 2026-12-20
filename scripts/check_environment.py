#!/usr/bin/env python3
"""Check native SLA prerequisites without authenticating or calling a model."""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TASKS = ("anthropic-takehome", "git-to-zig", "lua-native-compiler", "libexpat-to-x86asm", "dart-haskell")
SOL_TASKS = ("attn-bwd", "moe-sort", "add-rmsnorm")
LWE_TASK = "lwe-structured-recovery"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("codex", "claude"), default="codex")
    parser.add_argument("--task", choices=(*TASKS, *SOL_TASKS, LWE_TASK, "all"), default="anthropic-takehome",
                        help="'all' means the Anthropic kernel and FrontierSWE tasks")
    parser.add_argument("--assets-only", action="store_true", help="check task assets without checking the host or model CLI")
    args = parser.parse_args()
    tasks = TASKS if args.task == "all" else (args.task,)
    errors = []

    def check(label, action):
        try:
            detail = action()
            print(f"OK {label}" + (f": {detail}" if detail is not None else ""))
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            errors.append(label)
            print(f"FAIL {label}: {exc}", file=sys.stderr)

    def require(command):
        path = shutil.which(command)
        if path is None:
            raise RuntimeError(f"missing executable on PATH: {command}")
        return path

    if not args.assets_only:
        if sys.platform != "linux" or sys.version_info < (3, 11):
            parser.error("native SLA requires Linux and Python 3.11+")
        from sla.agents.codex import DEFAULT_ISOLATION_USER, compile_landlock_helper, landlock_abi
        from sla.sandbox import worker_identity

        def sandbox():
            abi = landlock_abi()
            if abi < 4:
                raise RuntimeError(f"Landlock ABI 4+ required; probe returned {abi}")
            user, bubblewrap = worker_identity(DEFAULT_ISOLATION_USER, DEFAULT_ISOLATION_USER)
            if os.geteuid() == 0:
                require("setpriv")
            return f"Landlock ABI {abi}; worker {user.pw_name}; " + (str(bubblewrap) if bubblewrap else "separate UID")

        for command in ("uv", "gcc", "git", args.backend):
            check(command, lambda command=command: require(command))
        if os.geteuid() == 0:
            def worker_cli():
                # Root-managed workers are a separate account with a system-only PATH.
                path = shutil.which(args.backend, path="/usr/local/bin:/usr/bin:/bin")
                if path is None:
                    raise RuntimeError(
                        f"root runs need a {args.backend} executable in /usr/local/bin that "
                        f"{DEFAULT_ISOLATION_USER} can run; one under /root is not enough"
                    )
                closed = [p for p in Path(path).resolve().parents if not p.stat().st_mode & 0o001]
                if closed:
                    raise RuntimeError(f"{DEFAULT_ISOLATION_USER} cannot enter {closed[-1]}, which holds {path}")
                return path
            check(f"{args.backend} for workers", worker_cli)
        if any(task in tasks for task in ("lua-native-compiler", "dart-haskell")):
            for command in ("g++", "make", "ld"):
                check(command, lambda command=command: require(command))
        check("native isolation", sandbox)
        check("native helper", compile_landlock_helper)
        if any(task not in ("anthropic-takehome", LWE_TASK) for task in tasks):
            def modal_dependency():
                if importlib.util.find_spec("modal") is None:
                    extra = "sol-execbench" if tasks[0] in SOL_TASKS else "frontier-swe"
                    raise RuntimeError(f"install the Modal client with uv sync --extra {extra}")
            check("Modal client", modal_dependency)

    from sla.tasks import load_task

    if "anthropic-takehome" in tasks:
        takehome = load_task("anthropic-takehome").plugin
        SECURE_EVALUATOR = takehome.SECURE_EVALUATOR
        check("Anthropic pinned template", takehome.require_pinned_template)

        def anthropic_evaluator():
            for name in ("secure_evaluate.py", "frozen_problem.py", "_sandbox_worker.py", "sandbox_launcher.c"):
                path = SECURE_EVALUATOR.parent / name
                if not path.is_file() or path.is_symlink():
                    raise RuntimeError(f"missing or non-regular evaluator asset: {path}")
            spec = importlib.util.spec_from_file_location("_sla_setup_evaluator", SECURE_EVALUATOR)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            try:
                module._load_frozen_problem()
                if not args.assets_only:
                    module._preflight_isolation()
            except module.EvaluationError as exc:
                raise RuntimeError(str(exc)) from exc
        check("Anthropic sealed evaluator", anthropic_evaluator)

    for suite, names in (("sol-execbench", SOL_TASKS), ("frontier-cs", (LWE_TASK,))):
        for task in tasks:
            if task in names:
                def task_preflight(name=f"{suite}/{task}"):
                    spec = load_task(name)
                    if hook := getattr(spec.plugin, "preflight", None):
                        hook(spec)
                check(f"{task} assets", task_preflight)
    if LWE_TASK in tasks and not args.assets_only:
        check("fplll", lambda: require("fplll"))

    if any(task in TASKS[1:] for task in tasks):
        for task in tasks:
            if task == "anthropic-takehome":
                continue
            def task_assets(task=task):
                spec = load_task(f"frontier-swe/{task}")
                spec.plugin._public_instruction(spec)
                spec.plugin._public_reference(spec)
                spec.plugin._public_starter(spec)
                spec.plugin.require_task_toolchain(spec)
            check(f"{task} reviewed assets", task_assets)

    if errors:
        print(f"{len(errors)} check(s) failed; see docs/environment.md", file=sys.stderr)
        return 1
    print("Checks passed. CLI login and deployed Modal evaluators are checked separately.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

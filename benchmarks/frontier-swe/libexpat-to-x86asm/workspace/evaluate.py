"""Submit a Frontier SWE libexpat-to-x86asm candidate bundle to Modal."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import modal


APP_NAME = os.environ.get(
    "SLA_FRONTIER_SWE_LIBEXPAT_MODAL_APP",
    os.environ.get("SLA_FRONTIER_SWE_MODAL_APP", "sla-frontier-swe-libexpat-x86asm-eval-v3"),
)
FUNCTION_NAME = os.environ.get(
    "SLA_FRONTIER_SWE_LIBEXPAT_MODAL_FUNCTION",
    os.environ.get("SLA_FRONTIER_SWE_MODAL_FUNCTION", "evaluate_patch"),
)
MODAL_TIMEOUT_SECONDS = int(
    os.environ.get("SLA_FRONTIER_SWE_LIBEXPAT_MODAL_TIMEOUT_SECONDS", "87000")
)


def format_result(result: dict[str, Any]) -> str:
    lines = [
        f"modal_status: {'success' if result.get('success') else 'failure'}",
        f"task: {result.get('task', 'libexpat-to-x86asm')}",
        f"mode: {result.get('mode', 'verifier')}",
        f"platform: {result.get('platform', 'modal')}",
    ]

    reward = result.get("reward")
    if reward is not None:
        lines.append(f"frontier_reward: {reward}")
    if result.get("raw_reward") is not None:
        lines.append(f"frontier_raw_reward: {result['raw_reward']}")
    official = result.get("official_score_detail") or {}
    if official:
        lines.append(f"official_correctness: {official.get('correctness')}")
        lines.append(f"official_speedup: {official.get('speedup')}")

    detail = result.get("reward_detail") or {}
    for key in ("official_score", "raw_reward", "score", "reward", "reason"):
        if key in detail:
            lines.append(f"{key}: {detail[key]}")

    additional = detail.get("additional_data") or {}
    for key in ("so_found", "anti_cheat_ok", "gcc_ok", "full_link"):
        if key in additional:
            lines.append(f"{key}: {additional[key]}")
    modules = additional.get("modules") or {}
    for module_name, stats in modules.items():
        if isinstance(stats, dict):
            lines.append(
                f"{module_name}: {stats.get('passed', 0)}/{stats.get('total', 0)} "
                f"weight={stats.get('weight', 0)}"
            )

    if result.get("shared_object"):
        lines.append(f"shared_object: {result['shared_object']}")
    if result.get("patch_applied") is not None:
        lines.append(f"patch_applied: {result['patch_applied']}")
    if result.get("verifier_returncode") is not None:
        lines.append(f"verifier_returncode: {result['verifier_returncode']}")
    if result.get("failure_stage"):
        lines.append(f"failure_stage: {result['failure_stage']}")
    if result.get("error"):
        lines.append(f"error: {result['error']}")

    for name in ("verifier_log_tail", "stdout_tail", "stderr_tail"):
        value = result.get(name)
        if value:
            lines.append(f"{name}:\n{value}")

    return "\n".join(lines)


def call_modal(candidate_text: str, mode: str) -> dict[str, Any]:
    function = modal.Function.from_name(APP_NAME, FUNCTION_NAME)
    result: list[str | None] = [None]
    error: list[Exception | None] = [None]

    def invoke() -> None:
        try:
            result[0] = function.remote(candidate_text, mode=mode)
        except Exception as exc:  # Modal exception classes vary by version.
            error[0] = exc

    thread = threading.Thread(target=invoke, daemon=True)
    thread.start()
    thread.join(timeout=MODAL_TIMEOUT_SECONDS)
    if thread.is_alive():
        raise TimeoutError(f"Modal call timed out after {MODAL_TIMEOUT_SECONDS}s")
    if error[0] is not None:
        raise RuntimeError(f"Modal call failed: {error[0]}")
    if result[0] is None:
        raise RuntimeError("Modal call returned no result")
    return json.loads(result[0])


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Frontier SWE libexpat-to-x86asm on Modal")
    parser.add_argument("candidate", nargs="?", default="candidate.bundle")
    parser.add_argument("--output", "-o", default="results.json")
    parser.add_argument("--mode", choices=("verifier", "smoke"), default="verifier")
    args = parser.parse_args()

    candidate = Path(args.candidate)
    if not candidate.is_file():
        print(f"candidate file not found: {candidate}", file=sys.stderr)
        return 1

    try:
        result = call_modal(candidate.read_text(), mode=args.mode)
    except (json.JSONDecodeError, RuntimeError, TimeoutError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(format_result(result))
    return 0 if result.get("success") and result.get("reward") is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())

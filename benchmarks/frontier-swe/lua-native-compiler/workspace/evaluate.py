"""Submit a Frontier SWE Lua Native Compiler candidate bundle to Modal."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import modal


APP_NAME = os.environ.get(
    "SLA_FRONTIER_SWE_MODAL_APP",
    "sla-frontier-swe-lua-native-compiler-111464a-v4-r3",
)
FUNCTION_NAME = os.environ.get(
    "SLA_FRONTIER_SWE_MODAL_FUNCTION",
    "evaluate_patch",
)
MODAL_TIMEOUT_SECONDS = int(
    os.environ.get("SLA_FRONTIER_SWE_MODAL_TIMEOUT_SECONDS", "87000")
)


def format_result(result: dict[str, Any]) -> str:
    lines = [
        f"modal_status: {'success' if result.get('success') else 'failure'}",
        f"task: {result.get('task', 'lua-native-compiler')}",
        f"mode: {result.get('mode', 'verifier')}",
        f"platform: {result.get('platform', 'modal')}",
        f"evaluator_version: {result.get('evaluator_version', 'unknown')}",
    ]

    reward = result.get("reward")
    if reward is not None:
        lines.append(f"frontier_reward: {reward}")

    detail = result.get("reward_detail") or {}
    for key in ("tests_passed", "tests_total", "test_pass_rate", "reason"):
        if key in detail:
            lines.append(f"{key}: {detail[key]}")

    if result.get("compiler_binary"):
        lines.append(f"compiler_binary: {result['compiler_binary']}")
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
    call = None
    try:
        # Keep a handle so a failed or timed-out wait can stop the remote work.
        call = function.spawn(candidate_text, mode=mode)
        raw_result = call.get(timeout=MODAL_TIMEOUT_SECONDS)
    except Exception as exc:  # Modal exception classes vary by version.
        error = f"Modal call failed: {type(exc).__name__}: {exc}"
        if call is not None:
            try:
                call.cancel(terminate_containers=True)
            except Exception as cancel_exc:
                error += f"; cancellation: {type(cancel_exc).__name__}: {cancel_exc}"
        raise RuntimeError(error) from exc
    if raw_result is None:
        raise RuntimeError("Modal call returned no result")
    return json.loads(raw_result)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Frontier SWE Lua Native Compiler on Modal")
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

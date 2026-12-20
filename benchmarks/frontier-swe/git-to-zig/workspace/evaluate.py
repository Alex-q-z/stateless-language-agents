"""Submit a Frontier SWE Git-to-Zig candidate bundle to Modal."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import modal


APP_NAME = os.environ.get(
    "SLA_FRONTIER_SWE_GIT_TO_ZIG_MODAL_APP",
    os.environ.get(
        "SLA_FRONTIER_SWE_MODAL_APP",
        "sla-frontier-swe-git-to-zig-111464a-v4-r5",
    ),
)
FUNCTION_NAME = os.environ.get(
    "SLA_FRONTIER_SWE_MODAL_FUNCTION",
    "evaluate_patch",
)
MODAL_TIMEOUT_SECONDS = int(
    os.environ.get("SLA_FRONTIER_SWE_GIT_TO_ZIG_MODAL_TIMEOUT_SECONDS", "86600")
)


def format_result(result: dict[str, Any]) -> str:
    lines = [
        f"modal_status: {'success' if result.get('success') else 'failure'}",
        f"task: {result.get('task', 'git-to-zig')}",
        f"mode: {result.get('mode', 'verifier')}",
        f"platform: {result.get('platform', 'modal')}",
        f"metric_source: {result.get('metric_source', 'official tests/compute_reward.py')}",
        f"evaluator_version: {result.get('evaluator_version', 'unknown')}",
        f"task_image_digest: {result.get('task_image_digest', 'unknown')}",
        f"tests_digest: {result.get('tests_digest', 'unknown')}",
    ]

    reward = result.get("reward")
    if reward is not None:
        lines.append(f"frontier_reward: {reward}")

    detail = result.get("reward_detail") or {}
    for key in ("total_passed", "total_failed", "total_skipped", "total_attempted", "scripts_run"):
        if key in detail:
            lines.append(f"{key}: {detail[key]}")

    if result.get("patch_applied") is not None:
        lines.append(f"patch_applied: {result['patch_applied']}")
    if result.get("verifier_returncode") is not None:
        lines.append(f"verifier_returncode: {result['verifier_returncode']}")
    if result.get("zig_version"):
        lines.append(f"zig_version: {result['zig_version']}")
    if result.get("failure_stage"):
        lines.append(f"failure_stage: {result['failure_stage']}")
    if result.get("error"):
        lines.append(f"error: {result['error']}")

    return "\n".join(lines)


def call_modal(candidate_text: str, mode: str) -> dict[str, Any]:
    function = modal.Function.from_name(APP_NAME, FUNCTION_NAME)
    submitted_at = time.time()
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
    payload = json.loads(raw_result)
    finished_at = time.time()
    payload["client_submitted_at"] = submitted_at
    payload["client_finished_at"] = finished_at
    payload["client_elapsed_seconds"] = round(finished_at - submitted_at, 3)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Frontier SWE Git-to-Zig on Modal")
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

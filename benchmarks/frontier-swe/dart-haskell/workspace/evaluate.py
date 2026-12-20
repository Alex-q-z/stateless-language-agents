"""Submit a Frontier SWE Dart-to-Haskell candidate bundle to Modal."""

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
    "SLA_FRONTIER_SWE_DART_MODAL_APP",
    "sla-frontier-swe-dart-haskell-111464a-v4-r5",
)
FUNCTION_NAME = os.environ.get(
    "SLA_FRONTIER_SWE_DART_MODAL_FUNCTION",
    "evaluate_patch",
)
MODAL_TIMEOUT_SECONDS = int(
    os.environ.get("SLA_FRONTIER_SWE_DART_MODAL_TIMEOUT_SECONDS", "86600")
)
MODAL_MAX_ATTEMPTS = int(
    os.environ.get("SLA_FRONTIER_SWE_DART_MODAL_MAX_ATTEMPTS", "1")
)
MODAL_RETRY_DELAY_SECONDS = float(
    os.environ.get("SLA_FRONTIER_SWE_DART_MODAL_RETRY_DELAY_SECONDS", "2")
)


def format_result(result: dict[str, Any]) -> str:
    lines = [
        f"modal_status: {'success' if result.get('success') else 'failure'}",
        f"task: {result.get('task', 'dart-style-haskell')}",
        f"mode: {result.get('mode', 'verifier')}",
        f"platform: {result.get('platform', 'modal')}",
        f"metric_source: {result.get('metric_source', 'official tests/compute_reward.py score')}",
        f"evaluator_version: {result.get('evaluator_version', 'unknown')}",
        f"task_image_digest: {result.get('task_image_digest', 'unknown')}",
        f"tests_digest: {result.get('tests_digest', 'unknown')}",
    ]

    score = result.get("score")
    if score is not None:
        lines.append(f"frontier_reward: {score}")
        lines.append(f"frontier_score: {score}")

    detail = result.get("reward_detail") or {}
    additional = detail.get("additional_data") or {}
    for key in (
        "total_tests",
        "total_passing",
        "total_failing",
        "short_passing",
        "short_total",
        "tall_passing",
        "tall_total",
        "hs_file_count",
        "anticheat_pass",
        "build_ok",
        "formatter_found",
    ):
        if key in additional:
            lines.append(f"{key}: {additional[key]}")

    if result.get("patch_applied") is not None:
        lines.append(f"patch_applied: {result['patch_applied']}")
    if result.get("verifier_returncode") is not None:
        lines.append(f"verifier_returncode: {result['verifier_returncode']}")
    if result.get("ghc_version"):
        lines.append(f"ghc_version: {result['ghc_version']}")
    if result.get("cabal_version"):
        lines.append(f"cabal_version: {result['cabal_version']}")
    if result.get("failure_stage"):
        lines.append(f"failure_stage: {result['failure_stage']}")
    if result.get("error"):
        lines.append(f"error: {result['error']}")

    return "\n".join(lines)


def call_modal(patch_text: str, mode: str) -> dict[str, Any]:
    function = modal.Function.from_name(APP_NAME, FUNCTION_NAME)
    if MODAL_MAX_ATTEMPTS < 1:
        raise ValueError("SLA_FRONTIER_SWE_DART_MODAL_MAX_ATTEMPTS must be positive")
    started_at = time.time()
    errors: list[str] = []
    for attempt in range(1, MODAL_MAX_ATTEMPTS + 1):
        call = None
        try:
            # A spawned call gives the client an addressable handle.  Unlike a
            # daemon thread around `.remote()`, it can be timed out and
            # cancelled explicitly when a Modal invocation becomes orphaned.
            call = function.spawn(patch_text, mode=mode)
            raw_result = call.get(timeout=MODAL_TIMEOUT_SECONDS)
        except Exception as exc:  # Modal exception classes vary by version.
            errors.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
            if call is not None:
                try:
                    call.cancel(terminate_containers=True)
                except Exception as cancel_exc:
                    errors.append(
                        f"attempt {attempt} cancellation: "
                        f"{type(cancel_exc).__name__}: {cancel_exc}"
                    )
            if attempt == MODAL_MAX_ATTEMPTS:
                raise RuntimeError("Modal call failed; " + "; ".join(errors)) from exc
            time.sleep(MODAL_RETRY_DELAY_SECONDS)
            continue
        if raw_result is None:
            errors.append(f"attempt {attempt}: Modal call returned no result")
            if attempt == MODAL_MAX_ATTEMPTS:
                raise RuntimeError("Modal call failed; " + "; ".join(errors))
            time.sleep(MODAL_RETRY_DELAY_SECONDS)
            continue
        payload = json.loads(raw_result)
        payload["client_attempt"] = attempt
        payload["client_max_attempts"] = MODAL_MAX_ATTEMPTS
        break
    else:  # pragma: no cover - the positive-attempt guard makes this unreachable.
        raise RuntimeError("Modal call exhausted without a result")

    submitted_at = started_at
    finished_at = time.time()
    payload["client_submitted_at"] = submitted_at
    payload["client_finished_at"] = finished_at
    payload["client_elapsed_seconds"] = round(finished_at - submitted_at, 3)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Frontier SWE Dart-to-Haskell on Modal")
    parser.add_argument("candidate", nargs="?", default="candidate.bundle")
    parser.add_argument("--output", "-o", default="results.json")
    parser.add_argument("--mode", choices=("verifier", "smoke"), default="verifier")
    args = parser.parse_args()

    candidate = Path(args.candidate)
    if not candidate.is_file():
        print(f"candidate patch not found: {candidate}", file=sys.stderr)
        return 1

    try:
        result = call_modal(candidate.read_text(), mode=args.mode)
    except (json.JSONDecodeError, RuntimeError, TimeoutError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(format_result(result))
    return 0 if result.get("success") and result.get("score") is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())

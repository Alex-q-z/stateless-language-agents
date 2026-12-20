#!/usr/bin/env python3
"""
CLI wrapper that submits a kernel to the deployed Modal B200 evaluator
and writes results.json in markdown format the agent can parse.

Deploy the evaluator once before running:
    uv run --extra sol-execbench modal deploy benchmarks/sol-execbench/add-rmsnorm/modal_eval.py

Usage:
    python evaluate.py submission.py -o results.json
    python evaluate.py submission.py -o results.json --mode test
"""

import argparse
import json
import sys
import threading

import modal

TEST_CASES = [
    {"batch_size": 6,     "hidden_size": 2048},
    {"batch_size": 1,     "hidden_size": 2048},
    {"batch_size": 34,    "hidden_size": 2048},
    {"batch_size": 79,    "hidden_size": 2048},
    {"batch_size": 16254, "hidden_size": 2048},
    {"batch_size": 12383, "hidden_size": 2048},
    {"batch_size": 64,    "hidden_size": 2048},
]

BASELINE_GEOMEAN_US = 6.31
SOL_GEOMEAN_US      = 1.40

# Per-shape (T_SOL_us, T_baseline_us) anchors from the NVIDIA SOL-ExecBench
# L1/210 leaderboard, keyed by (hidden_size, batch_size). Times converted from
# the published ms figures. Validated: geomean(T_baseline)≈6.31≈SCORE_SCALE,
# geomean(T_SOL)≈1.40.
SOL_ANCHORS = {
    (2048, 6):     (0.4,  3.3),
    (2048, 1):     (0.4,  3.3),
    (2048, 34):    (0.5,  3.2),
    (2048, 79):    (0.5,  3.1),
    (2048, 16254): (26.4, 38.5),
    (2048, 12383): (20.2, 31.9),
    (2048, 64):    (0.5,  3.0),
}


def sol_score(benchmark_details) -> float | None:
    """Mean per-shape SOL score: S = 1 / (1 + (T_k - T_SOL) / (T_b - T_SOL)).

    Returns None unless every one of the anchor shapes has a measured time,
    so a partial/failed benchmark never yields a misleading score.
    """
    scores = []
    for bd in benchmark_details or []:
        key = (bd.get("hidden_size"), bd.get("batch_size"))
        anchor = SOL_ANCHORS.get(key)
        tk = bd.get("mean_us")
        if anchor is None or tk is None:
            continue
        t_sol, t_b = anchor
        scores.append(1.0 / (1.0 + (tk - t_sol) / (t_b - t_sol)))
    if len(scores) != len(SOL_ANCHORS):
        return None
    return sum(scores) / len(scores)


def _case_label(tc: dict) -> str:
    return f"bs={tc['batch_size']} h={tc['hidden_size']}"


def format_results_markdown(res: dict, mode: str = "leaderboard") -> str:
    gpu      = res.get("gpu_name", "NVIDIA B200")
    torch_ver = res.get("torch_version", "unknown")
    plat     = res.get("platform", "modal-b200")

    if res["success"]:
        status_line = "**B200 on Modal ✅ success**"
    else:
        status_line = "**B200 on Modal ❌ failure**"

    lines = [status_line]

    if res["success"]:
        lines.append("> ✅ Testing successful")
        if mode == "leaderboard":
            lines.append("> ✅ Benchmarking successful")
    elif res.get("tests_passed", 0) == res.get("tests_total", 1):
        lines.append("> ✅ Testing successful")
        lines.append("> ❌ Benchmarking failed")
    else:
        lines.append("> ❌ Testing failed")

    lines += [
        "",
        "Running on:",
        f"* GPU: `{gpu}`",
        f"* Runtime: `CUDA`",
        f"* Platform: `{plat}`",
        f"* Torch: `{torch_ver}`",
        "",
    ]

    passed = res.get("tests_passed", 0)
    total  = res.get("tests_total", 0)
    lines.append(f"## {'✅' if passed == total else '❌'} Passed {passed}/{total} tests:")
    lines.append("```")
    for td in res.get("test_details", []):
        icon  = "✅" if td["passed"] else "❌"
        label = _case_label(td)
        lines.append(f"{icon} {label}")
        if td.get("error"):
            lines.append(f"   ERROR: {td['error']}")
    lines.append("```")

    if res.get("error") and not res["success"]:
        lines += ["", "## Error:", "```", res["error"], "```"]

    bm = res.get("benchmark")
    if bm and mode == "leaderboard":
        geomean = bm["geomean_us"]
        score   = bm.get("score", "")
        lines += ["", "## Benchmarks:", "```",
                  f"Geometric mean: ⏱ {geomean} µs", ""]
        # Leaderboard objective: mean per-shape SOL score (higher=better). The swarm
        # minimizes, so expose SOL cost = (1 - score) * 1000 (lower=better, ~0-1000,
        # latency-like magnitude so the existing reeval/tolerance thresholds carry over).
        score_sol = sol_score(res.get("benchmark_details", []))
        if score_sol is not None:
            lines.append(f"SOL score: {score_sol:.4f}")
            lines.append(f"SOL cost: {round((1.0 - score_sol) * 1000.0, 3)}")
            lines.append("")
        if score:
            lines.append(f"Score: {score}")
            lines.append(f"(baseline ≈ {BASELINE_GEOMEAN_US} µs, SOL ≈ {SOL_GEOMEAN_US} µs)")
            lines.append("")
        for bd in res.get("benchmark_details", []):
            label = _case_label(bd)
            lines.append(
                f"  {label}: ⏱ {bd['mean_us']} ± {bd['err_us']} µs"
                f"  (runs={bd.get('runs', '?')})"
            )
        lines.append("```")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Evaluate an add_rmsnorm kernel on Modal B200")
    parser.add_argument("submission", help="Path to submission.py")
    parser.add_argument("-o", "--output", default="results.json")
    parser.add_argument(
        "--mode",
        choices=["test", "leaderboard"],
        default="leaderboard",
        help="'test' for correctness only, 'leaderboard' for correctness + benchmark",
    )
    args = parser.parse_args()

    try:
        with open(args.submission) as f:
            kernel_code = f.read()
    except FileNotFoundError:
        print(f"Error: {args.submission} not found")
        sys.exit(1)

    print(f"Submitting {args.submission} to Modal B200 ({args.mode} mode)...")

    evaluate_kernel = modal.Function.from_name("sla-sol-execbench-add-rmsnorm", "evaluate_kernel")

    MODAL_TIMEOUT  = 600
    result_holder  = [None]
    error_holder   = [None]

    def _call():
        try:
            result_holder[0] = evaluate_kernel.remote(kernel_code, mode=args.mode)
        except Exception as e:
            error_holder[0] = e

    t = threading.Thread(target=_call, daemon=True)
    t.start()
    t.join(timeout=MODAL_TIMEOUT)

    if t.is_alive():
        print(f"Error: Modal call timed out after {MODAL_TIMEOUT}s", file=sys.stderr)
        sys.exit(2)
    if error_holder[0] is not None:
        print(f"Error: Modal call failed: {error_holder[0]}", file=sys.stderr)
        sys.exit(1)

    raw = result_holder[0]
    res = json.loads(raw)
    md  = format_results_markdown(res, mode=args.mode)

    with open(args.output, "w") as f:
        json.dump(md, f)

    print(md)
    sys.exit(0 if res["success"] else 1)


if __name__ == "__main__":
    main()

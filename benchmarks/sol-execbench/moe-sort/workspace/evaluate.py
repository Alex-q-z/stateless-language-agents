#!/usr/bin/env python3
"""
CLI wrapper that submits a kernel to the deployed Modal B200 evaluator
and writes results.json in markdown format the agent can parse.

Deploy the evaluator once before running:
    uv run --extra sol-execbench modal deploy benchmarks/sol-execbench/moe-sort/modal_eval.py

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
    {"batch_size": 8,  "seq_len": 256},
    {"batch_size": 64, "seq_len": 128},
    {"batch_size": 2,  "seq_len": 1024},
    {"batch_size": 32, "seq_len": 128},
    {"batch_size": 4,  "seq_len": 512},
    {"batch_size": 1,  "seq_len": 2048},
    {"batch_size": 4,  "seq_len": 544},
    {"batch_size": 2,  "seq_len": 1056},
    {"batch_size": 2,  "seq_len": 1088},
    {"batch_size": 2,  "seq_len": 2048},
    {"batch_size": 1,  "seq_len": 2080},
    {"batch_size": 1,  "seq_len": 2112},
    {"batch_size": 2,  "seq_len": 1120},
    {"batch_size": 1,  "seq_len": 4096},
    {"batch_size": 4,  "seq_len": 1024},
    {"batch_size": 8,  "seq_len": 288},
]

BASELINE_GEOMEAN_US = 53.18
SOL_GEOMEAN_US      = 0.41

# Per-shape (T_SOL_us, T_baseline_us) anchors from the NVIDIA SOL-ExecBench
# kernel #58 leaderboard, keyed by (batch_size, seq_len). Times converted from
# the published ms figures (sol_ms, baseline_latency_ms). Validated:
# geomean(T_baseline)≈53.18≈SCORE_SCALE, geomean(T_SOL)≈0.41.
SOL_ANCHORS = {
    (8, 256):   (0.409, 49.440),
    (64, 128):  (0.434, 55.296),
    (2, 1024):  (0.409, 49.536),
    (32, 128):  (0.417, 51.344),
    (4, 512):   (0.409, 49.216),
    (1, 2048):  (0.409, 49.264),
    (4, 544):   (0.409, 54.113),
    (2, 1056):  (0.409, 54.016),
    (2, 1088):  (0.409, 54.240),
    (2, 2048):  (0.417, 55.456),
    (1, 2080):  (0.409, 55.984),
    (1, 2112):  (0.409, 53.984),
    (2, 1120):  (0.409, 55.552),
    (1, 4096):  (0.417, 55.632),
    (4, 1024):  (0.417, 55.392),
    (8, 288):   (0.410, 53.425),
}


def sol_score(benchmark_details) -> float | None:
    """Mean per-shape SOL score: S = 1 / (1 + (T_k - T_SOL) / (T_b - T_SOL)).

    Returns None unless every one of the anchor shapes has a measured time,
    so a partial/failed benchmark never yields a misleading score.
    """
    scores = []
    for bd in benchmark_details or []:
        key = (bd.get("batch_size"), bd.get("seq_len"))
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
    return f"bs={tc['batch_size']} sl={tc['seq_len']}"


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
    parser = argparse.ArgumentParser(description="Evaluate a moe_sort kernel on Modal B200")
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

    evaluate_kernel = modal.Function.from_name("sla-sol-execbench-moe-sort", "evaluate_kernel")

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

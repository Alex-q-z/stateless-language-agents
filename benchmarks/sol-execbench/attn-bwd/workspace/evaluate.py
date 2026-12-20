#!/usr/bin/env python3
"""
CLI wrapper that submits a kernel to the deployed Modal B200 evaluator
and writes results.json in markdown format the agent can parse.

Deploy the evaluator once before running:
    uv run --extra sol-execbench modal deploy benchmarks/sol-execbench/attn-bwd/modal_eval.py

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
    {"batch_size": 4,  "seq_len_q": 256,  "seq_len_kv": 256},
    {"batch_size": 8,  "seq_len_q": 373,  "seq_len_kv": 449},
    {"batch_size": 4,  "seq_len_q": 1024, "seq_len_kv": 2048},
    {"batch_size": 64, "seq_len_q": 128,  "seq_len_kv": 128},
    {"batch_size": 2,  "seq_len_q": 256,  "seq_len_kv": 512},
    {"batch_size": 32, "seq_len_q": 691,  "seq_len_kv": 773},
    {"batch_size": 8,  "seq_len_q": 128,  "seq_len_kv": 128},
    {"batch_size": 32, "seq_len_q": 512,  "seq_len_kv": 512},
    {"batch_size": 4,  "seq_len_q": 211,  "seq_len_kv": 293},
    {"batch_size": 8,  "seq_len_q": 256,  "seq_len_kv": 256},
    {"batch_size": 16, "seq_len_q": 128,  "seq_len_kv": 256},
    {"batch_size": 1,  "seq_len_q": 1024, "seq_len_kv": 1024},
    {"batch_size": 16, "seq_len_q": 256,  "seq_len_kv": 512},
    {"batch_size": 32, "seq_len_q": 128,  "seq_len_kv": 128},
    {"batch_size": 1,  "seq_len_q": 512,  "seq_len_kv": 512},
    {"batch_size": 1,  "seq_len_q": 4096, "seq_len_kv": 4096},
]

BASELINE_GEOMEAN_US = 756.0
SOL_GEOMEAN_US      = 82.0

# Per-shape (T_SOL_us, T_baseline_us) anchors from the NVIDIA SOL-ExecBench L1/001
# leaderboard, keyed by (batch_size, seq_len_q, seq_len_kv). Validated:
# geomean(T_baseline)=755.4≈SCORE_SCALE 756, geomean(T_SOL)=81.7≈82.
SOL_ANCHORS = {
    (4,  256,  256):  (20.1,   89.7),
    (8,  373,  449):  (94.2,  840.8),
    (4,  1024, 2048): (540.9, 3208.3),
    (64, 128,  128):  (92.3,  1641.4),
    (2,  256,  512):  (18.7,  211.1),
    (32, 691,  773):  (1142.7, 9273.8),
    (8,  128,  128):  (11.9,  256.4),
    (32, 512,  512):  (578.1, 4250.2),
    (4,  211,  293):  (18.8,  266.7),
    (8,  256,  256):  (39.8,  509.0),
    (16, 128,  256):  (40.9,  485.2),
    (1,  1024, 1024): (69.3,  354.7),
    (16, 256,  512):  (147.0, 1109.1),
    (32, 128,  128):  (46.4,  840.4),
    (1,  512,  512):  (18.5,  133.3),
    (1,  4096, 4096): (1063.8, 4567.9),
}


def sol_score(benchmark_details) -> float | None:
    """Mean per-shape SOL score: S = 1 / (1 + (T_k - T_SOL) / (T_b - T_SOL)).

    Returns None unless every one of the 16 anchor shapes has a measured time,
    so a partial/failed benchmark never yields a misleading score.
    """
    scores = []
    for bd in benchmark_details or []:
        key = (bd.get("batch_size"), bd.get("seq_len_q"), bd.get("seq_len_kv"))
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
    return f"bs={tc['batch_size']} sq={tc['seq_len_q']} skv={tc['seq_len_kv']}"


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
        # minimizes, so expose SOL cost = (1 - score) * 1000 (lower=better, ~0-500,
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
    parser = argparse.ArgumentParser(description="Evaluate an attn_bwd kernel on Modal B200")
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

    evaluate_kernel = modal.Function.from_name("sla-sol-execbench-attn-bwd", "evaluate_kernel")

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

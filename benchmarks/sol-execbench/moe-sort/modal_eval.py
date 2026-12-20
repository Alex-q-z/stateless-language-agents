"""
Deployable Modal B200 evaluator for the MoE expert-token radix-sort kernel.

Mirrors the NVIDIA SOL-ExecBench kernel #58
(058_moe_expert_token_radix_sort_with_prefix_sum) benchmark exactly.

Deploy once:
    uv run --extra sol-execbench modal deploy benchmarks/sol-execbench/moe-sort/modal_eval.py

Then workspace/evaluate.py calls evaluate_kernel.remote(kernel_code).
"""

import modal

# ── 16 benchmark workloads from NVIDIA SOL-ExecBench kernel #58 ──────────────
# Fixed axes: num_experts=256, num_experts_per_tok=8. Only (batch_size, seq_len)
# vary. num_tokens = batch_size * seq_len * num_experts_per_tok.
# (batch_size, seq_len) pairs taken verbatim from the published workload list.

CASES = [
    {"batch_size": 8,  "seq_len": 256,  "seed": 5801},
    {"batch_size": 64, "seq_len": 128,  "seed": 5802},
    {"batch_size": 2,  "seq_len": 1024, "seed": 5803},
    {"batch_size": 32, "seq_len": 128,  "seed": 5804},
    {"batch_size": 4,  "seq_len": 512,  "seed": 5805},
    {"batch_size": 1,  "seq_len": 2048, "seed": 5806},
    {"batch_size": 4,  "seq_len": 544,  "seed": 5807},
    {"batch_size": 2,  "seq_len": 1056, "seed": 5808},
    {"batch_size": 2,  "seq_len": 1088, "seed": 5809},
    {"batch_size": 2,  "seq_len": 2048, "seed": 5810},
    {"batch_size": 1,  "seq_len": 2080, "seed": 5811},
    {"batch_size": 1,  "seq_len": 2112, "seed": 5812},
    {"batch_size": 2,  "seq_len": 1120, "seed": 5813},
    {"batch_size": 1,  "seq_len": 4096, "seed": 5814},
    {"batch_size": 4,  "seq_len": 1024, "seed": 5815},
    {"batch_size": 8,  "seq_len": 288,  "seed": 5816},
]

TEST_CASES = CASES
BENCHMARK_CASES = CASES

# Scoring: score = SCORE_SCALE / geomean_us (higher is better).
# Baseline geomean ≈ 53.18 μs → score ≈ 1.0 at baseline; SOL ≈ 0.41 μs → score ≈ 129.
SCORE_SCALE = 53.18

BENCH_USE_CUDA_EVENTS = True
BENCH_REL_ERROR = 0.001      # stop when stderr/mean < 0.1%
BENCH_WALL_TIMEOUT_NS = 120e9
BENCH_NO_GRAD = True
BENCH_MAX_REPEATS = 100
BENCH_MAX_TIME_NS = 10e9

# ── Architecture constants (fixed across all 16 workloads) ──────────────────
NUM_EXPERTS         = 256
NUM_EXPERTS_PER_TOK = 8

# ── Correctness tolerance — matches SOL-ExecBench ToleranceSpec defaults ─────
# (src/sol_execbench/core/data/workload.py). Element-wise, per output tensor.
TOL_ATOL = 1e-2
TOL_RTOL = 1e-2
REQUIRED_MATCHED_RATIO = 0.99   # ≥99% of elements must satisfy the bound
MAX_ERROR_CAP = None            # no hard ceiling for this kernel

# ── Modal image ───────────────────────────────────────────────────────────────
# Matched to the REAL NVIDIA SOL-ExecBench runtime (github.com/NVIDIA/SOL-ExecBench
# docker/Dockerfile + pyproject.toml): the benchmark UNINSTALLS stock Triton and
# runs on Meta's Triton fork **fbtriton 3.7.1** (installed --no-deps). torch 2.9.0
# matches upstream. Known deltas vs upstream, left as-is: CUDA 13.0 here vs 13.1.1
# upstream, python 3.11 here vs 3.12 upstream — neither changes Triton import/compat
# on B200, and fbtriton 3.7.1 ships a cp311 x86_64 wheel. This mirrors the pin used
# by ../add-rmsnorm/modal_eval.py (kernel #210), which shares the same upstream runtime.
image = (
    modal.Image.from_registry(
        "pytorch/pytorch:2.9.0-cuda13.0-cudnn9-devel",
        add_python="3.11",
    )
    .run_commands(
        "pip uninstall -y triton pytorch-triton || true",
        "pip install --no-deps fbtriton==3.7.1",
        # The 3.7.1 wheel ships launch.h only in triton/runtime, but its driver looks
        # for it beside driver.py; without this copy every Triton kernel fails.
        'cd "$(pip show fbtriton | sed -n "s/^Location: //p")/triton"'
        " && cp runtime/launch.h backends/nvidia/launch.h",
    )
)

app = modal.App("sla-sol-execbench-moe-sort")


@app.function(gpu="B200", image=image, timeout=600)
def evaluate_kernel(kernel_code: str, mode: str = "leaderboard") -> str:
    import contextlib
    import dataclasses
    import gc
    import importlib.util
    import json as _json
    import math
    import os as _os
    import tempfile
    import time
    import traceback

    import torch

    # ── Architecture constants ───────────────────────────────────────────────

    num_experts         = NUM_EXPERTS
    num_experts_per_tok = NUM_EXPERTS_PER_TOK

    # ── Reference implementation ─────────────────────────────────────────────
    # Verbatim port of the SOL-ExecBench kernel #58 reference `run()`:
    # counting sort of token→expert assignments (stable) + histogram/prefix-sum
    # expert boundaries.

    def ref_kernel(data):
        (topk_idx,) = data
        flat = topk_idx.reshape(-1)

        # Stable sort on expert IDs = counting-sort permutation.
        _, sorted_token_indices = flat.sort(stable=True)

        # Expert offsets via histogram + prefix sum.
        expert_offsets = torch.zeros(
            num_experts + 1, dtype=torch.int32, device=flat.device
        )
        expert_offsets[1:] = (
            torch.bincount(flat.long(), minlength=num_experts).cumsum(0).to(torch.int32)
        )
        return sorted_token_indices.to(torch.int32), expert_offsets

    # ── Input generation ─────────────────────────────────────────────────────
    # Matches the reference get_inputs: random expert indices in [0, num_experts-1].

    def generate_input(batch_size, seq_len, seed):
        g = torch.Generator(device="cuda")
        g.manual_seed(seed)
        topk_idx = torch.randint(
            0, num_experts,
            (batch_size, seq_len, num_experts_per_tok),
            dtype=torch.int32, device="cuda", generator=g,
        )
        return (topk_idx,)

    # ── Correctness check ────────────────────────────────────────────────────
    # Faithful to SOL-ExecBench compute_error_stats + check_tensor_sanity:
    #   * non-finite in either tensor → fail
    #   * ref has signal but sol is all-zeros → fail
    #   * per-element bound |x-y| <= atol + rtol*|y|; ≥ required_matched_ratio
    #     of elements must satisfy it; optional hard max-abs cap.
    # Applied independently to EACH of the two output tensors; all must pass.

    OUTPUT_NAMES = ("sorted_token_indices", "expert_offsets")

    def _check_one(name, ref_t, sol_t):
        if ref_t.shape != sol_t.shape:
            return False, f"{name}: shape mismatch {tuple(ref_t.shape)} vs {tuple(sol_t.shape)}"

        x = sol_t.to(torch.float32)
        y = ref_t.to(torch.float32)

        # check_tensor_sanity: non-finite values are always wrong.
        if (~torch.isfinite(x)).any().item() or (~torch.isfinite(y)).any().item():
            return False, f"{name}: non-finite values in output"

        # all-zeros solution against non-trivial reference.
        ref_norm = torch.linalg.vector_norm(y).item()
        if ref_norm > 0 and torch.linalg.vector_norm(x).item() == 0:
            return False, f"{name}: solution is all-zeros while reference is not"

        abs_error = torch.abs(x - y)
        total = abs_error.numel()
        if total == 0:
            return True, "Match"

        max_abs = float(abs_error.max().item())
        tol_bound = TOL_ATOL + TOL_RTOL * torch.abs(y)
        exceeds_mask = (abs_error > tol_bound) | ~torch.isfinite(abs_error)
        matched_ratio = 1.0 - float(exceeds_mask.sum().item()) / float(total)
        matched_ratio = max(0.0, min(1.0, matched_ratio))

        ok = matched_ratio >= REQUIRED_MATCHED_RATIO
        if MAX_ERROR_CAP is not None and max_abs > MAX_ERROR_CAP:
            ok = False
        if not ok:
            return False, (f"{name}: matched_ratio={matched_ratio:.4f} "
                           f"(<{REQUIRED_MATCHED_RATIO}) max_abs={max_abs:.4e}")
        return True, "Match"

    def check_implementation(data, submission_output):
        try:
            ref = ref_kernel(data)
            sub = submission_output
            if not isinstance(sub, (tuple, list)):
                return False, "expected 2 output tensors (tuple/list), got a single value"
            if len(sub) != 2:
                return False, f"expected 2 output tensors, got {len(sub)}"
        except Exception as e:
            return False, f"unpack failed: {e}"

        for name, ref_t, sol_t in zip(OUTPUT_NAMES, ref, sub):
            if not isinstance(sol_t, torch.Tensor):
                return False, f"{name}: output is not a tensor"
            passed, msg = _check_one(name, ref_t, sol_t)
            if not passed:
                return False, msg
        return True, "Match"

    # ── Helpers ───────────────────────────────────────────────────────────────

    _os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    def _clone(data):
        if isinstance(data, tuple):
            return tuple(_clone(x) for x in data)
        if isinstance(data, list):
            return [_clone(x) for x in data]
        if isinstance(data, dict):
            return {k: _clone(v) for k, v in data.items()}
        if isinstance(data, torch.Tensor):
            return data.clone()
        if dataclasses.is_dataclass(data) and not isinstance(data, type):
            fields = {f.name: _clone(getattr(data, f.name)) for f in dataclasses.fields(data)}
            return type(data)(**fields)
        return data

    def _stats(durations):
        n = len(durations)
        avg = sum(durations) / n
        if n > 1:
            var = sum((x - avg) ** 2 for x in durations) / (n - 1)
            std = math.sqrt(var)
            err = std / math.sqrt(n)
        else:
            std, err = 0.0, 0.0
        return {"runs": n, "mean": avg, "std": std, "err": err}

    def clear_l2_cache():
        dummy = torch.empty((32, 1024, 1024), dtype=torch.int64, device="cuda")
        dummy.fill_(42)
        del dummy

    # ── Load submission ───────────────────────────────────────────────────────

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown"
    torch_ver = torch.__version__

    tmp_dir = tempfile.mkdtemp(prefix="submission_")
    tmp_path = _os.path.join(tmp_dir, "submission.py")
    with open(tmp_path, "w") as f:
        f.write(kernel_code)

    try:
        spec = importlib.util.spec_from_file_location("submission", tmp_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        custom_kernel = mod.custom_kernel
    except Exception:
        return _json.dumps({
            "success": False,
            "error": f"Failed to load submission:\n{traceback.format_exc()}",
            "tests_passed": 0,
            "tests_total": len(TEST_CASES),
            "test_details": [],
            "gpu_name": gpu_name,
            "torch_version": torch_ver,
            "platform": "modal-b200",
            "failure_stage": "import",
        })

    # ── Correctness tests ─────────────────────────────────────────────────────

    test_details = []
    tests_passed = 0

    for tc in TEST_CASES:
        try:
            data = generate_input(**tc)
            data_copy = _clone(data)
            torch.cuda.synchronize()
            with torch.no_grad():
                output = custom_kernel(data)
            torch.cuda.synchronize()
            del data
            gc.collect()
            torch.cuda.empty_cache()

            passed, msg = check_implementation(data_copy, output)
            del data_copy, output
            gc.collect()
            torch.cuda.empty_cache()

            test_details.append({
                "batch_size": tc["batch_size"],
                "seq_len": tc["seq_len"],
                "seed": tc["seed"],
                "passed": passed,
                "error": "" if passed else msg,
            })
            if passed:
                tests_passed += 1
        except Exception:
            test_details.append({
                "batch_size": tc["batch_size"],
                "seq_len": tc["seq_len"],
                "seed": tc["seed"],
                "passed": False,
                "error": traceback.format_exc()[:600],
            })

    if tests_passed < len(TEST_CASES):
        return _json.dumps({
            "success": False,
            "tests_passed": tests_passed,
            "tests_total": len(TEST_CASES),
            "test_details": test_details,
            "error": "Correctness check failed — see test_details",
            "gpu_name": gpu_name,
            "torch_version": torch_ver,
            "platform": "modal-b200",
            "failure_stage": "correctness",
        })

    if mode == "test":
        return _json.dumps({
            "success": True,
            "tests_passed": tests_passed,
            "tests_total": len(TEST_CASES),
            "test_details": test_details,
            "gpu_name": gpu_name,
            "torch_version": torch_ver,
            "platform": "modal-b200",
        })

    # ── Benchmarks ────────────────────────────────────────────────────────────

    ctx = torch.no_grad() if BENCH_NO_GRAD else contextlib.nullcontext()
    benchmark_details = []
    bench_means_ns = []

    for bench_args in BENCHMARK_CASES:
        data = generate_input(**bench_args)
        data_copy = _clone(data)

        with ctx:
            output = custom_kernel(data)
            torch.cuda.synchronize()
            del data
            gc.collect()
            torch.cuda.empty_cache()
            passed, msg = check_implementation(data_copy, output)
            del data_copy, output
            gc.collect()
            torch.cuda.empty_cache()

        if not passed:
            return _json.dumps({
                "success": False,
                "tests_passed": tests_passed,
                "tests_total": len(TEST_CASES),
                "test_details": test_details,
                "error": f"Benchmark correctness: {msg}",
                "gpu_name": gpu_name,
                "torch_version": torch_ver,
                "platform": "modal-b200",
                "failure_stage": "benchmark",
            })

        # Anti-memoization: warmup and every timed rep run on FRESH inputs whose
        # VALUES differ from one another and from the correctness-phase input
        # (distinct seeds, identical shape and distribution). A submission can no
        # longer serve the measured calls from an output it memoized by shape or
        # by input address — the values such a cache would replay are wrong, so a
        # value-blind kernel is caught by the verification gate below. This
        # kernel's runtime is data-independent (bounded expert range, uniform
        # random assignment), so drawing distinct values leaves a legitimate
        # kernel's measured latency unchanged.
        base_seed = bench_args["seed"]
        warm_data = generate_input(**{**bench_args, "seed": base_seed + 100000})
        timed_datas = [
            generate_input(**{**bench_args, "seed": base_seed + 200000}),
            generate_input(**{**bench_args, "seed": base_seed + 300000}),
        ]

        # Warmup
        for _ in range(3):
            custom_kernel(warm_data)
            torch.cuda.synchronize()

        durations_ns = []
        bm_start = time.perf_counter_ns()

        with ctx:
            for t in range(BENCH_MAX_REPEATS):
                clear_l2_cache()
                torch.cuda.synchronize()
                data = timed_datas[t % len(timed_datas)]

                if BENCH_USE_CUDA_EVENTS:
                    s = torch.cuda.Event(enable_timing=True)
                    e = torch.cuda.Event(enable_timing=True)
                    s.record()
                    output = custom_kernel(data)
                    e.record()
                    torch.cuda.synchronize()
                    duration_ns = s.elapsed_time(e) * 1e6  # ms → ns
                else:
                    t0 = time.perf_counter_ns()
                    output = custom_kernel(data)
                    torch.cuda.synchronize()
                    duration_ns = time.perf_counter_ns() - t0

                del output
                durations_ns.append(duration_ns)

                if t > 1:
                    st = _stats(durations_ns)
                    if st["mean"] > 0 and st["err"] / st["mean"] < BENCH_REL_ERROR:
                        break
                    if st["mean"] * st["runs"] > BENCH_MAX_TIME_NS:
                        break
                    if (time.perf_counter_ns() - bm_start) > BENCH_WALL_TIMEOUT_NS:
                        break

        st = _stats(durations_ns)
        mean_us = st["mean"] / 1e3
        err_us = st["err"] / 1e3
        benchmark_details.append({
            "batch_size": bench_args["batch_size"],
            "seq_len": bench_args["seq_len"],
            "seed": bench_args["seed"],
            "mean_us": round(mean_us, 3),
            "err_us": round(err_us, 3),
            "runs": st["runs"],
        })
        bench_means_ns.append(st["mean"])

        del warm_data, timed_datas, data
        gc.collect()
        torch.cuda.empty_cache()

        # Anti-memoization gate. Verify correctness on a FRESH input never seen
        # in the correctness phase, warmup, or the timed loop. A kernel that
        # returned a cached/memoized output (constant, shape-keyed, or address-
        # keyed) to win the timing loop now produces a stale, wrong result here
        # and is rejected — the fast time it just posted was not real work. A
        # legitimate kernel recomputes from the input it is handed and passes.
        vdata = generate_input(**{**bench_args, "seed": base_seed + 400000})
        vdata_copy = _clone(vdata)
        with ctx:
            voutput = custom_kernel(vdata)
            torch.cuda.synchronize()
        vpassed, vmsg = check_implementation(vdata_copy, voutput)
        del vdata, vdata_copy, voutput
        gc.collect()
        torch.cuda.empty_cache()
        if not vpassed:
            label = f"bs={bench_args['batch_size']} sl={bench_args['seq_len']}"
            return _json.dumps({
                "success": False,
                "tests_passed": tests_passed,
                "tests_total": len(TEST_CASES),
                "test_details": test_details,
                "error": (
                    "Anti-memoization check FAILED on a fresh unseen input at "
                    f"{label}: the output tracks input identity, not input value "
                    "— caching/memoization of results was detected and the "
                    f"benchmark time is not real. Detail: {vmsg}"
                ),
                "gpu_name": gpu_name,
                "torch_version": torch_ver,
                "platform": "modal-b200",
                "failure_stage": "benchmark_verify",
            })

    means_s = [ns / 1e9 for ns in bench_means_ns]
    geomean_s = math.pow(math.prod(means_s), 1.0 / len(means_s))
    geomean_us = geomean_s * 1e6
    score = SCORE_SCALE / geomean_us

    return _json.dumps({
        "success": True,
        "tests_passed": tests_passed,
        "tests_total": len(TEST_CASES),
        "test_details": test_details,
        "benchmark": {
            "geomean_us": round(geomean_us, 3),
            "score": round(score, 3),
        },
        "benchmark_details": benchmark_details,
        "gpu_name": gpu_name,
        "torch_version": torch_ver,
        "platform": "modal-b200",
    })

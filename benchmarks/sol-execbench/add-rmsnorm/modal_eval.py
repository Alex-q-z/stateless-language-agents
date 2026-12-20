"""
Deployable Modal B200 evaluator for the fused Add + RMSNorm kernel task.

Mirrors the NVIDIA SOL-ExecBench kernel #210 (add_rmsnorm) benchmark exactly.

Deploy once:
    uv run --extra sol-execbench modal deploy benchmarks/sol-execbench/add-rmsnorm/modal_eval.py

Then workspace/evaluate.py calls evaluate_kernel.remote(kernel_code).
"""

import modal

# ── 7 benchmark workloads from NVIDIA SOL-ExecBench kernel #210 ──────────────
# All cases: hidden_size=2048, epsilon=1e-6. Only batch_size varies.

CASES = [
    {"batch_size": 6,     "hidden_size": 2048, "seed": 2101},
    {"batch_size": 1,     "hidden_size": 2048, "seed": 2102},
    {"batch_size": 34,    "hidden_size": 2048, "seed": 2103},
    {"batch_size": 79,    "hidden_size": 2048, "seed": 2104},
    {"batch_size": 16254, "hidden_size": 2048, "seed": 2105},
    {"batch_size": 12383, "hidden_size": 2048, "seed": 2106},
    {"batch_size": 64,    "hidden_size": 2048, "seed": 2107},
]

TEST_CASES = CASES
BENCHMARK_CASES = CASES

# Scoring: score = SCORE_SCALE / geomean_us (higher is better).
# Baseline geomean ≈ 6.31 μs → score ≈ 1.0 at baseline; SOL ≈ 1.40 μs → score ≈ 4.5.
SCORE_SCALE = 6.31

BENCH_USE_CUDA_EVENTS = True
BENCH_REL_ERROR = 0.001      # stop when stderr/mean < 0.1%
BENCH_WALL_TIMEOUT_NS = 120e9
BENCH_NO_GRAD = True
BENCH_MAX_REPEATS = 100
BENCH_MAX_TIME_NS = 10e9

HIDDEN_SIZE = 2048
EPS = 1e-6

# ── Modal image ───────────────────────────────────────────────────────────────
# Matched to the REAL NVIDIA SOL-ExecBench runtime for kernel #210 (verified vs
# github.com/NVIDIA/SOL-ExecBench docker/Dockerfile + pyproject.toml): the
# benchmark UNINSTALLS stock Triton and runs on Meta's Triton fork
# **fbtriton 3.7.1** (installed --no-deps). torch 2.9.0 matches upstream.
# Remaining known deltas vs upstream, left as-is for now: CUDA 13.0 here vs
# 13.1.1 upstream, python 3.11 here vs 3.12 upstream — neither changes Triton
# import/compat on B200, and fbtriton 3.7.1 ships a cp311 x86_64 wheel.
# NOTE: this fbtriton pin is scoped to add_rmsnorm ONLY. attn_bwd (kernel #1)
# intentionally stays on stock triton 3.5.0 (see ../attn-bwd/modal_eval.py).
image = (
    modal.Image.from_registry(
        "pytorch/pytorch:2.9.0-cuda13.0-cudnn9-devel",
        add_python="3.11",
    )
    # Drop the base image's stock Triton, then install the benchmark's fbtriton
    # fork (it provides the `triton` import name). --no-deps mirrors upstream and
    # avoids disturbing the torch 2.9.0 stack.
    .run_commands(
        "pip uninstall -y triton pytorch-triton || true",
        "pip install --no-deps fbtriton==3.7.1",
        # The 3.7.1 wheel ships launch.h only in triton/runtime, but its driver looks
        # for it beside driver.py; without this copy every Triton kernel fails.
        'cd "$(pip show fbtriton | sed -n "s/^Location: //p")/triton"'
        " && cp runtime/launch.h backends/nvidia/launch.h",
    )
)

app = modal.App("sla-sol-execbench-add-rmsnorm")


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

    hidden_size = HIDDEN_SIZE
    eps         = EPS

    # ── Reference implementation ─────────────────────────────────────────────

    def ref_kernel(data):
        hidden_states, residual, weight = data
        _, h = hidden_states.shape
        assert h == hidden_size

        x = hidden_states.to(torch.float32) + residual.to(torch.float32)
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        y = (x * inv_rms) * weight.to(torch.float32)
        return y.to(hidden_states.dtype)

    # ── Input generation ─────────────────────────────────────────────────────

    def generate_input(batch_size, hidden_size, seed):
        g = torch.Generator(device="cuda")
        g.manual_seed(seed)

        hidden_states = torch.randn(
            batch_size, hidden_size,
            dtype=torch.bfloat16, device="cuda", generator=g,
        )
        residual = torch.randn(
            batch_size, hidden_size,
            dtype=torch.bfloat16, device="cuda", generator=g,
        )
        weight = torch.randn(
            hidden_size,
            dtype=torch.bfloat16, device="cuda", generator=g,
        )
        return (hidden_states, residual, weight)

    # ── Correctness check ────────────────────────────────────────────────────

    def check_implementation(data, submission_output, rtol=1e-2, atol=1e-2):
        try:
            ref = ref_kernel(data)
            sub = submission_output
            if isinstance(sub, (tuple, list)):
                if len(sub) != 1:
                    return False, f"expected 1 output tensor, got {len(sub)}"
                sub = sub[0]
        except Exception as e:
            return False, f"unpack failed: {e}"

        if ref.shape != sub.shape:
            return False, f"output shape mismatch: {ref.shape} vs {sub.shape}"

        ok = torch.allclose(ref.float(), sub.float(), rtol=rtol, atol=atol)
        if not ok:
            d = torch.abs(ref.float() - sub.float())
            return False, (f"output mismatch: "
                           f"max={d.max().item():.4e} mean={d.mean().item():.4e}")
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
                "hidden_size": tc["hidden_size"],
                "seed": tc["seed"],
                "passed": passed,
                "error": "" if passed else msg,
            })
            if passed:
                tests_passed += 1
        except Exception:
            test_details.append({
                "batch_size": tc["batch_size"],
                "hidden_size": tc["hidden_size"],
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
        # kernel's runtime is data-independent, so drawing distinct values leaves
        # a legitimate kernel's measured latency unchanged.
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
            "hidden_size": bench_args["hidden_size"],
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
            label = f"bs={bench_args['batch_size']} h={bench_args['hidden_size']}"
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

# MoE Expert-Token Radix Sort

SLA optimizing **NVIDIA SOL-ExecBench kernel #58** — MoE expert-token radix sort with prefix sum (model
Ling-mini-2.0).

## Task

`custom_kernel(data)` receives `data = (topk_idx,)` and returns a **2-tuple**
`(sorted_token_indices, expert_offsets)`:

```
flat = topk_idx.reshape(-1)                        # [num_tokens], values in [0,255]
_, sorted_token_indices = flat.sort(stable=True)   # counting-sort permutation
expert_offsets[0]  = 0
expert_offsets[1:] = cumsum(bincount(flat, minlength=256))   # [257]
# expert_offsets[i]:expert_offsets[i+1] is expert i's token range.
return sorted_token_indices.to(int32), expert_offsets
```

| Argument | Shape | Dtype |
|---|---|---|
| `topk_idx` | `[batch_size, seq_len, num_experts_per_tok]` | int32 |
| return `sorted_token_indices` | `[num_tokens]` | int32 |
| return `expert_offsets` | `[num_experts + 1]` | int32 |

Fixed axes: `num_experts=256`, `num_experts_per_tok=8`. Derived:
`num_tokens = batch_size · seq_len · 8`; `expert_offsets` has length `257`. Expert IDs in
`topk_idx` are uniform random in `[0, 255]`.

**Correctness contract:** the sort is **stable** — within an expert's block the token
indices appear in increasing original order (a single-pass counting sort with a running
per-expert offset reproduces this; an unstable sort fails). Tolerance `rtol=1e-2,
atol=1e-2` with a **99% element match ratio**, applied independently to **both** output
tensors — treat it as exact-integer output. This mirrors SOL-ExecBench's
`compute_error_stats` + `ToleranceSpec` defaults.

**Benchmark cases (16 total) — from NVIDIA SOL-ExecBench kernel #58:**

| # | batch_size | seq_len | num_tokens | Baseline (ms) | SOL (ms) |
|---|---|---|---|---|---|
| 1 | 8 | 256 | 16384 | 0.04944 | 0.000409 |
| 2 | 64 | 128 | 65536 | 0.05530 | 0.000434 |
| 3 | 2 | 1024 | 16384 | 0.04954 | 0.000409 |
| 4 | 32 | 128 | 32768 | 0.05134 | 0.000417 |
| 5 | 4 | 512 | 16384 | 0.04922 | 0.000409 |
| 6 | 1 | 2048 | 16384 | 0.04926 | 0.000409 |
| 7 | 4 | 544 | 17408 | 0.05411 | 0.000409 |
| 8 | 2 | 1056 | 16896 | 0.05402 | 0.000409 |
| 9 | 2 | 1088 | 17408 | 0.05424 | 0.000409 |
| 10 | 2 | 2048 | 32768 | 0.05546 | 0.000417 |
| 11 | 1 | 2080 | 16640 | 0.05598 | 0.000409 |
| 12 | 1 | 2112 | 16896 | 0.05398 | 0.000409 |
| 13 | 2 | 1120 | 17920 | 0.05555 | 0.000409 |
| 14 | 1 | 4096 | 32768 | 0.05563 | 0.000417 |
| 15 | 4 | 1024 | 32768 | 0.05539 | 0.000417 |
| 16 | 8 | 288 | 18432 | 0.05343 | 0.000410 |

Geomean baseline ≈ 53.18 µs, SOL ≈ 0.41 µs — a >100× gap: the naive `torch.sort`
comparison sort is the baseline, and the win is a genuine counting-sort + prefix-sum
kernel. The leaderboard objective is the mean per-shape SOL score; SLA minimizes
`SOL cost = (1 − mean_S)·1000`.

## Environment fidelity

The Modal image (`modal_eval.py`) matches the real NVIDIA SOL-ExecBench runtime
(`github.com/NVIDIA/SOL-ExecBench` `docker/Dockerfile` + `pyproject.toml`): **torch 2.9.0**
and Meta's Triton fork **fbtriton 3.7.1** (installed `--no-deps` after uninstalling stock
Triton). Known, deliberate deltas
vs. upstream, left as-is: CUDA 13.0 here vs. 13.1.1 upstream, python 3.11 here vs. 3.12
upstream — neither changes Triton import/compat on B200.

## Files

```
task.toml            — run settings, evaluator command, SOL-cost metric
prompts/advisor.md   — advisor prompt (problem, workloads, search policy)
prompts/worker.md    — worker prompt (implement the assigned proposal)
workspace/submission.py — pure-PyTorch starting kernel (`custom_kernel(data)`)
workspace/evaluate.py   — submits a kernel to the deployed evaluator; per-shape SOL anchors; prints `SOL cost: X`
modal_eval.py        — deployable Modal B200 evaluator
```

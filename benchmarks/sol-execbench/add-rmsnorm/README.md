# Fused Add + RMSNorm

SLA optimizing **NVIDIA SOL-ExecBench kernel #210** — fused residual-add followed by RMSNorm for
Qwen3-30B-A3B.

## Task

`custom_kernel(data)` receives `data = (hidden_states, residual, weight)` and returns a
single tensor `output`:

```
x       = hidden_states.float() + residual.float()          # [B, 2048]
inv_rms = rsqrt(mean(x**2, dim=-1, keepdim=True) + 1e-6)     # [B, 1]
output  = (x * inv_rms) * weight.float()                     # [B, 2048]
return output.to(bfloat16)
```

| Argument | Shape | Dtype |
|---|---|---|
| `hidden_states` | `[batch_size, 2048]` | bfloat16 |
| `residual` | `[batch_size, 2048]` | bfloat16 |
| `weight` | `[2048]` | bfloat16 |
| return `output` | `[batch_size, 2048]` | bfloat16 |

Fixed: `hidden_size=2048`, `eps=1e-6`. Correctness tolerance `rtol=1e-2, atol=1e-2`.

**Benchmark cases (7 total) — from NVIDIA SOL-ExecBench:**

| # | hidden_size | batch_size | Baseline (ms) | SOL (ms) |
|---|---|---|---|---|
| 1 | 2048 | 6 | 0.0033 | 0.0004 |
| 2 | 2048 | 1 | 0.0033 | 0.0004 |
| 3 | 2048 | 34 | 0.0032 | 0.0005 |
| 4 | 2048 | 79 | 0.0031 | 0.0005 |
| 5 | 2048 | 16254 | 0.0385 | 0.0264 |
| 6 | 2048 | 12383 | 0.0319 | 0.0202 |
| 7 | 2048 | 64 | 0.0030 | 0.0005 |

Batch sizes span three orders of magnitude (1 → 16254). Geomean baseline ≈ 6.31 µs,
SOL ≈ 1.40 µs. The leaderboard objective is the mean per-shape SOL score; SLA
minimizes `SOL cost = (1 − mean_S)·1000`.

## Files

```
task.toml            — run settings, evaluator command, SOL-cost metric
prompts/advisor.md   — advisor prompt (problem, workloads, search policy)
prompts/worker.md    — worker prompt (implement the assigned proposal)
workspace/submission.py — pure-PyTorch starting kernel (`custom_kernel(data)`)
workspace/evaluate.py   — submits a kernel to the deployed evaluator; per-shape SOL anchors; prints `SOL cost: X`
modal_eval.py        — deployable Modal B200 evaluator
```

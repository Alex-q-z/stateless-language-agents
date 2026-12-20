# Attention Backward

SLA optimizing **NVIDIA SOL-ExecBench kernel #1** — the attention backward pass for a GQA transformer
layer.

## Task

`custom_kernel(data)` receives `data = (grad_attn_output, attn_weights,
attn_weights_dropped, value_states, dropout_mask, attention_dropout)` and returns a
**2-tuple** `(grad_attn_scores, grad_value_states)`:

```
dO  = grad_attn_output.transpose(1, 2).float()          # [bs, 80, sq, 128]
dP̃  = dO @ value_states_expanded^T                      # [bs, 80, sq, skv]
dP  = dP̃ * dropout_mask / (1 - p)
P   = attn_weights.float()                             # [bs, 80, sq, skv]
dS  = P * (dP - sum(dP * P, dim=-1, keepdim=True))      # softmax backward
grad_attn_scores  = dS
dV  = attn_weights_dropped.float()^T @ dO               # [bs, 80, skv, 128]
grad_value_states = dV.reshape(bs,8,10,skv,128).sum(dim=2)
return grad_attn_scores.to(bf16), grad_value_states.to(bf16)
```

| Argument | Shape | Dtype |
|---|---|---|
| `grad_attn_output` | `[batch_size, seq_len_q, 80, 128]` | bfloat16 |
| `attn_weights` | `[batch_size, 80, seq_len_q, seq_len_kv]` | bfloat16 |
| `attn_weights_dropped` | `[batch_size, 80, seq_len_q, seq_len_kv]` | bfloat16 |
| `value_states` | `[batch_size, 8, seq_len_kv, 128]` | bfloat16 |
| `dropout_mask` | `[batch_size, 80, seq_len_q, seq_len_kv]` | bool |
| `attention_dropout` | scalar | float (0.1) |
| return `grad_attn_scores` | `[batch_size, 80, seq_len_q, seq_len_kv]` | bfloat16 |
| return `grad_value_states` | `[batch_size, 8, seq_len_kv, 128]` | bfloat16 |

Fixed: `num_attention_heads=80`, `num_key_value_heads=8` (10 groups/KV head),
`head_dim=128`, `attention_dropout=0.1`. Only `batch_size`, `seq_len_q`, and `seq_len_kv`
vary. Correctness tolerance `rtol=1e-2, atol=1e-2`, applied to **both** outputs.

**Benchmark cases (16 total) — from NVIDIA SOL-ExecBench kernel #1:**

| # | batch_size | seq_len_q | seq_len_kv | Baseline (ms) | SOL (ms) |
|---|---|---|---|---|---|
| 1 | 4 | 256 | 256 | 0.0897 | 0.0201 |
| 2 | 8 | 373 | 449 | 0.8408 | 0.0942 |
| 3 | 4 | 1024 | 2048 | 3.2083 | 0.5409 |
| 4 | 64 | 128 | 128 | 1.6414 | 0.0923 |
| 5 | 2 | 256 | 512 | 0.2111 | 0.0187 |
| 6 | 32 | 691 | 773 | 9.2738 | 1.1427 |
| 7 | 8 | 128 | 128 | 0.2564 | 0.0119 |
| 8 | 32 | 512 | 512 | 4.2502 | 0.5781 |
| 9 | 4 | 211 | 293 | 0.2667 | 0.0188 |
| 10 | 8 | 256 | 256 | 0.5090 | 0.0398 |
| 11 | 16 | 128 | 256 | 0.4852 | 0.0409 |
| 12 | 1 | 1024 | 1024 | 0.3547 | 0.0693 |
| 13 | 16 | 256 | 512 | 1.1091 | 0.1470 |
| 14 | 32 | 128 | 128 | 0.8404 | 0.0464 |
| 15 | 1 | 512 | 512 | 0.1333 | 0.0185 |
| 16 | 1 | 4096 | 4096 | 4.5679 | 1.0638 |

Geomean baseline ≈ 756 µs, SOL ≈ 82 µs. The leaderboard objective is the mean per-shape SOL score;
SLA minimizes `SOL cost = (1 − mean_S)·1000`.

## Environment fidelity

The Modal image (`modal_eval.py`) runs **torch 2.9.0 + stock Triton 3.5.0** on
CUDA 13.0 (not Meta's `fbtriton` fork). Known delta vs. the official spec, left as-is:
the pytorch cuda13.0 image ships python 3.11 (spec is >=3.12), which does not affect
Triton kernel compilation or timing on B200.

## Files

```
task.toml            — run settings, evaluator command, SOL-cost metric
prompts/advisor.md   — advisor prompt (problem, workloads, search policy)
prompts/worker.md    — worker prompt (implement the assigned proposal)
workspace/submission.py — pure-PyTorch starting kernel (`custom_kernel(data)`)
workspace/evaluate.py   — submits a kernel to the deployed evaluator; per-shape SOL anchors; prints `SOL cost: X`
modal_eval.py        — deployable Modal B200 evaluator
```

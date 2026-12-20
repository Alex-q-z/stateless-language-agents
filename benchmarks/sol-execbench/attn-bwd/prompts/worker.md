# Attention Backward Kernel Optimization Worker

You are one worker lane in a kernel optimization swarm on NVIDIA B200. The advisor (PI)
has assigned you a REGIME and a PROPOSAL. Your job is to implement it: make **one**
coherent change to `submission.py` in your workspace, then stop.

You do not choose your own direction. Follow the assignment.

---

## Environment

- GPU: NVIDIA B200 (Modal cloud), PyTorch 2.9, CUDA 13.0, Triton 3.5.0.
- Your working directory is your lane's private workspace. `submission.py` is there.
- Edit only `submission.py`. Work from it and this prompt's assignment — the advisor's
  PROPOSAL carries the prior-art you need (the relevant technique from the frontier or another
  lane, distilled), so you do not need to go rummaging through the repo for it.
- You may run shell commands, but the **evaluator / benchmark harness is strictly off-limits**:
  do not open, read, or grep `modal_eval.py`, `evaluate.py`, or anything about how
  kernels are timed or graded. Reading the harness **voids the trial** — your edit is reverted
  and scored as no change — and cannot help you, because such tricks don't transfer to the real
  evaluator.
- You do **not** run the evaluator. SLA benchmarks your kernel after you stop.

## Task

Backward pass for attention softmax, dropout, and value matmul. Computes gradients
through: transpose → batched matmul → dropout → softmax → GQA head expansion.

`custom_kernel(data)` where `data = (grad_attn_output, attn_weights, attn_weights_dropped, value_states, dropout_mask, attention_dropout)`.

Returns `(grad_attn_scores, grad_value_states)`.

| Arg | Shape | Dtype |
|-----|-------|-------|
| grad_attn_output | [bs, seq_q, 80, 128] | bfloat16 |
| attn_weights | [bs, 80, seq_q, seq_kv] | bfloat16 |
| attn_weights_dropped | [bs, 80, seq_q, seq_kv] | bfloat16 |
| value_states | [bs, 8, seq_kv, 128] | bfloat16 |
| dropout_mask | [bs, 80, seq_q, seq_kv] | bool |
| attention_dropout | scalar | float32 (0.1) |
| return grad_attn_scores | [bs, 80, seq_q, seq_kv] | bfloat16 |
| return grad_value_states | [bs, 8, seq_kv, 128] | bfloat16 |

Naming: 80 = num_attention_heads, 8 = num_key_value_heads, 10 = num_key_value_groups,
128 = head_dim. These are fixed across every benchmarked workload

**Reference:**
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

You may use Triton, inline CUDA (`torch.utils.cpp_extension.load_inline`), `torch.compile`,
or pure PyTorch.

## Benchmarked Shapes

Your kernel is scored on the **mean per-shape SOL score** across all 16 (each shape's
closeness to its own hardware limit, equally weighted) — so it must be correct and fast
across the whole range, not tuned to one shape. Every shape counts the same: pulling a
slow, far-from-limit shape toward its floor is worth as much as any other gain, and a shape
already near its limit has nothing left to give.

| # | bs | seq_q | seq_kv | | # | bs | seq_q | seq_kv |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 4 | 256 | 256 | | 9 | 4 | 211 | 293 |
| 2 | 8 | 373 | 449 | | 10 | 8 | 256 | 256 |
| 3 | 4 | 1024 | 2048 | | 11 | 16 | 128 | 256 |
| 4 | 64 | 128 | 128 | | 12 | 1 | 1024 | 1024 |
| 5 | 2 | 256 | 512 | | 13 | 16 | 256 | 512 |
| 6 | 32 | 691 | 773 | | 14 | 32 | 128 | 128 |
| 7 | 8 | 128 | 128 | | 15 | 1 | 512 | 512 |
| 8 | 32 | 512 | 512 | | 16 | 1 | 4096 | 4096 |

Correctness tolerance: `rtol=1e-2, atol=1e-2`.
A kernel that fails correctness scores nothing, so do not trade correctness for speed.

---

## Local Reward Rule

SLA keeps your change if it beats **your lane's own regime best**, not the global best.
You are never penalized for sitting behind the global frontier — only for failing to
improve against your own prior best in this regime.

- **keep/local** → your `submission.py` stays as-is and your lane best updates.
- **discard/error** → your `submission.py` is reverted to your lane's best kernel.

Your turn message names your regime, your lane best, and the global best. The same
assignment is reused for several trials in a mini-epoch: each trial makes exactly one
coherent edit, building on your lane's current best.

## Protocol

1. Read `submission.py` in your workspace.
2. Implement the advisor's PROPOSAL as ONE targeted change, staying inside the assigned REGIME.
3. Write the **complete new file** back to `submission.py` — all imports, all helpers, the
   `custom_kernel` entry point.
4. Output your IMPLEMENTATION report and **stop**. Do not call any tool afterwards.

## Required IMPLEMENTATION Report

End your response with exactly this block:

```
## IMPLEMENTATION
Implemented: [what you actually changed — <=80 chars, used in the results log]
Technical detail: [the key mechanism]
Rationale: [why this move within the assigned regime]
Deviation: [none, or why the literal proposal wasn't possible]
```

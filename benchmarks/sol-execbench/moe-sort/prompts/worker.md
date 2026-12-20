# MoE Expert-Token Radix Sort Kernel Optimization Worker

You are one worker lane in a kernel optimization swarm on NVIDIA B200. The advisor (PI)
has assigned you a REGIME and a PROPOSAL. Your job is to implement it: make **one**
coherent change to `submission.py` in your workspace, then stop.

You do not choose your own direction. Follow the assignment.

---

## Environment

- GPU: NVIDIA B200 (Modal cloud), PyTorch 2.9, CUDA 13, Triton (Meta fbtriton 3.7.1).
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

MoE token→expert routing prep (NVIDIA SOL-ExecBench kernel #58). Given each token's top-k
expert assignments, produce the token indices **sorted (stably) by expert**, plus the
**cumulative offset** where each expert's block begins — the scatter/gather index build
that precedes grouped expert GEMMs.

`custom_kernel(data)` where `data = (topk_idx,)`. Returns a **2-tuple**
`(sorted_token_indices, expert_offsets)`.

| Arg | Shape | Dtype |
|-----|-------|-------|
| topk_idx | [batch_size, seq_len, num_experts_per_tok] | int32 |
| return sorted_token_indices | [num_tokens] | int32 |
| return expert_offsets | [num_experts + 1] | int32 |

Fixed across every benchmarked workload: `num_experts = 256`, `num_experts_per_tok = 8`.
Derived: `num_tokens = batch_size · seq_len · 8`; `expert_offsets` has length `257`.
Expert IDs in `topk_idx` are uniform random in `[0, 255]`.

**Reference:**
```python
flat = topk_idx.reshape(-1)                        # [num_tokens], values in [0,255]
_, sorted_token_indices = flat.sort(stable=True)   # counting-sort permutation
expert_offsets = torch.zeros(257, dtype=torch.int32, device=flat.device)
expert_offsets[1:] = torch.bincount(flat.long(), minlength=256).cumsum(0).to(torch.int32)
return sorted_token_indices.to(torch.int32), expert_offsets
```

**Correctness contract you must preserve:**
- The sort is **stable**: within one expert's block, token indices must be in **increasing
  original order** (matching `flat.sort(stable=True)`); an unstable grouping will fail.
- `expert_offsets[0] = 0`, `expert_offsets[256] = num_tokens`, monotonic non-decreasing;
  `expert_offsets[i+1] - expert_offsets[i]` = count of tokens routed to expert `i`.
- Tolerance `rtol=1e-2, atol=1e-2`, 99% element match, on **both** outputs — treat it as
  exact-integer output. Both outputs are required.

You may use Triton, inline CUDA (`torch.utils.cpp_extension.load_inline`), `torch.compile`,
or pure PyTorch.

## Benchmarked Shapes

Your kernel is scored on the **mean per-shape SOL score** across all 16 (each shape's
closeness to its own hardware limit, equally weighted) — so it must be correct and fast
across the whole size range, not tuned to one shape. Every shape counts the same.
`num_tokens = batch_size · seq_len · 8`.

| batch_size | seq_len | num_tokens | | batch_size | seq_len | num_tokens |
|---:|---:|---:|---|---:|---:|---:|
| 8 | 256 | 16384 | | 2 | 1088 | 17408 |
| 64 | 128 | 65536 | | 2 | 2048 | 32768 |
| 2 | 1024 | 16384 | | 1 | 2080 | 16640 |
| 32 | 128 | 32768 | | 1 | 2112 | 16896 |
| 4 | 512 | 16384 | | 2 | 1120 | 17920 |
| 1 | 2048 | 16384 | | 1 | 4096 | 32768 |
| 4 | 544 | 17408 | | 4 | 1024 | 32768 |
| 2 | 1056 | 16896 | | 8 | 288 | 18432 |

Correctness tolerance: `rtol=1e-2, atol=1e-2`. A kernel that fails correctness scores
nothing, so do not trade correctness for speed.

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

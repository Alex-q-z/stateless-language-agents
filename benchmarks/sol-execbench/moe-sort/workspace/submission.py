"""
Reference MoE expert-token radix sort — pure PyTorch baseline.

NVIDIA SOL-ExecBench kernel #58 (058_moe_expert_token_radix_sort_with_prefix_sum),
model Ling-mini-2.0. MoE token sorting and bucketing: an O(N) counting sort over
bounded expert indices (0..255), a prefix sum for cumulative expert offsets, and
the token indices sorted (stably) by expert assignment.

custom_kernel(data) receives:
    data = (topk_idx,)

    topk_idx    [batch_size, seq_len, num_experts_per_tok]   int32
                expert indices in [0, num_experts-1]

Returns a 2-tuple:
    sorted_token_indices   [num_tokens]            int32
    expert_offsets         [num_experts + 1]       int32

    num_tokens = batch_size * seq_len * num_experts_per_tok

Semantics (num_experts=256, num_experts_per_tok=8):
    flat = topk_idx.reshape(-1)                       # [num_tokens]
    _, sorted_token_indices = flat.sort(stable=True)  # counting-sort permutation
    expert_offsets[0]   = 0
    expert_offsets[1:]  = cumsum(bincount(flat, minlength=num_experts))
    # expert_offsets[i]:expert_offsets[i+1] is expert i's token range.
"""

import torch

NUM_EXPERTS         = 256
NUM_EXPERTS_PER_TOK = 8


def custom_kernel(data):
    (topk_idx,) = data
    flat = topk_idx.reshape(-1)

    # Stable sort on expert IDs == counting-sort permutation.
    _, sorted_token_indices = flat.sort(stable=True)

    # Expert offsets via histogram + prefix sum.
    expert_offsets = torch.zeros(NUM_EXPERTS + 1, dtype=torch.int32, device=flat.device)
    expert_offsets[1:] = (
        torch.bincount(flat.long(), minlength=NUM_EXPERTS).cumsum(0).to(torch.int32)
    )
    return sorted_token_indices.to(torch.int32), expert_offsets

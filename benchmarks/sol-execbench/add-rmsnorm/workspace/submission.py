"""
Reference fused Add + RMSNorm kernel — pure PyTorch baseline.

custom_kernel(data) receives:
    data = (hidden_states, residual, weight)

    hidden_states   [batch_size, hidden_size]   bfloat16
    residual        [batch_size, hidden_size]   bfloat16
    weight          [hidden_size]               bfloat16

Returns:
    output          [batch_size, hidden_size]   bfloat16

Semantics (Qwen3-30B-A3B pre-attention/MLP norm, hidden_size=2048, eps=1e-6):
    x = hidden_states + residual                 # in float32
    y = x * rsqrt(mean(x^2, -1) + eps) * weight  # RMSNorm
"""

import torch

HIDDEN_SIZE = 2048
EPS = 1e-6


def custom_kernel(data):
    hidden_states, residual, weight = data

    x = hidden_states.to(torch.float32) + residual.to(torch.float32)
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS)
    y = (x * inv_rms) * weight.to(torch.float32)
    return y.to(hidden_states.dtype)

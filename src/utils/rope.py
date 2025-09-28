from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor


def _rotate_half(x: Tensor) -> Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: Tensor, theta: float = 10000.0, time_index: Optional[int] = None) -> Tensor:
    """Apply simple RoPE to last dimension of x, optionally shifting by time index.

    Args:
        x: [batch, seq, hidden]
        theta: base for frequencies
        time_index: optional temporal index to shift phases (implements M-ROPE idea)
    """
    dim = x.shape[-1]
    half = dim // 2
    position = torch.arange(x.shape[1], device=x.device, dtype=x.dtype)
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, 2, device=x.device, dtype=x.dtype) / half))
    sinusoid_inp = torch.einsum("i,j->ij", position, inv_freq)
    if time_index is not None:
        sinusoid_inp = sinusoid_inp + (time_index * math.pi / 2)
    sin = torch.repeat_interleave(torch.sin(sinusoid_inp), repeats=2, dim=-1)
    cos = torch.repeat_interleave(torch.cos(sinusoid_inp), repeats=2, dim=-1)
    sin = sin.unsqueeze(0).unsqueeze(-2)
    cos = cos.unsqueeze(0).unsqueeze(-2)

    x1 = x[..., :half]
    x2 = x[..., half:half * 2]
    x_pair = torch.cat([x1, x2], dim=-1)
    x_rot = (x_pair * cos) + (_rotate_half(x_pair) * sin)
    x_out = torch.cat([x_rot, x[..., half * 2 :]], dim=-1)
    return x_out



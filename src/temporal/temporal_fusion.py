from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from ..utils.rope import apply_rope


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            nn.GELU(),
            nn.Linear(intermediate_size, hidden_size),
        )
        self.ln2 = nn.LayerNorm(hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        attn_out, _ = self.attn(query=x, key=x, value=x, need_weights=False)
        x = self.ln1(x + attn_out)
        mlp_out = self.mlp(x)
        x = self.ln2(x + mlp_out)
        return x


class TemporalFusionEncoder(nn.Module):
    """Fuse pre/post vision token sequences with lightweight transformer and optional M-ROPE."""

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        intermediate_size: int,
        fusion_type: str = "cross_attn",
        use_mrope: bool = True,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.use_mrope = use_mrope
        self.rope_theta = rope_theta
        self.fusion_type = fusion_type

        self.temporal_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        nn.init.normal_(self.temporal_token, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList(
            [TransformerBlock(hidden_size, num_heads, intermediate_size) for _ in range(num_layers)]
        )

        if fusion_type not in {"cross_attn", "concat"}:
            raise ValueError(f"Unsupported fusion_type: {fusion_type}")

    def forward(self, tokens_pre: Tensor, tokens_post: Tensor) -> Tensor:
        # tokens_*: [batch, seq, hidden]
        batch_size = tokens_pre.size(0)

        if self.use_mrope:
            # time index 0 for pre, 1 for post
            tokens_pre = apply_rope(tokens_pre, theta=self.rope_theta, time_index=0)
            tokens_post = apply_rope(tokens_post, theta=self.rope_theta, time_index=1)

        if self.fusion_type == "concat":
            x = torch.cat([tokens_pre, tokens_post], dim=1)
        else:
            # cross_attn style implemented as learnable temporal token prepended to concat
            t_token = self.temporal_token.expand(batch_size, -1, -1)
            x = torch.cat([t_token, tokens_pre, tokens_post], dim=1)

        for blk in self.blocks:
            x = blk(x)
        return x



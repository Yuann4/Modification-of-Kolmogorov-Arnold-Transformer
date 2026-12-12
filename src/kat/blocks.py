from typing import Optional

import torch
import torch.nn as nn

from .dynamic_conv import KANDynamicConv2d
from .layers import GRKANLayer


class KATBlock(nn.Module):
    """KAT transformer block.

    Combines multi-head self-attention with a GR-KAN MLP channel mixer.
    Optionally adds a parallel KAN-routed dynamic convolution branch
    for local feature extraction (set use_dynamic_conv=True).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        group_size: int = 8,
        mlp_ratio: float = 4.0,
        use_dynamic_conv: bool = False,
        k_experts: int = 4,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

        self.dynamic_conv: Optional[KANDynamicConv2d] = (
            KANDynamicConv2d(dim, k_num_experts=k_experts, group_size=group_size)
            if use_dynamic_conv
            else None
        )

        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            GRKANLayer(dim, mlp_hidden, group_size, init_mode="identity"),
            GRKANLayer(mlp_hidden, dim, group_size, init_mode="swish"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)

        if self.dynamic_conv is not None:
            x = x + attn_out + self.dynamic_conv(x_norm)
        else:
            x = x + attn_out

        x = x + self.mlp(self.norm2(x))
        return x

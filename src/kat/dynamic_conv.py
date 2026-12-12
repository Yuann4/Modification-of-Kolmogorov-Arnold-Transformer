import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .activations import RationalGroupActivation


class KANDynamicConv2d(nn.Module):
    """KAN-routed dynamic depthwise convolution.

    A KAN router selects a weighted combination of k expert kernels based on
    global average-pooled features. Uses group convolution for batch-parallel
    execution (no Python loop over samples).
    """

    def __init__(self, dim: int, kernel_size: int = 3, k_num_experts: int = 4, group_size: int = 8):
        super().__init__()
        self.k = k_num_experts
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.dim = dim

        # expert kernels: (K, C, 1, kH, kW) — depthwise (groups=C per sample)
        self.weight = nn.Parameter(torch.randn(k_num_experts, dim, 1, kernel_size, kernel_size))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")

        # KAN router
        self.router_act = RationalGroupActivation(dim, group_size=group_size)
        self.router_linear = nn.Linear(dim, k_num_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)  where L = 1 + H*W (cls_token + patches)
        B, L, C = x.shape
        cls_token = x[:, :1, :]
        patches = x[:, 1:, :]

        H = W = int(math.sqrt(patches.shape[1]))
        x_img = patches.transpose(1, 2).reshape(B, C, H, W)

        # router: GAP → KAN → softmax → (B, K)
        gap = x_img.mean(dim=[-2, -1])
        router_feat = self.router_act(gap.unsqueeze(1)).squeeze(1)
        weights = torch.softmax(self.router_linear(router_feat), dim=-1)

        # aggregate expert kernels: (B, C, 1, kH, kW)
        agg_weight = torch.einsum("bk,kcxhw->bcxhw", weights, self.weight)

        # batch-parallel group convolution
        # reshape: input (1, B*C, H, W), weight (B*C, 1, kH, kW), groups=B*C
        out = F.conv2d(
            x_img.reshape(1, B * C, H, W),
            agg_weight.reshape(B * C, 1, self.kernel_size, self.kernel_size),
            padding=self.padding,
            groups=B * C,
        ).view(B, C, H, W)

        out_patches = out.flatten(2).transpose(1, 2)
        return torch.cat([cls_token, out_patches], dim=1)

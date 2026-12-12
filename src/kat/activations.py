import torch
import torch.nn as nn


class RationalGroupActivation(nn.Module):
    """GR-KAN rational activation using Horner's method for efficient polynomial evaluation."""

    def __init__(self, in_features: int, group_size: int = 8, m: int = 5, n: int = 4):
        super().__init__()
        assert in_features % group_size == 0, "in_features must be divisible by group_size"
        self.in_features = in_features
        self.group_size = group_size
        self.m, self.n = m, n
        self.num_groups = in_features // group_size

        self.a_coeffs = nn.Parameter(torch.randn(self.num_groups, m + 1))
        self.b_coeffs = nn.Parameter(torch.randn(1, n))
        nn.init.normal_(self.a_coeffs, std=0.01)
        nn.init.normal_(self.b_coeffs, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        xg = x.view(B, L, self.num_groups, self.group_size)

        # numerator via Horner's method
        P = self.a_coeffs[:, self.m].view(1, 1, self.num_groups, 1).expand(B, L, -1, self.group_size)
        for i in range(self.m - 1, -1, -1):
            P = self.a_coeffs[:, i].view(1, 1, self.num_groups, 1) + xg * P

        # denominator via Horner's method
        Q = self.b_coeffs[:, self.n - 1].view(1, 1, 1, 1).expand(B, L, self.num_groups, self.group_size) * xg
        for i in range(self.n - 2, -1, -1):
            Q = (self.b_coeffs[:, i].view(1, 1, 1, 1) + Q) * xg

        return (P / (1 + torch.abs(Q))).view(B, L, C)

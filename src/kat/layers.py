import torch
import torch.nn as nn

from .activations import RationalGroupActivation


class GRKANLayer(nn.Module):
    """Single GR-KAN layer: rational activation followed by a linear projection."""

    def __init__(self, input_dim: int, output_dim: int, group_size: int = 8, init_mode: str = "identity"):
        super().__init__()
        self.activation = RationalGroupActivation(input_dim, group_size=group_size)
        self.linear = nn.Linear(input_dim, output_dim)
        self._init_weights(init_mode)

    def _init_weights(self, mode: str) -> None:
        if mode == "identity":
            nn.init.zeros_(self.activation.a_coeffs)
            with torch.no_grad():
                self.activation.a_coeffs[:, 1] = 1.0
            nn.init.zeros_(self.activation.b_coeffs)
        elif mode == "swish":
            nn.init.normal_(self.activation.a_coeffs, std=0.01)
            nn.init.normal_(self.activation.b_coeffs, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.activation(x))

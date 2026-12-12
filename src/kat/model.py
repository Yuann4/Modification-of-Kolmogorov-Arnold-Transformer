import torch
import torch.nn as nn

from .blocks import KATBlock


class PatchEmbed(nn.Module):
    """Split image into non-overlapping patches and project to embedding dim."""

    def __init__(self, img_size: int = 32, patch_size: int = 4, in_chans: int = 3, embed_dim: int = 192):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class KATModel(nn.Module):
    """Kolmogorov-Arnold Transformer (KAT).

    A Vision Transformer variant that replaces the standard FFN with a GR-KAN
    channel mixer. Optionally adds a parallel KAN-routed dynamic convolution
    branch in each block (use_dynamic_conv=True).

    Args:
        img_size:          Input image resolution (assumed square).
        patch_size:        Patch size for the patch embedding.
        in_chans:          Number of input channels (1 for grayscale, 3 for RGB).
        num_classes:       Number of output classes.
        embed_dim:         Token embedding dimension.
        depth:             Number of KATBlock layers.
        num_heads:         Number of attention heads.
        group_size:        Feature group size used by RationalGroupActivation.
        use_dynamic_conv:  If True, each block includes a KANDynamicConv2d branch.
        k_experts:         Number of expert kernels for KANDynamicConv2d.
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_chans: int = 3,
        num_classes: int = 10,
        embed_dim: int = 192,
        depth: int = 12,
        num_heads: int = 3,
        group_size: int = 8,
        use_dynamic_conv: bool = False,
        k_experts: int = 4,
    ):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.patch_embed.num_patches, embed_dim))

        self.blocks = nn.ModuleList([
            KATBlock(embed_dim, num_heads, group_size, use_dynamic_conv=use_dynamic_conv, k_experts=k_experts)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        x = x + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x)[:, 0])

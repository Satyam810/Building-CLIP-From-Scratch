"""
Vision Transformer (ViT) based Image Encoder for CLIP.

Converts an image into a fixed-size embedding in the joint vision-language
space using a patch-based Transformer architecture:

    Image → Patch Embed (Conv2d) → [CLS] + Position → Transformer × N → Project → L2 Norm
"""

import torch
import torch.nn as nn
from clip.modules import PositionalEmbedding, TransformerEncoder


class ImageEncoder(nn.Module):
    """ViT image encoder producing L2-normalised embeddings.

    Args:
        width:      Transformer hidden dimension.
        img_size:   (H, W) of input images.
        patch_size: (pH, pW) — image is split into non-overlapping patches.
        n_channels: Number of input channels (1 for grayscale, 3 for RGB).
        n_layers:   Number of Transformer encoder blocks.
        n_heads:    Number of attention heads per block.
        emb_dim:    Output embedding dimension (joint space).
        mlp_ratio:  MLP expansion ratio inside each Transformer block.
    """

    def __init__(
        self,
        width: int,
        img_size: tuple,
        patch_size: tuple,
        n_channels: int,
        n_layers: int,
        n_heads: int,
        emb_dim: int,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()

        assert img_size[0] % patch_size[0] == 0 and img_size[1] % patch_size[1] == 0, (
            f"Image size {img_size} must be divisible by patch size {patch_size}"
        )
        assert width % n_heads == 0, (
            f"Width ({width}) must be divisible by n_heads ({n_heads})"
        )

        self.n_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
        self.max_seq_length = self.n_patches + 1  # patches + [CLS]

        # ---- Patch Embedding ------------------------------------------------
        # Conv2d with kernel_size = stride = patch_size is equivalent to
        # linearly projecting each flattened patch independently.
        self.patch_embedding = nn.Conv2d(
            n_channels, width,
            kernel_size=patch_size,
            stride=patch_size,
        )

        # ---- [CLS] Token ----------------------------------------------------
        self.cls_token = nn.Parameter(torch.randn(1, 1, width))

        # ---- Positional Encoding --------------------------------------------
        self.positional_embedding = PositionalEmbedding(width, self.max_seq_length)

        # ---- Transformer Stack ----------------------------------------------
        self.encoder = nn.ModuleList([
            TransformerEncoder(width, n_heads, mlp_ratio) for _ in range(n_layers)
        ])

        # ---- Final LayerNorm + Projection -----------------------------------
        self.ln_post = nn.LayerNorm(width)
        self.projection = nn.Parameter(torch.randn(width, emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Batch of images, shape ``(B, C, H, W)``.

        Returns:
            L2-normalised image embeddings, shape ``(B, emb_dim)``.
        """
        B = x.shape[0]

        # 1. Patch embedding: (B, C, H, W) → (B, width, H', W') → (B, n_patches, width)
        x = self.patch_embedding(x)
        x = x.flatten(2).transpose(1, 2)

        # 2. Prepend [CLS] token: (B, n_patches + 1, width)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        # 3. Add positional embeddings
        x = self.positional_embedding(x)

        # 4. Transformer encoder
        for layer in self.encoder:
            x = layer(x)

        # 5. Extract [CLS] representation
        x = self.ln_post(x[:, 0, :])

        # 6. Project to joint embedding space
        x = x @ self.projection

        # 7. L2 normalisation
        x = x / x.norm(dim=-1, keepdim=True)

        return x

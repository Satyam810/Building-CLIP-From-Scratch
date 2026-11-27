"""
CLIP: Contrastive Language–Image Pre-training model.

Ties the image encoder, text encoder, and contrastive loss together
into a single ``nn.Module`` that returns the training loss from its
``forward()`` and exposes separate ``encode_image`` / ``encode_text``
methods for inference.
"""

import numpy as np
import torch
import torch.nn as nn

from clip.config import CLIPConfig
from clip.image_encoder import ImageEncoder
from clip.text_encoder import TextEncoder
from clip.losses import infonce_loss, siglip_loss, triplet_loss


class CLIP(nn.Module):
    """CLIP model with pluggable loss functions.

    Args:
        config: A ``CLIPConfig`` instance defining all hyper-parameters.
    """

    def __init__(self, config: CLIPConfig) -> None:
        super().__init__()
        self.config = config

        # ---- Encoders -------------------------------------------------------
        self.image_encoder = ImageEncoder(
            width=config.vision.width,
            img_size=config.vision.img_size,
            patch_size=config.vision.patch_size,
            n_channels=config.vision.n_channels,
            n_layers=config.vision.n_layers,
            n_heads=config.vision.n_heads,
            emb_dim=config.emb_dim,
            mlp_ratio=config.vision.mlp_ratio,
        )

        self.text_encoder = TextEncoder(
            vocab_size=config.text.vocab_size,
            width=config.text.width,
            max_seq_length=config.text.max_seq_length,
            n_heads=config.text.n_heads,
            n_layers=config.text.n_layers,
            emb_dim=config.emb_dim,
            mlp_ratio=config.text.mlp_ratio,
        )

        # ---- Learnable temperature & bias -----------------------------------
        self.temperature = nn.Parameter(
            torch.ones([]) * np.log(1 / config.temperature_init)
        )
        self.bias = nn.Parameter(torch.zeros([]))  # used only by SigLIP

        self.loss_type = config.loss_type

    # ------------------------------------------------------------------ #
    #  Encoding helpers (for inference)                                    #
    # ------------------------------------------------------------------ #

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """Encode images → L2-normalised embeddings (B, emb_dim)."""
        return self.image_encoder(image)

    def encode_text(
        self, text: torch.Tensor, mask: torch.Tensor = None
    ) -> torch.Tensor:
        """Encode text → L2-normalised embeddings (B, emb_dim)."""
        return self.text_encoder(text, mask=mask)

    # ------------------------------------------------------------------ #
    #  Forward (training)                                                  #
    # ------------------------------------------------------------------ #

    def forward(
        self,
        image: torch.Tensor,
        text: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Compute contrastive loss for a batch of image-text pairs.

        Args:
            image: (B, C, H, W) batch of images.
            text:  (B, seq_len) batch of tokenised text.
            mask:  (B, seq_len, seq_len) padding attention mask.

        Returns:
            Scalar loss value.
        """
        I_e = self.encode_image(image)
        T_e = self.encode_text(text, mask=mask)

        if self.loss_type == "infonce":
            return infonce_loss(I_e, T_e, self.temperature)
        elif self.loss_type == "siglip":
            return siglip_loss(I_e, T_e, self.temperature, self.bias)
        elif self.loss_type == "triplet":
            return triplet_loss(I_e, T_e)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

    # ------------------------------------------------------------------ #
    #  Utilities                                                           #
    # ------------------------------------------------------------------ #

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def count_parameters(self) -> dict:
        """Count trainable parameters by component."""
        def _count(module: nn.Module) -> int:
            return sum(p.numel() for p in module.parameters() if p.requires_grad)

        return {
            "image_encoder": _count(self.image_encoder),
            "text_encoder": _count(self.text_encoder),
            "temperature": 1,
            "total": _count(self),
        }

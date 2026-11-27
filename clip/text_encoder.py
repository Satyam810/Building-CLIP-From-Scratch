"""
Transformer-based Text Encoder for CLIP.

Converts tokenised text into a fixed-size embedding in the joint
vision-language space:

    Tokens → Embed → Position → Transformer × N (masked) → EOT Pooling → Project → L2 Norm
"""

import torch
import torch.nn as nn
from clip.modules import PositionalEmbedding, TransformerEncoder


class TextEncoder(nn.Module):
    """Text encoder producing L2-normalised embeddings.

    Uses the [EOT] (End of Text) token representation as the sequence
    summary — analogous to [CLS] pooling in BERT but positioned at the
    *end* of the actual text, right before padding begins.

    Args:
        vocab_size:      Number of token IDs (256 for byte-level encoding).
        width:           Transformer hidden dimension.
        max_seq_length:  Maximum input sequence length.
        n_heads:         Number of attention heads per Transformer block.
        n_layers:        Number of Transformer encoder blocks.
        emb_dim:         Output embedding dimension (joint space).
        mlp_ratio:       MLP expansion ratio inside each Transformer block.
    """

    def __init__(
        self,
        vocab_size: int,
        width: int,
        max_seq_length: int,
        n_heads: int,
        n_layers: int,
        emb_dim: int,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()

        self.max_seq_length = max_seq_length

        # ---- Token Embedding ------------------------------------------------
        self.token_embedding = nn.Embedding(vocab_size, width)

        # ---- Positional Encoding --------------------------------------------
        self.positional_embedding = PositionalEmbedding(width, max_seq_length)

        # ---- Transformer Stack ----------------------------------------------
        self.encoder = nn.ModuleList([
            TransformerEncoder(width, n_heads, mlp_ratio) for _ in range(n_layers)
        ])

        # ---- Final LayerNorm + Projection -----------------------------------
        self.ln_post = nn.LayerNorm(width)
        self.projection = nn.Parameter(torch.randn(width, emb_dim))

    def forward(
        self,
        text: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            text: Tokenised text, shape ``(B, seq_len)``.
            mask: Padding attention mask, shape ``(B, seq_len, seq_len)``.

        Returns:
            L2-normalised text embeddings, shape ``(B, emb_dim)``.
        """
        # 1. Token embedding
        x = self.token_embedding(text)

        # 2. Positional embedding
        x = self.positional_embedding(x)

        # 3. Transformer encoder (with optional padding mask)
        for layer in self.encoder:
            x = layer(x, mask=mask)

        # 4. Post-LN
        x = self.ln_post(x)

        # 5. Extract [EOT] representation
        #    mask[:, 0] is the 1-D validity mask (1 = real token, 0 = pad).
        #    The EOT token sits at the last non-pad position.
        if mask is not None:
            eot_indices = torch.sum(mask[:, 0], dim=1).long() - 1
        else:
            eot_indices = torch.full(
                (text.shape[0],), text.shape[1] - 1,
                dtype=torch.long, device=text.device,
            )

        x = x[torch.arange(text.shape[0], device=text.device), eot_indices]

        # 6. Project to joint embedding space
        x = x @ self.projection

        # 7. L2 normalisation
        x = x / x.norm(dim=-1, keepdim=True)

        return x

"""
Core Transformer building blocks for CLIP.

Implements the fundamental components shared by both the image and text
encoders:
  - Sinusoidal Positional Embedding  (Vaswani et al., 2017)
  - Scaled Dot-Product Attention Head
  - Multi-Head Attention
  - Pre-LN Transformer Encoder Block with residual connections
"""

import math
import torch
import torch.nn as nn


# ====================================================================== #
#  Positional Embedding                                                   #
# ====================================================================== #

class PositionalEmbedding(nn.Module):
    """Fixed sinusoidal positional encoding.

    Encodes absolute position using sine and cosine functions at different
    frequencies so the Transformer can distinguish token order without
    recurrence.  Registered as a non-trainable buffer (moves with the
    model to GPU and is saved in checkpoints, but receives no gradients).

    Shape:
        Input:  (batch, seq_len, width)
        Output: (batch, seq_len, width)   — input + positional encoding
    """

    def __init__(self, width: int, max_seq_length: int) -> None:
        super().__init__()

        pe = torch.zeros(max_seq_length, width)
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, width, 2, dtype=torch.float)
            * (-math.log(10000.0) / width)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        # Handle odd width: cosine columns may be one fewer than sine columns
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])

        # (1, max_seq_length, width)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


# ====================================================================== #
#  Attention                                                              #
# ====================================================================== #

class AttentionHead(nn.Module):
    """Single scaled dot-product attention head.

    Computes  Attention(Q, K, V) = softmax(Q K^T / √d_k) V
    with optional masking for padding tokens.
    """

    def __init__(self, width: int, head_size: int) -> None:
        super().__init__()
        self.head_size = head_size
        self.query = nn.Linear(width, head_size)
        self.key = nn.Linear(width, head_size)
        self.value = nn.Linear(width, head_size)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Scaled dot-product attention
        attention = Q @ K.transpose(-2, -1) / math.sqrt(self.head_size)

        if mask is not None:
            attention = attention.masked_fill(mask == 0, float("-inf"))

        attention = torch.softmax(attention, dim=-1)
        return attention @ V


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism.

    Runs *n_heads* parallel attention heads (each with head_size = width // n_heads),
    concatenates their outputs, and projects back to the original width.
    """

    def __init__(self, width: int, n_heads: int) -> None:
        super().__init__()
        self.head_size = width // n_heads
        self.heads = nn.ModuleList(
            [AttentionHead(width, self.head_size) for _ in range(n_heads)]
        )
        self.projection = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        out = torch.cat([head(x, mask=mask) for head in self.heads], dim=-1)
        return self.projection(out)


# ====================================================================== #
#  Transformer Encoder                                                    #
# ====================================================================== #

class TransformerEncoder(nn.Module):
    """Pre-LN Transformer encoder block.

    Architecture (each block):
        x  →  LN  →  Multi-Head Attention  →  + residual
           →  LN  →  2-layer MLP (GELU)    →  + residual

    Pre-LayerNorm (applying LN *before* each sub-layer) is more stable
    during training than the original post-LN design.
    """

    def __init__(self, width: int, n_heads: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.mha = MultiHeadAttention(width, n_heads)
        self.ln2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * mlp_ratio),
            nn.GELU(),
            nn.Linear(width * mlp_ratio, width),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        x = x + self.mha(self.ln1(x), mask=mask)
        x = x + self.mlp(self.ln2(x))
        return x

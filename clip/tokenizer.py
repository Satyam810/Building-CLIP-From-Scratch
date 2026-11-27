"""
Simple byte-level tokenizer for CLIP text encoding.

Uses UTF-8 byte values as token IDs with special SOT / EOT delimiters.
This is intentionally minimal — production systems (OpenAI CLIP, SigLIP)
use BPE or SentencePiece.  The byte-level approach keeps the tutorial
self-contained with no external tokenizer dependencies.
"""

import torch
from typing import Tuple, Optional

# Special token characters
SOT_TOKEN = chr(2)   # Start of Text
EOT_TOKEN = chr(3)   # End of Text
PAD_TOKEN = chr(0)   # Padding


def tokenize(
    text: str,
    max_seq_length: int = 32,
    encode: bool = True,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Tokenize text using byte-level encoding.

    Encoding:
        "hello" → [SOT] h e l l o [EOT] [PAD] [PAD] ...

    Args:
        text:           Input text string (encoding) or token tensor (decoding).
        max_seq_length: Fixed output length (pad / truncate to this).
        encode:         If True → encode text to tokens; False → decode back.
        mask:           Attention mask (required for decoding).

    Returns:
        (tokens, mask) when encoding; (decoded_text, None) when decoding.
    """
    if encode:
        # Wrap with special tokens
        sequence = SOT_TOKEN + text + EOT_TOKEN

        # Truncate if too long (keep EOT at the end)
        if len(sequence) > max_seq_length:
            sequence = sequence[: max_seq_length - 1] + EOT_TOKEN

        # Pad to fixed length
        sequence += PAD_TOKEN * (max_seq_length - len(sequence))

        # Convert to byte-value tensor
        tokens = torch.IntTensor(list(sequence.encode("utf-8")))

        # Build attention mask: 1 for real tokens, 0 for padding
        n_real = int(tokens.nonzero().shape[0])
        mask = torch.cat([
            torch.ones(n_real, dtype=torch.int32),
            torch.zeros(max_seq_length - n_real, dtype=torch.int32),
        ])

        return tokens, mask

    else:
        # Decode: strip SOT, EOT, and padding
        if mask is not None:
            end_idx = int(mask.nonzero().max()) + 1
            decoded = [chr(x) for x in text[1 : end_idx - 1]]
        else:
            decoded = [chr(x) for x in text if x > 3]
        return "".join(decoded), None

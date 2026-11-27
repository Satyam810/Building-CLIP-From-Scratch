"""
Contrastive loss functions for CLIP training.

Implements three loss functions for experimental comparison:

1. **InfoNCE** — Original CLIP contrastive loss (Radford et al., 2021).
   Uses symmetric softmax cross-entropy over the similarity matrix.

2. **SigLIP** — Sigmoid-based contrastive loss (Zhai et al., 2023).
   Treats each pair as an independent binary classification, removing
   the global softmax normalization. Scales better with batch size.

3. **Triplet** — Triplet margin loss with online hard-negative mining.
   Classic metric learning baseline for comparison.
"""

import torch
import torch.nn.functional as F


def infonce_loss(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """InfoNCE contrastive loss (original CLIP).

    Aligns matching image-text pairs along the diagonal of the [N, N]
    similarity matrix and pushes non-matching pairs apart.

    Args:
        image_embeddings: (N, D) L2-normalised image embeddings.
        text_embeddings:  (N, D) L2-normalised text embeddings.
        temperature:      Learnable log-temperature scalar.

    Returns:
        Scalar loss value.
    """
    # Temperature-scaled cosine similarity [N, N]
    logits = (image_embeddings @ text_embeddings.T) * torch.exp(temperature)

    # Ground truth: each image i matches text i
    labels = torch.arange(logits.shape[0], device=logits.device)

    # Symmetric cross-entropy
    loss_i2t = F.cross_entropy(logits, labels)       # image → text
    loss_t2i = F.cross_entropy(logits.T, labels)     # text → image

    return (loss_i2t + loss_t2i) / 2


def siglip_loss(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    temperature: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Sigmoid contrastive loss (SigLIP).

    Each (image, text) pair is treated as an independent binary
    classification: +1 if they match, −1 otherwise.  Unlike InfoNCE,
    there is no softmax over the batch — this makes SigLIP more
    amenable to large-batch distributed training.

    Reference:
        Zhai et al., "Sigmoid Loss for Language Image Pre-Training" (2023)

    Args:
        image_embeddings: (N, D) L2-normalised image embeddings.
        text_embeddings:  (N, D) L2-normalised text embeddings.
        temperature:      Learnable log-temperature scalar.
        bias:             Learnable bias scalar.

    Returns:
        Scalar loss value.
    """
    logits = (image_embeddings @ text_embeddings.T) * torch.exp(temperature) + bias
    n = logits.shape[0]

    # +1 on diagonal (match), −1 elsewhere (non-match)
    labels = 2 * torch.eye(n, device=logits.device) - 1

    # Sigmoid binary cross-entropy summed over all pairs
    loss = -F.logsigmoid(labels * logits).sum() / n

    return loss


def triplet_loss(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    margin: float = 0.2,
) -> torch.Tensor:
    """Triplet margin loss with online hard-negative mining.

    For each positive (image_i, text_i) pair, the hardest in-batch
    negative is the most similar non-matching item.  A margin is
    enforced between positive and negative similarities.

    Args:
        image_embeddings: (N, D) L2-normalised image embeddings.
        text_embeddings:  (N, D) L2-normalised text embeddings.
        margin:           Minimum gap between positive and negative similarity.

    Returns:
        Scalar loss value.
    """
    sim = image_embeddings @ text_embeddings.T
    n = sim.shape[0]

    # Positive similarities (diagonal)
    pos = sim.diag()

    # Mask to exclude the positive pair from negative mining
    neg_mask = ~torch.eye(n, dtype=torch.bool, device=sim.device)

    # Hardest negatives per axis
    neg_i = sim.masked_fill(~neg_mask, -float("inf")).max(dim=1)[0]
    neg_t = sim.masked_fill(~neg_mask, -float("inf")).max(dim=0)[0]

    # Hinge loss
    loss_i = F.relu(neg_i - pos + margin).mean()
    loss_t = F.relu(neg_t - pos + margin).mean()

    return (loss_i + loss_t) / 2


# ---------------------------------------------------------------------- #
#  Factory                                                                #
# ---------------------------------------------------------------------- #

def get_loss_fn(loss_type: str):
    """Return the loss function matching *loss_type*.

    Args:
        loss_type: One of ``"infonce"``, ``"siglip"``, ``"triplet"``.

    Raises:
        ValueError: If *loss_type* is unknown.
    """
    _registry = {
        "infonce": infonce_loss,
        "siglip": siglip_loss,
        "triplet": triplet_loss,
    }
    if loss_type not in _registry:
        raise ValueError(
            f"Unknown loss type '{loss_type}'. Choose from {list(_registry)}"
        )
    return _registry[loss_type]

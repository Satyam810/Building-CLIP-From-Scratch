"""
Visualization utilities for CLIP embeddings and training metrics.

Provides publication-quality plots for:
  - Training loss curves
  - Image–text cosine similarity heatmaps
  - t-SNE embedding scatter plots
  - Ablation / scaling result bar charts
"""

import os
import json
from typing import Dict, List, Optional

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for scripts / Colab
import matplotlib.pyplot as plt


# ====================================================================== #
#  Training curves                                                        #
# ====================================================================== #

def plot_training_curves(
    losses: List[float],
    save_path: str = "results/training_loss.png",
    title: str = "CLIP Training Loss",
) -> None:
    """Plot and save a training loss curve."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(range(1, len(losses) + 1), losses, linewidth=2, color="steelblue")
    ax.set_xlabel("Epoch", fontsize=14)
    ax.set_ylabel("Loss", fontsize=14)
    ax.set_title(title, fontsize=16)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Saved training curve to {save_path}")


# ====================================================================== #
#  Similarity matrix                                                      #
# ====================================================================== #

def plot_similarity_matrix(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    labels: List[str],
    save_path: str = "results/similarity_matrix.png",
) -> None:
    """Plot cosine similarity heatmap between image and text embeddings."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with torch.no_grad():
        sim = (image_embeddings @ text_embeddings.T).cpu().numpy()

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(sim, cmap="viridis", aspect="auto")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Text", fontsize=14)
    ax.set_ylabel("Image", fontsize=14)
    ax.set_title("Image–Text Cosine Similarity", fontsize=16)

    for i in range(len(labels)):
        for j in range(len(labels)):
            colour = "white" if sim[i, j] < sim.mean() else "black"
            ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center",
                    color=colour, fontsize=8)

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Saved similarity matrix to {save_path}")


# ====================================================================== #
#  t-SNE                                                                  #
# ====================================================================== #

def plot_tsne_embeddings(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    class_names: List[str],
    save_path: str = "results/tsne.png",
    modality: str = "image",
    n_samples: int = 2000,
) -> None:
    """Plot 2-D t-SNE visualisation of CLIP embeddings, coloured by class."""
    from sklearn.manifold import TSNE

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Subsample for speed
    if embeddings.shape[0] > n_samples:
        idx = torch.randperm(embeddings.shape[0])[:n_samples]
        embeddings = embeddings[idx]
        labels = labels[idx]

    emb_np = embeddings.cpu().numpy()
    lab_np = labels.cpu().numpy()

    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    emb_2d = tsne.fit_transform(emb_np)

    fig, ax = plt.subplots(figsize=(12, 10))
    for i, name in enumerate(class_names):
        mask = lab_np == i
        ax.scatter(emb_2d[mask, 0], emb_2d[mask, 1], s=10, alpha=0.6, label=name)

    ax.legend(loc="best", fontsize=10, markerscale=3)
    ax.set_title(f"t-SNE of {modality.capitalize()} Embeddings", fontsize=16)
    ax.set_xlabel("t-SNE 1", fontsize=14)
    ax.set_ylabel("t-SNE 2", fontsize=14)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Saved t-SNE plot to {save_path}")


# ====================================================================== #
#  Experiment result charts                                               #
# ====================================================================== #

def plot_ablation_results(
    results: Dict[str, Dict],
    metric: str = "accuracy",
    save_path: str = "results/ablation.png",
    title: str = "Ablation Study Results",
) -> None:
    """Grouped bar chart comparing experiments on a single metric."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    experiments = list(results.keys())
    values = [results[e].get(metric, 0) for e in experiments]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(len(experiments)), values, color="steelblue", edgecolor="navy")

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=11)

    ax.set_xticks(range(len(experiments)))
    ax.set_xticklabels(experiments, rotation=45, ha="right", fontsize=11)
    ax.set_ylabel(metric.replace("_", " ").title(), fontsize=14)
    ax.set_title(title, fontsize=16)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Saved ablation chart to {save_path}")


def plot_scaling_curves(
    param_counts: List[int],
    accuracies: List[float],
    save_path: str = "results/scaling.png",
    title: str = "Scaling Analysis: Parameters vs Accuracy",
) -> None:
    """Line chart of model size (log scale) vs accuracy."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(param_counts, accuracies, "o-", linewidth=2, markersize=8, color="steelblue")

    for x, y in zip(param_counts, accuracies):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=11)

    ax.set_xlabel("Number of Parameters", fontsize=14)
    ax.set_ylabel("Top-1 Accuracy (%)", fontsize=14)
    ax.set_title(title, fontsize=16)
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Saved scaling curve to {save_path}")


def plot_loss_comparison(
    loss_curves: Dict[str, List[float]],
    save_path: str = "results/loss_comparison.png",
    title: str = "Loss Function Comparison",
) -> None:
    """Overlay training curves for different loss functions."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    for name, losses in loss_curves.items():
        ax.plot(range(1, len(losses) + 1), losses, linewidth=2, label=name)

    ax.set_xlabel("Epoch", fontsize=14)
    ax.set_ylabel("Loss", fontsize=14)
    ax.set_title(title, fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Saved loss comparison to {save_path}")


# ====================================================================== #
#  Helpers                                                                #
# ====================================================================== #

def save_metrics(metrics: dict, save_path: str) -> None:
    """Save a metrics dictionary as pretty-printed JSON."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  → Saved metrics to {save_path}")

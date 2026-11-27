"""
Evaluation script for trained CLIP models.

Computes:
  - Top-1 and Top-5 zero-shot classification accuracy
  - Image-to-text retrieval metrics (R@1, R@5, R@10)
  - Per-class accuracy breakdown
  - Optional t-SNE and similarity matrix visualisations

Usage:
    python evaluate.py --checkpoint checkpoints/tiny_infonce_20260101 --visualize
"""

import argparse
import os
import json

import torch
import numpy as np

from clip import CLIPConfig, CLIP
from clip.dataset import get_dataset, get_dataloader
from clip.tokenizer import tokenize
from clip.visualize import (
    plot_tsne_embeddings,
    plot_similarity_matrix,
    save_metrics,
)


# ---------------------------------------------------------------------- #
#  CLI                                                                     #
# ---------------------------------------------------------------------- #

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained CLIP model")
    p.add_argument("--checkpoint", required=True,
                   help="Path to experiment directory or .pt file")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--visualize", action="store_true",
                   help="Generate t-SNE / similarity matrix figures")
    p.add_argument("--n-vis-samples", type=int, default=2000)
    return p.parse_args()


# ---------------------------------------------------------------------- #
#  Model loading                                                           #
# ---------------------------------------------------------------------- #

def load_model(checkpoint_path: str, device: torch.device):
    """Load model and config from an experiment directory or .pt file."""
    if os.path.isdir(checkpoint_path):
        config_path = os.path.join(checkpoint_path, "config.json")
        model_path  = os.path.join(checkpoint_path, "best_model.pt")
    else:
        config_path = os.path.join(os.path.dirname(checkpoint_path), "config.json")
        model_path  = checkpoint_path

    config = CLIPConfig.load(config_path)
    model  = CLIP(config).to(device)

    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return model, config


# ---------------------------------------------------------------------- #
#  Encode all class captions → text features                               #
# ---------------------------------------------------------------------- #

def _encode_captions(model, captions_dict, max_seq_length, device):
    """Return (text_features, text_tokens, text_masks) for all class captions."""
    tokens_list, masks_list = [], []
    for cap in captions_dict.values():
        tok, msk = tokenize(cap, max_seq_length=max_seq_length)
        tokens_list.append(tok)
        masks_list.append(msk)

    text_tokens = torch.stack(tokens_list).to(device)
    text_masks  = torch.stack(masks_list)
    text_masks  = text_masks.unsqueeze(1).repeat(1, max_seq_length, 1).to(device)

    with torch.no_grad():
        text_features = model.encode_text(text_tokens, mask=text_masks)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    return text_features


# ---------------------------------------------------------------------- #
#  Classification accuracy                                                 #
# ---------------------------------------------------------------------- #

@torch.no_grad()
def evaluate_accuracy(model, test_loader, captions_dict, class_names,
                      max_seq_length, device):
    """Top-1, Top-5, and per-class accuracy."""
    text_features = _encode_captions(model, captions_dict, max_seq_length, device)

    correct_top1 = 0
    correct_top5 = 0
    total = 0
    per_class_correct = {c: 0 for c in class_names}
    per_class_total   = {c: 0 for c in class_names}
    all_image_features = []
    all_labels = []

    for batch in test_loader:
        images = batch["image"].to(device)
        labels = batch["label"]

        image_features = model.encode_image(images)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        sim = (100.0 * image_features @ text_features.T).softmax(dim=-1)

        # Top-1
        _, top1 = sim.topk(1, dim=-1)
        matches = top1.squeeze(-1).cpu() == labels
        correct_top1 += matches.sum().item()

        # Top-5
        k = min(5, sim.shape[1])
        _, top5 = sim.topk(k, dim=-1)
        for i, label in enumerate(labels):
            if label.item() in top5[i].cpu().tolist():
                correct_top5 += 1

        # Per-class
        for i, label in enumerate(labels):
            name = class_names[label.item()]
            per_class_total[name] += 1
            if matches[i].item():
                per_class_correct[name] += 1

        total += len(labels)
        all_image_features.append(image_features.cpu())
        all_labels.extend(labels.tolist())

    all_image_features = torch.cat(all_image_features, dim=0)

    per_class_acc = {
        c: round(100 * per_class_correct[c] / max(per_class_total[c], 1), 2)
        for c in class_names
    }

    return {
        "top1_accuracy": round(100 * correct_top1 / total, 2),
        "top5_accuracy": round(100 * correct_top5 / total, 2),
        "total_samples": total,
        "per_class_accuracy": per_class_acc,
        "image_features": all_image_features,
        "text_features": text_features.cpu(),
        "labels": all_labels,
    }


# ---------------------------------------------------------------------- #
#  Retrieval metrics                                                       #
# ---------------------------------------------------------------------- #

@torch.no_grad()
def evaluate_retrieval(model, test_loader, captions_dict,
                       max_seq_length, device):
    """Image-to-text retrieval R@1, R@5, R@10."""
    text_features = _encode_captions(model, captions_dict, max_seq_length, device)

    all_image_features = []
    all_labels = []

    for batch in test_loader:
        images = batch["image"].to(device)
        labels = batch["label"]

        image_features = model.encode_image(images)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        all_image_features.append(image_features.cpu())
        all_labels.extend(labels.tolist())

    all_image_features = torch.cat(all_image_features, dim=0)
    all_labels_t = torch.tensor(all_labels)

    sim = all_image_features @ text_features.cpu().T
    k = min(10, sim.shape[1])
    _, topk = sim.topk(k, dim=-1)

    r1 = (topk[:, 0] == all_labels_t).float().mean().item() * 100
    r5 = sum(
        all_labels_t[i].item() in topk[i, :min(5, k)].tolist()
        for i in range(len(all_labels_t))
    ) / len(all_labels_t) * 100
    r10 = sum(
        all_labels_t[i].item() in topk[i].tolist()
        for i in range(len(all_labels_t))
    ) / len(all_labels_t) * 100

    return {
        "R@1":  round(r1, 2),
        "R@5":  round(r5, 2),
        "R@10": round(r10, 2),
    }


# ---------------------------------------------------------------------- #
#  Main                                                                    #
# ---------------------------------------------------------------------- #

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, config = load_model(args.checkpoint, device)
    print(f"Loaded checkpoint from: {args.checkpoint}")

    output_dir = args.output_dir or (
        args.checkpoint if os.path.isdir(args.checkpoint)
        else os.path.dirname(args.checkpoint)
    )
    os.makedirs(output_dir, exist_ok=True)

    test_set = get_dataset(config.dataset, train=False,
                           max_seq_length=config.text.max_seq_length)
    test_loader = get_dataloader(test_set,
                                 batch_size=config.training.batch_size,
                                 shuffle=False)

    # ---- Classification --------------------------------------------------
    print(f"\n{'='*60}")
    print("  Classification Accuracy")
    print(f"{'='*60}")

    acc = evaluate_accuracy(
        model, test_loader, test_set.captions, test_set.class_names,
        config.text.max_seq_length, device,
    )

    print(f"  Top-1 Accuracy : {acc['top1_accuracy']:.2f}%")
    print(f"  Top-5 Accuracy : {acc['top5_accuracy']:.2f}%")
    print(f"\n  Per-class accuracy:")
    for cls_name, cls_acc in acc["per_class_accuracy"].items():
        print(f"    {cls_name:>15s}: {cls_acc:.1f}%")

    # ---- Retrieval -------------------------------------------------------
    print(f"\n{'='*60}")
    print("  Image → Text Retrieval")
    print(f"{'='*60}")

    ret = evaluate_retrieval(
        model, test_loader, test_set.captions,
        config.text.max_seq_length, device,
    )

    print(f"  R@1 : {ret['R@1']:.2f}%")
    print(f"  R@5 : {ret['R@5']:.2f}%")
    print(f"  R@10: {ret['R@10']:.2f}%")

    # ---- Save metrics ----------------------------------------------------
    all_metrics = {
        "classification": {
            "top1_accuracy": acc["top1_accuracy"],
            "top5_accuracy": acc["top5_accuracy"],
            "per_class_accuracy": acc["per_class_accuracy"],
        },
        "retrieval": ret,
    }
    save_metrics(all_metrics, os.path.join(output_dir, "eval_metrics.json"))

    # ---- Visualisations --------------------------------------------------
    if args.visualize:
        print(f"\n{'='*60}")
        print("  Generating Visualisations")
        print(f"{'='*60}")

        plot_tsne_embeddings(
            acc["image_features"],
            torch.tensor(acc["labels"]),
            test_set.class_names,
            save_path=os.path.join(output_dir, "tsne_images.png"),
            modality="image",
            n_samples=args.n_vis_samples,
        )

        # Pick one representative embedding per class for the heatmap
        class_image_embs = []
        for c in range(len(test_set.class_names)):
            idxs = [i for i, l in enumerate(acc["labels"]) if l == c]
            class_image_embs.append(acc["image_features"][idxs[0]])
        class_image_embs = torch.stack(class_image_embs)

        plot_similarity_matrix(
            class_image_embs,
            acc["text_features"],
            test_set.class_names,
            save_path=os.path.join(output_dir, "similarity_matrix.png"),
        )

    print(f"\n  Results saved to: {output_dir}")


if __name__ == "__main__":
    main()

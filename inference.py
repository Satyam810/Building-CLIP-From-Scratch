"""
Zero-shot classification demo for CLIP.

Loads a trained model, picks a test image, and classifies it against
arbitrary text labels — demonstrating the open-vocabulary capability
that makes CLIP special.

Usage:
    python inference.py --checkpoint checkpoints/tiny_infonce_20260101 --index 1000
    python inference.py --checkpoint checkpoints/base_infonce --custom-labels cat dog bird fish car
"""

import argparse
import os

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from clip import CLIPConfig, CLIP
from clip.dataset import get_dataset
from clip.tokenizer import tokenize


def parse_args():
    p = argparse.ArgumentParser(description="CLIP Zero-Shot Classification Demo")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--index", type=int, default=1000,
                   help="Image index from the test set")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--custom-labels", nargs="+", default=None,
                   help="Custom class labels for open-vocabulary classification")
    p.add_argument("--save-path", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Load model ------------------------------------------------------
    if os.path.isdir(args.checkpoint):
        config = CLIPConfig.load(os.path.join(args.checkpoint, "config.json"))
        ckpt   = torch.load(os.path.join(args.checkpoint, "best_model.pt"),
                            map_location=device, weights_only=False)
    else:
        config = CLIPConfig.load(
            os.path.join(os.path.dirname(args.checkpoint), "config.json")
        )
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    model = CLIP(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # ---- Data ------------------------------------------------------------
    test_set = get_dataset(config.dataset, train=False,
                           max_seq_length=config.text.max_seq_length)
    class_names = args.custom_labels or test_set.class_names

    # ---- Encode text labels ----------------------------------------------
    text_tokens = torch.stack([
        tokenize(name, max_seq_length=config.text.max_seq_length)[0]
        for name in class_names
    ]).to(device)

    text_masks = torch.stack([
        tokenize(name, max_seq_length=config.text.max_seq_length)[1]
        for name in class_names
    ])
    text_masks = text_masks.unsqueeze(1).repeat(
        1, config.text.max_seq_length, 1
    ).to(device)

    # ---- Pick a test image -----------------------------------------------
    sample = test_set[args.index]
    img = sample["image"].unsqueeze(0).to(device)
    true_label = sample["label"]

    # ---- Inference -------------------------------------------------------
    with torch.no_grad():
        image_features = model.encode_image(img)
        text_features  = model.encode_text(text_tokens, mask=text_masks)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features  = text_features / text_features.norm(dim=-1, keepdim=True)

        similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
        values, indices = similarity[0].topk(min(args.top_k, len(class_names)))

    # ---- Print results ---------------------------------------------------
    gt_name = test_set.class_names[true_label]
    print(f"\nGround Truth: {gt_name}")
    print(f"\nTop-{args.top_k} Zero-Shot Predictions:")
    print("-" * 40)
    for rank, (val, idx) in enumerate(zip(values, indices), 1):
        name = class_names[idx]
        conf = 100 * val.item()
        mark = " ✓" if idx == true_label else ""
        print(f"  {rank}. {name:>16s}: {conf:5.2f}%{mark}")

    # ---- Plot ------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Image
    img_np = sample["image"].permute(1, 2, 0).numpy()
    if img_np.shape[2] == 1:
        ax1.imshow(img_np.squeeze(), cmap="gray")
    else:
        # Undo normalisation for display (approximate)
        ax1.imshow(img_np.clip(0, 1))
    ax1.set_title(f"Ground Truth: {gt_name}", fontsize=14)
    ax1.axis("off")

    # Bar chart
    top_names  = [class_names[i] for i in indices.cpu()]
    top_values = [v.item() * 100 for v in values]
    colors = [
        "forestgreen" if indices[i] == true_label else "steelblue"
        for i in range(len(indices))
    ]

    bars = ax2.barh(range(len(top_names)), top_values, color=colors)
    ax2.set_yticks(range(len(top_names)))
    ax2.set_yticklabels(top_names, fontsize=12)
    ax2.set_xlabel("Confidence (%)", fontsize=12)
    ax2.set_title("Zero-Shot Predictions", fontsize=14)
    ax2.invert_yaxis()

    for bar, val in zip(bars, top_values):
        ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                 f"{val:.1f}%", va="center", fontsize=10)

    fig.tight_layout()
    save_path = args.save_path or "zero_shot_result.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nVisualisation saved to: {save_path}")


if __name__ == "__main__":
    main()

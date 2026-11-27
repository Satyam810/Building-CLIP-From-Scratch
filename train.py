"""
Training script for CLIP.

Usage examples:

    # Train with blog-matching tiny config
    python train.py --config tiny --loss infonce

    # Train a larger model on CIFAR-10
    python train.py --config cifar10_base --loss siglip --epochs 25

    # Train with a custom JSON config
    python train.py --config-file experiments/configs/custom.json
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.optim as optim

from clip import CLIPConfig, CLIP
from clip.dataset import get_dataset, get_dataloader
from clip.visualize import plot_training_curves, save_metrics


# ---------------------------------------------------------------------- #
#  CLI                                                                     #
# ---------------------------------------------------------------------- #

def parse_args():
    p = argparse.ArgumentParser(description="Train CLIP from scratch")
    p.add_argument("--config", default="tiny",
                   choices=["tiny", "small", "base", "cifar10_small", "cifar10_base"],
                   help="Named model-size preset (default: tiny)")
    p.add_argument("--config-file", default=None,
                   help="Path to a custom CLIPConfig JSON (overrides --config)")
    p.add_argument("--loss", default="infonce",
                   choices=["infonce", "siglip", "triplet"],
                   help="Contrastive loss function (default: infonce)")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--output-dir", default="checkpoints")
    p.add_argument("--experiment-name", default=None,
                   help="Sub-folder name inside --output-dir")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------------- #
#  Config factory                                                          #
# ---------------------------------------------------------------------- #

_PRESETS = {
    "tiny":          CLIPConfig.tiny,
    "small":         CLIPConfig.small,
    "base":          CLIPConfig.base,
    "cifar10_small": CLIPConfig.cifar10_small,
    "cifar10_base":  CLIPConfig.cifar10_base,
}


# ---------------------------------------------------------------------- #
#  Training loop                                                           #
# ---------------------------------------------------------------------- #

def train(args):
    # Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # ---- Config ----------------------------------------------------------
    if args.config_file:
        config = CLIPConfig.load(args.config_file)
    else:
        config = _PRESETS[args.config]()

    config.loss_type = args.loss
    if args.epochs is not None:
        config.training.epochs = args.epochs
    if args.lr is not None:
        config.training.lr = args.lr
    if args.batch_size is not None:
        config.training.batch_size = args.batch_size

    # ---- Device ----------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = (f" ({torch.cuda.get_device_name()})" if device.type == "cuda" else "")
    print(f"Device: {device}{gpu_name}")

    # ---- Experiment directory --------------------------------------------
    exp_name = args.experiment_name or (
        f"{args.config}_{args.loss}_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    exp_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    config.save(os.path.join(exp_dir, "config.json"))

    # ---- Data ------------------------------------------------------------
    train_set = get_dataset(config.dataset, train=True,
                            max_seq_length=config.text.max_seq_length)
    test_set  = get_dataset(config.dataset, train=False,
                            max_seq_length=config.text.max_seq_length)
    train_loader = get_dataloader(train_set,
                                  batch_size=config.training.batch_size,
                                  shuffle=True)

    # ---- Model -----------------------------------------------------------
    model = CLIP(config).to(device)
    params = model.count_parameters()
    print(f"\nModel parameters:")
    for k, v in params.items():
        print(f"  {k:>15s}: {v:>10,}")

    # ---- Optimiser -------------------------------------------------------
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.training.lr,
        weight_decay=config.training.weight_decay,
    )

    # ---- Train -----------------------------------------------------------
    header = (
        f"\n{'='*60}\n"
        f" Training CLIP  |  Config: {args.config}  |  Loss: {args.loss}\n"
        f" Dataset: {config.dataset}  |  Epochs: {config.training.epochs}\n"
        f" Batch: {config.training.batch_size}  |  LR: {config.training.lr}\n"
        f"{'='*60}\n"
    )
    print(header)

    best_loss = float("inf")
    epoch_losses: list[float] = []
    t0 = time.time()

    for epoch in range(config.training.epochs):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            images   = batch["image"].to(device)
            captions = batch["caption"].to(device)
            masks    = batch["mask"].to(device)

            loss = model(images, captions, masks)

            optimizer.zero_grad()
            loss.backward()

            if config.training.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.training.grad_clip
                )

            optimizer.step()

            running_loss += loss.item()
            n_batches += 1

        avg_loss = running_loss / max(n_batches, 1)
        epoch_losses.append(avg_loss)

        elapsed = time.time() - t0
        print(
            f"Epoch [{epoch+1:>3d}/{config.training.epochs}]  "
            f"Loss: {avg_loss:.4f}  "
            f"({elapsed:.0f}s elapsed)"
        )

        # Save best
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": best_loss,
                "config_name": args.config,
            }, os.path.join(exp_dir, "best_model.pt"))
            print(f"  → Best model saved (loss: {best_loss:.4f})")

    # ---- Save final model ------------------------------------------------
    torch.save({
        "epoch": config.training.epochs - 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": avg_loss,
        "config_name": args.config,
    }, os.path.join(exp_dir, "final_model.pt"))

    # ---- Save metrics & plot ---------------------------------------------
    total_time = time.time() - t0
    metrics = {
        "config": args.config,
        "loss_type": args.loss,
        "dataset": config.dataset,
        "best_loss": best_loss,
        "final_loss": avg_loss,
        "epoch_losses": epoch_losses,
        "parameters": params,
        "training_time_seconds": round(total_time, 1),
    }
    save_metrics(metrics, os.path.join(exp_dir, "training_metrics.json"))
    plot_training_curves(epoch_losses,
                         save_path=os.path.join(exp_dir, "training_loss.png"))

    print(
        f"\n{'='*60}\n"
        f" Training complete!  Best loss: {best_loss:.4f}\n"
        f" Time: {total_time:.0f}s  |  Saved to: {exp_dir}\n"
        f"{'='*60}"
    )

    return exp_dir


# ---------------------------------------------------------------------- #

if __name__ == "__main__":
    train(parse_args())

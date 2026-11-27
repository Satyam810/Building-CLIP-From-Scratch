"""
Experiment runner for comprehensive CLIP research.

Orchestrates three experiment suites:

1. **Ablation study**      — tiny → small → base on FashionMNIST
2. **Loss comparison**     — InfoNCE vs SigLIP vs Triplet (same model size)
3. **Scaling analysis**    — parameter count vs accuracy curve

Usage:
    python run_experiments.py --experiment all --output-dir experiments
    python run_experiments.py --experiment loss_comparison --config small
    python run_experiments.py --experiment ablation
"""

import argparse
import json
import os
import subprocess
import sys

import torch

from clip import CLIPConfig, CLIP
from clip.visualize import (
    plot_ablation_results,
    plot_scaling_curves,
    plot_loss_comparison,
    save_metrics,
)


# ---------------------------------------------------------------------- #
#  Helpers                                                                 #
# ---------------------------------------------------------------------- #

def _run_cmd(cmd: list[str]) -> bool:
    """Run a subprocess, printing its output live. Return True on success."""
    print(f"  $ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=os.getcwd())
    return result.returncode == 0


def _train_and_eval(config_name: str, loss_type: str, output_dir: str,
                    extra_args: list[str] | None = None) -> dict | None:
    """Train + evaluate one experiment. Return eval metrics or None on failure."""
    exp_name = f"{config_name}_{loss_type}"
    exp_dir  = os.path.join(output_dir, exp_name)

    # Train
    cmd = [
        sys.executable, "train.py",
        "--config", config_name,
        "--loss", loss_type,
        "--output-dir", output_dir,
        "--experiment-name", exp_name,
    ]
    if extra_args:
        cmd.extend(extra_args)

    print(f"\n{'='*60}")
    print(f"  Training: {config_name}  |  Loss: {loss_type}")
    print(f"{'='*60}")

    if not _run_cmd(cmd):
        print(f"  ✗ Training failed for {exp_name}")
        return None

    # Evaluate
    eval_cmd = [
        sys.executable, "evaluate.py",
        "--checkpoint", exp_dir,
        "--visualize",
    ]
    _run_cmd(eval_cmd)

    # Load & return metrics
    for path in [
        os.path.join(exp_dir, "eval_metrics.json"),
        os.path.join(exp_dir, "training_metrics.json"),
    ]:
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            return data

    return None


# ---------------------------------------------------------------------- #
#  Experiment 1: Ablation Study                                            #
# ---------------------------------------------------------------------- #

def ablation_study(args):
    """Compare tiny → small → base on FashionMNIST with InfoNCE loss."""
    print(f"\n{'#'*60}")
    print("  EXPERIMENT 1: ABLATION STUDY (Model Size)")
    print(f"{'#'*60}")

    configs  = ["tiny", "small", "base"]
    out_dir  = os.path.join(args.output_dir, "ablation")
    results  = {}
    presets  = {"tiny": CLIPConfig.tiny, "small": CLIPConfig.small, "base": CLIPConfig.base}

    for cfg in configs:
        metrics = _train_and_eval(cfg, "infonce", out_dir)
        if metrics and "classification" in metrics:
            n_params = CLIP(presets[cfg]()).count_parameters()["total"]
            results[cfg] = {
                "accuracy": metrics["classification"]["top1_accuracy"],
                "top5_accuracy": metrics["classification"]["top5_accuracy"],
                "parameters": n_params,
            }

    if results:
        plot_ablation_results(
            results,
            save_path=os.path.join(out_dir, "ablation_results.png"),
            title="Ablation Study: Model Size vs Accuracy",
        )
        save_metrics(results, os.path.join(out_dir, "ablation_summary.json"))
        _print_summary("Ablation", results)

    return results


# ---------------------------------------------------------------------- #
#  Experiment 2: Loss Function Comparison                                  #
# ---------------------------------------------------------------------- #

def loss_comparison(args):
    """Compare InfoNCE, SigLIP, and Triplet loss on the same model size."""
    print(f"\n{'#'*60}")
    print("  EXPERIMENT 2: LOSS FUNCTION COMPARISON")
    print(f"{'#'*60}")

    loss_types = ["infonce", "siglip", "triplet"]
    cfg_name   = args.config
    out_dir    = os.path.join(args.output_dir, "loss_comparison")
    results    = {}
    loss_curves: dict[str, list[float]] = {}

    for loss_type in loss_types:
        metrics = _train_and_eval(cfg_name, loss_type, out_dir)
        if metrics:
            # Might be eval_metrics or training_metrics
            if "classification" in metrics:
                results[loss_type] = {
                    "accuracy": metrics["classification"]["top1_accuracy"],
                    "top5_accuracy": metrics["classification"]["top5_accuracy"],
                }
            # Try loading training curves separately
            curves_path = os.path.join(
                out_dir, f"{cfg_name}_{loss_type}", "training_metrics.json"
            )
            if os.path.exists(curves_path):
                with open(curves_path) as f:
                    train_data = json.load(f)
                if "epoch_losses" in train_data:
                    loss_curves[loss_type] = train_data["epoch_losses"]
                if "classification" not in metrics:
                    results[loss_type] = {
                        "accuracy": 0,
                        "final_loss": train_data.get("final_loss"),
                    }

    if results:
        plot_ablation_results(
            results,
            save_path=os.path.join(out_dir, "loss_comparison_accuracy.png"),
            title="Loss Function Comparison (Accuracy)",
        )
        save_metrics(results, os.path.join(out_dir, "comparison_summary.json"))
        _print_summary("Loss Comparison", results)

    if loss_curves:
        plot_loss_comparison(
            loss_curves,
            save_path=os.path.join(out_dir, "loss_curves_overlay.png"),
        )

    return results


# ---------------------------------------------------------------------- #
#  Experiment 3: Scaling Analysis                                          #
# ---------------------------------------------------------------------- #

def scaling_analysis(args):
    """Plot parameter count vs accuracy scaling curve."""
    print(f"\n{'#'*60}")
    print("  EXPERIMENT 3: SCALING ANALYSIS")
    print(f"{'#'*60}")

    configs    = ["tiny", "small", "base"]
    presets    = {"tiny": CLIPConfig.tiny, "small": CLIPConfig.small, "base": CLIPConfig.base}
    out_dir    = os.path.join(args.output_dir, "scaling")
    results    = {}
    param_list = []
    acc_list   = []

    for cfg in configs:
        n_params = CLIP(presets[cfg]()).count_parameters()["total"]
        metrics  = _train_and_eval(cfg, "infonce", out_dir)
        if metrics and "classification" in metrics:
            acc = metrics["classification"]["top1_accuracy"]
            param_list.append(n_params)
            acc_list.append(acc)
            results[cfg] = {"parameters": n_params, "accuracy": acc}

    if param_list:
        plot_scaling_curves(
            param_list, acc_list,
            save_path=os.path.join(out_dir, "scaling_curve.png"),
        )
        save_metrics(results, os.path.join(out_dir, "scaling_summary.json"))
        _print_summary("Scaling", results)

    return results


# ---------------------------------------------------------------------- #
#  Pretty-print                                                            #
# ---------------------------------------------------------------------- #

def _print_summary(name: str, results: dict):
    print(f"\n{'─'*50}")
    print(f"  {name} Summary")
    print(f"{'─'*50}")
    for key, val in results.items():
        print(f"  {key:>12s}: {val}")


# ---------------------------------------------------------------------- #
#  Main                                                                    #
# ---------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser(description="Run CLIP experiments")
    p.add_argument("--experiment", required=True,
                   choices=["ablation", "loss_comparison", "scaling", "all"])
    p.add_argument("--config", default="small",
                   help="Preset for loss comparison (default: small)")
    p.add_argument("--output-dir", default="experiments")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    combined = {}

    if args.experiment in ("ablation", "all"):
        combined["ablation"] = ablation_study(args)

    if args.experiment in ("loss_comparison", "all"):
        combined["loss_comparison"] = loss_comparison(args)

    if args.experiment in ("scaling", "all"):
        combined["scaling"] = scaling_analysis(args)

    save_metrics(combined, os.path.join(args.output_dir, "all_results.json"))

    print(f"\n{'='*60}")
    print("  ALL EXPERIMENTS COMPLETE")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

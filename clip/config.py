"""
Configuration system for CLIP model variants and experiments.

Provides dataclass-based configs with named presets (tiny, small, base)
for rapid experimentation and reproducible ablation studies.
"""

from dataclasses import dataclass, field, asdict
from typing import Tuple
import json
import copy


@dataclass
class VisionConfig:
    """Configuration for the Vision Transformer (ViT) encoder."""
    width: int = 64
    img_size: Tuple[int, int] = (28, 28)
    patch_size: Tuple[int, int] = (7, 7)
    n_channels: int = 1
    n_layers: int = 6
    n_heads: int = 8
    mlp_ratio: int = 4


@dataclass
class TextConfig:
    """Configuration for the Text Transformer encoder."""
    vocab_size: int = 256
    width: int = 64
    max_seq_length: int = 64
    n_layers: int = 6
    n_heads: int = 8
    mlp_ratio: int = 4


@dataclass
class TrainingConfig:
    """Configuration for training hyperparameters."""
    lr: float = 1e-3
    epochs: int = 20
    batch_size: int = 128
    weight_decay: float = 1e-4
    warmup_steps: int = 100
    use_amp: bool = False
    grad_clip: float = 1.0
    seed: int = 42


@dataclass
class CLIPConfig:
    """Complete CLIP model configuration.

    Bundles vision, text, and training configs together with model-level
    settings (embedding dimension, loss function, dataset).

    Use the named constructors for standard presets::

        config = CLIPConfig.tiny()   # matches the blog post
        config = CLIPConfig.base()   # larger model for experiments
    """

    emb_dim: int = 128
    temperature_init: float = 0.07
    loss_type: str = "infonce"        # "infonce" | "siglip" | "triplet"
    dataset: str = "fashion_mnist"    # "fashion_mnist" | "cifar10"

    vision: VisionConfig = field(default_factory=VisionConfig)
    text: TextConfig = field(default_factory=TextConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    # ------------------------------------------------------------------ #
    #  Serialization                                                      #
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        """Save configuration to a JSON file."""
        data = asdict(self)
        # Convert tuples to lists for JSON compatibility
        data["vision"]["img_size"] = list(data["vision"]["img_size"])
        data["vision"]["patch_size"] = list(data["vision"]["patch_size"])
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "CLIPConfig":
        """Load configuration from a JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        v = data.pop("vision")
        v["img_size"] = tuple(v["img_size"])
        v["patch_size"] = tuple(v["patch_size"])
        t = data.pop("text")
        tr = data.pop("training")
        return cls(
            vision=VisionConfig(**v),
            text=TextConfig(**t),
            training=TrainingConfig(**tr),
            **data,
        )

    # ------------------------------------------------------------------ #
    #  Named presets — FashionMNIST                                       #
    # ------------------------------------------------------------------ #
    @classmethod
    def tiny(cls) -> "CLIPConfig":
        """Tiny preset (≈15 K params) — matches the blog post exactly."""
        return cls(
            emb_dim=32,
            vision=VisionConfig(
                width=9, img_size=(28, 28), patch_size=(14, 14),
                n_channels=1, n_layers=3, n_heads=3,
            ),
            text=TextConfig(
                vocab_size=256, width=32, max_seq_length=32,
                n_layers=4, n_heads=8,
            ),
            training=TrainingConfig(lr=1e-3, epochs=10, batch_size=128),
        )

    @classmethod
    def small(cls) -> "CLIPConfig":
        """Small preset (≈200 K params) — good balance of speed and quality."""
        return cls(
            emb_dim=64,
            vision=VisionConfig(
                width=48, img_size=(28, 28), patch_size=(7, 7),
                n_channels=1, n_layers=4, n_heads=8,
            ),
            text=TextConfig(
                vocab_size=256, width=64, max_seq_length=48,
                n_layers=4, n_heads=8,
            ),
            training=TrainingConfig(lr=5e-4, epochs=15, batch_size=128),
        )

    @classmethod
    def base(cls) -> "CLIPConfig":
        """Base preset (≈1 M params) — full experiment quality."""
        return cls(
            emb_dim=128,
            vision=VisionConfig(
                width=128, img_size=(28, 28), patch_size=(7, 7),
                n_channels=1, n_layers=6, n_heads=8,
            ),
            text=TextConfig(
                vocab_size=256, width=128, max_seq_length=64,
                n_layers=6, n_heads=8,
            ),
            training=TrainingConfig(
                lr=3e-4, epochs=20, batch_size=128, weight_decay=1e-4,
            ),
        )

    # ------------------------------------------------------------------ #
    #  Named presets — CIFAR-10                                           #
    # ------------------------------------------------------------------ #
    @classmethod
    def cifar10_small(cls) -> "CLIPConfig":
        """Small preset for CIFAR-10 (32×32 RGB)."""
        return cls(
            emb_dim=64,
            dataset="cifar10",
            vision=VisionConfig(
                width=48, img_size=(32, 32), patch_size=(8, 8),
                n_channels=3, n_layers=4, n_heads=8,
            ),
            text=TextConfig(
                vocab_size=256, width=64, max_seq_length=48,
                n_layers=4, n_heads=8,
            ),
            training=TrainingConfig(lr=5e-4, epochs=20, batch_size=128),
        )

    @classmethod
    def cifar10_base(cls) -> "CLIPConfig":
        """Base preset for CIFAR-10 (32×32 RGB)."""
        return cls(
            emb_dim=128,
            dataset="cifar10",
            vision=VisionConfig(
                width=128, img_size=(32, 32), patch_size=(8, 8),
                n_channels=3, n_layers=6, n_heads=8,
            ),
            text=TextConfig(
                vocab_size=256, width=128, max_seq_length=64,
                n_layers=6, n_heads=8,
            ),
            training=TrainingConfig(
                lr=3e-4, epochs=25, batch_size=128, weight_decay=1e-4,
            ),
        )

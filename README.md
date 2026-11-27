# Building CLIP from Scratch with PyTorch

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Medium](https://img.shields.io/badge/Medium-Blog%20Post-00ab6c.svg)](https://medium.com/@satyamvatsa810/building-clip-from-scratch-with-pytorch-a-step-by-step-guide-to-vision-language-models-56adba1c4112)

A modular, from-scratch PyTorch implementation of **CLIP (Contrastive Language–Image Pre-training)**, accompanying the Medium article:
> **[Building CLIP from Scratch with PyTorch: A Step-by-Step Guide to Vision-Language Models](https://medium.com/@satyamvatsa810/building-clip-from-scratch-with-pytorch-a-step-by-step-guide-to-vision-language-models-56adba1c4112)**

Beyond reproducing the blog's minimal FashionMNIST CLIP model, this repository extends the implementation into a research-ready benchmark supporting **multiple contrastive objectives** (InfoNCE, SigLIP, Triplet), **model scaling presets** (`tiny`, `small`, `base`), **multi-dataset support** (FashionMNIST, CIFAR-10), **retrieval & zero-shot evaluation**, and **embedding visualizations** (t-SNE, similarity heatmaps).

---

## Architecture Overview

```text
  Image (B, C, H, W)                          Text (B, seq_len)
        │                                            │
        ▼                                            ▼
  Conv2d Patch Embedding                      Token Embedding (UTF-8 bytes)
        │                                            │
        ▼                                            ▼
  Prepend [CLS] + Sinusoidal PE               + Sinusoidal PE
        │                                            │
        ▼                                            ▼
  Transformer Encoder × L_v                   Transformer Encoder × L_t (masked)
        │                                            │
        ▼                                            ▼
  Extract [CLS] Token                         Extract [EOT] Token
        │                                            │
        ▼                                            ▼
  Linear Projection + L2 Norm                 Linear Projection + L2 Norm
        │                                            │
        └──────────────► [N × N] Cosine ◄────────────┘
                           Similarity
                               │
                               ▼
              Contrastive Loss (InfoNCE / SigLIP / Triplet)
```

---

## Project Structure

```text
clip/
├── __init__.py          # Package exports
├── config.py            # Dataclass configs & presets (tiny, small, base, cifar10_*)
├── modules.py           # Sinusoidal PositionalEmbedding, AttentionHead, MHA, Pre-LN Transformer
├── tokenizer.py         # Byte-level UTF-8 tokenizer with SOT/EOT/PAD tokens
├── image_encoder.py     # Custom Vision Transformer (ViT) encoder
├── text_encoder.py      # Masked Transformer text encoder with EOT pooling
├── losses.py            # InfoNCE, SigLIP, and Triplet hard-negative losses
├── model.py             # CLIP wrapper combining encoders + contrastive objectives
├── dataset.py           # FashionMNIST & CIFAR-10 datasets with caption templates
└── visualize.py         # Training curves, similarity heatmaps, t-SNE, scaling plots
notebooks/
├── CLIP_from_Scratch_Blog_Reproduction.ipynb   # Exact Medium blog walkthrough
└── CLIP_Research_Experiments.ipynb             # Full Tier-3 ablation, loss & scaling suite
docs/
└── TECHNICAL_REPORT.md  # Technical report documenting methodology & experiments
tests/
└── test_clip.py         # Unit & smoke tests for all components
train.py                 # CLI training script
evaluate.py              # Top-1 / Top-5 accuracy, R@1 / R@5 / R@10 retrieval & plots
inference.py             # Zero-shot open-vocabulary classification demo
run_experiments.py       # Automated ablation, loss comparison, and scaling runner
```

---

## Model Presets

| Preset | Dataset | Image Width / Layers / Heads | Text Width / Layers / Heads | Emb Dim | Loss |
|--------|---------|------------------------------|-----------------------------|---------|------|
| `tiny` *(Blog)* | FashionMNIST | 9 / 3 / 3 | 32 / 4 / 8 | 32 | InfoNCE |
| `small` | FashionMNIST | 48 / 4 / 8 | 64 / 4 / 8 | 64 | InfoNCE |
| `base` | FashionMNIST | 128 / 6 / 8 | 128 / 6 / 8 | 128 | InfoNCE |
| `cifar10_small` | CIFAR-10 | 48 / 4 / 8 | 64 / 4 / 8 | 64 | InfoNCE |
| `cifar10_base` | CIFAR-10 | 128 / 6 / 8 | 128 / 6 / 8 | 128 | InfoNCE |

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/Satyam810/Building-CLIP-From-Scratch.git
cd Building-CLIP-From-Scratch
pip install -r requirements.txt
pip install -e .
```

### 2. Train a Model

```bash
# Reproduce the blog post configuration (tiny preset on FashionMNIST)
python train.py --config tiny --loss infonce

# Train the larger base model with SigLIP loss
python train.py --config base --loss siglip --epochs 20

# Train on CIFAR-10
python train.py --config cifar10_small --loss infonce
```

### 3. Evaluate & Visualize

```bash
python evaluate.py --checkpoint checkpoints/tiny_infonce_YYYYMMDD_HHMMSS --visualize
```

Outputs `eval_metrics.json` (Top-1, Top-5, per-class accuracy, R@1, R@5, R@10), `tsne_images.png`, and `similarity_matrix.png`.

### 4. Zero-Shot Inference

```bash
python inference.py --checkpoint checkpoints/tiny_infonce_YYYYMMDD_HHMMSS --index 1000
```

### 5. Run Full Research Experiments

```bash
# Run ablation study, loss comparison (InfoNCE vs SigLIP vs Triplet), and scaling analysis
python run_experiments.py --experiment all --output-dir experiments
```

---

## Google Colab Execution

You can run both the blog reproduction and the full research experiment suite directly on a Colab GPU:

1. Upload or clone this repository into Google Colab.
2. Open [`notebooks/CLIP_from_Scratch_Blog_Reproduction.ipynb`](notebooks/CLIP_from_Scratch_Blog_Reproduction.ipynb) for the step-by-step blog walkthrough.
3. Open [`notebooks/CLIP_Research_Experiments.ipynb`](notebooks/CLIP_Research_Experiments.ipynb) to run all ablations, loss comparisons, scaling curves, and CIFAR-10 benchmarks, and export the generated figures & JSON summaries.

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## References

- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP, ICML 2021)
- Zhai et al., *Sigmoid Loss for Language Image Pre-Training* (SigLIP, ICCV 2023)
- Vaswani et al., *Attention Is All You Need* (NeurIPS 2017)
- Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (ViT, ICLR 2021)

## License

MIT License — see [LICENSE](LICENSE).

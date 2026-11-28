# Technical Report: Building and Benchmarking CLIP from Scratch

**Author:** Satyam Kumar  
**Companion Article:** [Building CLIP from Scratch with PyTorch: A Step-by-Step Guide to Vision-Language Models](https://medium.com/@satyamvatsa810/building-clip-from-scratch-with-pytorch-a-step-by-step-guide-to-vision-language-models-56adba1c4112)

---

## 1. Abstract

Contrastive Language–Image Pre-training (CLIP) learns aligned multimodal representations by jointly training an image encoder and a text encoder to maximize cosine similarity for matching image–text pairs while minimizing similarity for mismatched pairs. In this work, we implement CLIP from scratch in PyTorch—including sinusoidal positional encodings, scaled dot-product multi-head attention, a Vision Transformer (ViT) image encoder, and a masked Transformer text encoder—and conduct controlled experiments across model scales (`tiny`, `small`, `base`), contrastive objectives (**InfoNCE**, **SigLIP**, **Triplet**), and datasets (**FashionMNIST**, **CIFAR-10**).

---

## 2. Architecture & Implementation Details

### 2.1 Shared Transformer Blocks (`clip/modules.py`)
- **Sinusoidal Positional Embedding:** Fixed sine/cosine encodings registered as non-trainable buffers (`register_buffer`).
- **Multi-Head Attention:** Parallel scaled dot-product attention heads (`Q K^T / sqrt(d_k)`) with `-inf` padding mask support and linear output projection.
- **Pre-LN Transformer Encoder:** LayerNorm applied prior to both Multi-Head Attention and the 2-layer GELU MLP (`mlp_ratio=4`), stabilized with residual connections.

### 2.2 Modality Encoders
- **Image Encoder (`clip/image_encoder.py`):** Splits `(C, H, W)` images into non-overlapping patches via `Conv2d(kernel_size=patch_size, stride=patch_size)`, prepends a learnable `[CLS]` token, passes through `L_v` Transformer blocks, applies post-LayerNorm to the `[CLS]` token, projects to `emb_dim`, and L2-normalizes.
- **Text Encoder (`clip/text_encoder.py`):** Uses a UTF-8 byte-level tokenizer (`vocab_size=256`, `SOT=chr(2)`, `EOT=chr(3)`, `PAD=chr(0)`), passes through `L_t` masked Transformer blocks, extracts the `[EOT]` token representation (last non-padding index), projects to `emb_dim`, and L2-normalizes.

### 2.3 Contrastive Objectives (`clip/losses.py`)
1. **InfoNCE (Radford et al., 2021):** Symmetric cross-entropy over temperature-scaled `[N, N]` cosine similarity logits with learnable log-temperature initialized to `log(1 / 0.07)`.
2. **SigLIP (Zhai et al., 2023):** Pairwise sigmoid binary classification (`+1` diagonal, `-1` off-diagonal) with learnable temperature and bias, avoiding global batch-level softmax normalization.
3. **Triplet Margin Loss:** Online hard-negative mining within each batch enforcing a cosine similarity margin `m = 0.2`.

---

## 3. Experimental Setup

Run all experiments via:
```bash
python run_experiments.py --experiment all --output-dir experiments
```
or interactively in Google Colab via `notebooks/CLIP_Research_Experiments.ipynb`.

### 3.1 Model Configurations
| Preset | Dataset | Image Size / Patch | ViT (W / L / H) | Text (W / L / H) | Emb Dim |
|--------|---------|--------------------|-----------------|------------------|---------|
| `tiny` | FashionMNIST | 28×28 / 14×14 | 9 / 3 / 3 | 32 / 4 / 8 | 32 |
| `small` | FashionMNIST | 28×28 / 7×7 | 48 / 4 / 8 | 64 / 4 / 8 | 64 |
| `base` | FashionMNIST | 28×28 / 7×7 | 128 / 6 / 8 | 128 / 6 / 8 | 128 |
| `cifar10_small` | CIFAR-10 | 32×32 / 8×8 | 48 / 4 / 8 | 64 / 4 / 8 | 64 |
| `cifar10_base` | CIFAR-10 | 32×32 / 8×8 | 128 / 6 / 8 | 128 / 6 / 8 | 128 |

---

## 4. Results *(NVIDIA Tesla T4)*

### 4.1 Model Scaling & Ablation (FashionMNIST, InfoNCE)
| Model | Parameters | Top-1 Acc (%) | Top-5 Acc (%) | R@1 (%) | Training Time (s) |
|-------|------------|---------------|---------------|---------|-------------------|
| `tiny` | 65,453 | 84.18 | 99.58 | 84.18 | 476 |
| `small` | 339,250 | 88.55 | 99.86 | 88.55 | 919 |
| `base` | 2,451,842 | 88.98 | 99.67 | 88.98 | 1,755 |

### 4.2 Contrastive Loss Comparison (FashionMNIST, `small`)
| Loss Function | Top-1 Acc (%) | Top-5 Acc (%) | Final Train Loss |
|---------------|---------------|---------------|------------------|
| InfoNCE | 88.59 | 99.77 | 2.8019 |
| SigLIP | 88.14 | 99.73 | 3.8453 |
| Triplet | 27.18 | 82.49 | 0.2000 |

### 4.3 Generalization to RGB Natural Images (CIFAR-10)
| Model | Loss | Top-1 Acc (%) | Top-5 Acc (%) |
|-------|------|---------------|---------------|
| `cifar10_small` | InfoNCE | 58.78 | 94.63 |
| `cifar10_base` | InfoNCE | 61.08 | 94.89 |

---

## 5. Qualitative Analysis & Figures

Generated automatically by `evaluate.py --visualize` and `run_experiments.py` (saved in [`assets/plots/`](../assets/plots/)):
- [`loss_curves_overlay.png`](../assets/plots/loss_curves_overlay.png) — InfoNCE vs. SigLIP vs. Triplet convergence
- [`ablation_results.png`](../assets/plots/ablation_results.png) — Model size ablation bar chart
- [`scaling_curve.png`](../assets/plots/scaling_curve.png) — Log-parameter count vs. Top-1 accuracy
- [`loss_comparison_accuracy.png`](../assets/plots/loss_comparison_accuracy.png) — Loss function Top-1 accuracy comparison
- [`cifar10_base_tsne.png`](../assets/plots/cifar10_base_tsne.png) — 2D t-SNE projection of learned CIFAR-10 image embeddings
- [`cifar10_base_similarity_matrix.png`](../assets/plots/cifar10_base_similarity_matrix.png) — Image–text cosine similarity heatmap across CIFAR-10 classes

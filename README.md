<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img src="assets/hero-light.svg" alt="Building CLIP from Scratch — image patches and text tokens converging into a shared embedding space" width="900">
</picture>

<br/>

A from-scratch PyTorch implementation of **CLIP** — custom Vision Transformer, masked Transformer text encoder, byte-level tokenizer, and three contrastive objectives (**InfoNCE**, **SigLIP**, **Triplet**) — with zero dependency on `transformers` or pretrained weights.

**Read the full walkthrough:** [Building CLIP from Scratch with PyTorch (Medium)](https://medium.com/@satyamvatsa810/building-clip-from-scratch-with-pytorch-a-step-by-step-guide-to-vision-language-models-56adba1c4112)

<br/>

<a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/></a>
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge" alt="MIT License"/></a>
<a href="https://medium.com/@satyamvatsa810/building-clip-from-scratch-with-pytorch-a-step-by-step-guide-to-vision-language-models-56adba1c4112"><img src="https://img.shields.io/badge/Medium-Article-000000?style=for-the-badge&logo=medium&logoColor=white" alt="Medium Article"/></a>
<a href="https://colab.research.google.com/github/Satyam810/Building-CLIP-From-Scratch/blob/main/notebooks/CLIP_Research_Experiments.ipynb"><img src="https://img.shields.io/badge/Colab-Experiments-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab"/></a>

</div>

---

## Core Mechanism

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/similarity-matrix-dark.svg">
  <img src="assets/similarity-matrix-light.svg" alt="Animated similarity matrix — diagonal pairs align during training" width="400">
</picture>

</div>

A batch of $B$ images and their captions are projected into a shared, L2-normalized embedding space. Multiplying them produces a $B \times B$ cosine similarity matrix — training pushes the matching diagonal pairs up and all $B^2 - B$ off-diagonal pairs down.

---

## Architecture & Objectives

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <img src="assets/architecture-light.svg" alt="CLIP architecture — ViT image encoder and masked Transformer text encoder converging into contrastive loss" width="900">
</picture>

</div>

- **Vision Encoder** ([`clip/image_encoder.py`](clip/image_encoder.py)) — `Conv2d` patchify (`kernel_size = stride = patch_size`), learnable `[CLS]` token, sinusoidal positional encodings, and Pre-LN Transformer blocks ([`clip/modules.py`](clip/modules.py)).
- **Text Encoder** ([`clip/text_encoder.py`](clip/text_encoder.py)) — Byte-level UTF-8 tokenizer with `[SOT]`/`[EOT]` framing ([`clip/tokenizer.py`](clip/tokenizer.py)), causal/padding attention mask, and **`[EOT]` pooling** at the final non-padding token.

All three contrastive objectives share the same training loop in [`clip/losses.py`](clip/losses.py):

| Objective | Formulation | Key Property |
|---|---|---|
| **InfoNCE** ([Radford et al., 2021](https://arxiv.org/abs/2103.00020)) | $`\mathcal{L}_{\text{InfoNCE}} = \frac{1}{2}\left[\text{CE}(\mathbf{S} e^\tau, \mathbf{y}) + \text{CE}(\mathbf{S}^T e^\tau, \mathbf{y})\right]`$ | Symmetric batch softmax; learnable temperature $`\tau`$ |
| **SigLIP** ([Zhai et al., 2023](https://arxiv.org/abs/2303.15343)) | $`\mathcal{L}_{\text{SigLIP}} = -\frac{1}{N}\sum_{i,j}\log\sigma\bigl(y_{ij}(s_{ij} e^\tau + b)\bigr)`$ | Pairwise binary loss ($`y_{ij} \in \{+1,-1\}`$); no global softmax |
| **Triplet** | $`\mathcal{L}_{\text{Triplet}} = \text{ReLU}\bigl(\text{sim}_{\text{hard-neg}} - \text{sim}_{\text{pos}} + m\bigr)`$ | Online hardest-negative mining with margin $`m = 0.2`$ |

<div align="center">
  <img src="assets/plots/loss_curves_overlay.png" alt="Training loss curves comparing InfoNCE, SigLIP, and Triplet on FashionMNIST" width="680">
</div>

---

## Zero-Shot Open-Vocabulary Inference

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/zeroshot-dark.svg">
  <img src="assets/zeroshot-light.svg" alt="Zero-shot open-vocabulary inference flow" width="820">
</picture>

</div>

At inference time, arbitrary text prompts are encoded once and ranked by cosine similarity against any query image ([`inference.py`](inference.py)):

```bash
python inference.py --checkpoint checkpoints/small_infonce --custom-labels "ankle boot" sneaker sandal handbag
```

---

## Empirical Results

All experiments below were run on a single **NVIDIA Tesla T4** via [`notebooks/CLIP_Research_Experiments.ipynb`](notebooks/CLIP_Research_Experiments.ipynb).

### 1. Model Scaling (FashionMNIST, InfoNCE)

| Preset | Params | Top-1 Acc | Top-5 Acc | R@1 | Time |
|---|---:|---:|---:|---:|---:|
| `tiny` | 65,453 | **84.18%** | 99.58% | 84.18% | 476s |
| `small` | 339,250 | **88.55%** | 99.86% | 88.55% | 919s |
| `base` | 2,451,842 | **88.98%** | 99.67% | 88.98% | 1,755s |

<div align="center">
  <img src="assets/plots/ablation_results.png" alt="Model size ablation results on FashionMNIST" width="48%">
  <img src="assets/plots/scaling_curve.png" alt="Parameter count vs zero-shot Top-1 accuracy scaling curve" width="48%">
</div>

### 2. Contrastive Loss Comparison (`small` preset, FashionMNIST)

| Loss | Top-1 Acc | Top-5 Acc | R@1 | Final Loss | Time |
|---|---:|---:|---:|---:|---:|
| **InfoNCE** | **88.59%** | 99.77% | 88.59% | 2.8019 | 912s |
| **SigLIP** | **88.14%** | 99.73% | 88.14% | 3.8453 | 903s |
| **Triplet** | 27.18% | 82.49% | 27.15% | 0.2000 | 907s |

<div align="center">
  <img src="assets/plots/loss_comparison_accuracy.png" alt="Zero-shot accuracy comparison across InfoNCE, SigLIP, and Triplet" width="580">
</div>

### 3. CIFAR-10 Generalization (InfoNCE)

| Preset | Params | Top-1 Acc | Top-5 Acc | R@1 | Time |
|---|---:|---:|---:|---:|---:|
| `cifar10_small` | 346,114 | **58.78%** | 94.63% | 58.78% | 1,144s |
| `cifar10_base` | 2,470,146 | **61.08%** | 94.89% | 61.08% | 1,955s |

<div align="center">
  <img src="assets/plots/cifar10_base_tsne.png" alt="t-SNE projection of CIFAR-10 base image embeddings" width="48%">
  <img src="assets/plots/cifar10_base_similarity_matrix.png" alt="Image-text cosine similarity matrix on CIFAR-10 base" width="48%">
</div>

**Key Findings:**
- **Scaling saturates early on 28×28 grayscale:** `tiny` → `small` adds +4.37% Top-1, while a 7× jump to `base` adds only +0.43%.
- **Hard-negative Triplet collapses without semi-hard filtering:** `small_triplet` stalled at `loss = 0.2000` (the exact margin $m = 0.2$), whereas InfoNCE (88.59%) and SigLIP (88.14%) converged within 0.45% of each other.
- **RGB natural images expose caption bottlenecks:** Without data augmentation or prompt ensembles, `cifar10_base` reaches 61.08% Top-1 (94.89% Top-5), cleanly separating distinct classes (`ship`, `airplane`) while overlapping on fine-grained pairs (`cat`, `dog`).

---

## Presets & Quickstart

Exact parameter counts computed directly from [`clip/config.py`](clip/config.py):

| Preset | Dataset | Input / Patch | Vision (W/L/H) | Text (W/L/H) | Params |
|---|---|---|---|---|---:|
| `tiny` | FashionMNIST | 28×28 / 14×14 | 9 / 3 / 3 | 32 / 4 / 8 | **65,453** |
| `small` | FashionMNIST | 28×28 / 7×7 | 48 / 4 / 8 | 64 / 4 / 8 | **339,250** |
| `base` | FashionMNIST | 28×28 / 7×7 | 128 / 6 / 8 | 128 / 6 / 8 | **2,451,842** |
| `cifar10_small` | CIFAR-10 | 32×32 / 8×8 | 48 / 4 / 8 | 64 / 4 / 8 | **346,114** |
| `cifar10_base` | CIFAR-10 | 32×32 / 8×8 | 128 / 6 / 8 | 128 / 6 / 8 | **2,470,146** |

```bash
git clone https://github.com/Satyam810/Building-CLIP-From-Scratch.git && cd Building-CLIP-From-Scratch
pip install -r requirements.txt && pip install -e .

python train.py --config small --loss infonce                 # Train a preset
python evaluate.py --checkpoint checkpoints/small_infonce --visualize
python run_experiments.py --experiment all                    # Full ablation + loss + CIFAR-10 suite
python -m unittest discover -s tests -v                       # Run unit tests (7 tests)
```

| Notebook | Purpose | Link |
|---|---|---|
| Blog Walkthrough | Reproduces the `tiny` preset from the Medium article | [![Colab](https://img.shields.io/badge/Colab-Walkthrough-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Satyam810/Building-CLIP-From-Scratch/blob/main/notebooks/CLIP_from_Scratch_Blog_Reproduction.ipynb) |
| Research Experiments | Runs the full scaling, loss, and CIFAR-10 benchmarks | [![Colab](https://img.shields.io/badge/Colab-Experiments-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Satyam810/Building-CLIP-From-Scratch/blob/main/notebooks/CLIP_Research_Experiments.ipynb) |

---

## Documentation & Citation

- **Architecture & Experiment Log:** [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md)
- **Contributing:** [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md)

```bibtex
@misc{kumar2026clipscratch,
  author       = {Satyam Kumar},
  title        = {Building CLIP from Scratch with PyTorch},
  year         = {2026},
  howpublished = {\url{https://github.com/Satyam810/Building-CLIP-From-Scratch}},
  note         = {Article: \url{https://medium.com/@satyamvatsa810/building-clip-from-scratch-with-pytorch-a-step-by-step-guide-to-vision-language-models-56adba1c4112}}
}
```

<div align="center">

MIT License © 2026 [Satyam Kumar](https://github.com/Satyam810) · [Medium Article](https://medium.com/@satyamvatsa810/building-clip-from-scratch-with-pytorch-a-step-by-step-guide-to-vision-language-models-56adba1c4112) · [Colab Experiments](https://colab.research.google.com/github/Satyam810/Building-CLIP-From-Scratch/blob/main/notebooks/CLIP_Research_Experiments.ipynb)

</div>

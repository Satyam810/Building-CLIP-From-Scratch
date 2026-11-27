<div align="center">

<!-- Animated Typing Header -->
<a href="https://github.com/Satyam810/Building-CLIP-From-Scratch">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=28&duration=3000&pause=1000&color=3B82F6&center=true&vCenter=true&multiline=true&repeat=true&width=780&height=95&lines=Building+CLIP+from+Scratch+with+PyTorch;Vision-Language+Pre-Training+%E2%80%A2+Ablations+%E2%80%A2+Zero-Shot+Eval" alt="Typing SVG" />
</a>

<p align="center">
  <strong>A clean, modular, research-grade PyTorch implementation of Contrastive Language–Image Pre-training (CLIP)</strong><br/>
  Built from first principles — custom ViT, masked Transformer text encoder, InfoNCE / SigLIP / Triplet objectives, and full scaling benchmarks.
</p>

<p align="center">
  <strong>Companion Article:</strong>
  <a href="https://medium.com/@satyamvatsa810/building-clip-from-scratch-with-pytorch-a-step-by-step-guide-to-vision-language-models-56adba1c4112">
    Building CLIP from Scratch with PyTorch: A Step-by-Step Guide to Vision-Language Models (Medium)
  </a>
</p>

<!-- Badges -->
<p align="center">
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge" alt="MIT License"/></a>
  <a href="https://medium.com/@satyamvatsa810/building-clip-from-scratch-with-pytorch-a-step-by-step-guide-to-vision-language-models-56adba1c4112"><img src="https://img.shields.io/badge/Medium-Read%20the%20Article-000000?style=for-the-badge&logo=medium&logoColor=white" alt="Medium Article"/></a>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/Satyam810/Building-CLIP-From-Scratch/blob/main/notebooks/CLIP_from_Scratch_Blog_Reproduction.ipynb">
    <img src="https://img.shields.io/badge/Colab-Blog%20Reproduction-F9AB00?style=flat-square&logo=googlecolab&logoColor=white" alt="Open Blog Reproduction in Colab"/>
  </a>
  <a href="https://colab.research.google.com/github/Satyam810/Building-CLIP-From-Scratch/blob/main/notebooks/CLIP_Research_Experiments.ipynb">
    <img src="https://img.shields.io/badge/Colab-Tier--3%20Research%20Suite-F9AB00?style=flat-square&logo=googlecolab&logoColor=white" alt="Open Research Suite in Colab"/>
  </a>
  <img src="https://img.shields.io/github/stars/Satyam810/Building-CLIP-From-Scratch?style=flat-square&color=3B82F6" alt="GitHub Stars"/>
  <img src="https://img.shields.io/github/last-commit/Satyam810/Building-CLIP-From-Scratch?style=flat-square&color=8B5CF6" alt="Last Commit"/>
</p>

</div>

---

## Table of Contents

- [Highlights](#highlights)
- [Architecture & Tensor Flow](#architecture--tensor-flow)
- [Contrastive Learning & Batch Similarity](#contrastive-learning--batch-similarity)
- [Model Presets](#model-presets)
- [Experimental Benchmarks](#experimental-benchmarks)
- [Quick Start](#quick-start)
- [CLI Reference](#cli-reference)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Citation & References](#citation--references)

---

## Highlights

- **100% From-Scratch PyTorch:** No `transformers` or `open_clip` wrappers — sinusoidal positional encodings, scaled dot-product attention, multi-head attention, Pre-LN Transformer blocks, ViT patch embeddings, and byte-level tokenizer implemented explicitly.
- **3 Contrastive Objectives:** Benchmark **InfoNCE** (original CLIP), **SigLIP** (pairwise sigmoid loss), and **Triplet Margin Loss** (online hard-negative mining) under identical training budgets.
- **5 Scaling Presets:** Ranging from `tiny` (~15K params, exact Medium blog reproduction) to `base` (~1M+ params) across **FashionMNIST** and **CIFAR-10**.
- **Research & Evaluation Suite:** Top-1 / Top-5 zero-shot classification, per-class accuracy, image-to-text retrieval (`R@1`, `R@5`, `R@10`), t-SNE projections, and cosine similarity heatmaps.
- **Reproducible Notebooks:** One-click Google Colab notebooks for both the blog walkthrough and full Tier-3 experiments.

---

## Architecture & Tensor Flow

```mermaid
flowchart LR
    subgraph Vision["Image Encoder (Custom ViT)"]
        I["Image (B, C, H, W)"] --> P["Conv2d Patchify<br/>(B, N_p, W_v)"]
        P --> CLS["Prepend [CLS] +<br/>Sinusoidal PE"]
        CLS --> TV["Pre-LN Transformer x L_v"]
        TV --> EXV["Extract [CLS] + LN<br/>(B, W_v)"]
        EXV --> PV["Linear Proj + L2 Norm<br/>(B, D)"]
    end

    subgraph Text["Text Encoder (Masked Transformer)"]
        T["Caption String"] --> TOK["UTF-8 Byte Tokenizer<br/>[SOT] ... [EOT] [PAD]"]
        TOK --> EMB["Token Embed +<br/>Sinusoidal PE"]
        EMB --> TT["Masked Transformer x L_t"]
        TT --> EXT["Extract [EOT] + LN<br/>(B, W_t)"]
        EXT --> PT["Linear Proj + L2 Norm<br/>(B, D)"]
    end

    PV --> SIM["[B x B] Cosine Similarity<br/>(I_e @ T_e^T) * exp(tau)"]
    PT --> SIM
    SIM --> LOSS["Contrastive Loss<br/>InfoNCE / SigLIP / Triplet"]
```

### Key Architectural Details

| Component | Implementation | Design Rationale |
|---|---|---|
| **Positional Encoding** | Fixed sinusoidal `register_buffer` | Moves with device & saves in checkpoints without gradient updates |
| **Attention** | Scaled dot-product (`Q K^T / sqrt(d_k)`) | Supports `(B, seq_len, seq_len)` `-inf` padding masks |
| **Transformer Block** | Pre-LN (`LayerNorm` before MHA & GELU MLP) | More stable gradient flow than Post-LN |
| **Image Pooling** | Learnable `[CLS]` token at index `0` | Aggregates global patch context |
| **Text Pooling** | `[EOT]` token at last non-pad index | Captures full sequence context before padding |
| **Projection & Norm** | Learned `nn.Parameter(width, emb_dim)` + L2 norm | Maps both modalities onto the unit hypersphere |

---

## Contrastive Learning & Batch Similarity

During training, a batch of **B** `(image, caption)` pairs is encoded into L2-normalized embeddings `I_e` and `T_e` of shape `(B, D)`. Multiplying them produces a `B × B` pairwise cosine similarity matrix:

```text
                Text 0    Text 1    Text 2   ...   Text B-1
  Image 0   [  +pos       neg       neg              neg   ]
  Image 1   [   neg      +pos       neg              neg   ]
  Image 2   [   neg       neg      +pos              neg   ]
    ...
  Image B-1 [   neg       neg       neg             +pos   ]
```

| Objective | Formula / Mechanism | Key Property |
|---|---|---|
| **InfoNCE** *(CLIP)* | Symmetric cross-entropy over `logits * exp(tau)` | Standard softmax normalization across the batch |
| **SigLIP** | Pairwise `-logsigmoid(y_ij * (logits_ij + b))` | Eliminates global softmax; scales cleanly across batch sizes |
| **Triplet** | `ReLU(sim_hard_neg - sim_pos + margin)` (`m = 0.2`) | Classic metric-learning baseline with online hard-negative mining |

---

## Model Presets

| Preset | Dataset | Input / Patch | Vision `(W / L / H)` | Text `(W / L / H)` | `emb_dim` | `batch_size` | `epochs` |
|---|---|---|---|---|---|---|---|
| `tiny` *(Blog)* | FashionMNIST | `28×28` / `14×14` | `9 / 3 / 3` | `32 / 4 / 8` | `32` | `128` | `10` |
| `small` | FashionMNIST | `28×28` / `7×7` | `48 / 4 / 8` | `64 / 4 / 8` | `64` | `128` | `15` |
| `base` | FashionMNIST | `28×28` / `7×7` | `128 / 6 / 8` | `128 / 6 / 8` | `128` | `128` | `20` |
| `cifar10_small` | CIFAR-10 | `32×32` / `8×8` | `48 / 4 / 8` | `64 / 4 / 8` | `64` | `128` | `20` |
| `cifar10_base` | CIFAR-10 | `32×32` / `8×8` | `128 / 6 / 8` | `128 / 6 / 8` | `128` | `128` | `25` |

---

## Experimental Benchmarks

> Full experimental methodology and results template are tracked in [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md). Run the Colab suite to populate all metrics and figures.

<details>
<summary><strong>1. Model Scaling & Ablation (FashionMNIST, InfoNCE)</strong></summary>

| Preset | Parameters | Top-1 Acc (%) | Top-5 Acc (%) | Retrieval R@1 (%) |
|---|---|---|---|---|
| `tiny` *(Blog)* | ~15K | *~85% (blog baseline)* | *Pending Colab run* | *Pending Colab run* |
| `small` | ~200K | *Pending Colab run* | *Pending Colab run* | *Pending Colab run* |
| `base` | ~1M+ | *Pending Colab run* | *Pending Colab run* | *Pending Colab run* |

</details>

<details>
<summary><strong>2. Loss Function Comparison (FashionMNIST, small)</strong></summary>

| Loss | Top-1 Acc (%) | Top-5 Acc (%) | Final Train Loss |
|---|---|---|---|
| **InfoNCE** | *Pending Colab run* | *Pending Colab run* | *Pending Colab run* |
| **SigLIP** | *Pending Colab run* | *Pending Colab run* | *Pending Colab run* |
| **Triplet** | *Pending Colab run* | *Pending Colab run* | *Pending Colab run* |

</details>

<details>
<summary><strong>3. Generalization to RGB Natural Images (CIFAR-10)</strong></summary>

| Preset | Loss | Top-1 Acc (%) | Top-5 Acc (%) |
|---|---|---|---|
| `cifar10_small` | InfoNCE | *Pending Colab run* | *Pending Colab run* |
| `cifar10_base` | InfoNCE | *Pending Colab run* | *Pending Colab run* |

</details>

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/Satyam810/Building-CLIP-From-Scratch.git
cd Building-CLIP-From-Scratch

# 2. Install dependencies & editable package
pip install -r requirements.txt
pip install -e .
```

---

## CLI Reference

```bash
# Train the blog-matching tiny model
python train.py --config tiny --loss infonce --epochs 10

# Train base model with SigLIP loss
python train.py --config base --loss siglip --epochs 20

# Train on CIFAR-10
python train.py --config cifar10_base --loss infonce

# Evaluate Top-1 / Top-5, Retrieval (R@1, R@5, R@10), t-SNE & similarity heatmap
python evaluate.py --checkpoint checkpoints/<experiment_dir> --visualize

# Zero-shot inference on a test sample (or with custom open-vocabulary labels)
python inference.py --checkpoint checkpoints/<experiment_dir> --index 1000
python inference.py --checkpoint checkpoints/<experiment_dir> --custom-labels sneaker boot sandal bag

# Run full Tier-3 research suite (ablation + loss comparison + scaling)
python run_experiments.py --experiment all --output-dir experiments
```

---

## Project Structure

<details>
<summary>Click to expand full repository tree</summary>

```text
Building-CLIP-From-Scratch/
├── clip/
│   ├── __init__.py          # Public package exports
│   ├── config.py            # Dataclass configs & presets (tiny, small, base, cifar10_*)
│   ├── modules.py           # PositionalEmbedding, AttentionHead, MHA, Pre-LN Transformer
│   ├── tokenizer.py         # Byte-level UTF-8 tokenizer (SOT/EOT/PAD)
│   ├── image_encoder.py     # Custom Vision Transformer (ViT) encoder
│   ├── text_encoder.py      # Masked Transformer text encoder with EOT pooling
│   ├── losses.py            # InfoNCE, SigLIP, and Triplet hard-negative losses
│   ├── model.py             # CLIP wrapper combining encoders + contrastive objectives
│   ├── dataset.py           # FashionMNIST & CIFAR-10 datasets with caption templates
│   └── visualize.py         # Loss curves, similarity heatmaps, t-SNE, scaling charts
├── notebooks/
│   ├── CLIP_from_Scratch_Blog_Reproduction.ipynb   # Exact Medium blog walkthrough
│   └── CLIP_Research_Experiments.ipynb             # Full Tier-3 Colab experiment suite
├── docs/
│   └── TECHNICAL_REPORT.md  # Mini-paper documenting architecture & experiments
├── tests/
│   └── test_clip.py         # Unit & smoke tests (tokenizer, modules, losses, presets)
├── train.py                 # CLI training script
├── evaluate.py              # Accuracy, retrieval & visualization script
├── inference.py             # Zero-shot classification demo
├── run_experiments.py       # Automated ablation, loss comparison & scaling runner
├── requirements.txt
├── setup.py
└── LICENSE
```

</details>

---

## Testing

```bash
python -m unittest discover -s tests -v
```

Covers tokenizer encode/decode round-trips, sequence truncation, sinusoidal positional encodings (even & odd widths), multi-head attention masking, forward/backward passes across all presets and loss functions, L2 normalization invariants, and JSON config serialization.

---

## Citation & References

If you find this implementation useful, consider reading the companion article or citing the original papers:

```bibtex
@misc{kumar2026clipscratch,
  author       = {Satyam Kumar},
  title        = {Building CLIP from Scratch with PyTorch: A Step-by-Step Guide to Vision-Language Models},
  year         = {2026},
  howpublished = {\url{https://github.com/Satyam810/Building-CLIP-From-Scratch}}
}
```

- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP, ICML 2021)
- Zhai et al., *Sigmoid Loss for Language Image Pre-Training* (SigLIP, ICCV 2023)
- Vaswani et al., *Attention Is All You Need* (NeurIPS 2017)
- Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (ViT, ICLR 2021)

---

<div align="center">
  <sub>MIT License &copy; 2026 Satyam Kumar</sub>
</div>

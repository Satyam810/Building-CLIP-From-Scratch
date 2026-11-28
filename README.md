<div align="center">

<!-- Hero Banner -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img src="assets/hero-light.svg" alt="Building CLIP from Scratch — image patches and text tokens converging into a shared embedding space" width="900">
</picture>

<br/>

I wrote a [step-by-step article on Medium](https://medium.com/@satyamvatsa810/building-clip-from-scratch-with-pytorch-a-step-by-step-guide-to-vision-language-models-56adba1c4112) explaining every line of this implementation. This repo is the code behind that post.

<br/>

<a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/></a>
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge" alt="MIT License"/></a>
<a href="https://medium.com/@satyamvatsa810/building-clip-from-scratch-with-pytorch-a-step-by-step-guide-to-vision-language-models-56adba1c4112"><img src="https://img.shields.io/badge/Medium-Article-000000?style=for-the-badge&logo=medium&logoColor=white" alt="Medium Article"/></a>
<a href="https://colab.research.google.com/github/Satyam810/Building-CLIP-From-Scratch/blob/main/notebooks/CLIP_Research_Experiments.ipynb"><img src="https://img.shields.io/badge/Colab-Experiments-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open in Colab"/></a>

</div>

---

## See it in 10 seconds

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/similarity-matrix-dark.svg">
  <img src="assets/similarity-matrix-light.svg" alt="Animated similarity matrix — diagonal lights up as image-text pairs align during training" width="400">
</picture>

</div>

> A batch of images and their captions are encoded into vectors. Multiply them to get a B×B similarity matrix. Training pushes the diagonal up and everything else down. That's CLIP.

---

## Why this exists

I wanted to understand CLIP by building it — not by reading someone else's abstraction layer. This repo has zero dependency on `transformers`, `open_clip`, or any pretrained model. Every component (sinusoidal positional encodings, scaled dot-product attention, the ViT patch embedding, the byte-level tokenizer, three different contrastive losses) is implemented explicitly in PyTorch so you can read the actual tensor operations.

If you're the kind of person who learns by reading source code and running experiments, this is for you.

---

## Quick Start

```bash
git clone https://github.com/Satyam810/Building-CLIP-From-Scratch.git
cd Building-CLIP-From-Scratch
pip install -r requirements.txt && pip install -e .
```

Train the tiny preset (matches the [Medium blog post](https://medium.com/@satyamvatsa810/building-clip-from-scratch-with-pytorch-a-step-by-step-guide-to-vision-language-models-56adba1c4112) exactly) and run zero-shot classification:

```python
from clip import CLIP, CLIPConfig
from clip.tokenizer import tokenize
import torch

config = CLIPConfig.tiny()
model = CLIP(config)
ckpt = torch.load("checkpoints/tiny_infonce/best_model.pt", map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# Zero-shot with your own labels
labels = ["t-shirt", "trouser", "sneaker", "bag", "ankle boot"]
tokens = torch.stack([tokenize(l, max_seq_length=32)[0] for l in labels])
masks = torch.stack([tokenize(l, max_seq_length=32)[1] for l in labels])

with torch.no_grad():
    text_emb = model.encode_text(tokens, mask=masks.unsqueeze(1).expand(-1, 32, -1))
    image_emb = model.encode_image(test_image.unsqueeze(0))  # (1, 1, 28, 28)
    prediction = labels[(image_emb @ text_emb.T).squeeze().argmax()]
```

---

## How CLIP works here

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <img src="assets/architecture-light.svg" alt="Architecture diagram — image and text paths through encoders into shared embedding space" width="900">
</picture>

### Patchify: images become sequences

The image encoder splits each image into non-overlapping patches using a `Conv2d` where `kernel_size = stride = patch_size`. This turns a `(B, C, H, W)` image into a sequence of patch embeddings, just like words in a sentence.

```python
# From clip/image_encoder.py — the core trick that makes ViT work
self.patch_embedding = nn.Conv2d(
    n_channels, width,
    kernel_size=patch_size,  # e.g. (14, 14) for tiny
    stride=patch_size,
)
# (B, C, H, W) → (B, width, H', W') → flatten → (B, n_patches, width)
x = self.patch_embedding(x)
x = x.flatten(2).transpose(1, 2)
```

A learnable `[CLS]` token is prepended, sinusoidal positional encodings are added, and the sequence goes through `L_v` Pre-LN Transformer blocks. The `[CLS]` output gets projected to the joint embedding space and L2-normalized. ([`clip/image_encoder.py`](clip/image_encoder.py))

### Text pooling: [EOT], not [CLS]

Unlike BERT-style models that use `[CLS]` at position 0, the text encoder extracts the **`[EOT]`** (End of Text) token — the last real token before padding. This follows the original CLIP design.

```python
# From clip/text_encoder.py — EOT pooling
eot_indices = torch.sum(mask[:, 0], dim=1).long() - 1
x = x[torch.arange(text.shape[0], device=text.device), eot_indices]
x = x @ self.projection   # → (B, emb_dim)
x = x / x.norm(dim=-1, keepdim=True)  # L2 normalize
```

The tokenizer is byte-level UTF-8 — every character becomes its byte value, wrapped with `[SOT]` and `[EOT]`, padded to a fixed length. No BPE, no SentencePiece, no external dependencies. ([`clip/tokenizer.py`](clip/tokenizer.py))

### Attention from scratch

Each Transformer block uses Pre-LayerNorm (norm *before* the sublayer, not after) with manually implemented scaled dot-product attention:

```python
# From clip/modules.py — single attention head
Q, K, V = self.query(x), self.key(x), self.value(x)
attention = Q @ K.transpose(-2, -1) / math.sqrt(self.head_size)
if mask is not None:
    attention = attention.masked_fill(mask == 0, float("-inf"))
attention = torch.softmax(attention, dim=-1)
return attention @ V
```

Multiple heads are concatenated and projected back. The MLP uses GELU activation with a 4× expansion ratio. ([`clip/modules.py`](clip/modules.py))

---

## The three contrastive losses

This repo implements three objectives under the same training loop so you can compare them directly.

### InfoNCE (original CLIP)

The loss from [Radford et al., 2021](https://arxiv.org/abs/2103.00020). Symmetric softmax cross-entropy over the similarity matrix:

$$
\mathcal{L}_{\text{InfoNCE}} = \frac{1}{2}\left[\text{CE}(\mathbf{S} \cdot e^\tau, \mathbf{y}) + \text{CE}(\mathbf{S}^T \cdot e^\tau, \mathbf{y})\right]
$$

where $\mathbf{S}_{ij} = \mathbf{I}_i \cdot \mathbf{T}_j$ and $\mathbf{y} = [0, 1, \ldots, N{-}1]$.

```python
# clip/losses.py
logits = (image_embeddings @ text_embeddings.T) * torch.exp(temperature)
labels = torch.arange(logits.shape[0], device=logits.device)
loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
```

### SigLIP

From [Zhai et al., 2023](https://arxiv.org/abs/2303.15343). Each pair is an independent binary classification — no global softmax over the batch. This makes it scale better for distributed training:

$$
\mathcal{L}_{\text{SigLIP}} = -\frac{1}{N} \sum_{i,j} \log\sigma\bigl(y_{ij} \cdot (s_{ij} \cdot e^\tau + b)\bigr)
$$

where $y_{ij} = +1$ on diagonal, $-1$ elsewhere.

```python
# clip/losses.py
labels = 2 * torch.eye(n, device=logits.device) - 1
loss = -F.logsigmoid(labels * logits).sum() / n
```

### Triplet (hard-negative mining)

A metric-learning baseline. For each positive pair, finds the hardest in-batch negative and enforces a margin:

$$
\mathcal{L}_{\text{Triplet}} = \text{ReLU}\bigl(\text{sim}_{\text{hard-neg}} - \text{sim}_{\text{pos}} + m\bigr), \quad m = 0.2
$$

```python
# clip/losses.py
neg_i = sim.masked_fill(~neg_mask, -float("inf")).max(dim=1)[0]
loss_i = F.relu(neg_i - pos + margin).mean()
```

All three losses are in [`clip/losses.py`](clip/losses.py) — each under 30 lines.

<div align="center">
  <img src="assets/plots/loss_curves_overlay.png" alt="Training loss curves comparing InfoNCE, SigLIP, and Triplet on FashionMNIST" width="700">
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

## Results

All benchmarks below were run on a single NVIDIA Tesla T4 GPU via [notebooks/CLIP_Research_Experiments.ipynb](notebooks/CLIP_Research_Experiments.ipynb). Every number and plot comes directly from those runs.

### Model Scaling (FashionMNIST, InfoNCE)

| Preset | Total Params | Image Encoder | Text Encoder | Top-1 Acc | Top-5 Acc | R@1 | Train Time |
|--------|-------------|---------------|-------------|-----------|-----------|-----|------------|
| `tiny` | 65,453 | 5,355 | 60,096 | **84.18%** | 99.58% | 84.18% | 476s |
| `small` | 339,250 | 118,704 | 220,544 | **88.55%** | 99.86% | 88.55% | 919s |
| `base` | 2,451,842 | 1,212,800 | 1,239,040 | **88.98%** | 99.67% | 88.98% | 1,755s |

<div align="center">
  <img src="assets/plots/ablation_results.png" alt="Model size ablation results on FashionMNIST" width="48%">
  <img src="assets/plots/scaling_curve.png" alt="Parameter count vs zero-shot Top-1 accuracy scaling curve" width="48%">
</div>

### Loss Function Comparison (FashionMNIST, `small` preset)

| Loss | Top-1 Acc | Top-5 Acc | R@1 | Final Train Loss | Train Time |
|------|-----------|-----------|-----|-----------------|------------|
| **InfoNCE** | **88.59%** | 99.77% | 88.59% | 2.8019 | 912s |
| **SigLIP** | **88.14%** | 99.73% | 88.14% | 3.8453 | 903s |
| **Triplet** | 27.18% | 82.49% | 27.15% | 0.2000 | 907s |

<div align="center">
  <img src="assets/plots/loss_comparison_accuracy.png" alt="Zero-shot accuracy comparison across InfoNCE, SigLIP, and Triplet" width="600">
</div>

### CIFAR-10 Generalization (InfoNCE)

| Preset | Total Params | Top-1 Acc | Top-5 Acc | R@1 | Train Time |
|--------|-------------|-----------|-----------|-----|------------|
| `cifar10_small` | 346,114 | **58.78%** | 94.63% | 58.78% | 1,144s |
| `cifar10_base` | 2,470,146 | **61.08%** | 94.89% | 61.08% | 1,955s |

<div align="center">
  <img src="assets/plots/cifar10_base_tsne.png" alt="t-SNE projection of CIFAR-10 base image embeddings" width="48%">
  <img src="assets/plots/cifar10_base_similarity_matrix.png" alt="Image-text cosine similarity matrix on CIFAR-10 base" width="48%">
</div>

### What I learned from the runs

- **Scaling saturates fast on FashionMNIST:** Going from `tiny` (65K params) to `small` (339K params) added +4.37% Top-1 accuracy (84.18% → 88.55%), while jumping 7× further to `base` (2.45M params) only added +0.43% (88.98%). For 28×28 grayscale images, `small` hits the sweet spot.
- **Triplet collapsed to the margin:** `small_triplet` stalled right at `loss = 0.2000` (the exact margin $m = 0.2$) and reached only 27.18% Top-1. Online hardest-negative mining without semi-hard filtering or a temperature scale caused embeddings to collapse early, whereas InfoNCE (88.59%) and SigLIP (88.14%) converged reliably within 0.45% of each other.
- **RGB natural images need more than fixed captions:** Without data augmentation or diverse prompt templates, `cifar10_base` reaches 61.08% Top-1 (94.89% Top-5), and the t-SNE plot shows clear separation for distinct classes (`ship`, `airplane`) with tighter overlap between visually similar ones (`cat`, `dog`).

---

## Model presets

Five configurations that cover different experiment needs. Parameter counts are computed directly from the code, not estimated.

| Preset | Dataset | Input | Patch | Vision W/L/H | Text W/L/H | `emb_dim` | Batch | Epochs | Total Params |
|--------|---------|-------|-------|--------------|------------|-----------|-------|--------|-------------|
| `tiny` | FashionMNIST | 28×28 | 14×14 | 9 / 3 / 3 | 32 / 4 / 8 | 32 | 128 | 10 | **65,453** |
| `small` | FashionMNIST | 28×28 | 7×7 | 48 / 4 / 8 | 64 / 4 / 8 | 64 | 128 | 15 | **339,250** |
| `base` | FashionMNIST | 28×28 | 7×7 | 128 / 6 / 8 | 128 / 6 / 8 | 128 | 128 | 20 | **2,451,842** |
| `cifar10_small` | CIFAR-10 | 32×32 | 8×8 | 48 / 4 / 8 | 64 / 4 / 8 | 64 | 128 | 20 | **346,114** |
| `cifar10_base` | CIFAR-10 | 32×32 | 8×8 | 128 / 6 / 8 | 128 / 6 / 8 | 128 | 128 | 25 | **2,470,146** |

The `tiny` preset reproduces the [Medium article](https://medium.com/@satyamvatsa810/building-clip-from-scratch-with-pytorch-a-step-by-step-guide-to-vision-language-models-56adba1c4112) exactly. Scale up to `base` for better accuracy at the cost of training time.

---

## Reproduce everything

### Train a single model

```bash
python train.py --config tiny --loss infonce --epochs 10
python train.py --config base --loss siglip --epochs 20
python train.py --config cifar10_base --loss infonce
```

### Evaluate (zero-shot + retrieval + visualizations)

```bash
python evaluate.py --checkpoint checkpoints/<experiment_dir> --visualize
```

This generates Top-1/Top-5 accuracy, per-class breakdown, retrieval R@1/R@5/R@10, a t-SNE plot, and a cosine similarity heatmap.

### Zero-shot inference with custom labels

```bash
python inference.py --checkpoint checkpoints/<experiment_dir> --index 1000
python inference.py --checkpoint checkpoints/<experiment_dir> --custom-labels sneaker boot sandal bag coat
```

### Run the full experiment suite

```bash
python run_experiments.py --experiment all --output-dir experiments
```

This runs the ablation study (scaling across tiny/small/base), loss comparison (InfoNCE vs SigLIP vs Triplet), and CIFAR-10 generalization. Takes about 2-3 hours on a T4.

### Google Colab

| Notebook | Description |
|----------|-------------|
| [![Colab](https://img.shields.io/badge/Colab-Blog_Walkthrough-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Satyam810/Building-CLIP-From-Scratch/blob/main/notebooks/CLIP_from_Scratch_Blog_Reproduction.ipynb) | Step-by-step reproduction of the Medium article |
| [![Colab](https://img.shields.io/badge/Colab-Full_Experiments-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Satyam810/Building-CLIP-From-Scratch/blob/main/notebooks/CLIP_Research_Experiments.ipynb) | All experiments: ablation, loss comparison, CIFAR-10 |

---

## Project structure

```text
Building-CLIP-From-Scratch/
├── clip/
│   ├── config.py            # Dataclass configs with 5 presets + JSON save/load
│   ├── modules.py           # Positional encoding, attention heads, Pre-LN Transformer
│   ├── tokenizer.py         # Byte-level UTF-8 tokenizer (SOT/EOT/PAD)
│   ├── image_encoder.py     # Vision Transformer with Conv2d patchify + [CLS] pooling
│   ├── text_encoder.py      # Masked Transformer with [EOT] pooling
│   ├── losses.py            # InfoNCE, SigLIP, Triplet (each < 30 lines)
│   ├── model.py             # CLIP wrapper: encode_image, encode_text, forward
│   ├── dataset.py           # FashionMNIST + CIFAR-10 with caption templates
│   └── visualize.py         # Loss curves, heatmaps, t-SNE, scaling charts
├── train.py                 # Training loop with AdamW, grad clipping, checkpointing
├── evaluate.py              # Zero-shot accuracy, retrieval metrics, visualizations
├── inference.py             # Interactive demo with custom open-vocabulary labels
├── run_experiments.py       # Automated experiment runner (ablation / loss / scaling)
├── notebooks/
│   ├── CLIP_from_Scratch_Blog_Reproduction.ipynb
│   └── CLIP_Research_Experiments.ipynb
├── docs/
│   ├── TECHNICAL_REPORT.md  # Architecture and experiment documentation
│   └── CONTRIBUTING.md      # Contribution guidelines
├── tests/
│   └── test_clip.py         # 7 unit tests covering all components
├── assets/                  # Animated SVG diagrams for this README
├── requirements.txt
├── setup.py
└── LICENSE (MIT)
```

---

## Testing

```bash
python -m unittest discover -s tests -v
```

The test suite covers: tokenizer encode/decode round-trips, sequence truncation and padding, sinusoidal positional encodings (even and odd widths), multi-head attention masking, forward and backward passes across all five presets with all three loss functions, L2 normalization invariants, and JSON config serialization.

---

## Roadmap

- [x] Add results from Colab experiments (tables and figures)
- [ ] Learning rate scheduler (cosine annealing with warmup)
- [ ] Mixed-precision training (`torch.cuda.amp`)
- [ ] Flickr8k / COCO Captions support
- [ ] Gradient accumulation for larger effective batch sizes
- [ ] BPE tokenizer option alongside byte-level
- [ ] Pre-trained checkpoint downloads
- [ ] Attention visualization (which patches attend to which tokens)
- [ ] ONNX export for inference

---

## FAQ

**Q: Why byte-level tokenization instead of BPE?**
Because the goal is to show every component from scratch. BPE would require either a training phase or importing a pretrained tokenizer — both defeat the purpose. Byte-level works surprisingly well for short FashionMNIST/CIFAR-10 captions.

**Q: Can I use this with my own dataset?**
Yes. Add a new dataset class in `clip/dataset.py` following the `FashionMNISTDataset` pattern — implement `__len__`, `__getitem__` returning `(image_tensor, token_tensor, mask_tensor)`, and register it in the `_registry` dict. Add a matching preset in `clip/config.py`.

**Q: Why are there more text parameters than image parameters in `tiny`?**
The tiny vision encoder has `width=9` (intentionally small to match the blog), while the text encoder has `width=32`. Transformers scale quadratically with width due to MLP layers, so the text encoder dominates. Scale up to `base` for balanced encoders.

---

## Citation

If this implementation is useful in your work:

```bibtex
@misc{kumar2026clipscratch,
  author       = {Satyam Kumar},
  title        = {Building CLIP from Scratch with PyTorch},
  year         = {2026},
  howpublished = {\url{https://github.com/Satyam810/Building-CLIP-From-Scratch}},
  note         = {Companion article: \url{https://medium.com/@satyamvatsa810/building-clip-from-scratch-with-pytorch-a-step-by-step-guide-to-vision-language-models-56adba1c4112}}
}
```

**Key references:**
- Radford et al., [*Learning Transferable Visual Models From Natural Language Supervision*](https://arxiv.org/abs/2103.00020) (CLIP, ICML 2021)
- Zhai et al., [*Sigmoid Loss for Language Image Pre-Training*](https://arxiv.org/abs/2303.15343) (SigLIP, ICCV 2023)
- Dosovitskiy et al., [*An Image is Worth 16×16 Words*](https://arxiv.org/abs/2010.11929) (ViT, ICLR 2021)
- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (NeurIPS 2017)

---

<div align="center">

MIT License © 2026 [Satyam Kumar](https://github.com/Satyam810)

Built from scratch with PyTorch · [Read the article](https://medium.com/@satyamvatsa810/building-clip-from-scratch-with-pytorch-a-step-by-step-guide-to-vision-language-models-56adba1c4112) · [Open in Colab](https://colab.research.google.com/github/Satyam810/Building-CLIP-From-Scratch/blob/main/notebooks/CLIP_Research_Experiments.ipynb)

</div>

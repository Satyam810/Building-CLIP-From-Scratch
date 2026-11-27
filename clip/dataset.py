"""
Dataset classes for CLIP training and evaluation.

Each dataset maps integer class labels to natural-language captions and
returns ``(image, caption_tokens, attention_mask, label)`` tuples.

Supported datasets:
  - **FashionMNIST** — 28×28 grayscale clothing images, 10 classes
  - **CIFAR-10**     — 32×32 RGB natural images, 10 classes
"""

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.datasets as tv_datasets
import torchvision.transforms as T
from clip.tokenizer import tokenize
from typing import Dict


# ====================================================================== #
#  Caption templates                                                      #
# ====================================================================== #

FASHION_MNIST_CAPTIONS = {
    0: "An image of a t-shirt/top",
    1: "An image of trousers",
    2: "An image of a pullover",
    3: "An image of a dress",
    4: "An image of a coat",
    5: "An image of a sandal",
    6: "An image of a shirt",
    7: "An image of a sneaker",
    8: "An image of a bag",
    9: "An image of an ankle boot",
}

CIFAR10_CAPTIONS = {
    0: "An image of an airplane",
    1: "An image of an automobile",
    2: "An image of a bird",
    3: "An image of a cat",
    4: "An image of a deer",
    5: "An image of a dog",
    6: "An image of a frog",
    7: "An image of a horse",
    8: "An image of a ship",
    9: "An image of a truck",
}

# Class names (without template) for zero-shot evaluation
FASHION_MNIST_CLASSES = [
    "t-shirt/top", "trousers", "pullover", "dress", "coat",
    "sandal", "shirt", "sneaker", "bag", "ankle boot",
]

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


# ====================================================================== #
#  FashionMNIST                                                           #
# ====================================================================== #

class FashionMNISTDataset(Dataset):
    """FashionMNIST with auto-generated text captions for CLIP training.

    Each grayscale clothing image is paired with a fixed caption template
    derived from its integer class label (e.g. 0 → "An image of a t-shirt/top").
    """

    def __init__(self, train: bool = True, max_seq_length: int = 32, root: str = "./data") -> None:
        self.max_seq_length = max_seq_length
        self.captions = FASHION_MNIST_CAPTIONS
        self.class_names = FASHION_MNIST_CLASSES
        self.transform = T.Compose([T.ToTensor()])
        self.dataset = tv_datasets.FashionMNIST(
            root=root, train=train, download=True, transform=self.transform
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img, label = self.dataset[idx]

        # Caption → tokens + 1-D mask
        caption_text = self.captions[label]
        tokens, mask = tokenize(caption_text, max_seq_length=self.max_seq_length)

        # Expand mask to 2-D for multi-head attention: (seq,) → (seq, seq)
        mask_2d = mask.unsqueeze(0).repeat(self.max_seq_length, 1)

        return {
            "image": img,
            "caption": tokens,
            "mask": mask_2d,
            "label": label,
        }


# ====================================================================== #
#  CIFAR-10                                                               #
# ====================================================================== #

class CIFAR10Dataset(Dataset):
    """CIFAR-10 with auto-generated text captions for CLIP training.

    Each 32×32 RGB image is paired with a fixed caption template
    (e.g. 0 → "An image of an airplane").
    """

    def __init__(self, train: bool = True, max_seq_length: int = 32, root: str = "./data") -> None:
        self.max_seq_length = max_seq_length
        self.captions = CIFAR10_CAPTIONS
        self.class_names = CIFAR10_CLASSES
        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(
                mean=[0.4914, 0.4822, 0.4465],
                std=[0.2470, 0.2435, 0.2616],
            ),
        ])
        self.dataset = tv_datasets.CIFAR10(
            root=root, train=train, download=True, transform=self.transform
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img, label = self.dataset[idx]

        # Caption → tokens + 1-D mask
        caption_text = self.captions[label]
        tokens, mask = tokenize(caption_text, max_seq_length=self.max_seq_length)

        # Expand mask to 2-D
        mask_2d = mask.unsqueeze(0).repeat(self.max_seq_length, 1)

        return {
            "image": img,
            "caption": tokens,
            "mask": mask_2d,
            "label": label,
        }


# ====================================================================== #
#  Factory helpers                                                        #
# ====================================================================== #

def get_dataset(name: str, train: bool = True, max_seq_length: int = 32) -> Dataset:
    """Create a dataset by name.

    Args:
        name:           ``"fashion_mnist"`` or ``"cifar10"``.
        train:          If True return training split, else test split.
        max_seq_length: Max token sequence length for the tokenizer.
    """
    _registry = {
        "fashion_mnist": FashionMNISTDataset,
        "cifar10": CIFAR10Dataset,
    }
    if name not in _registry:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(_registry)}")
    return _registry[name](train=train, max_seq_length=max_seq_length)


def get_dataloader(
    dataset: Dataset,
    batch_size: int = 128,
    shuffle: bool = True,
    num_workers: int = 2,
) -> DataLoader:
    """Create a DataLoader with standard settings."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

"""
CLIP: Contrastive Language-Image Pre-training — Built from Scratch.

A research-grade PyTorch implementation of CLIP with multiple loss functions,
model configurations, and comprehensive evaluation tools.

Author: Satyam Kumar
Blog:   https://medium.com/@satyamvatsa810/building-clip-from-scratch-with-pytorch
"""

from clip.config import CLIPConfig, VisionConfig, TextConfig, TrainingConfig
from clip.model import CLIP
from clip.tokenizer import tokenize
from clip.dataset import FashionMNISTDataset, CIFAR10Dataset, get_dataset, get_dataloader

__version__ = "1.0.0"
__author__ = "Satyam Kumar"

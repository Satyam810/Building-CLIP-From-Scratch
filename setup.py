"""Package setup for clip-from-scratch."""

from setuptools import setup, find_packages

setup(
    name="clip-from-scratch",
    version="1.0.0",
    author="Satyam Kumar",
    author_email="satyamvatsa810@gmail.com",
    description=(
        "CLIP (Contrastive Language-Image Pre-training) implemented from "
        "scratch in PyTorch — with ablation studies, multiple loss functions, "
        "and comprehensive evaluation."
    ),
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/Satyam810/Building-CLIP-From-Scratch",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.24.0",
        "matplotlib>=3.7.0",
        "datasets>=2.14.0",
        "scikit-learn>=1.3.0",
        "Pillow>=10.0.0",
        "tqdm>=4.65.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)

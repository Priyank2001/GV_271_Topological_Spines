"""MNIST as float tensors (same ``Split`` type as ``cifar.py``), read with torchvision from ``data/mnist/``.

The files are downloaded on first use (``MNIST_ROOT`` overrides the folder). Images are scaled to 0..1 and
normalised with the training set's mean / std, shape (N, 1, 28, 28).
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

from . import ROOT
from .cifar import Split

DEFAULT_ROOT = Path(os.environ.get("MNIST_ROOT", ROOT / "data" / "mnist"))
MEAN, STD = 0.1307, 0.3081


def _split(ds) -> Split:
    x = ds.data.float().div_(255).unsqueeze(1)
    return Split((x - MEAN) / STD, ds.targets.long())


def load(root: Path = DEFAULT_ROOT) -> tuple[Split, Split]:
    """(train 60,000, test 10,000)."""
    from torchvision.datasets import MNIST
    root = Path(root)
    return _split(MNIST(root, train=True, download=True)), _split(MNIST(root, train=False, download=True))

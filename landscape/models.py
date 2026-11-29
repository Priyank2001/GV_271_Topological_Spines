"""The networks whose loss landscapes are studied: a small CNN (CIFAR-10) and an MLP (MNIST), both
without normalisation layers.

No BatchNorm on purpose: with BatchNorm the loss at theta(x) would also depend on running
statistics that are not part of the weight vector, so a point of the subspace would not fix
the function. Three conv blocks + two linear layers, 0.19 M parameters, ~16 MFLOP per image,
so the loss at hundreds of thousands of weight vectors can be evaluated in minutes.
"""
from __future__ import annotations

import torch
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, width: int = 32, num_classes: int = 10):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            nn.Conv2d(3, w, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),            # 16x16
            nn.Conv2d(w, 2 * w, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),        # 8x8
            nn.Conv2d(2 * w, 2 * w, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 4x4
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(2 * w * 16, 4 * w), nn.ReLU(),
                                  nn.Linear(4 * w, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class MLP(nn.Module):
    """Fully connected ReLU network for MNIST (28x28 grey images), no normalisation layers.
    784-64-64-10 has 55,050 parameters."""

    def __init__(self, in_dim: int = 784, hidden: tuple = (64, 64), num_classes: int = 10):
        super().__init__()
        layers, prev = [nn.Flatten()], in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


ARCHITECTURES = {"SmallCNN": SmallCNN, "MLP": MLP}


def build(arch: dict) -> nn.Module:
    """Model from its saved description, e.g. ``{"name": "SmallCNN", "width": 32}`` or
    ``{"name": "MLP", "hidden": [64, 64]}``."""
    arch = dict(arch)
    name = arch.pop("name")
    if name not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {name!r}")
    if "hidden" in arch:
        arch["hidden"] = tuple(arch["hidden"])
    return ARCHITECTURES[name](**arch)

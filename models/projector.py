"""Configurable projection MLP for CycliST student and teacher networks."""

from __future__ import annotations

import torch
import torch.nn as nn


class ProjectionMLP(nn.Module):
    """Two-layer projection MLP (default provisional: 2048 -> 2048 -> 256)."""

    def __init__(
        self,
        in_dim: int = 2048,
        hidden_dim: int = 2048,
        out_dim: int = 256,
        use_bn: bool = False,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim

        act_cls = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
        }.get(activation.lower())
        if act_cls is None:
            raise ValueError(f"Unsupported projector activation: {activation!r}")

        layers = [nn.Linear(in_dim, hidden_dim)]
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(act_cls())
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

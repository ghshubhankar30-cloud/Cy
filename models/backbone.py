"""Shared ResNet-50 backbone with optional Domain-Specific BatchNorm."""

from __future__ import annotations

from typing import Iterable, List, Optional

import torch
import torch.nn as nn
from torchvision import models

from models.dsbn import replace_bn_with_dsbn, set_active_domain


class ResNet50Backbone(nn.Module):
    """ResNet-50 feature extractor (final FC removed -> 2048-d pooled feature)."""

    FEATURE_DIM = 2048

    def __init__(
        self,
        domain_keys: Iterable[str],
        pretrained: bool = True,
        use_dsbn: bool = True,
    ) -> None:
        super().__init__()
        self.domain_keys: List[str] = list(domain_keys)
        self.use_dsbn = use_dsbn
        self.active_domain: str = self.domain_keys[0]
        self.feature_dim = self.FEATURE_DIM

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        net = models.resnet50(weights=weights)
        net.fc = nn.Identity()

        self.num_dsbn_layers = 0
        if use_dsbn:
            self.num_dsbn_layers = replace_bn_with_dsbn(net, self.domain_keys)

        self.encoder = net

    def set_domain(self, domain: str) -> None:
        """Select active domain on all DSBN modules (or validate domain if shared BN)."""
        if domain not in self.domain_keys:
            raise KeyError(
                f"Unknown domain {domain!r}. Valid domains: {self.domain_keys}"
            )
        self.active_domain = domain
        if self.use_dsbn:
            count = set_active_domain(self.encoder, domain)
            if count != self.num_dsbn_layers:
                raise RuntimeError(
                    f"Expected {self.num_dsbn_layers} DSBN layers, updated {count}"
                )

    def forward(self, x: torch.Tensor, domain: Optional[str] = None) -> torch.Tensor:
        if domain is not None:
            self.set_domain(domain)
        return self.encoder(x)

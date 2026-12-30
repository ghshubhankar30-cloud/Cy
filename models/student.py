"""CycliST Student network: shared ResNet-50 + DSBN + projector + per-domain heads."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn

from datasets.registry import get_num_outputs
from models.backbone import ResNet50Backbone
from models.projector import ProjectionMLP


class CycliSTStudent(nn.Module):
    """Student model with one shared backbone, shared projector, and one head per domain."""

    def __init__(
        self,
        domain_keys: Iterable[str],
        pretrained: bool = True,
        use_dsbn: bool = True,
        projector_hidden_dim: int = 2048,
        projector_out_dim: int = 256,
        projector_use_bn: bool = False,
        projector_activation: str = "relu",
        head_input: str = "projector",
        binary_mode: str = "two_logit_ce",
        ordinal_mode: str = "cumulative_bce",
    ) -> None:
        super().__init__()
        self.domain_keys: List[str] = list(domain_keys)
        if head_input not in {"projector", "backbone"}:
            raise ValueError(
                f"Invalid head_input {head_input!r}; expected 'projector' or 'backbone'"
            )
        self.head_input = head_input
        self.binary_mode = binary_mode
        self.ordinal_mode = ordinal_mode

        self.backbone = ResNet50Backbone(
            domain_keys=self.domain_keys,
            pretrained=pretrained,
            use_dsbn=use_dsbn,
        )
        self.projector = ProjectionMLP(
            in_dim=self.backbone.feature_dim,
            hidden_dim=projector_hidden_dim,
            out_dim=projector_out_dim,
            use_bn=projector_use_bn,
            activation=projector_activation,
        )

        head_in_dim = (
            projector_out_dim if head_input == "projector" else self.backbone.feature_dim
        )
        self.heads = nn.ModuleDict(
            {
                d: nn.Linear(
                    head_in_dim,
                    get_num_outputs(
                        d,
                        binary_mode=binary_mode,
                        ordinal_mode=ordinal_mode,
                    ),
                )
                for d in self.domain_keys
            }
        )
        self.active_domain: str = self.domain_keys[0]

    def set_domain(self, domain: str) -> None:
        if domain not in self.heads:
            raise KeyError(
                f"Unknown domain {domain!r}. Valid domains: {self.domain_keys}"
            )
        self.active_domain = domain
        self.backbone.set_domain(domain)

    def forward(
        self,
        x: torch.Tensor,
        domain: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        if domain is not None:
            self.set_domain(domain)
        features = self.backbone(x)
        proj = self.projector(features)
        head_feat = proj if self.head_input == "projector" else features
        logits = self.heads[self.active_domain](head_feat)
        return {
            "features": features,
            "proj": proj,
            "logits": logits,
        }

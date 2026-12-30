"""CycliST Teacher network: EMA copy of backbone + projector (optional eval heads).

The teacher has NO classification heads during training, receives NO gradients,
and is permanently kept in ``eval()`` mode. During evaluation on downstream
tasks, the student's modality-specific classification head can be applied to the
teacher's features/projections (see ``evaluation/evaluate.py``).
"""

from __future__ import annotations

import copy
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn

from models.backbone import ResNet50Backbone
from models.projector import ProjectionMLP
from models.student import CycliSTStudent


class CycliSTTeacher(nn.Module):
    """Frozen eval-mode Teacher network matching Student backbone and projector."""

    def __init__(
        self,
        domain_keys: Iterable[str],
        use_dsbn: bool = True,
        projector_hidden_dim: int = 2048,
        projector_out_dim: int = 256,
        projector_use_bn: bool = False,
        projector_activation: str = "relu",
    ) -> None:
        super().__init__()
        self.domain_keys: List[str] = list(domain_keys)
        self.backbone = ResNet50Backbone(
            domain_keys=self.domain_keys,
            pretrained=False,
            use_dsbn=use_dsbn,
        )
        self.projector = ProjectionMLP(
            in_dim=self.backbone.feature_dim,
            hidden_dim=projector_hidden_dim,
            out_dim=projector_out_dim,
            use_bn=projector_use_bn,
            activation=projector_activation,
        )
        self.active_domain: str = self.domain_keys[0]
        self.freeze()
        super().train(False)

    @classmethod
    def from_student(cls, student: CycliSTStudent) -> "CycliSTTeacher":
        """Construct a frozen Teacher initialized directly from a Student."""
        teacher = cls(
            domain_keys=student.domain_keys,
            use_dsbn=student.backbone.use_dsbn,
            projector_hidden_dim=student.projector.hidden_dim,
            projector_out_dim=student.projector.out_dim,
            projector_use_bn=any(
                isinstance(m, nn.BatchNorm1d) for m in student.projector.net
            ),
        )
        # Ensure projector matches student architecture cleanly
        teacher.projector = copy.deepcopy(student.projector)
        teacher.init_from_student(student)
        teacher.freeze()
        super(CycliSTTeacher, teacher).train(False)
        return teacher

    def init_from_student(self, student: CycliSTStudent) -> None:
        """Copy backbone and projector weights and buffers from student to teacher."""
        with torch.no_grad():
            self.backbone.load_state_dict(copy.deepcopy(student.backbone.state_dict()))
            self.projector.load_state_dict(copy.deepcopy(student.projector.state_dict()))
        self.freeze()
        super().train(False)

    def freeze(self) -> None:
        for param in self.parameters():
            param.requires_grad = False

    def train(self, mode: bool = True) -> "CycliSTTeacher":
        """Keep the Teacher permanently in eval mode even if ``.train(True)`` is called."""
        return super().train(False)

    def set_domain(self, domain: str) -> None:
        if domain not in self.domain_keys:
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
        with torch.no_grad():
            features = self.backbone(x)
            proj = self.projector(features)
        return {
            "features": features.detach(),
            "proj": proj.detach(),
        }

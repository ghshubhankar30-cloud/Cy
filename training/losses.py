"""Task-aware classification loss dispatcher and configurable consistency loss.

Primary objective:
    L_total = L_cls(logits, targets) + lambda_consistency * L_consist(z_student, z_teacher)
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets.registry import get_spec


def ordinal_targets_from_labels(targets: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Convert integer ordinal labels ``[B]`` in ``0..K-1`` to cumulative binary targets
    ``[B, K-1]`` where column ``k`` is ``1{y > k}``."""
    if targets.ndim != 1:
        raise ValueError(f"Expected 1D ordinal labels, got shape {tuple(targets.shape)}")
    thresholds = torch.arange(num_classes - 1, device=targets.device).unsqueeze(0)
    return (targets.unsqueeze(1) > thresholds).float()


def ordinal_cumulative_logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
    """Convert ``K-1`` cumulative logits ``P(y > k)`` into ``K`` class probabilities.

    Clamps non-monotonic differences to zero and renormalizes so output rows form
    valid probability distributions compatible with multi-class AUC evaluation.
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D cumulative logits, got shape {tuple(logits.shape)}")
    cum_probs = torch.sigmoid(logits)  # [B, K-1], P(y > k)
    batch_size, num_thresholds = cum_probs.shape
    num_classes = num_thresholds + 1

    # Enforce monotonic non-increasing cumulative probabilities for valid intervals
    cum_mono = torch.cummin(cum_probs, dim=1).values
    ones = torch.ones((batch_size, 1), device=logits.device, dtype=logits.dtype)
    zeros = torch.zeros((batch_size, 1), device=logits.device, dtype=logits.dtype)
    extended = torch.cat([ones, cum_mono, zeros], dim=1)  # [B, K+1]
    probs = (extended[:, :-1] - extended[:, 1:]).clamp(min=0.0)
    row_sums = probs.sum(dim=1, keepdim=True)
    probs = torch.where(row_sums > 0, probs / row_sums.clamp(min=1e-12), torch.full_like(probs, 1.0 / num_classes))
    return probs


def ordinal_cumulative_logits_to_pred(logits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Predict integer ordinal class in ``0..K-1`` by counting ``P(y > k) > threshold``."""
    return (torch.sigmoid(logits) > threshold).sum(dim=1).long()


class ClassificationLossDispatcher(nn.Module):
    """Domain-aware supervised classification loss with strict shape/dtype validation."""

    def __init__(
        self,
        binary_mode: str = "two_logit_ce",
        ordinal_mode: str = "cumulative_bce",
    ) -> None:
        super().__init__()
        if binary_mode not in {"two_logit_ce", "one_logit_bce"}:
            raise ValueError(f"Unsupported binary_mode: {binary_mode!r}")
        if ordinal_mode not in {"cumulative_bce", "ce"}:
            raise ValueError(f"Unsupported ordinal_mode: {ordinal_mode!r}")
        self.binary_mode = binary_mode
        self.ordinal_mode = ordinal_mode
        self.ce = nn.CrossEntropyLoss()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        domain: str,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        spec = get_spec(domain)
        if not logits.is_floating_point():
            raise TypeError(f"{domain}: logits must be floating point, got {logits.dtype}")
        if logits.ndim != 2:
            raise ValueError(
                f"{domain}: expected 2D logits [B, C], got shape {tuple(logits.shape)}"
            )

        if spec.task == "multi-label":
            if logits.shape[1] != spec.num_classes:
                raise ValueError(
                    f"{domain} (multi-label): expected {spec.num_classes} logits, "
                    f"got {logits.shape[1]}"
                )
            if targets.ndim != 2 or targets.shape != logits.shape:
                raise ValueError(
                    f"{domain} (multi-label): expected targets shape {tuple(logits.shape)}, "
                    f"got {tuple(targets.shape)}"
                )
            if not targets.is_floating_point():
                raise TypeError(
                    f"{domain} (multi-label): BCEWithLogitsLoss requires float targets, "
                    f"got {targets.dtype}"
                )
            return self.bce(logits, targets)

        # Remaining tasks use scalar class label per sample: accept [B] or [B, 1]
        if targets.ndim == 2 and targets.shape[1] == 1:
            targets_1d = targets.squeeze(1)
        elif targets.ndim == 1:
            targets_1d = targets
        else:
            raise ValueError(
                f"{domain} ({spec.task}): expected targets shape [B] or [B, 1], "
                f"got {tuple(targets.shape)}"
            )

        if targets_1d.shape[0] != logits.shape[0]:
            raise ValueError(
                f"{domain}: batch size mismatch between logits ({logits.shape[0]}) "
                f"and targets ({targets_1d.shape[0]})"
            )

        if spec.task == "multi-class":
            if targets_1d.dtype not in (torch.int64, torch.int32, torch.long):
                raise TypeError(
                    f"{domain} (multi-class): CrossEntropyLoss requires integer targets, "
                    f"got {targets_1d.dtype}"
                )
            if logits.shape[1] != spec.num_classes:
                raise ValueError(
                    f"{domain} (multi-class): expected {spec.num_classes} logits, "
                    f"got {logits.shape[1]}"
                )
            return self.ce(logits, targets_1d.long())

        if spec.task == "binary":
            if self.binary_mode == "two_logit_ce":
                if targets_1d.dtype not in (torch.int64, torch.int32, torch.long):
                    raise TypeError(
                        f"{domain} (binary two_logit_ce): expected integer targets, "
                        f"got {targets_1d.dtype}"
                    )
                if logits.shape[1] != 2:
                    raise ValueError(
                        f"{domain} (binary two_logit_ce): expected 2 logits, "
                        f"got {logits.shape[1]}"
                    )
                return self.ce(logits, targets_1d.long())
            # one_logit_bce
            if logits.shape[1] != 1:
                raise ValueError(
                    f"{domain} (binary one_logit_bce): expected 1 logit, got {logits.shape[1]}"
                )
            if targets_1d.dtype not in (torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.int64, torch.int32):
                raise TypeError(
                    f"{domain} (binary one_logit_bce): unsupported target dtype {targets_1d.dtype}"
                )
            return self.bce(logits, targets_1d.float().unsqueeze(1))

        if spec.task == "ordinal":
            if targets_1d.dtype not in (torch.int64, torch.int32, torch.long):
                raise TypeError(
                    f"{domain} (ordinal): expected integer targets in 0..{spec.num_classes - 1}, "
                    f"got {targets_1d.dtype}"
                )
            if self.ordinal_mode == "cumulative_bce":
                expected_logits = spec.num_classes - 1
                if logits.shape[1] != expected_logits:
                    raise ValueError(
                        f"{domain} (ordinal cumulative_bce): expected {expected_logits} logits, "
                        f"got {logits.shape[1]}"
                    )
                cum_targets = ordinal_targets_from_labels(targets_1d.long(), spec.num_classes)
                return self.bce(logits, cum_targets)
            # Benchmark-compatible 5-class CE alternative
            if logits.shape[1] != spec.num_classes:
                raise ValueError(
                    f"{domain} (ordinal ce): expected {spec.num_classes} logits, "
                    f"got {logits.shape[1]}"
                )
            return self.ce(logits, targets_1d.long())

        raise ValueError(f"Unsupported task type {spec.task!r} for domain {domain!r}")


class ConsistencyLoss(nn.Module):
    """Configurable projection consistency loss interface (teacher output detached)."""

    def __init__(self, consistency_type: str = "normalized_mse", eps: float = 1e-8) -> None:
        super().__init__()
        valid = {"normalized_mse", "cosine", "mse", "none"}
        if consistency_type not in valid:
            raise ValueError(
                f"Unsupported consistency_type {consistency_type!r}. Valid: {sorted(valid)}"
            )
        self.consistency_type = consistency_type
        self.eps = eps

    def forward(
        self,
        z_student: torch.Tensor,
        z_teacher: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.consistency_type == "none" or z_teacher is None:
            return z_student.new_tensor(0.0)

        if z_student.shape != z_teacher.shape:
            raise ValueError(
                f"Projection shape mismatch: student {tuple(z_student.shape)} "
                f"vs teacher {tuple(z_teacher.shape)}"
            )

        z_t = z_teacher.detach()

        if self.consistency_type == "normalized_mse":
            # Blueprint §6.2: mean(|| normalize(z_s) - normalize(stopgrad(z_t)) ||^2_2)
            z_s_n = F.normalize(z_student, p=2, dim=-1, eps=self.eps)
            z_t_n = F.normalize(z_t, p=2, dim=-1, eps=self.eps)
            return ((z_s_n - z_t_n) ** 2).sum(dim=-1).mean()

        if self.consistency_type == "cosine":
            return (1.0 - F.cosine_similarity(z_student, z_t, dim=-1, eps=self.eps)).mean()

        if self.consistency_type == "mse":
            return F.mse_loss(z_student, z_t)

        raise RuntimeError(f"Unhandled consistency_type: {self.consistency_type!r}")


class CycliSTLoss(nn.Module):
    """Combined objective: ``L_total = L_cls + lambda_consistency * L_consist``."""

    def __init__(
        self,
        binary_mode: str = "two_logit_ce",
        ordinal_mode: str = "cumulative_bce",
        consistency_type: str = "normalized_mse",
        lambda_consistency: float = 1.0,
    ) -> None:
        super().__init__()
        self.cls_loss = ClassificationLossDispatcher(
            binary_mode=binary_mode,
            ordinal_mode=ordinal_mode,
        )
        self.consist_loss = ConsistencyLoss(consistency_type=consistency_type)
        self.lambda_consistency = float(lambda_consistency)

    def forward(
        self,
        domain: str,
        logits: torch.Tensor,
        targets: torch.Tensor,
        z_student: torch.Tensor,
        z_teacher: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        l_cls = self.cls_loss(domain=domain, logits=logits, targets=targets)
        l_consist = self.consist_loss(z_student=z_student, z_teacher=z_teacher)
        l_total = l_cls + self.lambda_consistency * l_consist
        return {
            "total": l_total,
            "cls": l_cls.detach(),
            "consist": l_consist.detach(),
        }

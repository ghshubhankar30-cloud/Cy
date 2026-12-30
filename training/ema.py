"""Named-parameter EMA updater and configurable teacher BN-buffer policy.

Important fidelity note:
- Alberti (2026) Ch. 8 (pp. 29-30) states: "exponential moving average updates are
  restricted to shared backbone weights rather than modality-specific normalization
  layers."
- Therefore, by default ``ema_scope="backbone_only"`` updates ONLY non-DSBN named
  parameters in ``backbone``, strictly excluding DSBN affine weights/biases.
- Set ``ema_scope="backbone_and_projector"`` to also EMA the projector (blueprint spec).
- Never zips student and teacher parameters positionally (teacher has no task heads).
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from models.dsbn import collect_dsbn_modules, is_dsbn_key
from models.student import CycliSTStudent
from models.teacher import CycliSTTeacher


class EMAUpdater:
    """Explicit named-parameter EMA updater with configurable scope and BN buffer policy."""

    VALID_SCOPES = {"backbone_only", "backbone_and_projector"}
    VALID_BN_POLICIES = {"copy_active", "ema_active", "none"}
    VALID_SCHEDULES = {"constant", "cosine"}

    def __init__(
        self,
        momentum: float = 0.99,
        scope: str = "backbone_only",
        bn_buffer_policy: str = "copy_active",
        bn_buffer_momentum: float = 0.99,
        schedule: str = "constant",
        total_steps: Optional[int] = None,
    ) -> None:
        if not (0.0 <= momentum <= 1.0):
            raise ValueError(f"EMA momentum must be in [0, 1], got {momentum}")
        if scope not in self.VALID_SCOPES:
            raise ValueError(f"Invalid EMA scope {scope!r}. Valid: {sorted(self.VALID_SCOPES)}")
        if bn_buffer_policy not in self.VALID_BN_POLICIES:
            raise ValueError(
                f"Invalid bn_buffer_policy {bn_buffer_policy!r}. "
                f"Valid: {sorted(self.VALID_BN_POLICIES)}"
            )
        if schedule not in self.VALID_SCHEDULES:
            raise ValueError(
                f"Invalid EMA schedule {schedule!r}. Valid: {sorted(self.VALID_SCHEDULES)}"
            )
        if not (0.0 <= bn_buffer_momentum <= 1.0):
            raise ValueError(
                f"bn_buffer_momentum must be in [0, 1], got {bn_buffer_momentum}"
            )

        self.base_momentum = float(momentum)
        self.scope = scope
        self.bn_buffer_policy = bn_buffer_policy
        self.bn_buffer_momentum = float(bn_buffer_momentum)
        self.schedule = schedule
        self.total_steps = total_steps

    def get_momentum(self, step: int = 0) -> float:
        """Compute EMA decay alpha at ``step``."""
        if self.schedule == "constant" or not self.total_steps or self.total_steps <= 1:
            return self.base_momentum
        progress = min(max(step / float(self.total_steps), 0.0), 1.0)
        return 1.0 - (1.0 - self.base_momentum) * (math.cos(math.pi * progress) + 1.0) * 0.5

    def matched_parameter_names(
        self,
        student: CycliSTStudent,
        teacher: CycliSTTeacher,
    ) -> List[Tuple[str, nn.Parameter, nn.Parameter]]:
        """Return strictly name-matched ``(full_name, student_param, teacher_param)`` pairs."""
        submodules = ["backbone"]
        if self.scope == "backbone_and_projector":
            submodules.append("projector")

        pairs: List[Tuple[str, nn.Parameter, nn.Parameter]] = []
        for sub_name in submodules:
            s_params = dict(getattr(student, sub_name).named_parameters())
            t_params = dict(getattr(teacher, sub_name).named_parameters())
            if set(s_params.keys()) != set(t_params.keys()):
                missing_t = sorted(set(s_params.keys()) - set(t_params.keys()))
                missing_s = sorted(set(t_params.keys()) - set(s_params.keys()))
                raise RuntimeError(
                    f"Parameter mismatch in {sub_name}: "
                    f"missing in teacher={missing_t}, missing in student={missing_s}"
                )
            for name in sorted(s_params.keys()):
                # Thesis pp. 29-30: exclude modality-specific DSBN affine weights from EMA.
                if is_dsbn_key(name):
                    continue
                sp = s_params[name]
                tp = t_params[name]
                if sp.shape != tp.shape:
                    raise RuntimeError(
                        f"Shape mismatch for {sub_name}.{name}: {sp.shape} vs {tp.shape}"
                    )
                pairs.append((f"{sub_name}.{name}", sp, tp))
        return pairs

    @torch.no_grad()
    def update(
        self,
        student: CycliSTStudent,
        teacher: CycliSTTeacher,
        active_domain: str,
        step: int = 0,
    ) -> float:
        """Apply one EMA update step and the configured active-domain BN-buffer policy.

        Returns the momentum alpha used.
        """
        alpha = self.get_momentum(step)
        pairs = self.matched_parameter_names(student, teacher)
        for _name, s_param, t_param in pairs:
            t_param.data.mul_(alpha).add_(s_param.data, alpha=1.0 - alpha)

        self._update_bn_buffers(student, teacher, active_domain)
        return alpha

    @torch.no_grad()
    def _update_bn_buffers(
        self,
        student: CycliSTStudent,
        teacher: CycliSTTeacher,
        active_domain: str,
    ) -> None:
        if self.bn_buffer_policy == "none":
            return

        if student.backbone.use_dsbn:
            s_dsbns = collect_dsbn_modules(student.backbone)
            t_dsbns = collect_dsbn_modules(teacher.backbone)
            if set(s_dsbns.keys()) != set(t_dsbns.keys()):
                raise RuntimeError("DSBN module mismatch between student and teacher")
            for name in sorted(s_dsbns.keys()):
                s_bn = s_dsbns[name].get_bn(active_domain)
                t_bn = t_dsbns[name].get_bn(active_domain)
                self._sync_single_bn(s_bn, t_bn)
        else:
            # Shared BN ablation: match BatchNorm2d modules by name
            s_bns = {n: m for n, m in student.backbone.named_modules() if isinstance(m, nn.BatchNorm2d)}
            t_bns = {n: m for n, m in teacher.backbone.named_modules() if isinstance(m, nn.BatchNorm2d)}
            for name in sorted(s_bns.keys()):
                self._sync_single_bn(s_bns[name], t_bns[name])

    def _sync_single_bn(self, s_bn: nn.BatchNorm2d, t_bn: nn.BatchNorm2d) -> None:
        if not s_bn.track_running_stats or not t_bn.track_running_stats:
            return
        if self.bn_buffer_policy == "copy_active":
            t_bn.running_mean.copy_(s_bn.running_mean)
            t_bn.running_var.copy_(s_bn.running_var)
            t_bn.num_batches_tracked.copy_(s_bn.num_batches_tracked)
        elif self.bn_buffer_policy == "ema_active":
            m = self.bn_buffer_momentum
            t_bn.running_mean.mul_(m).add_(s_bn.running_mean, alpha=1.0 - m)
            t_bn.running_var.mul_(m).add_(s_bn.running_var, alpha=1.0 - m)
            t_bn.num_batches_tracked.copy_(s_bn.num_batches_tracked)

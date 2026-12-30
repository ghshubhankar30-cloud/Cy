"""Evaluation runner for student and teacher models across MedMNIST domains.

Note on Teacher evaluation:
Because the CycliST teacher has no separate classification heads during training,
its evaluation applies the student's domain-specific classification head
``student.heads[domain]`` on top of the teacher's representation (matching
``student.head_input``: projector output or pooled backbone feature).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.medmnist_loader import unpack_batch
from datasets.registry import TABLE_8_1_TARGETS, get_spec
from evaluation.metrics import compute_domain_metrics
from models.student import CycliSTStudent
from models.teacher import CycliSTTeacher


@torch.no_grad()
def evaluate_single_domain(
    domain: str,
    loader: DataLoader,
    student: CycliSTStudent,
    teacher: Optional[CycliSTTeacher],
    device: torch.device,
    binary_mode: str = "two_logit_ce",
    ordinal_mode: str = "cumulative_bce",
    multilabel_threshold: float = 0.5,
) -> Dict[str, Dict]:
    """Evaluate student (and teacher if provided) on one domain DataLoader."""
    was_training = student.training
    student.eval()
    student.set_domain(domain)

    if teacher is not None:
        teacher.eval()
        teacher.set_domain(domain)

    s_logits_list: List[torch.Tensor] = []
    t_logits_list: List[torch.Tensor] = []
    targets_list: List[torch.Tensor] = []

    for batch in loader:
        x_s, x_t, targets = unpack_batch(batch)
        x_s = x_s.to(device, non_blocking=True)
        targets_list.append(targets.cpu())

        s_out = student(x_s, domain=domain)
        s_logits_list.append(s_out["logits"].cpu())

        if teacher is not None:
            x_t = x_t.to(device, non_blocking=True)
            t_out = teacher(x_t, domain=domain)
            head_feat = t_out["proj"] if student.head_input == "projector" else t_out["features"]
            t_logits = student.heads[domain](head_feat)
            t_logits_list.append(t_logits.cpu())

    all_targets = torch.cat(targets_list, dim=0)
    all_s_logits = torch.cat(s_logits_list, dim=0)

    result: Dict[str, Dict] = {
        "student": compute_domain_metrics(
            domain=domain,
            logits=all_s_logits,
            targets=all_targets,
            binary_mode=binary_mode,
            ordinal_mode=ordinal_mode,
            multilabel_threshold=multilabel_threshold,
        )
    }

    if teacher is not None:
        all_t_logits = torch.cat(t_logits_list, dim=0)
        result["teacher"] = compute_domain_metrics(
            domain=domain,
            logits=all_t_logits,
            targets=all_targets,
            binary_mode=binary_mode,
            ordinal_mode=ordinal_mode,
            multilabel_threshold=multilabel_threshold,
        )

    if was_training:
        student.train()

    return result


@torch.no_grad()
def evaluate_all_domains(
    student: CycliSTStudent,
    teacher: Optional[CycliSTTeacher],
    loaders: Dict[str, DataLoader],
    device: torch.device,
    binary_mode: str = "two_logit_ce",
    ordinal_mode: str = "cumulative_bce",
    multilabel_threshold: float = 0.5,
) -> Dict:
    """Evaluate student and teacher independently across all configured domains."""
    per_domain: Dict[str, Dict] = {}
    s_aucs: List[float] = []
    t_aucs: List[float] = []

    for domain, loader in loaders.items():
        res = evaluate_single_domain(
            domain=domain,
            loader=loader,
            student=student,
            teacher=teacher,
            device=device,
            binary_mode=binary_mode,
            ordinal_mode=ordinal_mode,
            multilabel_threshold=multilabel_threshold,
        )
        per_domain[domain] = res
        if res["student"]["auc"] is not None:
            s_aucs.append(float(res["student"]["auc"]))
        if "teacher" in res and res["teacher"]["auc"] is not None:
            t_aucs.append(float(res["teacher"]["auc"]))

    return {
        "per_domain": per_domain,
        # Equal-weight unweighted mean across domains with valid AUC
        "student_mean_auc": float(np.mean(s_aucs)) if s_aucs else None,
        "teacher_mean_auc": float(np.mean(t_aucs)) if t_aucs else None,
        "aggregate_definition": "equal-weight unweighted mean of per-domain primary AUC",
    }


def format_comparison_markdown(eval_results: Dict) -> str:
    """Format per-domain AUC (%) against Table 8.1 reference targets from Alberti (2026)."""
    lines = [
        "| Domain | Dataset | Task | Student AUC (%) | Teacher AUC (%) | Thesis Baseline (%) | Thesis CycliST (%) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    per_domain = eval_results["per_domain"]
    for domain, res in per_domain.items():
        spec = get_spec(domain)
        s_auc = res["student"]["auc"]
        s_str = f"{s_auc * 100:.2f}" if s_auc is not None else "n/a"
        t_auc = res.get("teacher", {}).get("auc")
        t_str = f"{t_auc * 100:.2f}" if t_auc is not None else "n/a"
        base, base_std, target = TABLE_8_1_TARGETS[domain]
        lines.append(
            f"| {domain} | {spec.display_name} | {spec.task} | {s_str} | {t_str} | "
            f"{base:.2f} ± {base_std:.2f} | {target:.2f} |"
        )
    sm = eval_results.get("student_mean_auc")
    tm = eval_results.get("teacher_mean_auc")
    lines.append("")
    lines.append(
        f"**Unweighted mean AUC (equal weight per domain):** "
        f"Student = {sm * 100:.2f}% | Teacher = {tm * 100:.2f}%"
        if (sm is not None and tm is not None)
        else f"**Unweighted mean AUC (equal weight per domain):** Student = {sm} | Teacher = {tm}"
    )
    return "\n".join(lines)

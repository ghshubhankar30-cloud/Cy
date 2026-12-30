"""Task-specific evaluation metrics for all 12 MedMNIST 2D datasets.

Handles:
- Multi-class: accuracy, macro-F1, OvR macro AUC
- Binary (two_logit_ce or one_logit_bce): AUC, accuracy, F1, sensitivity, specificity
- Multi-label (ChestMNIST): macro-AUC, micro-AUC, macro-F1 at explicit threshold
- Ordinal (RetinaMNIST, cumulative_bce or ce): MAE, accuracy, QWK, macro OvR AUC
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    mean_absolute_error,
    roc_auc_score,
)

from datasets.registry import get_spec
from training.losses import (
    ordinal_cumulative_logits_to_pred,
    ordinal_cumulative_logits_to_probs,
)


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray, **kwargs) -> Optional[float]:
    """Compute ROC-AUC, returning None if only a single class is present in a tiny split."""
    try:
        val = float(roc_auc_score(y_true, y_score, **kwargs))
        return None if np.isnan(val) else val
    except ValueError:
        return None


def _safe_multilabel_macro_auc(y_true: np.ndarray, y_prob: np.ndarray) -> Optional[float]:
    aucs = []
    for c in range(y_true.shape[1]):
        col = y_true[:, c]
        if len(np.unique(col)) < 2:
            continue
        val = _safe_auc(col, y_prob[:, c])
        if val is not None:
            aucs.append(val)
    return float(np.mean(aucs)) if aucs else None


def _safe_multiclass_ovr_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int,
) -> Optional[float]:
    present = np.unique(y_true)
    if len(present) < 2:
        return None
    if len(present) == num_classes:
        return _safe_auc(y_true, y_prob, multi_class="ovr", average="macro")
    # Fallback when a small synthetic/smoke split omits one or more classes
    aucs = []
    for c in present:
        binary = (y_true == c).astype(np.int64)
        val = _safe_auc(binary, y_prob[:, int(c)])
        if val is not None:
            aucs.append(val)
    return float(np.mean(aucs)) if aucs else None


def compute_domain_metrics(
    domain: str,
    logits: torch.Tensor,
    targets: torch.Tensor,
    binary_mode: str = "two_logit_ce",
    ordinal_mode: str = "cumulative_bce",
    multilabel_threshold: float = 0.5,
) -> Dict[str, Optional[float]]:
    """Compute task-appropriate metrics for one domain from raw logits and targets."""
    spec = get_spec(domain)
    logits_cpu = logits.detach().float().cpu()
    targets_cpu = targets.detach().cpu()

    if spec.task == "multi-label":
        y_true = targets_cpu.numpy().astype(np.int64)
        y_prob = torch.sigmoid(logits_cpu).numpy()
        y_pred = (y_prob >= multilabel_threshold).astype(np.int64)
        macro_auc = _safe_multilabel_macro_auc(y_true, y_prob)
        micro_auc = _safe_auc(y_true.ravel(), y_prob.ravel())
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        return {
            "task": spec.task,
            "auc": macro_auc,
            "macro_auc": macro_auc,
            "micro_auc": micro_auc,
            "macro_f1": macro_f1,
            "threshold": multilabel_threshold,
        }

    y_true = targets_cpu.view(-1).numpy().astype(np.int64)

    if spec.task == "multi-class":
        y_prob = torch.softmax(logits_cpu, dim=-1).numpy()
        y_pred = np.argmax(y_prob, axis=1)
        return {
            "task": spec.task,
            "auc": _safe_multiclass_ovr_auc(y_true, y_prob, spec.num_classes),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        }

    if spec.task == "binary":
        if binary_mode == "two_logit_ce":
            probs_2 = torch.softmax(logits_cpu, dim=-1).numpy()
            y_score = probs_2[:, 1]
            y_pred = np.argmax(probs_2, axis=1)
        elif binary_mode == "one_logit_bce":
            y_score = torch.sigmoid(logits_cpu.squeeze(1)).numpy()
            y_pred = (y_score >= 0.5).astype(np.int64)
        else:
            raise ValueError(f"Unsupported binary_mode: {binary_mode!r}")

        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else None
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else None
        return {
            "task": spec.task,
            "auc": _safe_auc(y_true, y_score) if len(np.unique(y_true)) == 2 else None,
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "sensitivity": sensitivity,
            "specificity": specificity,
        }

    if spec.task == "ordinal":
        if ordinal_mode == "cumulative_bce":
            y_prob = ordinal_cumulative_logits_to_probs(logits_cpu).numpy()
            y_pred = ordinal_cumulative_logits_to_pred(logits_cpu).numpy()
        elif ordinal_mode == "ce":
            y_prob = torch.softmax(logits_cpu, dim=-1).numpy()
            y_pred = np.argmax(y_prob, axis=1)
        else:
            raise ValueError(f"Unsupported ordinal_mode: {ordinal_mode!r}")

        qwk = (
            float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
            if len(np.unique(np.concatenate([y_true, y_pred]))) > 1
            else 0.0
        )
        return {
            "task": spec.task,
            "auc": _safe_multiclass_ovr_auc(y_true, y_prob, spec.num_classes),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "qwk": qwk,
        }

    raise ValueError(f"Unknown task {spec.task!r} for domain {domain!r}")

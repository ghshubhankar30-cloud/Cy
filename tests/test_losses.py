"""Unit tests for task-aware classification loss dispatcher and consistency loss."""

from __future__ import annotations

import math

import pytest
import torch

from datasets.registry import ALL_DOMAINS, get_num_outputs
from training.losses import (
    ClassificationLossDispatcher,
    ConsistencyLoss,
    CycliSTLoss,
    ordinal_cumulative_logits_to_probs,
    ordinal_targets_from_labels,
)


def test_loss_dispatch_all_tasks_valid_shapes_and_dtypes():
    disp = ClassificationLossDispatcher(
        binary_mode="two_logit_ce", ordinal_mode="cumulative_bce"
    )
    bs = 4
    for d in ALL_DOMAINS:
        out_dim = get_num_outputs(d, "two_logit_ce", "cumulative_bce")
        logits = torch.randn(bs, out_dim)
        if d == "chest":
            targets = torch.randint(0, 2, (bs, 14)).float()
        elif d in {"pneumonia", "breast"}:
            targets = torch.randint(0, 2, (bs, 1)).long()
        elif d == "retina":
            targets = torch.randint(0, 5, (bs, 1)).long()
        else:
            c = out_dim
            targets = torch.randint(0, c, (bs,)).long()
        loss = disp(d, logits, targets)
        assert loss.ndim == 0
        assert torch.isfinite(loss)


def test_loss_dispatch_rejects_wrong_shapes_and_dtypes():
    disp = ClassificationLossDispatcher(
        binary_mode="two_logit_ce", ordinal_mode="cumulative_bce"
    )
    # ChestMNIST must NOT accept integer 1D class targets
    with pytest.raises((ValueError, TypeError)):
        disp("chest", torch.randn(4, 14), torch.randint(0, 14, (4,)).long())

    # ChestMNIST must NOT accept integer 2D targets
    with pytest.raises(TypeError):
        disp("chest", torch.randn(4, 14), torch.randint(0, 2, (4, 14)).long())

    # Multi-class must reject float labels
    with pytest.raises(TypeError):
        disp("path", torch.randn(4, 9), torch.zeros(4).float())

    # RetinaMNIST cumulative_bce requires 4 logits, not 5
    with pytest.raises(ValueError):
        disp("retina", torch.randn(4, 5), torch.randint(0, 5, (4,)).long())


def test_binary_one_logit_bce_and_ordinal_ce_modes():
    disp = ClassificationLossDispatcher(binary_mode="one_logit_bce", ordinal_mode="ce")
    loss_bin = disp("pneumonia", torch.randn(4, 1), torch.randint(0, 2, (4,)).long())
    loss_ord = disp("retina", torch.randn(4, 5), torch.randint(0, 5, (4,)).long())
    assert torch.isfinite(loss_bin) and torch.isfinite(loss_ord)


def test_ordinal_targets_and_prob_conversion():
    labels = torch.tensor([0, 2, 4])
    cum = ordinal_targets_from_labels(labels, num_classes=5)
    expected = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )
    assert torch.equal(cum, expected)

    probs = ordinal_cumulative_logits_to_probs(torch.randn(6, 4))
    assert probs.shape == (6, 5)
    assert torch.allclose(probs.sum(dim=1), torch.ones(6), atol=1e-5)
    assert (probs >= 0).all()


def test_consistency_loss_numerics_and_stopgrad():
    z_s = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    z_t = torch.tensor([[1.0, 0.0], [1.0, 0.0]], requires_grad=True)

    loss_nmse = ConsistencyLoss("normalized_mse")(z_s, z_t)
    # Row 0 identical -> 0.0; Row 1 orthogonal unit vectors -> squared L2 = 2.0; mean = 1.0
    assert math.isclose(loss_nmse.item(), 1.0, rel_tol=1e-5)

    loss_cos = ConsistencyLoss("cosine")(z_s, z_t)
    # Row 0 cos=1 -> 0; Row 1 cos=0 -> 1; mean = 0.5
    assert math.isclose(loss_cos.item(), 0.5, rel_tol=1e-5)

    loss_nmse.backward()
    assert z_s.grad is not None
    assert z_t.grad is None  # Teacher output detached!

    loss_none = ConsistencyLoss("none")(z_s, z_t)
    assert loss_none.item() == 0.0


def test_total_loss_weighting():
    criterion = CycliSTLoss(
        consistency_type="normalized_mse",
        lambda_consistency=0.5,
    )
    logits = torch.randn(3, 9, requires_grad=True)
    targets = torch.tensor([0, 3, 8])
    z_s = torch.randn(3, 16, requires_grad=True)
    z_t = torch.randn(3, 16)
    out = criterion("path", logits, targets, z_s, z_t)
    expected = out["cls"].item() + 0.5 * out["consist"].item()
    assert math.isclose(out["total"].item(), expected, rel_tol=1e-5)

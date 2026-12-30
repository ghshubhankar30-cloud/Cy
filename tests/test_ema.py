"""Unit tests for named-parameter EMA updates and teacher BN-buffer policy."""

from __future__ import annotations

import copy

import torch

from models.dsbn import collect_dsbn_modules, is_dsbn_key
from models.student import CycliSTStudent
from models.teacher import CycliSTTeacher
from training.ema import EMAUpdater


def _make_pair():
    torch.manual_seed(7)
    student = CycliSTStudent(
        domain_keys=["path", "breast"],
        pretrained=False,
        use_dsbn=True,
        projector_hidden_dim=64,
        projector_out_dim=32,
    )
    teacher = CycliSTTeacher.from_student(student)
    return student, teacher


def test_ema_exact_math_and_excludes_dsbn_params():
    student, teacher = _make_pair()

    # Record initial teacher conv weight, DSBN affine weight, and projector weight
    t_conv_init = teacher.backbone.encoder.conv1.weight.clone()
    t_dsbn_path_init = collect_dsbn_modules(teacher.backbone)["encoder.bn1"].bns["path"].weight.clone()
    t_dsbn_breast_init = collect_dsbn_modules(teacher.backbone)["encoder.bn1"].bns["breast"].weight.clone()
    t_proj_init = teacher.projector.net[0].weight.clone()

    # Perturb student backbone conv, DSBN affine, and projector weights
    with torch.no_grad():
        student.backbone.encoder.conv1.weight.add_(2.0)
        collect_dsbn_modules(student.backbone)["encoder.bn1"].bns["path"].weight.add_(3.0)
        collect_dsbn_modules(student.backbone)["encoder.bn1"].bns["breast"].weight.add_(4.0)
        student.projector.net[0].weight.add_(5.0)

    s_conv_after = student.backbone.encoder.conv1.weight.clone()

    updater = EMAUpdater(momentum=0.9, scope="backbone_only", bn_buffer_policy="none")
    pairs = updater.matched_parameter_names(student, teacher)
    assert all(not is_dsbn_key(name) for name, _, _ in pairs)
    assert all(name.startswith("backbone.") for name, _, _ in pairs)

    alpha = updater.update(student, teacher, active_domain="path", step=0)
    assert alpha == 0.9

    # Exact mathematical EMA check on shared backbone conv1
    expected_conv = 0.9 * t_conv_init + 0.1 * s_conv_after
    assert torch.allclose(teacher.backbone.encoder.conv1.weight, expected_conv, atol=1e-6)

    # Thesis pp. 29-30: DSBN affine weights NOT EMA-updated
    assert torch.equal(
        collect_dsbn_modules(teacher.backbone)["encoder.bn1"].bns["path"].weight,
        t_dsbn_path_init,
    )
    assert torch.equal(
        collect_dsbn_modules(teacher.backbone)["encoder.bn1"].bns["breast"].weight,
        t_dsbn_breast_init,
    )

    # Projector NOT updated under scope="backbone_only"
    assert torch.equal(teacher.projector.net[0].weight, t_proj_init)


def test_ema_backbone_and_projector_scope():
    student, teacher = _make_pair()
    t_proj_init = teacher.projector.net[0].weight.clone()
    with torch.no_grad():
        student.projector.net[0].weight.add_(1.5)
    s_proj_after = student.projector.net[0].weight.clone()

    updater = EMAUpdater(
        momentum=0.8,
        scope="backbone_and_projector",
        bn_buffer_policy="none",
    )
    updater.update(student, teacher, active_domain="path", step=0)
    expected_proj = 0.8 * t_proj_init + 0.2 * s_proj_after
    assert torch.allclose(teacher.projector.net[0].weight, expected_proj, atol=1e-6)


def test_bn_buffer_policies_only_touch_active_domain():
    student, teacher = _make_pair()
    s_dsbn = collect_dsbn_modules(student.backbone)["encoder.bn1"]
    t_dsbn = collect_dsbn_modules(teacher.backbone)["encoder.bn1"]

    with torch.no_grad():
        s_dsbn.bns["path"].running_mean.fill_(10.0)
        s_dsbn.bns["path"].running_var.fill_(3.0)
        s_dsbn.bns["path"].num_batches_tracked.fill_(7)
        s_dsbn.bns["breast"].running_mean.fill_(99.0)
        s_dsbn.bns["breast"].num_batches_tracked.fill_(42)

    breast_mean_before = copy.deepcopy(t_dsbn.bns["breast"].running_mean)
    breast_count_before = copy.deepcopy(t_dsbn.bns["breast"].num_batches_tracked)

    # copy_active
    EMAUpdater(momentum=0.9, bn_buffer_policy="copy_active").update(
        student, teacher, active_domain="path"
    )
    assert torch.allclose(t_dsbn.bns["path"].running_mean, s_dsbn.bns["path"].running_mean)
    assert torch.equal(t_dsbn.bns["path"].num_batches_tracked, s_dsbn.bns["path"].num_batches_tracked)
    # Inactive domain untouched
    assert torch.equal(t_dsbn.bns["breast"].running_mean, breast_mean_before)
    assert torch.equal(t_dsbn.bns["breast"].num_batches_tracked, breast_count_before)

    # ema_active
    prev_mean = t_dsbn.bns["path"].running_mean.clone()
    with torch.no_grad():
        s_dsbn.bns["path"].running_mean.fill_(20.0)
    EMAUpdater(
        momentum=0.9,
        bn_buffer_policy="ema_active",
        bn_buffer_momentum=0.5,
    ).update(student, teacher, active_domain="path")
    assert torch.allclose(
        t_dsbn.bns["path"].running_mean,
        0.5 * prev_mean + 0.5 * s_dsbn.bns["path"].running_mean,
    )
    assert torch.equal(t_dsbn.bns["breast"].running_mean, breast_mean_before)

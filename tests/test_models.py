"""Unit tests for Student and Teacher model architecture, shapes, and no-grad behavior."""

from __future__ import annotations

import pytest
import torch

from datasets.registry import ALL_DOMAINS, get_num_outputs
from models.dsbn import get_active_domains
from models.student import CycliSTStudent
from models.teacher import CycliSTTeacher


@pytest.mark.parametrize("head_input", ["projector", "backbone"])
def test_student_all_12_head_shapes_and_feature_dims(head_input: str):
    student = CycliSTStudent(
        domain_keys=ALL_DOMAINS,
        pretrained=False,
        use_dsbn=True,
        projector_hidden_dim=128,
        projector_out_dim=64,
        head_input=head_input,
        binary_mode="two_logit_ce",
        ordinal_mode="cumulative_bce",
    )
    student.eval()
    x = torch.randn(2, 3, 32, 32)
    for d in ALL_DOMAINS:
        out = student(x, domain=d)
        assert out["features"].shape == (2, 2048)
        assert out["proj"].shape == (2, 64)
        expected_out = get_num_outputs(d, "two_logit_ce", "cumulative_bce")
        assert out["logits"].shape == (2, expected_out)
        active = get_active_domains(student.backbone)
        assert len(active) == 53  # ResNet-50 has 53 BatchNorm2d layers
        assert all(v == d for v in active.values())


def test_alternative_binary_and_ordinal_head_shapes():
    student = CycliSTStudent(
        domain_keys=["pneumonia", "breast", "retina"],
        pretrained=False,
        projector_hidden_dim=64,
        projector_out_dim=32,
        binary_mode="one_logit_bce",
        ordinal_mode="ce",
    )
    student.eval()
    x = torch.randn(2, 3, 32, 32)
    assert student(x, domain="pneumonia")["logits"].shape == (2, 1)
    assert student(x, domain="breast")["logits"].shape == (2, 1)
    assert student(x, domain="retina")["logits"].shape == (2, 5)


def test_teacher_init_matches_student_and_stays_frozen_eval():
    student = CycliSTStudent(
        domain_keys=["path", "chest", "retina"],
        pretrained=False,
        use_dsbn=True,
        projector_hidden_dim=128,
        projector_out_dim=64,
    )
    teacher = CycliSTTeacher.from_student(student)

    # Teacher has no heads attribute
    assert not hasattr(teacher, "heads")

    # All teacher parameters match student backbone/projector at init
    s_b = dict(student.backbone.named_parameters())
    t_b = dict(teacher.backbone.named_parameters())
    assert set(s_b.keys()) == set(t_b.keys())
    for k in s_b:
        assert torch.equal(s_b[k], t_b[k])

    s_p = dict(student.projector.named_parameters())
    t_p = dict(teacher.projector.named_parameters())
    assert set(s_p.keys()) == set(t_p.keys())
    for k in s_p:
        assert torch.equal(s_p[k], t_p[k])

    # Frozen and locked in eval mode even after .train(True)
    assert all(not p.requires_grad for p in teacher.parameters())
    teacher.train(True)
    assert not teacher.training
    assert all(not m.training for m in teacher.modules())

    # Forward outputs are detached and create no gradients
    x = torch.randn(2, 3, 32, 32, requires_grad=True)
    t_out = teacher(x, domain="path")
    assert not t_out["features"].requires_grad
    assert not t_out["proj"].requires_grad
    assert all(p.grad is None for p in teacher.parameters())

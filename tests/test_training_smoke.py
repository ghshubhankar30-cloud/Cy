"""Integration and smoke tests: overfit, checkpoint resume, scheduler, 12-domain cycle."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from datasets.medmnist_loader import _create_medmnist_split, build_domain_loaders
from datasets.registry import ALL_DOMAINS, get_spec, verify_against_medmnist_info
from evaluation.evaluate import evaluate_all_domains
from models.student import CycliSTStudent
from models.teacher import CycliSTTeacher
from training.losses import CycliSTLoss
from training.scheduler import CyclicTaskScheduler
from training.trainer import CycliSTTrainer


def _tiny_config(output_dir: Path, domains, cycles: int = 1, max_steps: int | None = None):
    return {
        "experiment": {
            "name": "test_smoke",
            "seed": 123,
            "output_dir": str(output_dir),
            "deterministic": True,
        },
        "data": {
            "domains": list(domains),
            "image_size": 32,
            "batch_size": 2,
            "eval_batch_size": 4,
            "num_workers": 0,
            "pin_memory": False,
            "normalization": "imagenet",
            "download": False,
            "two_view": False,
            "augmentation": "none",
            "synthetic": True,
            "synthetic_samples_per_domain": 4,
        },
        "model": {
            "backbone": "resnet50",
            "pretrained": False,
            "use_dsbn": True,
            "use_teacher": True,
            "feature_dim": 2048,
            "projector_hidden_dim": 64,
            "projector_out_dim": 32,
            "projector_use_bn": False,
            "projector_activation": "relu",
            "head_input": "projector",
            "binary_mode": "two_logit_ce",
            "ordinal_mode": "cumulative_bce",
        },
        "losses": {
            "consistency_type": "normalized_mse",
            "lambda_consistency": 1.0,
            "multilabel_threshold": 0.5,
        },
        "ema": {
            "momentum": 0.99,
            "schedule": "constant",
            "scope": "backbone_only",
            "bn_buffer_policy": "copy_active",
            "bn_buffer_momentum": 0.99,
        },
        "scheduler": {
            "mode": "round_robin_one_batch",
            "steps_per_domain": 1,
            "cycles": cycles,
            "max_steps_per_cycle": max_steps,
        },
        "optimizer": {
            "name": "adamw",
            "lr": 1e-3,
            "weight_decay": 0.0,
            "lr_scheduler": "none",
            "grad_clip_norm": None,
            "grad_accum_steps": 1,
        },
        "training": {
            "device": "cpu",
            "mixed_precision": False,
            "log_every_steps": 100,
            "val_every_cycles": 1,
            "save_every_cycles": 1,
            "eval_unfocused_trajectory": False,
        },
    }


def test_medmnist_metadata_matches_registry():
    pytest.importorskip("medmnist")
    verified = verify_against_medmnist_info(ALL_DOMAINS)
    assert len(verified) == 12
    assert verified["organ_a"]["flag"] == "organamnist"
    assert verified["chest"]["task"] == "multi-label, binary-class"
    assert verified["retina"]["task"] == "ordinal-regression"


def test_one_batch_overfit_decreases_loss():
    torch.manual_seed(0)
    student = CycliSTStudent(
        domain_keys=["path"],
        pretrained=False,
        use_dsbn=True,
        projector_hidden_dim=64,
        projector_out_dim=32,
    )
    teacher = CycliSTTeacher.from_student(student)
    criterion = CycliSTLoss(consistency_type="normalized_mse", lambda_consistency=0.1)
    opt = torch.optim.AdamW(student.parameters(), lr=5e-3)

    x = torch.randn(4, 3, 32, 32)
    y = torch.tensor([0, 2, 5, 8], dtype=torch.long)

    losses = []
    student.train()
    for _ in range(15):
        opt.zero_grad()
        s_out = student(x, domain="path")
        t_out = teacher(x, domain="path")
        out = criterion("path", s_out["logits"], y, s_out["proj"], t_out["proj"])
        out["total"].backward()
        opt.step()
        losses.append(out["cls"].item())

    assert losses[-1] < losses[0] * 0.25, f"Expected strong overfit drop, got {losses}"


def test_scheduler_modes():
    loaders = build_domain_loaders(
        domains=["pneumonia", "breast", "retina"],
        split="train",
        image_size=32,
        batch_size=2,
        synthetic=True,
        synthetic_samples_per_domain=4,
    )

    s_rr = CyclicTaskScheduler(loaders, mode="round_robin_one_batch")
    seq_rr = [d for d, _ in s_rr.iter_cycle()]
    assert seq_rr == ["pneumonia", "breast", "retina", "pneumonia", "breast", "retina"]

    s_full = CyclicTaskScheduler(loaders, mode="full_loader_per_domain")
    seq_full = [d for d, _ in s_full.iter_cycle()]
    assert seq_full == ["pneumonia", "pneumonia", "breast", "breast", "retina", "retina"]

    s_fixed = CyclicTaskScheduler(loaders, mode="fixed_steps_per_domain", steps_per_domain=3)
    seq_fixed = [d for d, _ in s_fixed.iter_cycle()]
    assert len(seq_fixed) == 9
    assert s_fixed.domain_step_counts == {"pneumonia": 3, "breast": 3, "retina": 3}


def test_checkpoint_save_and_resume_exact_state(tmp_path: Path):
    domains = ["pneumonia", "chest"]
    cfg = _tiny_config(tmp_path / "run1", domains=domains, cycles=1, max_steps=2)
    train_loaders = build_domain_loaders(
        domains=domains, split="train", image_size=32, batch_size=2, synthetic=True, synthetic_samples_per_domain=4, seed=1
    )
    val_loaders = build_domain_loaders(
        domains=domains, split="val", image_size=32, batch_size=2, synthetic=True, synthetic_samples_per_domain=4, seed=1
    )
    trainer1 = CycliSTTrainer(cfg, train_loaders, val_loaders, device=torch.device("cpu"))
    trainer1.fit()
    ckpt_path = trainer1.ckpt_dir / "latest.pth"
    assert ckpt_path.exists()
    assert (trainer1.ckpt_dir / "config.json").exists()

    saved_conv = trainer1.student.backbone.encoder.conv1.weight.clone()
    saved_t_conv = trainer1.teacher.backbone.encoder.conv1.weight.clone()

    # Resume into a fresh trainer for cycle 2
    cfg2 = _tiny_config(tmp_path / "run2", domains=domains, cycles=2, max_steps=2)
    trainer2 = CycliSTTrainer(cfg2, train_loaders, val_loaders, device=torch.device("cpu"))
    trainer2.resume_from(ckpt_path)

    assert trainer2.start_cycle == 1
    assert trainer2.global_step == trainer1.global_step
    assert torch.equal(trainer2.student.backbone.encoder.conv1.weight, saved_conv)
    assert torch.equal(trainer2.teacher.backbone.encoder.conv1.weight, saved_t_conv)

    summary = trainer2.fit()
    assert summary["global_step"] == 4


def test_full_12_domain_cyclic_smoke_and_evaluation(tmp_path: Path):
    cfg = _tiny_config(tmp_path / "smoke12", domains=ALL_DOMAINS, cycles=1, max_steps=12)
    train_loaders = build_domain_loaders(
        domains=ALL_DOMAINS,
        split="train",
        image_size=32,
        batch_size=2,
        synthetic=True,
        synthetic_samples_per_domain=4,
        seed=42,
    )
    val_loaders = build_domain_loaders(
        domains=ALL_DOMAINS,
        split="val",
        image_size=32,
        batch_size=4,
        synthetic=True,
        synthetic_samples_per_domain=4,
        seed=42,
    )
    trainer = CycliSTTrainer(cfg, train_loaders, val_loaders, device=torch.device("cpu"))
    summary = trainer.fit()
    assert summary["global_step"] == 12
    assert all(summary["domain_step_counts"][d] == 1 for d in ALL_DOMAINS)

    eval_out = evaluate_all_domains(
        student=trainer.student,
        teacher=trainer.teacher,
        loaders=val_loaders,
        device=torch.device("cpu"),
    )
    assert set(eval_out["per_domain"].keys()) == set(ALL_DOMAINS)
    assert "chest" in eval_out["per_domain"]
    assert "macro_auc" in eval_out["per_domain"]["chest"]["student"]
    assert "qwk" in eval_out["per_domain"]["retina"]["student"]


def test_missing_data_root_is_created(tmp_path, monkeypatch):
    """MedMNIST rejects a custom root that does not exist, as in a fresh clone."""
    import medmnist

    data_root = tmp_path / "data" / "medmnist"

    class FakePneumoniaMNIST:
        def __init__(self, root, **kwargs):
            if not Path(root).is_dir():
                raise RuntimeError("root directory does not exist")

        def __len__(self):
            return 0

    monkeypatch.setattr(medmnist, "PneumoniaMNIST", FakePneumoniaMNIST)
    _create_medmnist_split(
        spec=get_spec("pneumonia"),
        split="train",
        data_root=str(data_root),
        image_size=28,
        transform=None,
        download=True,
    )
    assert data_root.is_dir()

"""Core CycliST trainer supporting full runs, ablations, smoke tests, and resume."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.medmnist_loader import unpack_batch
from evaluation.evaluate import evaluate_all_domains
from models.student import CycliSTStudent
from models.teacher import CycliSTTeacher
from training.checkpoint import load_checkpoint, restore_rng_state, save_checkpoint
from training.ema import EMAUpdater
from training.losses import CycliSTLoss
from training.scheduler import CyclicTaskScheduler


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device_cfg: str = "auto") -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_cfg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no CUDA device is available.")
    return torch.device(device_cfg)


def build_models_from_config(
    config: Dict[str, Any],
    device: torch.device,
) -> tuple[CycliSTStudent, Optional[CycliSTTeacher]]:
    data_cfg = config["data"]
    model_cfg = config["model"]
    domains = list(data_cfg["domains"])

    student = CycliSTStudent(
        domain_keys=domains,
        pretrained=bool(model_cfg.get("pretrained", True)),
        use_dsbn=bool(model_cfg.get("use_dsbn", True)),
        projector_hidden_dim=int(model_cfg.get("projector_hidden_dim", 2048)),
        projector_out_dim=int(model_cfg.get("projector_out_dim", 256)),
        projector_use_bn=bool(model_cfg.get("projector_use_bn", False)),
        projector_activation=str(model_cfg.get("projector_activation", "relu")),
        head_input=str(model_cfg.get("head_input", "projector")),
        binary_mode=str(model_cfg.get("binary_mode", "two_logit_ce")),
        ordinal_mode=str(model_cfg.get("ordinal_mode", "cumulative_bce")),
    ).to(device)

    teacher: Optional[CycliSTTeacher] = None
    if bool(model_cfg.get("use_teacher", True)):
        teacher = CycliSTTeacher.from_student(student).to(device)
        teacher.freeze()
        teacher.eval()

    return student, teacher


class CycliSTTrainer:
    """Runs cyclic student-teacher training across independent MedMNIST loaders."""

    def __init__(
        self,
        config: Dict[str, Any],
        train_loaders: Dict[str, DataLoader],
        val_loaders: Dict[str, DataLoader],
        device: Optional[torch.device] = None,
    ) -> None:
        self.config = config
        self.train_loaders = train_loaders
        self.val_loaders = val_loaders
        self.domains: List[str] = list(train_loaders.keys())
        self.device = device or resolve_device(config["training"].get("device", "auto"))

        exp_cfg = config["experiment"]
        seed_everything(
            int(exp_cfg.get("seed", 42)),
            deterministic=bool(exp_cfg.get("deterministic", True)),
        )

        self.output_dir = Path(exp_cfg.get("output_dir", "runs/default"))
        self.ckpt_dir = self.output_dir / "checkpoints"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.student, self.teacher = build_models_from_config(config, self.device)

        loss_cfg = config["losses"]
        model_cfg = config["model"]
        self.criterion = CycliSTLoss(
            binary_mode=str(model_cfg.get("binary_mode", "two_logit_ce")),
            ordinal_mode=str(model_cfg.get("ordinal_mode", "cumulative_bce")),
            consistency_type=(
                str(loss_cfg.get("consistency_type", "normalized_mse"))
                if self.teacher is not None
                else "none"
            ),
            lambda_consistency=(
                float(loss_cfg.get("lambda_consistency", 1.0))
                if self.teacher is not None
                else 0.0
            ),
        )
        self.multilabel_threshold = float(loss_cfg.get("multilabel_threshold", 0.5))

        opt_cfg = config["optimizer"]
        opt_name = str(opt_cfg.get("name", "adamw")).lower()
        lr = float(opt_cfg.get("lr", 1e-4))
        wd = float(opt_cfg.get("weight_decay", 1e-4))
        if opt_name == "adamw":
            self.optimizer = torch.optim.AdamW(self.student.parameters(), lr=lr, weight_decay=wd)
        elif opt_name == "adam":
            self.optimizer = torch.optim.Adam(self.student.parameters(), lr=lr, weight_decay=wd)
        elif opt_name == "sgd":
            self.optimizer = torch.optim.SGD(
                self.student.parameters(), lr=lr, momentum=0.9, weight_decay=wd
            )
        else:
            raise ValueError(f"Unsupported optimizer: {opt_name!r}")

        self.grad_clip_norm = opt_cfg.get("grad_clip_norm")
        self.grad_accum_steps = max(1, int(opt_cfg.get("grad_accum_steps", 1)))

        train_cfg = config["training"]
        self.use_amp = bool(train_cfg.get("mixed_precision", True)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(
            device=self.device.type if self.use_amp else "cpu",
            enabled=self.use_amp,
        )

        sched_cfg = config["scheduler"]
        self.cycles = int(sched_cfg.get("cycles", 100))
        self.scheduler = CyclicTaskScheduler(
            loaders=self.train_loaders,
            mode=str(sched_cfg.get("mode", "round_robin_one_batch")),
            steps_per_domain=int(sched_cfg.get("steps_per_domain", 4)),
            max_steps_per_cycle=sched_cfg.get("max_steps_per_cycle"),
        )

        total_est_steps = max(1, self.cycles * self.scheduler.estimate_steps_per_cycle())
        ema_cfg = config["ema"]
        self.ema_updater = EMAUpdater(
            momentum=float(ema_cfg.get("momentum", 0.99)),
            scope=str(ema_cfg.get("scope", "backbone_only")),
            bn_buffer_policy=str(ema_cfg.get("bn_buffer_policy", "copy_active")),
            bn_buffer_momentum=float(ema_cfg.get("bn_buffer_momentum", 0.99)),
            schedule=str(ema_cfg.get("schedule", "constant")),
            total_steps=total_est_steps,
        )

        lr_sched_name = str(opt_cfg.get("lr_scheduler", "none")).lower()
        if lr_sched_name == "cosine":
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=max(1, self.cycles)
            )
        elif lr_sched_name == "none":
            self.lr_scheduler = None
        else:
            raise ValueError(f"Unsupported lr_scheduler: {lr_sched_name!r}")

        self.start_cycle = 0
        self.global_step = 0
        self.best_val_metrics: Dict[str, Any] = {
            "best_student_mean_auc": -1.0,
            "best_teacher_mean_auc": -1.0,
            "best_student_cycle": -1,
            "best_teacher_cycle": -1,
        }
        self.train_log_path = self.output_dir / "train_log.jsonl"
        self.val_log_path = self.output_dir / "val_history.jsonl"

    def resume_from(self, checkpoint_path: str | Path) -> None:
        ckpt = load_checkpoint(checkpoint_path, map_location=self.device)
        self.student.load_state_dict(ckpt["student_state_dict"])
        if self.teacher is not None and ckpt.get("teacher_state_dict") is not None:
            self.teacher.load_state_dict(ckpt["teacher_state_dict"])
            self.teacher.freeze()
            self.teacher.eval()
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scaler_state_dict") is not None:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        if self.lr_scheduler is not None and ckpt.get("lr_scheduler_state_dict") is not None:
            self.lr_scheduler.load_state_dict(ckpt["lr_scheduler_state_dict"])
        if ckpt.get("scheduler_state") is not None:
            self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.start_cycle = int(ckpt["cycle"])
        self.global_step = int(ckpt["global_step"])
        self.best_val_metrics = dict(ckpt.get("best_val_metrics", self.best_val_metrics))
        restore_rng_state(ckpt.get("rng_state"))

    def _append_jsonl(self, path: Path, record: Dict[str, Any]) -> None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def train_step(self, domain: str, batch, accumulate_index: int = 0) -> Dict[str, Any]:
        """Run one homogeneous-domain training step."""
        self.student.train()
        if self.teacher is not None:
            self.teacher.eval()

        x_student, x_teacher, targets = unpack_batch(batch)
        x_student = x_student.to(self.device, non_blocking=True)
        x_teacher = x_teacher.to(self.device, non_blocking=True)
        targets = targets.to(self.device, non_blocking=True)

        self.student.set_domain(domain)
        if self.teacher is not None:
            self.teacher.set_domain(domain)

        should_zero = (accumulate_index % self.grad_accum_steps) == 0
        should_step = ((accumulate_index + 1) % self.grad_accum_steps) == 0
        if should_zero:
            self.optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
            s_out = self.student(x_student, domain=domain)
            z_teacher = None
            if self.teacher is not None:
                with torch.no_grad():
                    t_out = self.teacher(x_teacher, domain=domain)
                z_teacher = t_out["proj"]

            losses = self.criterion(
                domain=domain,
                logits=s_out["logits"],
                targets=targets,
                z_student=s_out["proj"],
                z_teacher=z_teacher,
            )
            scaled_loss = losses["total"] / float(self.grad_accum_steps)

        self.scaler.scale(scaled_loss).backward()

        ema_alpha = None
        if should_step:
            if self.grad_clip_norm is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.student.parameters(), float(self.grad_clip_norm)
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.teacher is not None:
                ema_alpha = self.ema_updater.update(
                    student=self.student,
                    teacher=self.teacher,
                    active_domain=domain,
                    step=self.global_step,
                )

        self.global_step += 1
        return {
            "step": self.global_step,
            "domain": domain,
            "loss_total": float(losses["total"].detach().item()),
            "loss_cls": float(losses["cls"].item()),
            "loss_consist": float(losses["consist"].item()),
            "ema_alpha": ema_alpha,
        }

    def save_ckpt(self, filename: str, cycle: int) -> Path:
        return save_checkpoint(
            path=self.ckpt_dir / filename,
            student=self.student,
            teacher=self.teacher,
            optimizer=self.optimizer,
            scaler=self.scaler if self.use_amp else None,
            scheduler_state=self.scheduler.state_dict(),
            cycle=cycle,
            global_step=self.global_step,
            config=self.config,
            best_val_metrics=self.best_val_metrics,
            lr_scheduler=self.lr_scheduler,
        )

    def fit(self) -> Dict[str, Any]:
        train_cfg = self.config["training"]
        log_every = max(1, int(train_cfg.get("log_every_steps", 10)))
        val_every = max(1, int(train_cfg.get("val_every_cycles", 1)))
        save_every = max(1, int(train_cfg.get("save_every_cycles", 1)))
        eval_unfocused = bool(train_cfg.get("eval_unfocused_trajectory", False))

        history: List[Dict[str, Any]] = []

        for cycle in range(self.start_cycle, self.cycles):
            t0 = time.time()
            cycle_losses: Dict[str, List[float]] = {d: [] for d in self.domains}
            last_domain_in_cycle: Optional[str] = None

            for idx, (domain, batch) in enumerate(self.scheduler.iter_cycle()):
                metrics = self.train_step(domain, batch, accumulate_index=idx)
                metrics["cycle"] = cycle + 1
                cycle_losses[domain].append(metrics["loss_total"])
                last_domain_in_cycle = domain

                if self.global_step % log_every == 0:
                    self._append_jsonl(self.train_log_path, metrics)
                    print(
                        f"[cycle {cycle + 1}/{self.cycles} | step {self.global_step}] "
                        f"domain={domain:<9s} total={metrics['loss_total']:.4f} "
                        f"cls={metrics['loss_cls']:.4f} consist={metrics['loss_consist']:.4f}"
                    )

            # Flush any trailing accumulated gradients
            if self.grad_accum_steps > 1 and (len(cycle_losses) > 0):
                remainder = sum(len(v) for v in cycle_losses.values()) % self.grad_accum_steps
                if remainder != 0:
                    if self.grad_clip_norm is not None:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.student.parameters(), float(self.grad_clip_norm)
                        )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    if self.teacher is not None and last_domain_in_cycle is not None:
                        self.ema_updater.update(
                            self.student, self.teacher, last_domain_in_cycle, self.global_step
                        )

            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            elapsed = time.time() - t0
            completed_cycle = cycle + 1

            val_record: Dict[str, Any] = {
                "cycle": completed_cycle,
                "global_step": self.global_step,
                "elapsed_sec": round(elapsed, 2),
                "domain_step_counts": dict(self.scheduler.domain_step_counts),
                "focused_domain": last_domain_in_cycle if eval_unfocused else None,
                "train_mean_loss": {
                    d: (float(np.mean(v)) if v else None) for d, v in cycle_losses.items()
                },
            }

            if completed_cycle % val_every == 0 or completed_cycle == self.cycles:
                val_results = evaluate_all_domains(
                    student=self.student,
                    teacher=self.teacher,
                    loaders=self.val_loaders,
                    device=self.device,
                    binary_mode=self.student.binary_mode,
                    ordinal_mode=self.student.ordinal_mode,
                    multilabel_threshold=self.multilabel_threshold,
                )
                val_record["validation"] = val_results
                s_mean = val_results["student_mean_auc"]
                t_mean = val_results.get("teacher_mean_auc")

                if s_mean is not None and s_mean > self.best_val_metrics["best_student_mean_auc"]:
                    self.best_val_metrics["best_student_mean_auc"] = s_mean
                    self.best_val_metrics["best_student_cycle"] = completed_cycle
                    self.save_ckpt("best_student.pth", completed_cycle)

                if (
                    self.teacher is not None
                    and t_mean is not None
                    and t_mean > self.best_val_metrics["best_teacher_mean_auc"]
                ):
                    self.best_val_metrics["best_teacher_mean_auc"] = t_mean
                    self.best_val_metrics["best_teacher_cycle"] = completed_cycle
                    self.save_ckpt("best_teacher.pth", completed_cycle)

                t_str = f"{t_mean:.4f}" if t_mean is not None else "n/a"
                s_str = f"{s_mean:.4f}" if s_mean is not None else "n/a"
                print(
                    f"--> Cycle {completed_cycle} val complete ({elapsed:.2f}s) | "
                    f"student_mean_auc={s_str} teacher_mean_auc={t_str}"
                )

            if completed_cycle % save_every == 0 or completed_cycle == self.cycles:
                self.save_ckpt("latest.pth", completed_cycle)

            self._append_jsonl(self.val_log_path, val_record)
            history.append(val_record)

        return {
            "completed_cycles": self.cycles,
            "global_step": self.global_step,
            "best_val_metrics": self.best_val_metrics,
            "domain_step_counts": dict(self.scheduler.domain_step_counts),
            "history": history,
        }

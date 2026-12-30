"""Checkpoint saving/loading with full config, library versions, and RNG state."""

from __future__ import annotations

import json
import os
import platform
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


def collect_environment_versions() -> Dict[str, Optional[str]]:
    """Record exact runtime library versions for reproducibility."""
    versions: Dict[str, Optional[str]] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    for pkg in ("torchvision", "medmnist", "sklearn", "yaml"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = None
    return versions


def capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if "torch_cuda" in state and torch.cuda.is_available():
        cuda_states = [s.cpu() for s in state["torch_cuda"]]
        torch.cuda.set_rng_state_all(cuda_states)


def save_checkpoint(
    path: str | Path,
    student: torch.nn.Module,
    teacher: Optional[torch.nn.Module],
    optimizer: torch.optim.Optimizer,
    scaler: Optional[Any],
    scheduler_state: Dict[str, Any],
    cycle: int,
    global_step: int,
    config: Dict[str, Any],
    best_val_metrics: Dict[str, Any],
    lr_scheduler: Optional[Any] = None,
) -> Path:
    """Save a self-contained checkpoint and sidecar JSON config."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "cycle": int(cycle),
        "global_step": int(global_step),
        "student_state_dict": student.state_dict(),
        "teacher_state_dict": teacher.state_dict() if teacher is not None else None,
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "lr_scheduler_state_dict": lr_scheduler.state_dict() if lr_scheduler is not None else None,
        "scheduler_state": scheduler_state,
        "config": config,
        "versions": collect_environment_versions(),
        "best_val_metrics": best_val_metrics,
        "rng_state": capture_rng_state(),
    }

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)

    # Machine-readable config sidecar
    cfg_path = out_path.parent / "config.json"
    if not cfg_path.exists():
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump({"config": config, "versions": payload["versions"]}, f, indent=2)

    return out_path


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Load a checkpoint saved by ``save_checkpoint``."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    return torch.load(ckpt_path, map_location=map_location, weights_only=False)

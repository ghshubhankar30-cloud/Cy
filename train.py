"""CLI entrypoint for training CycliST on MedMNIST 2D (or synthetic smoke data)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import yaml

from datasets.medmnist_loader import build_domain_loaders
from datasets.registry import validate_domains
from training.trainer import CycliSTTrainer


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CycliST on MedMNIST 2D datasets.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment_resnet50.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional checkpoint path to resume from.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a short smoke test (1 cycle, small batch limit).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use offline synthetic tensors instead of downloading MedMNIST.",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=None,
        help="Override domain keys (e.g., --domains pneumonia breast).",
    )
    parser.add_argument("--cycles", type=int, default=None, help="Override cycle count.")
    parser.add_argument("--image-size", type=int, default=None, help="Override image size.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--device", type=str, default=None, help="auto | cuda | cpu")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output dir.")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable ImageNet pretrained backbone weights (useful offline).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.domains is not None:
        cfg["data"]["domains"] = validate_domains(args.domains)
    if args.cycles is not None:
        cfg["scheduler"]["cycles"] = args.cycles
    if args.image_size is not None:
        cfg["data"]["image_size"] = args.image_size
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.device is not None:
        cfg["training"]["device"] = args.device
    if args.seed is not None:
        cfg["experiment"]["seed"] = args.seed
    if args.output_dir is not None:
        cfg["experiment"]["output_dir"] = args.output_dir
    if args.synthetic:
        cfg["data"]["synthetic"] = True
    if args.no_pretrained:
        cfg["model"]["pretrained"] = False

    if args.smoke_test:
        cfg["scheduler"]["cycles"] = 1
        cfg["scheduler"]["max_steps_per_cycle"] = min(
            cfg["scheduler"].get("max_steps_per_cycle") or len(cfg["data"]["domains"]),
            len(cfg["data"]["domains"]),
        )
        cfg["training"]["log_every_steps"] = 1
        cfg["training"]["val_every_cycles"] = 1
        cfg["training"]["save_every_cycles"] = 1
        if cfg["data"].get("synthetic", False):
            cfg["data"]["image_size"] = min(int(cfg["data"]["image_size"]), 32)
            cfg["model"]["pretrained"] = False
            cfg["model"]["projector_hidden_dim"] = min(
                int(cfg["model"]["projector_hidden_dim"]), 256
            )

    data_cfg = cfg["data"]
    domains = validate_domains(data_cfg["domains"])
    common_loader_kwargs = dict(
        domains=domains,
        data_root=str(data_cfg.get("data_root", "./data/medmnist")),
        image_size=int(data_cfg.get("image_size", 224)),
        num_workers=int(data_cfg.get("num_workers", 2)),
        pin_memory=bool(data_cfg.get("pin_memory", True)),
        normalization=str(data_cfg.get("normalization", "imagenet")),
        download=bool(data_cfg.get("download", True)),
        memory_map=bool(data_cfg.get("memory_map", False)),
        cache_dir=data_cfg.get("cache_dir"),
        synthetic=bool(data_cfg.get("synthetic", False)),
        synthetic_samples_per_domain=int(data_cfg.get("synthetic_samples_per_domain", 16)),
        seed=int(cfg["experiment"].get("seed", 42)),
    )

    train_loaders = build_domain_loaders(
        split="train",
        batch_size=int(data_cfg.get("batch_size", 8)),
        augmentation=str(data_cfg.get("augmentation", "none")),
        two_view=bool(data_cfg.get("two_view", False)),
        **common_loader_kwargs,
    )
    val_loaders = build_domain_loaders(
        split="val",
        batch_size=int(data_cfg.get("eval_batch_size", 32)),
        augmentation="none",
        two_view=False,
        **common_loader_kwargs,
    )

    trainer = CycliSTTrainer(cfg, train_loaders=train_loaders, val_loaders=val_loaders)
    if args.resume:
        trainer.resume_from(args.resume)
        print(f"Resumed from {args.resume} at cycle={trainer.start_cycle}, step={trainer.global_step}")

    summary = trainer.fit()
    summary_path = Path(cfg["experiment"]["output_dir"]) / "train_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "completed_cycles": summary["completed_cycles"],
                "global_step": summary["global_step"],
                "best_val_metrics": summary["best_val_metrics"],
                "domain_step_counts": summary["domain_step_counts"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Done. Summary saved to {summary_path}")


if __name__ == "__main__":
    main()

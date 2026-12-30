"""CLI entrypoint for evaluating a saved CycliST checkpoint on official splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets.medmnist_loader import build_domain_loaders
from evaluation.evaluate import evaluate_all_domains, format_comparison_markdown
from training.checkpoint import load_checkpoint
from training.trainer import build_models_from_config, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a CycliST checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pth checkpoint.")
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["val", "test"],
        help="Dataset split to evaluate (keep 'test' untouched until final evaluation).",
    )
    parser.add_argument("--device", type=str, default="auto", help="auto | cuda | cpu")
    parser.add_argument("--synthetic", action="store_true", help="Evaluate on synthetic split.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override eval batch size.")
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    cfg = ckpt["config"]

    # Never try to download ImageNet weights during checkpoint evaluation
    cfg_eval = json.loads(json.dumps(cfg))
    cfg_eval["model"]["pretrained"] = False

    student, teacher = build_models_from_config(cfg_eval, device=device)
    student.load_state_dict(ckpt["student_state_dict"])
    if teacher is not None and ckpt.get("teacher_state_dict") is not None:
        teacher.load_state_dict(ckpt["teacher_state_dict"])
        teacher.freeze()
        teacher.eval()

    data_cfg = cfg["data"]
    loaders = build_domain_loaders(
        domains=list(data_cfg["domains"]),
        split=args.split,
        data_root=str(data_cfg.get("data_root", "./data/medmnist")),
        image_size=int(data_cfg.get("image_size", 224)),
        batch_size=int(args.batch_size or data_cfg.get("eval_batch_size", 32)),
        num_workers=int(data_cfg.get("num_workers", 2)),
        pin_memory=bool(data_cfg.get("pin_memory", True)),
        normalization=str(data_cfg.get("normalization", "imagenet")),
        augmentation="none",
        two_view=False,
        download=bool(data_cfg.get("download", True)),
        memory_map=bool(data_cfg.get("memory_map", False)),
        cache_dir=data_cfg.get("cache_dir"),
        synthetic=bool(args.synthetic or data_cfg.get("synthetic", False)),
        synthetic_samples_per_domain=int(data_cfg.get("synthetic_samples_per_domain", 16)),
        seed=int(cfg["experiment"].get("seed", 42)),
    )

    results = evaluate_all_domains(
        student=student,
        teacher=teacher,
        loaders=loaders,
        device=device,
        binary_mode=student.binary_mode,
        ordinal_mode=student.ordinal_mode,
        multilabel_threshold=float(cfg["losses"].get("multilabel_threshold", 0.5)),
    )
    results["checkpoint"] = str(args.checkpoint)
    results["split"] = args.split
    results["cycle"] = ckpt["cycle"]
    results["versions"] = ckpt.get("versions")

    print(format_comparison_markdown(results))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation JSON to {out_path}")


if __name__ == "__main__":
    main()

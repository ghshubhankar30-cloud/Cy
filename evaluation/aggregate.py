"""Aggregate multi-seed evaluation JSON files into mean +/- std summary tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def aggregate_result_files(paths: List[Path]) -> Dict:
    """Aggregate per-domain student/teacher AUCs across multiple seed JSON files."""
    if not paths:
        raise ValueError("No result files provided")

    payloads = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    domains = list(payloads[0]["per_domain"].keys())

    summary: Dict[str, Dict] = {}
    for d in domains:
        s_vals = [
            p["per_domain"][d]["student"]["auc"] * 100.0
            for p in payloads
            if p["per_domain"][d]["student"]["auc"] is not None
        ]
        t_vals = [
            p["per_domain"][d]["teacher"]["auc"] * 100.0
            for p in payloads
            if "teacher" in p["per_domain"][d]
            and p["per_domain"][d]["teacher"]["auc"] is not None
        ]
        summary[d] = {
            "student_auc_mean": float(np.mean(s_vals)) if s_vals else None,
            "student_auc_std": float(np.std(s_vals, ddof=0)) if s_vals else None,
            "teacher_auc_mean": float(np.mean(t_vals)) if t_vals else None,
            "teacher_auc_std": float(np.std(t_vals, ddof=0)) if t_vals else None,
            "n_seeds": len(payloads),
        }

    return {
        "n_files": len(paths),
        "sources": [str(p) for p in paths],
        "aggregate_definition": "mean ± std across seeds per domain (ddof=0)",
        "per_domain": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate CycliST multi-seed results.")
    parser.add_argument("inputs", nargs="+", type=Path, help="Evaluation JSON files.")
    parser.add_argument("--output", type=Path, default=None, help="Optional output JSON path.")
    args = parser.parse_args()

    agg = aggregate_result_files(args.inputs)
    print("| Domain | Student AUC (%) | Teacher AUC (%) | Seeds |")
    print("| --- | ---: | ---: | ---: |")
    for d, stats in agg["per_domain"].items():
        s_str = (
            f"{stats['student_auc_mean']:.2f} ± {stats['student_auc_std']:.2f}"
            if stats["student_auc_mean"] is not None
            else "n/a"
        )
        t_str = (
            f"{stats['teacher_auc_mean']:.2f} ± {stats['teacher_auc_std']:.2f}"
            if stats["teacher_auc_mean"] is not None
            else "n/a"
        )
        print(f"| {d} | {s_str} | {t_str} | {stats['n_seeds']} |")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(agg, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

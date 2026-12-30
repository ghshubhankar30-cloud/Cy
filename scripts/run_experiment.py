"""Train with automatic resume and a results table after every validated cycle.

Stop at any time with Ctrl+C. Run the same command again to continue from the last
completed cycle (at most one cycle of work is lost).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.2f}"


def table(rec: dict) -> str:
    val = rec["validation"]
    row = "{:<11}{:>12}{:>13}{:>13}{:>13}{:>12}".format
    lines = [
        f"===== RESULTS AFTER CYCLE {rec['cycle']} (step {rec['global_step']}) =====",
        row("dataset", "student AUC", "teacher AUC", "student acc", "teacher acc", "train loss"),
    ]
    for domain, res in val["per_domain"].items():
        s, t = res["student"], res.get("teacher", {})
        loss = rec["train_mean_loss"].get(domain)
        lines.append(row(domain, pct(s.get("auc")), pct(t.get("auc")), pct(s.get("accuracy")),
                         pct(t.get("accuracy")), "n/a" if loss is None else f"{loss:.4f}"))
    lines.append(row("MEAN AUC", pct(val["student_mean_auc"]), pct(val["teacher_mean_auc"]), "", "", ""))
    return "\n".join(lines) + "\n"


def read_history(out: Path) -> list:
    path = out / "val_history.jsonl"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.endswith("\n")]


def show_new(out: Path, seen: int) -> int:
    records = read_history(out)
    for rec in records[seen:]:
        if "validation" in rec:
            text = table(rec)
            print("\n" + text, flush=True)
            with open(out / "results_by_cycle.txt", "a", encoding="utf-8") as f:
                f.write(text + "\n")
    return len(records)


def find_data_root(configured: str) -> str:
    """Kaggle mounts attached datasets at varying paths, so search when the usual one is absent."""
    if configured.startswith("/kaggle/input") and not Path(configured).exists():
        for match in Path("/kaggle/input").rglob("pathmnist_224.npz"):
            return str(match.parent)
        raise SystemExit("Attach the Kaggle dataset amirhoseinheidari/medmnist to this notebook first.")
    return configured


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/local_224px.yaml")
    p.add_argument("--output-dir", help="Use a different folder for each experiment.")
    p.add_argument("--ema-scope", choices=["backbone_only", "backbone_and_projector"])
    p.add_argument("--cycles", type=int)
    p.add_argument("--val-every", type=int)
    p.add_argument("--data-root")
    p.add_argument("--cache-dir")
    args = p.parse_args()

    os.chdir(REPO)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for section, key, value in [
        ("experiment", "output_dir", args.output_dir),
        ("ema", "scope", args.ema_scope),
        ("scheduler", "cycles", args.cycles),
        ("training", "val_every_cycles", args.val_every),
        ("data", "data_root", args.data_root),
        ("data", "cache_dir", args.cache_dir),
    ]:
        if value is not None:
            cfg[section][key] = value
    cfg["data"]["data_root"] = find_data_root(cfg["data"]["data_root"])

    out = Path(cfg["experiment"]["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    used = out / "config_used.yaml"
    latest = out / "checkpoints" / "latest.pth"
    if latest.exists() and used.exists():
        with open(used, encoding="utf-8") as f:
            previous = yaml.safe_load(f)
        if previous["ema"] != cfg["ema"] or previous["model"] != cfg["model"]:
            raise SystemExit(f"{out} holds a run with different settings. Choose another --output-dir.")
    with open(used, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    cmd = [sys.executable, "train.py", "--config", str(used)]
    if latest.exists():
        cmd += ["--resume", str(latest)]
        print(f"Continuing from {latest}", flush=True)

    seen, start = len(read_history(out)), time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace",
                            env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
    try:
        for line in proc.stdout:
            seen = show_new(out, seen)
            if line.strip():
                print(f"[{time.time() - start:6.0f}s] {line}", end="", flush=True)
        code = proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait()
        show_new(out, seen)
        print("\nPaused. Run the same command again to continue from the last completed cycle.")
        return 130
    show_new(out, seen)
    print("Run finished." if code == 0 else f"Training stopped with exit code {code}.")
    return code


if __name__ == "__main__":
    sys.exit(main())

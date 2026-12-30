# CycliST MedMNIST Replication (PyTorch)

Reproducible PyTorch implementation of **CycliST** for the 12 MedMNIST 2D benchmarks, reconciling the supplied replication blueprint (`CycliST_Replication_Coding_Agent_Instructions.pdf`) with **Alberti (2026), Chapter 8** (thesis pp. 28–33).

> **Scope note:** Chapter 8 (12-dataset MedMNIST 2D) is implemented here. Chapter 9 (chest X-ray foundation model distillation from external disease/anatomy/vision-language experts) depends on external pretrained expert models and datasets and is out of scope.

> **Fidelity notice:** Several details (exact consistency loss equation, projector dimensions, EMA momentum, BN buffer policy, optimizer settings, and augmentations) are **not** specified in the thesis excerpt. They are explicitly labeled `[PROVISIONAL]` in configs and cataloged in [ASSUMPTIONS.md](ASSUMPTIONS.md). Do **not** claim an exact reproduction of original-author code or Table 8.1 numbers unless verified on full 224×224 training across 3 seeds.

## Key Features
- **Shared ResNet-50 + DSBN**: Recursive replacement of every `nn.BatchNorm2d` with `DomainSpecificBN2d` holding 12 independent BN modules (deep-copied from ImageNet pretrained BN state at initialization).
- **Explicit Domain Registry**: `organamnist → organ_a` (never string-stripping `"mnist"`), verified directly against `medmnist.INFO`.
- **Configurable Student–Teacher Architecture**:
  - `ema.scope`: `backbone_only` (default, matching thesis pp. 29–30 wording excluding DSBN) or `backbone_and_projector` (blueprint).
  - `ema.bn_buffer_policy`: `copy_active` (default provisional), `ema_active`, or `none`.
  - `model.head_input`: `projector` (default, matching Fig. 8.2 & Blueprint §3.1/§3.4) or `backbone` (2048-d ablation).
  - `model.binary_mode`: `two_logit_ce` or `one_logit_bce`.
  - `model.ordinal_mode`: `cumulative_bce` (CORAL-style, preserves RetinaMNIST ordinal semantics) or `ce` (5-class benchmark-compatible).
- **Task-Aware Losses & Pluggable Consistency**: Strict shape/dtype validation; `BCEWithLogitsLoss` for ChestMNIST multi-label; `normalized_mse`, `cosine`, `mse`, or `none` consistency loss with stop-grad on teacher output.
- **Cyclic Task Schedulers**: `round_robin_one_batch`, `full_loader_per_domain`, and `fixed_steps_per_domain` (never mixes domains in a batch).
- **Ablation Support**: Toggle `use_dsbn: false`, `use_teacher: false`, `lambda_consistency: 0.0`, or single-domain specialist baselines (`configs/ablation_specialist.yaml`).
- **Checkpoint & Resume**: Saves student, teacher, optimizer, scaler, LR scheduler, cyclic scheduler state, full config, exact library versions, and RNG state.

> **Continuing this project on another computer?** See [HANDOFF.md](HANDOFF.md) for the current status, one-command setup and how to pause and resume runs.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# If running on an NVIDIA GPU (e.g., RTX 4060 8 GB), install CUDA PyTorch first:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
```

## Commands

### 1. Run all unit and smoke tests (synthetic tensors, no GPU or download required)
```powershell
python -m pytest tests/ -v
```

### 2. Run offline synthetic full 12-dataset smoke test
```powershell
python train.py --config configs/experiment_resnet50.yaml --smoke-test --synthetic --no-pretrained
```

### 3. Two-domain real MedMNIST smoke test (PneumoniaMNIST + BreastMNIST at 28×28)
```powershell
python train.py --config configs/smoke_2domain.yaml
```

### 4. Full 12-dataset training (conservative defaults for RTX 4060 8 GB)
```powershell
python train.py --config configs/experiment_resnet50.yaml
```

This config sets `data.memory_map: true`, which unpacks each split to disk once and reads images on demand instead of loading ~42 GB into RAM. Allow ~30 GB for the downloads plus ~42 GB for the unpacked train and val splits; use `data.cache_dir` to put the unpacked files on a different drive (for example, when `data_root` is read-only).

#### Reduced 64×64 run for Kaggle (single T4)
```powershell
python train.py --config configs/kaggle_64px.yaml
```
Uses 20 cycles of 6,000 steps (500 batches per domain per cycle). Results are not comparable with the 224×224 numbers in Table 8.1.

#### Reduced 224×224 run for Kaggle (single T4)
Attach the public dataset [`amirhoseinheidari/medmnist`](https://www.kaggle.com/datasets/amirhoseinheidari/medmnist) (all 12 files match the official MedMNIST checksums) to the notebook, then:
```powershell
python train.py --config configs/kaggle_224px.yaml
```
Uses the same 20 cycles of 6,000 steps, validating every second cycle. Images are unpacked to `/kaggle/temp` (~42 GB) at the start of each session, and checkpoints go to `/kaggle/working`. The shorter schedule means results are not directly comparable with Table 8.1.

### 5. Resume training
```powershell
python train.py --config configs/experiment_resnet50.yaml --resume runs/cyclist_resnet50_medmnist12/checkpoints/latest.pth
```

### 6. Specialist baseline (single dataset, e.g. RetinaMNIST)
```powershell
python train.py --config configs/ablation_specialist.yaml --domains retina --output-dir runs/specialist_retina
```

### 7. Evaluate checkpoint (keep `test` untouched until final evaluation!)
```powershell
python evaluate.py --checkpoint runs/cyclist_resnet50_medmnist12/checkpoints/best_teacher.pth --split val
python evaluate.py --checkpoint runs/cyclist_resnet50_medmnist12/checkpoints/best_teacher.pth --split test --output eval_seed42.json
```

### 8. Aggregate multi-seed results
```powershell
python -m evaluation.aggregate eval_seed42.json eval_seed43.json eval_seed44.json --output eval_summary.json
```

## Reference Targets — Alberti (2026), Table 8.1 (Test AUC %)

| Domain | Dataset | Specialist Baseline (%) | CycliST Teacher (%) | Δ |
| --- | --- | ---: | ---: | ---: |
| `path` | PathMNIST | 96.90 ± 1.26 | 98.28 | +1.38 |
| `chest` | ChestMNIST | 78.74 ± 1.63 | 81.60 | +2.86 |
| `derma` | DermaMNIST | 93.94 ± 1.73 | 97.42 | +3.48 |
| `oct` | OCTMNIST | 97.75 ± 1.70 | 99.71 | +1.96 |
| `pneumonia` | PneumoniaMNIST | 97.32 ± 1.47 | 99.07 | +1.75 |
| `retina` | RetinaMNIST | 74.00 ± 0.78 | 80.60 | +6.60 |
| `breast` | BreastMNIST | 86.72 ± 1.37 | 92.47 | +5.75 |
| `blood` | BloodMNIST | 99.89 ± 0.07 | 99.96 | +0.07 |
| `tissue` | TissueMNIST | 94.30 ± 0.71 | 94.91 | +0.61 |
| `organ_a` | OrganAMNIST | 99.56 ± 0.11 | 99.71 | +0.15 |
| `organ_c` | OrganCMNIST | 98.75 ± 0.28 | 99.19 | +0.44 |
| `organ_s` | OrganSMNIST | 96.94 ± 0.53 | 97.62 | +0.68 |

> Note: Although the thesis prose (p. 31) remarks on *"a few datasets"* being slightly below baseline, Table 8.1 itself reports CycliST above the baseline on all 12/12 datasets.

## Verified Environment Versions
Exact runtime versions (`python`, `torch`, `torchvision`, `medmnist`, `numpy`, `sklearn`, `yaml`) are automatically recorded in every checkpoint and `config.json` sidecar.

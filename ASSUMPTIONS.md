# Assumptions & Source-Fidelity Audit

This file separates facts directly verified from **Alberti (2026), Chapter 8** (thesis pp. 28–33) from provisional engineering choices introduced by the replication blueprint or left unspecified by the thesis.

## Directly Verified in Alberti (2026), Chapter 8
| Element | Source Location | Verified Fact |
| --- | --- | --- |
| Datasets | p. 28, Table 8.1 | All 12 MedMNIST 2D datasets with official train/val/test splits. |
| Backbone | p. 29 | Standardized ResNet-50 shared across all 12 tasks and specialist baselines. |
| Epochs / Hyperparameters | p. 29 | Same number of epochs per dataset and same global hyperparameters across CycliST. |
| Specialist Baselines | p. 29 | 12 individual models (one per dataset); best val checkpoint selected; test AUC reported. |
| DSBN | pp. 29–30 | Domain-specific batch normalization per modality while sharing remaining backbone weights. |
| EMA Scope | pp. 29–30 | *"exponential moving average updates are restricted to shared backbone weights rather than modality-specific normalization layers."* |
| Visual Routing | Fig. 8.2 (p. 30) | Draws `Student → Projector → active CLS head`, `Teacher → Projector`, stop-grad (`//`) on `L_consist`, and `EMA` dashed arrow from Student to Teacher. |
| Training Cycles | Fig. 8.3 (p. 33) | Validation `mAUC` trajectories plotted over cycles `1` through `91+` (focused vs. unfocused vs. baseline). |
| Table 8.1 Targets | p. 32 | Test AUC (%) for all 12 datasets (CycliST exceeds baseline on 12/12 in the table). |

## Conflicts Resolved via Config Flags
| Conflict | Thesis Wording | Blueprint Default | Repo Default & Flag |
| --- | --- | --- | --- |
| EMA scope | Shared backbone weights only (excluding DSBN) | Shared backbone + projector | `ema.scope: backbone_only` (also supports `backbone_and_projector`); DSBN affine params are always excluded. |
| Teacher BN buffers | Not specified | Copy active domain BN buffers after student update | `ema.bn_buffer_policy: copy_active` (also supports `ema_active`, `none`). |
| Classification head input | Fig. 8.2 shows `Projector → CLS` | §3.1/§3.4 show `Projector → head` | `model.head_input: projector` (also supports `backbone` 2048-d ablation). |

## Unverified / Provisional Choices (Do Not Claim as Original-Paper Settings)
- **Projector architecture:** `Linear(2048 → 2048) → ReLU → Linear(2048 → 256)` (no BN).
- **Consistency loss equation:** `mean(|| normalize(z_s) - normalize(stopgrad(z_t)) ||_2^2)` (`cosine`, `mse`, `none` supported).
- **Loss weight `λ`:** `1.0` initial smoke default (sensitivity study required).
- **EMA momentum `α`:** `0.99` constant (cosine schedule supported).
- **Cyclic schedule:** `round_robin_one_batch` default for balanced debugging (`full_loader_per_domain` and `fixed_steps_per_domain` supported).
- **Optimizer & LR:** `AdamW(lr=1e-4, weight_decay=1e-4)`, no LR scheduler initially.
- **Image size & normalization:** MedMNIST official `size=224`, grayscale→RGB, ImageNet mean/std normalization, no aggressive augmentation, same-input student/teacher (`two_view: false`).
- **Binary & ordinal formulations:** `two_logit_ce` (alt: `one_logit_bce`); RetinaMNIST `cumulative_bce` CORAL-style (alt: `ce` 5-class).
- **Teacher eval head:** Since teacher has no separate classification heads during training, `evaluation/evaluate.py` applies `student.heads[domain]` on top of teacher representations.
- **Table 8.1 prose vs. table discrepancy:** Thesis p. 31 says *"a few datasets"* are marginally below baseline, while Table 8.1 shows CycliST higher on all 12/12 datasets.
- **Chapter 9 exclusion:** Chest X-ray multi-expert distillation depends on external pretrained expert models and external datasets (ChestX-ray14, PadChest, CheXpert) and is not replicated here.

# Handoff: where the project stands and how to continue

Last updated 2026-12-30. Update this file whenever a run finishes or a decision changes.

## Status

| Item | State |
|---|---|
| 224px data | All 12 files on Kaggle match the official MD5 checksums (public dataset `amirhoseinheidari/medmnist`) |
| Run 1: `ema.scope: backbone_only` (thesis wording) | Started on Kaggle 2026-12-30, 20 cycles x 6,000 steps. Results so far: `results/run1_224px_by_cycle.txt` |
| Run 2: `ema.scope: backbone_and_projector` | **Not started.** Everything else must match Run 1 |
| Comparison of Run 1 and Run 2 | Waiting for both |

Run 1 is version 1 of the private Kaggle notebook `notebook7726921b67`. It runs on Kaggle's servers and does not need any
computer to stay on. When it finishes, its Output tab holds `runs/cyclist_224px/` with `results_by_cycle.txt`,
`val_history.jsonl` and three checkpoints of about 0.5 GB each.

## What we know so far

- The student's mean validation AUC has stayed between 91% and 93.5% since cycle 1.
- The teacher trails the student. With `backbone_only`, the teacher's projector keeps its random starting weights for the
  whole run, yet it is scored with the student's classifier. Run 2 tests whether updating the projector closes the gap.
- Chest and Tissue are weakest. Each cycle uses 500 batches of 8 images per dataset, so 20 cycles are only about one pass
  through Chest's 78,468 training images. No bug was found in its labels, loss or AUC.
- Retina looks like overfitting (1,080 training images, seen about 4 times per cycle).
- Path swings by several points between cycles, probably from the small batch size and constant learning rate.
- The schedule is far shorter than the full one, so results are not directly comparable with Table 8.1.
- Each setting has one seed only: treat differences of a point or so as noise.

## Continue on your own Windows computer

Needs: [Git](https://git-scm.com), Python 3.12, an NVIDIA GPU, and about 80 GB free on one drive.

```powershell
git clone https://github.com/ghshubhankar30-cloud/Cy.git
```
```powershell
cd Cy
```
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```
Setup installs everything, reports whether it found a GPU, and runs the tests. For an RTX 50-series card add `-Cuda cu128`.

Download the images (30 GB, can be interrupted and run again):
```powershell
.venv\Scripts\python scripts\download_data.py
```

Run 2:
```powershell
.venv\Scripts\python scripts\run_experiment.py --config configs/local_224px.yaml --ema-scope backbone_and_projector --output-dir runs/run2_ema_projector
```

- **Pause:** press Ctrl+C. **Continue:** run the same command again. At most one cycle is repeated.
- **Results:** printed after every cycle and saved in `results_by_cycle.txt` in the output folder.
- **Another drive:** add `--data-root E:\medmnist` to the last two commands.
- For the fairest comparison run both settings on the same machine, or run Run 2 on Kaggle like Run 1.

If Windows reports that an Application Control policy blocked a file (as on the office PC), use Kaggle instead.

## Continue on Kaggle (no GPU needed at home, about 5 hours, free quota 30 GPU hours a week)

1. Open the dataset `amirhoseinheidari/medmnist` on Kaggle, then **Code > Create a notebook**.
2. Settings > Accelerator > **GPU T4 x2**.
3. Replace the sample code with this one cell:

```
!mkdir -p /kaggle/temp && cd /kaggle/temp && git clone -q https://github.com/ghshubhankar30-cloud/Cy.git && pip install -q medmnist
!cd /kaggle/temp/Cy && python scripts/run_experiment.py --config configs/kaggle_224px.yaml --val-every 1 --ema-scope backbone_and_projector --output-dir /kaggle/working/runs/run2_ema_projector
```

4. **Save Version > Save & Run All**. Watch the results in the version's **Logs** tab. A computer does not need to stay on.

A Kaggle run cannot be paused. Cancelling it may lose its checkpoints.

## Continue with Claude Code

Open the `Cy` folder in Claude Code and send:

> Read HANDOFF.md and continue. First check my Kaggle Run 1 results with me, then help me start Run 2.

Claude reads `CLAUDE.md` automatically, so the earlier chat is not needed.

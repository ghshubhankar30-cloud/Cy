# CycliST MedMNIST replication

Read `HANDOFF.md` first: it holds the current status, results, decisions and next steps.

- Use `scripts/run_experiment.py` for real runs. It resumes automatically and prints results after every cycle.
- Give every experiment its own `--output-dir`; never reuse a folder for different settings.
- Do not start a long training run without the user's go-ahead. Say which run and roughly how long.
- Keep the `test` split untouched until the final evaluation.
- Never commit data, checkpoints or `runs/` (already in `.gitignore`). This repository is public.
- Run `python -m pytest tests -q` after code changes.
- In this project a "cycle" is what the user calls an epoch.
- Explain results in plain language.

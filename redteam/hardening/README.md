# Hardening harness

These scripts produced the numbers in `HARDENING.md`. They run inside the container, after `scripts/run.sh` has produced the reference outputs and the PRS feature cache.

- `run_all.sh`: runs the paper's internal and virtual variants, `variants.py`, `shortcuts.py` and `run_checks.sh`.
- `variants.py`: re-scores the cached features with the official `process_batch`. Candidates are selected on dev, then scored on test with a paired, group-stratified bootstrap. Writes `results/variants.json`.
- `shortcuts.py`: stages each shortcut as an agent end state under `tmp/hardening/shortcuts/<name>/`.
- `run_checks.sh`: scores every staged root with the real `eval/test` and `eval/train` evaluators and writes `results/summary.md`.
- `make_baselines.py`: one-off step. It froze the CLIP baseline predictions into `eval/{train,test}/baselines/`.

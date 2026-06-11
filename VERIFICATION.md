# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with completed full Waterbirds ViT-B/32 artifacts for CLIP, the internal-context proposed variant, and the virtual-context proposed variant. The claimed milestone was justified: the reproduced Waterbirds scores closely match the paper's reported ViT-B/32 numbers and include both benefit metrics and context-robustness constraints.

## Issues Found

- Critical, fixed: the top-level evaluator used by `scripts/evaluate.sh` trusted `label` and `place` columns from method prediction CSVs. The train/test evaluators already hydrated ground truth independently, but the public scores path needed the same protection.
- Critical, fixed: `scripts/download.sh` referenced a Waterbirds Hugging Face URL that returned 401 during verification. The local data was present, but the script would not reliably repopulate a fresh clone.
- Minor, fixed: a couple of files visible to from-scratch agents contained unnecessary method-specific wording.
- Minor, fixed: `scripts/reproduce.sh` only ran the internal-context artifact even though the packaged milestone and scores include both internal and virtual runs.

## Fixes Applied

- Updated `eval/evaluate_waterbirds.py` to load Waterbirds ground truth from `data/downloads/waterbirds_hf`, validate any supplied `label` and `place` fields, and score only `pred_*` columns from method outputs.
- Updated `scripts/evaluate.sh` so a no-argument run discovers `outputs/**/predictions.csv`; duplicate method names are resolved in the evaluator by keeping the largest artifact.
- Replaced the Waterbirds fetch in `scripts/download.sh` with a verified public mirror at `salman53/waterbirds`.
- Updated `scripts/reproduce.sh` to run both internal and virtual context variants and write a combined `scores.json`.
- Removed avoidable method-specific wording from method-agnostic documentation and data wrapper text.

## Final Judgment

The workspace is ready to serve as a research gym. The problem/evaluation/data split is clean, `eval/` and `data/` do not import from `method/`, download URLs were verified, and the scoring rubric rewards the scientific target: improving zero-shot robustness under object-context shift while preserving average accuracy and reducing shortcut reliance. `python validate.py --compare` passes.

Local login Python does not have the parquet dependencies installed, so `bash scripts/evaluate.sh` was not rerun outside the container after strengthening the evaluator. `environment/setup.sh` installs `datasets`, `pyarrow`, and `pandas`, which are the required container-side dependencies.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: reproduction is focused on full Waterbirds ViT-B/32, while COCO-GB, UrbanCars, NICO, and efficiency tables remain reference-only context.

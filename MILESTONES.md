# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 14:02] - none
- Read the paper briefing and official implementation notes for CounterfactualCLIP.
- Vendored the official implementation and added a Waterbirds runner that uses its PRS hooks and counterfactual TDE scoring.
- Downloaded the public Waterbirds test parquet and LAION ViT-B/32 checkpoint into `data/downloads/`.
- Prepared a GPU smoke job on a 256-sample Waterbirds subset; milestone remained `none` until the job completed.

### [2026-06-11 14:10] - none
- Job `b0a6d5a8-7d8` failed before running the method because `regex` was missing from the container setup.
- Added `regex` to `environment/setup.sh` and prepared a resubmission of the same smoke test.

### [2026-06-11 14:49] - core_claim
- Job `edff705b-0d7` completed the actual CounterfactualCLIP Waterbirds pipeline end-to-end on a 256-sample test subset.
- The internal-context method improved worst-group accuracy from 18.18% for frozen CLIP to 57.69%, and average accuracy from 60.55% to 69.92%.
- `python validate.py` passed after aligning `scores.json` method and metric keys with `reference.json`.

### [2026-06-11 15:20] - core_claim
- Corrected the Waterbirds scoring labels and paper reference values to the ViT-B/32 backbone used by the runnable reproduction.
- Prepared a full Waterbirds test-split job in a fresh output directory to strengthen the core claim beyond the 256-sample smoke run.

### [2026-06-11 15:35] - core_claim
- Audited the workspace after handoff: the method implements the paper's representation-level RCC steps, evaluation reads prediction artifacts without importing `method/`, and the reduced-scale scores regenerate from the saved CSV.
- Fixed `scripts/reproduce.sh` to default to the fresh full-run output directory and force feature extraction, matching `scripts/run.sh`.
- Prepared another full Waterbirds job because no full-run artifacts were present yet.

## Stop Justification

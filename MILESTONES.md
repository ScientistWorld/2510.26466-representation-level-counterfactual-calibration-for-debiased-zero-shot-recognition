# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-11 14:02] - none
- Read the paper briefing and official implementation notes for CounterfactualCLIP.
- Vendored the official implementation and added a Waterbirds runner that uses its PRS hooks and counterfactual TDE scoring.
- Downloaded the public Waterbirds test parquet and LAION ViT-B/32 checkpoint into `data/downloads/`.
- Prepared a GPU smoke job on a 256-sample Waterbirds subset; milestone remains `none` until that job completes successfully.

### [2026-06-11 14:10] - none
- Job `b0a6d5a8-7d8` failed before running the method because `regex` was missing from the container setup.
- Added `regex` to `environment/setup.sh` and prepared a resubmission of the same smoke test.

### [2026-06-11 14:49] - core_claim
- Job `edff705b-0d7` completed the actual CounterfactualCLIP Waterbirds pipeline end-to-end on a 256-sample test subset.
- The internal-context method improved worst-group accuracy from 18.18% for frozen CLIP to 57.69%, and average accuracy from 60.55% to 69.92%.
- `python validate.py` passes after aligning `scores.json` method and metric keys with `reference.json`.

## Stop Justification
- Stopped after reaching `core_claim` on the minimum Waterbirds reproduction. The remaining gap to higher milestones is scale and coverage: full Waterbirds, COCO-GB, and UrbanCars were not rerun in this final validated package.

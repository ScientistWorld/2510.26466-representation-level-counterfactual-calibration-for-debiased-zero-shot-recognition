# Reproduction Milestones

**Current: none**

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

## Stop Justification
- Not stopped.

# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 15:07] - core_claim
- Full Waterbirds ViT-B/32 internal-context CounterfactualCLIP run completed on 5,794 test images.
- Reproduced the central claim: representation-level counterfactual calibration improved worst-group accuracy from 34.55% to 71.65% while preserving average accuracy, improving it from 64.88% to 81.52%.
- `python validate.py --compare` passes, including separation checks that `eval/` does not import from `method/`.

### [2026-06-11 14:57] - method_runs
- The paper's PRS extraction, counterfactual context selection, TDE scoring, and evaluation pipeline ran end-to-end.

## Stop Justification
- Completed at milestone `core_claim`.

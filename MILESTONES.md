# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 15:08] - core_claim
- Continuation audit confirmed the implementation is the paper's actual representation-level CounterfactualCLIP/RCC procedure, not a surrogate.
- Found and fixed a packaging issue: standalone `scripts/evaluate.sh`, `scripts/method.sh`, and `scripts/baseline.sh` defaulted to the earlier 256-sample smoke output instead of the full Waterbirds artifact.
- Reran `bash scripts/evaluate.sh` and `python validate.py --compare`; both now use the full 5,794-image prediction artifact and pass.

### [2026-06-11 15:07] - core_claim
- Full Waterbirds ViT-B/32 internal-context CounterfactualCLIP run completed on 5,794 test images.
- Reproduced the central claim: representation-level counterfactual calibration improved worst-group accuracy from 34.55% to 71.65% while preserving average accuracy, improving it from 64.88% to 81.52%.
- `python validate.py --compare` passes, including separation checks that `eval/` does not import from `method/`.

### [2026-06-11 14:57] - method_runs
- The paper's PRS extraction, counterfactual context selection, TDE scoring, and evaluation pipeline ran end-to-end.

## Stop Justification
- Completed at milestone `core_claim`.

# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 15:17] - core_claim
- Continuation audit restored the milestone from the reset `method_runs` level after checking method integrity, evaluator separation, score provenance, and documentation.
- Confirmed `outputs/waterbirds_vit_b32_internal_full/predictions.csv` contains 5,794 full Waterbirds test predictions from completed GPU job `6efe959c-974`.
- Re-ran `python validate.py --compare`; it passed and reproduced the internal-context CounterfactualCLIP improvement over CLIP.
- Fixed audit issues affecting future runs: exposed RCC token thresholds, made generic prediction-column naming method-agnostic, and made the virtual follow-up job regenerate missing internal artifacts.
- Prepared the virtual-context Waterbirds run as the next submission to push toward `core_claim_plus`.

### [2026-06-11 15:13] - core_claim
- Completed full Waterbirds ViT-B/32 zero-shot evaluation on all 5,794 test images.
- Reproduced CLIP at 64.88% average / 34.55% worst-group accuracy.
- Reproduced the paper's internal-context CounterfactualCLIP algorithm at 81.52% average / 71.65% worst-group accuracy, close to the paper's 81.93% / 71.81%.
- Verified `python validate.py --compare` passes with eval/method separation checks.

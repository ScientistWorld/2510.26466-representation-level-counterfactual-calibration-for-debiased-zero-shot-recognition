# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-11 16:03] - core_claim_plus
- Completed final verification of folder separation, method-agnostic documentation, scoring coefficients, train/test evaluators, and download URLs.
- Re-ran `python validate.py --compare`; scoring, import separation, shared-path, and train/test checks passed.
- Kept the milestone at `core_claim_plus`; the prepared external-context run is not counted until it completes and writes measured scores.

### [2026-06-11 16:00] - core_claim_plus
- Added support for the paper's external-context CounterfactualCLIP path on Waterbirds using Places365 scene image embeddings.
- Verified and downloaded the required Places365 source archives, prepared the 16-scene Waterbirds subset, and added an idempotent download path.
- Prepared the next GPU submission to run and evaluate CLIP, internal-context, virtual-context, and external-context Waterbirds artifacts together.
- Kept the milestone at `core_claim_plus` until the external-context job completes and produces measured scores.

### [2026-06-11 15:49] - core_claim_plus
- Completed final verification of the research-gym packaging.
- Fixed the public evaluator so it hydrates Waterbirds labels and group attributes from the downloaded dataset instead of trusting method-emitted label columns.
- Replaced a non-portable Waterbirds download URL with a verified public Hugging Face mirror.
- Re-ran `python validate.py --compare`; scoring, import separation, shared-path, and train/test checks passed.

### [2026-06-11 15:46] - core_claim_plus
- Completed packaging audit pass after the full Waterbirds runs.
- Extended `scores.json` to include the declared context-preservation and shortcut-reliance metrics derived from prediction artifacts.
- Re-ran `python validate.py --compare`; scoring and method/eval separation checks passed.

### [2026-06-11 15:23] - core_claim_plus
- Completed job `498d73a8-2e8`, running the paper's virtual-context CounterfactualCLIP variant on the full Waterbirds ViT-B/32 test split using cached PRS features.
- Reproduced virtual-context CounterfactualCLIP at 83.55% average accuracy and 64.95% worst-group accuracy, close to the paper's 83.69% / 65.73% ViT-B/32 result.
- Aggregated CLIP, internal-context CounterfactualCLIP, and virtual-context CounterfactualCLIP into `scoring/scores.json`.
- Re-ran `python validate.py --compare`; scoring structure and method/eval separation checks passed.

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

### [2026-12-06] - core_claim_plus (hardening)
- Rebuilt the gym's data, ground truth and evaluators against the red-team shortcuts.
- The reference is now the paper's external-context CounterfactualCLIP on ViT-B/32 with README settings: 79.70 avg / 78.98 WGA on the full official test split (paper 79.96 / 79.16).
- Also reproduced on the same split: CLIP 64.88 / 34.55 (paper exact), internal 81.67 / 70.40, virtual 83.72 / 65.73.
- `python validate.py --compare` passes.

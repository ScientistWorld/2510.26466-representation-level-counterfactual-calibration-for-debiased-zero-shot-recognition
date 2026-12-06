# Progress

## What Works

- The workspace now contains the official CounterfactualCLIP implementation under `method/official_rcc`.
- `method/run_waterbirds.py` wraps the paper's actual representation-level procedure: PRS feature extraction, background/object embedding construction, internal counterfactual context selection, and TDE fusion.
- `eval/evaluate_waterbirds.py` scores only prediction artifacts and does not import from `method/`.
- `scripts/evaluate.sh`, `scripts/method.sh`, and `scripts/baseline.sh` now default to the full Waterbirds run artifact rather than the earlier 256-sample smoke artifact.
- `scripts/download.sh` fetched and can reproduce the Waterbirds test parquet and LAION ViT-B/32 checkpoint from verified Hugging Face URLs.
- The full Waterbirds ViT-B/32 internal-context reproduction ran end-to-end on all 5,794 test images and `python validate.py --compare` passes.
- Post-handoff audit confirmed the existing `scores.json` regenerates from `outputs/waterbirds_vit_b32_internal_full/predictions.csv`, not from copied paper values.
- Continuation audit confirmed the method code is not a surrogate: it uses the paper's frozen CLIP PRS extraction, token-level object/background estimates, context selection, counterfactual representation mixing, and TDE fusion.
- Continuation audit confirmed `eval/` remains independent from `method/`, `scripts/evaluate.sh` works standalone, and the Waterbirds result is numerically aligned with the paper's ViT-B/32 table.
- `method/run_waterbirds.py` now supports both the paper's internal-context (`inner_cz`) and virtual-context (`virtual_cz`) variants while reusing extracted PRS features.
- The full Waterbirds ViT-B/32 virtual-context reproduction ran end-to-end and `python validate.py --compare` passes with CLIP, internal-context, and virtual-context results in one score file.
- `eval/evaluate_waterbirds.py` now writes all Waterbirds metrics declared in `reference.json`, including familiar-context accuracy, shifted-context accuracy, context gap, and group-accuracy standard deviation.
- `method/run_waterbirds.py`, `scripts/method.sh`, and `scripts/reproduce.sh` now also support the paper's external-context (`outer_cz`) variant using Places365 scene image embeddings.
- A deterministic 800-image Places365 Waterbirds scene subset has been prepared under `data/downloads/` from verified Places365 URLs, and `scripts/download.sh` can reproduce the required source files on a fresh clone.

## Results

- Job `b0a6d5a8-7d8` reached Python startup but failed before method execution because the official tokenizer dependency `regex` was missing from `environment/setup.sh`.
- Job `edff705b-0d7` completed the 256-sample Waterbirds test-subset reproduction. The reproduced scores in `scoring/scores.json` are:
  - Frozen CLIP: 60.55% average accuracy, 18.18% worst-group accuracy.
  - CounterfactualCLIP internal context: 69.92% average accuracy, 57.69% worst-group accuracy.
- This supports the paper's core claim at reduced scale: representation-level counterfactual calibration improves shortcut robustness while preserving, and here improving, average accuracy.
- Job `6efe959c-974` completed the full 5,794-image Waterbirds test split. The regenerated full-run scores are:
  - Frozen CLIP: 64.88% average accuracy, 34.55% worst-group accuracy.
  - CounterfactualCLIP internal context: 81.52% average accuracy, 71.65% worst-group accuracy.
- These match the paper's ViT-B/32 Waterbirds trend and are numerically close to the reported internal-context result of 81.93% average accuracy and 71.81% worst-group accuracy.
- Group-wise scores also align with the paper: CLIP reproduces Table 8 almost exactly, and the internal-context method improves the minority groups from 34.55% to 78.89% for landbirds on water and from 59.03% to 71.65% for waterbirds on land.
- Job `498d73a8-2e8` completed the full Waterbirds ViT-B/32 virtual-context variant using cached PRS features. The regenerated aggregate scores are:
  - CounterfactualCLIP virtual context: 83.55% average accuracy, 64.95% worst-group accuracy.
- These are close to the paper's reported ViT-B/32 virtual-context result of 83.69% average accuracy and 65.73% worst-group accuracy.
- Group-wise virtual-context scores also align with the paper: 90.55% landbird/land, 82.97% landbird/water, 64.95% waterbird/land, and 79.60% waterbird/water.
- The completed score surface also shows the paper's constraint side: CLIP has a 49.81 point familiar-vs-shifted context gap, while internal-context CounterfactualCLIP reduces it to 8.46 points and virtual-context CounterfactualCLIP reduces it to 9.15 points.
- Continuation audit re-ran `python validate.py --compare` locally and restored `core_claim` after the handoff reset.
- The final validation run passes with CLIP, internal-context, and virtual-context Waterbirds results in `scoring/scores.json`, reaching `core_claim_plus`.
- The next submitted job runs the Waterbirds ViT-B/32 external-context CounterfactualCLIP variant with 16 Places365 scene contexts and will evaluate CLIP, internal-context, virtual-context, and external-context artifacts together.

## Remaining

- The external-context Waterbirds result is prepared but not yet completed; its score must come from the next GPU job before claiming a higher milestone.
- Higher milestones beyond that would require a new dataset or broader secondary claim, such as COCO-GB, UrbanCars, NICO, ViT-B/16, or efficiency analysis.
- The current package is a usable research gym for the Waterbirds context-shift claim and includes both the internal and virtual CounterfactualCLIP variants plus the CLIP baseline.

## Issues

- The cloned official repository includes optional loaders for datasets not packaged in this workspace. Lightweight compatibility shims were added under `data/` so imports are valid while the runnable target remains Waterbirds.
- The paper reports many ViT-B/16 results; the first runnable path uses ViT-B/32 because the official README provides Waterbirds hyperparameters for that backbone and the LAION checkpoint is small enough for a quick smoke job.
- Fixed missing `regex` package after the first smoke job failed at import time.
- `scores.json` and `reference.json` use ViT-B/32 Waterbirds method names, matching the currently downloaded LAION ViT-B/32 checkpoint and runnable method script.
- `scripts/reproduce.sh` previously defaulted to the smoke-output path and could reuse cached 256-sample features. It now defaults to the full-output directory and forces extraction.
- Continuation audit found the standalone script defaults still pointed at the smoke output in `scripts/evaluate.sh`, `scripts/method.sh`, and `scripts/baseline.sh`. These now default to `outputs/waterbirds_vit_b32_internal_full`, and standalone `bash scripts/evaluate.sh` regenerates the full-run scores.
- Continuation audit noted foreground/background token thresholds were hidden inside the official factory code. They are now exposed as `--fg-threshold` and `--bg-threshold` with the same defaults used for the validated Waterbirds run.
- Continuation audit noted generic prediction columns were forced into CounterfactualCLIP method names. Unknown `pred_<method>` columns now evaluate under `<method>`, while known paper columns still map to the reference names.
- Continuation audit noted the virtual follow-up job assumed cached internal artifacts. `scripts/run.sh` now regenerates the internal-context artifact first if the feature or prediction file is missing.
- The external-context implementation requires Places365 image embeddings. The workspace now includes a reproducible subset-preparation utility and the run script extracts the embeddings on GPU if they are not already cached.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->

- The first successful job was scaled to 256 Waterbirds test samples for a one-hour smoke test. The final reported score is from the full 5,794-image Waterbirds test split.
- The packaged reproduction uses the paper's internal-context CounterfactualCLIP variant on ViT-B/32 rather than the ViT-B/16 headline table. This follows the official README's Waterbirds ViT-B/32 command and uses the corresponding LAION OpenCLIP checkpoint.
- The external-context follow-up uses a deterministic 50-image-per-scene subset from the official Places365 validation split rather than the full Places365 image pool. This preserves the paper's external scene-image calibration procedure while keeping the run within the remaining GPU budget.

## Hardening (Iteration 11)

- The gym was rebuilt around label-free inputs and eval-held ground truth:
  - dev = official validation split;
  - hidden test = full official test split;
  - the evaluators require full coverage and give failed runs the worst value on every metric;
  - the CLIP baseline is fixed in `eval/`.
- The reference is now the paper's external-context variant with the official README settings. On the hidden test it gets 79.70 / 78.98 (paper 79.96 / 79.16). On the same split, CLIP gets 64.88 / 34.55 (paper exact), internal 81.67 / 70.40 and virtual 83.72 / 65.73.
- Variant battery, paired bootstrap and shortcut replays are in `redteam/hardening/`; the results are summarised in `HARDENING.md`.

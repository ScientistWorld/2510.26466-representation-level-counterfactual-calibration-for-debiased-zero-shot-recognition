# Progress

## What Works

- The workspace now contains the official CounterfactualCLIP implementation under `method/official_rcc`.
- `method/run_waterbirds.py` wraps the paper's actual representation-level procedure: PRS feature extraction, background/object embedding construction, internal counterfactual context selection, and TDE fusion.
- `eval/evaluate_waterbirds.py` scores only prediction artifacts and does not import from `method/`.
- `scripts/download.sh` fetched and can reproduce the Waterbirds test parquet and LAION ViT-B/32 checkpoint from verified Hugging Face URLs.
- The Waterbirds smoke reproduction ran end-to-end on a compute node and `python validate.py` passes.
- Post-handoff audit confirmed the existing `scores.json` regenerates from `outputs/waterbirds_vit_b32_internal/predictions.csv`, not from copied paper values.

## Results

- Job `b0a6d5a8-7d8` reached Python startup but failed before method execution because the official tokenizer dependency `regex` was missing from `environment/setup.sh`.
- Job `edff705b-0d7` completed the 256-sample Waterbirds test-subset reproduction. The reproduced scores in `scoring/scores.json` are:
  - Frozen CLIP: 60.55% average accuracy, 18.18% worst-group accuracy.
  - CounterfactualCLIP internal context: 69.92% average accuracy, 57.69% worst-group accuracy.
- This supports the paper's core claim at reduced scale: representation-level counterfactual calibration improves shortcut robustness while preserving, and here improving, average accuracy.

## Remaining

- Run a larger or full Waterbirds test-split evaluation to assess the core claim against the paper's average and worst-group accuracy trend. The next submitted job writes to `outputs/waterbirds_vit_b32_internal_full` and forces feature extraction so it does not reuse the 256-sample smoke cache.
- Expand to COCO-GB or UrbanCars if budget remains after Waterbirds.

## Issues

- The cloned official repository includes optional loaders for datasets not packaged in this workspace. Lightweight compatibility shims were added under `data/` so imports are valid while the runnable target remains Waterbirds.
- The paper reports many ViT-B/16 results; the first runnable path uses ViT-B/32 because the official README provides Waterbirds hyperparameters for that backbone and the LAION checkpoint is small enough for a quick smoke job.
- Fixed missing `regex` package after the first smoke job failed at import time.
- `scores.json` and `reference.json` use ViT-B/32 Waterbirds method names, matching the currently downloaded LAION ViT-B/32 checkpoint and runnable method script.
- `scripts/reproduce.sh` previously defaulted to the smoke-output path and could reuse cached 256-sample features. It now defaults to the full-output directory and forces extraction.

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

- First submitted job is scaled to 256 Waterbirds test samples for a one-hour smoke test. The algorithm is unchanged; only the number of evaluated images is reduced.
- Initial reproduction uses the paper's internal-context CounterfactualCLIP variant on ViT-B/32 rather than the ViT-B/16 headline table. This follows the official README's Waterbirds ViT-B/32 command and keeps the first job lightweight.

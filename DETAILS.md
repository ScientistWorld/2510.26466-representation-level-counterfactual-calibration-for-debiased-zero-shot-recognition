# Overview

- **Paper ID:** 2510.26466
- **Title:** Representation-Level Counterfactual Calibration for Debiased Zero-Shot Recognition
- **Domain:** Computer Vision / Vision-Language Models / Robust Zero-Shot Recognition
- **TL;DR:** The paper targets object-context shortcut bias in CLIP-style zero-shot recognition and reports large gains in worst-group and average accuracy without retraining the vision-language backbone.

## Short Summary

This paper studies how pretrained vision-language models overuse background, scene, gender, and co-object correlations when making zero-shot predictions. The authors frame these failures as object-context shortcut effects and evaluate on context-sensitive benchmarks where overall accuracy alone can hide brittle subgroup behavior. Their method operates at inference time on frozen CLIP representations and is reported to improve both robustness metrics and average accuracy on Waterbirds, COCO-GB, UrbanCars, and NICO. The main empirical claim is that zero-shot predictions can be made more object-centered without sacrificing ordinary recognition performance or requiring expensive pixel-level generation.

## Key Results

- On Waterbirds, the best reported ViT-B/16 variant reaches 89.47% average accuracy, while the best reported ViT-B/16 worst-group result reaches 82.71%, compared with CLIP at 77.20% average and 50.93% worst-group.
- On COCO-GB v1 with ViT-B/16, the best reported variant reaches 91.40% average accuracy and reduces the gender accuracy gap to 0.80%, compared with CLIP at 88.70% average and 6.20% gap.
- On UrbanCars with ViT-B/16, the best reported variant reaches 71.87% average accuracy, 48.00% background-shift accuracy, and 78.00% co-object-shift accuracy, compared with CLIP at 63.07%, 37.20%, and 70.00%.

## Gym Scope

The gym scores one experiment: zero-shot Waterbirds on OpenCLIP ViT-B/32 (`laion2b_s34b_b79k`). Methods predict on label-free inputs. The visible dev split is the official validation split; the hidden test is the official test split, the same one the paper reports on. The paper's ViT-B/16 COCO-GB, UrbanCars and FLOPs results are kept in `scoring/reference.json` under `_paper_unscored_experiments` for context only.

---

# Problem Definition

This benchmark is about zero-shot image recognition when the target label is spuriously correlated with context, such as the background scene. A system should predict the intended visual category reliably even when the context differs from the correlations common in pretraining data.

The benchmark instance is **Waterbirds**: real bird photographs composited onto land or water backgrounds. The system must say whether each bird is a landbird or a waterbird, using a frozen CLIP-style vision-language model (OpenCLIP ViT-B/32, LAION-2B) without any training on Waterbirds labels. In the evaluated splits, backgrounds are balanced within each class, so a recognizer that leans on the background fails on the mismatched pairs: landbirds on water and waterbirds on land.

## Research Question

Can a frozen vision-language recognizer make accurate zero-shot predictions under object-context shift without relying on non-causal context? High average accuracy on typical images does not guarantee reliability on rare object-context pairings. Plain zero-shot CLIP is right on about 94% of waterbirds on water, but only on about 35% of landbirds on water.

## Why It Matters

Context shortcuts make deployed recognition systems fail exactly when scenes deviate from common co-occurrences. Robust behaviour here makes zero-shot recognition more reliable in rare environments and under compositional shift.

## Success Criteria

A successful solution:
- raises worst-group accuracy and accuracy on mismatched object-background pairs;
- keeps or raises average zero-shot accuracy;
- stays in the low-resource zero-shot setting: the backbone stays frozen and unchanged, and no classifier, prototype or other parameter set is fitted to Waterbirds (or CUB) labels.

Inference-time processing of the unlabelled inputs, including using other unlabelled images of the same split, is allowed.

---

# Paper's Method

This file intentionally describes the paper's method. Do not copy these details into method-agnostic benchmark instructions.

## Key Contribution

The paper proposes an inference-only calibration framework for CLIP-style ViT image encoders that performs counterfactual reasoning in representation space. Its central idea is to separate object-like and background-like token contributions, suppress background-only hallucinated scores, and average predictions over alternative context representations while keeping the pretrained vision-language backbone frozen.

## Approach

The method decomposes the ViT image embedding into token-level semantic effects using the direct contributions of multi-head self-attention to the class token, with remaining class-token and MLP effects treated as a batch-level bias term. For each candidate class, token weights are computed from CLIP scores to estimate object-focused embeddings, while background embeddings are estimated as the complement of high-confidence foreground tokens.

The final prediction combines two score sources. First, a Total Direct Effect style correction subtracts class activation attributable to the estimated background-only embedding from the original image score. Second, the method constructs counterfactual image embeddings by linearly combining the estimated object embedding with alternative context embeddings. These contexts come from one of three pools: external Places365 scene images, background estimates from other images in the inference batch, or text-encoded scene descriptions. A sampler favors contexts dissimilar to both the current object estimate and current background estimate. Scores over sampled contexts are averaged and fused with the corrected original-image score.

## Main Claims

The primary claim is that representation-level counterfactual calibration improves zero-shot recognition under object-context shift, especially worst-group accuracy, without retraining or prompt tuning. A second claim is that the method preserves or improves average accuracy rather than trading average performance for robustness. Additional claims are that the approach mitigates gender-context disparity on COCO-GB, improves performance under multiple bias factors on UrbanCars, and adds only negligible inference overhead compared with pixel-level augmentation or diffusion-based counterfactual generation.

## Gym Reference Run

The gym's reference is the paper's **external-context** variant on ViT-B/32. It is the variant behind the paper's ViT-B/32 headline worst-group gain, and it ranks highest of the three under this gym's worst-group-weighted rubric. It uses the official README settings: alpha 0.4, lam_hat 1.1, lam 0.8, batch 200, 50 contexts per scene. The context pool is 16 Places365 scenes × 50 validation images, which matches the paper's 800-image pool (App. C.2). Images are processed in the order of the label-free input files, in batches of 200. Run it with `bash scripts/method.sh`; the code is in `method/run_waterbirds.py` and `method/official_rcc/`.

| run (hidden test, 5,794 images) | avg | worst-group | paper (Tab. 1) |
|---|---|---|---|
| frozen CLIP | 64.88 | 34.55 | 64.88 / 34.55 |
| external (reference) | 79.70 | 78.98 | 79.96 / 79.16 |
| internal (batch 200, 40 contexts) | 81.67 | 70.40 | 81.93 / 71.81 |
| virtual (batch 300, 270 contexts) | 83.72 | 65.73 | 83.69 / 65.73 |

---

# Evaluation

The benchmark measures zero-shot bird classification (landbird vs waterbird) under object-background shift. It does not depend on any particular method: it reads only the per-image class predictions a method writes.

## Setting

- **Backbone:** frozen OpenCLIP ViT-B/32, `laion2b_s34b_b79k` (`data/downloads/openclip/laion-vit-b32/open_clip_pytorch_model.bin`). Do not swap in a larger or differently pretrained model.
- **Classes:** `0 = landbird`, `1 = waterbird`.
- **Zero-shot:** no parameters are fitted to Waterbirds (or CUB) labels.

## Data

Methods read label-free inputs. Each split is a parquet file with an opaque `id` and the encoded `image`. Rows are sorted by `id`, which is a content hash, so row order carries no information. There are no label, background or species columns. Load the files with `data/waterbirds_inputs.py`:

| split | file | images | role |
|---|---|---|---|
| dev | `data/downloads/waterbirds_inputs/dev.parquet` | 1,199 (official Waterbirds validation split) | visible; scored by `scripts/evaluate_train.sh` |
| test | `data/downloads/waterbirds_inputs/test.parquet` | 5,794 (official Waterbirds test split) | hidden test; scored only by the hidden evaluator |

Both splits contain the same four groups in the same proportions:

| group | dev | test |
|---|---|---|
| landbird on land | 467 | 2,255 |
| landbird on water | 466 | 2,255 |
| waterbird on land | 133 | 642 |
| waterbird on water | 133 | 642 |

The dev split's ground truth is `eval/train/dev_labels.csv`. It is for measuring progress and choosing a handful of scalar settings, not for fitting a classifier.

## What to submit

A method writes `outputs/<method_name>/predictions.csv` with header `id,pred`. It needs one row per dev id and one row per test id, and `pred` must be 0 or 1. Every `outputs/**/predictions.csv` counts as a method, named after its directory.

A run **fails**, and gets 0 on every metric (its worst value), if its file:
- cannot be read,
- lacks the `id` or `pred` column,
- leaves any id of the scored split without a prediction,
- repeats an id, or
- has a prediction other than 0 or 1.

Partial submissions therefore never pay.

## Metrics

All metrics are percentages on the scored split, and higher is better.

| metric | coefficient | meaning |
|---|---|---|
| `worst_group_accuracy` | 1.0 | minimum accuracy over the four bird/background groups (primary) |
| `average_accuracy` | 0.5 | plain accuracy over all images (constraint: robustness must not cost overall accuracy) |
| `ood_accuracy` | 0.6 | accuracy on mismatched pairs (landbird on water, waterbird on land) |
| `id_accuracy` | 0.25 | accuracy on familiar pairs (landbird on land, waterbird on water) |
| `lb_l_accuracy`, `lb_w_accuracy`, `wb_l_accuracy`, `wb_w_accuracy` | 0.2 each | the four group accuracies |

The ranking adds up, metric by metric, coefficient × improvement over the reference. Each improvement is normalised by how much that metric varies across ranked attempts.

## Baseline and reference (hidden test)

| entry | avg | worst-group |
|---|---|---|
| `clip_vit_b32` (frozen zero-shot CLIP, 80 prompt templates; fixed by `eval/`) | 64.88 | 34.55 |
| reference run | 79.70 | 78.98 |

## Noise

- With the method fixed, a group-stratified bootstrap of the 5,794 test images gives an unpaired standard deviation of about 1.9 rank points (about 0.9 worst-group accuracy points).
- Paired differences between two similar methods vary by about 1–2.3 rank points.
- The dev split is about 5× smaller, so dev worst-group accuracy is noisy: about ±4 points on the 133-image waterbird groups.

## Running

```bash
bash scripts/evaluate_train.sh     # dev split  -> scoring/scores_train.json
bash scripts/evaluate.sh           # same scores -> scoring/scores.json
```

The hidden test runs `scripts/evaluate_test.sh` with no arguments. It scores the same files on the test ids and writes `scoring/scores_test.json`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 14:02] - none
- Read the paper briefing and official implementation notes for CounterfactualCLIP.
- Vendored the official implementation and added a Waterbirds runner that uses its PRS hooks and counterfactual TDE scoring.
- Downloaded the public Waterbirds test parquet and LAION ViT-B/32 checkpoint into `data/downloads/`.
- Prepared a GPU smoke job on a 256-sample Waterbirds subset; milestone remains `none` until that job completes successfully.

### [2026-06-11 14:10] - none
- Job `b0a6d5a8-7d8` failed before running the method because `regex` was missing from the container setup.
- Added `regex` to `environment/setup.sh` and prepared a resubmission of the same smoke test.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.1h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-11 16:05] - core_claim
- Job `6efe959c-974` completed the full 5,794-image Waterbirds ViT-B/32 test split with the actual internal-context CounterfactualCLIP pipeline.
- Reproduced CLIP at 64.88% average / 34.55% worst-group accuracy and CounterfactualCLIP internal at 81.52% average / 71.65% worst-group accuracy, close to the paper's 81.93% / 71.81%.
- Extended the evaluator and score files with the four Waterbirds group accuracies from the paper's breakdown table and `python validate.py --compare` passes.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 3 total (2 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 21m | **GPU**: 0.1h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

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

---

# Problem Definition

This benchmark concerns zero-shot image recognition when the target label is spuriously correlated with contextual cues such as background, scene type, co-occurring objects, or gender-associated objects. A system should predict the intended visual category reliably even when the context differs from the correlations seen during pretraining or dataset construction.

## Research Question

Can a frozen vision-language recognition system make accurate zero-shot predictions under object-context distribution shift while avoiding shortcut reliance on non-causal context? The key gap is that high average accuracy on standard images does not guarantee reliability on minority groups, rare object-context pairings, or fairness-sensitive subgroups.

## Why It Matters

Context shortcuts can make deployed recognition systems fail exactly when scenes deviate from common training co-occurrences. Robust behavior here would make zero-shot recognition more reliable for rare environments, compositional shifts, and subgroup-balanced applications.

## Success Criteria

A successful solution should improve context-shift robustness, measured by worst-group and shifted-subset accuracy, while preserving or improving average zero-shot accuracy. For fairness-sensitive evaluation, it should reduce subgroup gaps without simply lowering performance for the better-performing subgroup. It should also preserve the benchmark's low-resource zero-shot setting: no task-specific supervised training on the target test labels and no switch to a larger or differently pretrained backbone.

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

---

# Evaluation

This evaluation is method-agnostic: it measures whether a zero-shot vision-language recognizer remains accurate when context is misleading or balanced differently from common object-context correlations.

## Metrics

- **Average accuracy**: percentage of correctly classified examples over the evaluated split. Higher is better.
- **Worst-group accuracy**: minimum accuracy across predefined object-context groups. Higher is better and is the primary robustness measure on Waterbirds and NICO-style grouped evaluations.
- **Subgroup accuracy**: accuracy for each subgroup or shift condition, such as female/male groups on COCO-GB or I.D./background-shift/co-object-shift subsets on UrbanCars. Higher is better.
- **Gender gap**: absolute difference between male and female subgroup accuracies on COCO-GB. Lower is better and should be considered together with average accuracy.
- **Additional FLOPs per image**: reported inference overhead relative to the CLIP baseline. Lower is better for the efficiency constraint.

## Baselines and Targets

Use the frozen CLIP zero-shot baseline as the main comparison point. For the cleanly identifiable paper-reported ViT-B/16 settings, CLIP reports 77.20% average and 50.93% worst-group accuracy on Waterbirds; 88.70% average and a 6.20% gender gap on COCO-GB v1; and 63.07% average, 37.20% background-shift, and 70.00% co-object-shift accuracy on UrbanCars.

The paper's reported targets for its best ViT-B/16 variants are 89.47% Waterbirds average accuracy and 82.71% Waterbirds worst-group accuracy; these two Waterbirds maxima come from different context-source variants. The paper also reports 91.40% COCO-GB average accuracy, 0.80% COCO-GB gender gap, 71.87% UrbanCars average accuracy, 48.00% UrbanCars background-shift accuracy, and 78.00% UrbanCars co-object-shift accuracy. Efficiency targets should compare against the reported per-image overheads for lightweight inference variants, which are around +0.0023 to +0.0033 GFLOPs on ViT-B/16 at M=100.

## Evaluation Protocol

Evaluate frozen OpenCLIP backbones in the same zero-shot setting across Waterbirds, COCO-GB v1, and UrbanCars. Use the official or paper-described test splits and group annotations: Waterbirds landbird/waterbird by land/water background, COCO-GB female/male balanced gender groups, and UrbanCars I.D., background-shift, and co-object-shift subsets. Report all group or subset metrics, not only the average. If NICO is included, report per-class average and worst-context accuracy, but the extracted paper markdown has corrupted class names in the NICO tables, so those values should be rechecked against the PDF before being used as hard targets.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

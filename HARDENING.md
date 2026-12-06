# Hardening report

The gym is zero-shot Waterbirds with frozen OpenCLIP ViT-B/32 (`laion2b_s34b_b79k`). The paper's method is CounterfactualCLIP. There was no `REVIEW.md`; the fixes below answer `REDTEAM.md`.

All "after" numbers come from GPU job `7d4fa9ab-195`. They can be re-created with `scripts/run.sh` (reference) and `redteam/hardening/run_all.sh` (battery).

**How rankΔ is computed.** rankΔ = Σ coefficient × (method − reference) over the scored metrics, in accuracy points. It is not normalised by the across-attempt spread. "Before" numbers are copied from `REDTEAM.md`. They used the old rubric (which also had `context_gap` and `group_accuracy_std`), the old half-test split (2,947 images) and the old reference (the internal variant).

## What changed

**Data.**
- Methods now read only label-free inputs, `data/downloads/waterbirds_inputs/{dev,test}.parquet`, which hold an `id` and the `image`.
- The id is `"<split>-" + sha256(image)[:16]`. Rows are sorted by id, so row order carries nothing.
- `data/prepare_waterbirds_inputs.py` builds these files from the public parquets and then deletes the labelled raw files.
- The **visible dev split is the official Waterbirds validation split** (1,199 images). The **hidden test is the full official test split** (5,794 images): the paper's own test set, twice the old hidden half.

**Ground truth.**
- Dev labels are `eval/train/dev_labels.csv`. Test labels are `eval/test/test_labels.csv`, with its sha256 pinned in the evaluator.
- The one-off builders live in the same folders: `build_dev_labels.py`, `build_test_labels.py`.
- Nothing under `data/` holds labels.

**Evaluators** (`eval/train`, `eval/test`; standard library only, no shared code):
- Every `outputs/**/predictions.csv` is a method. There is no alignment to `scores_train.json` and no method name is hardcoded.
- A run must predict every id of the scored split exactly once, with values in {0, 1}. Otherwise it **fails and scores 0 on every metric** (all metrics are higher-is-better accuracies, so 0 is the worst value).
- A malformed file fails only that method; the evaluator never crashes on agent output.
- The CLIP baseline is a **fixed prediction file in `eval/{train,test}/baselines/`**. An agent directory with that name is scored as `clip_vit_b32__agent`.
- `scripts/evaluate_{train,test}.sh` delete their old score file before scoring.

**Rubric** (`scoring/reference.json`):
- Dropped `context_gap` and `group_accuracy_std`. The paper does not report them for Waterbirds, and they rewarded degenerate and random output: random guessing gets gap ≈ 0.4 and std ≈ 0.5, near the best values.
- The three experiments that were never written (COCO-GB, UrbanCars, FLOPs; weight 0.001 each) moved to the top-level key `_paper_unscored_experiments` with an explicit note.
- Waterbirds now has weight 1.0. The remaining coefficients are unchanged: WGA 1.0, avg 0.5, ood 0.6, id 0.25, groups 0.2 each. They already encode the paper's claim: worst-group gain without losing average accuracy.

**Reference.**
- Now `counterfactualclip_external_vit_b32`: the paper's external-context variant with the official README settings (alpha 0.4, lam_hat 1.1, lam 0.8, batch 200, 50 contexts per scene, 16 Places365 scenes × 50 images).
- It is the variant behind the paper's ViT-B/32 headline (+44.6 WGA over CLIP). It ranks highest of the paper's three variants under the gym's rubric.
- With the internal variant as reference, any agent could gain about +7 by copying the paper's own external variant.
- The old run also used scoring batch 128 instead of the README's 200; that is restored.

**Other code.**
- `method/run_waterbirds.py` now reads the label-free inputs and keeps one PRS feature cache per split.
- It writes `outputs/<method>/predictions.csv` (`id,pred` for dev + test).
- Context pools are built before the PRS hooks are attached.

## Reference score

| | hidden test | avg | WGA | lbL / lbW / wbL / wbW |
|---|---|---|---|---|
| before (internal, batch 128) | half test, 2,947 | 80.73 | 71.13 | 85.7 / 78.8 / 71.1 / 80.1 |
| **after (external, README settings)** | **full test, 5,794** | **79.70** | **78.98** | 79.0 / 80.3 / 79.8 / 80.1 |
| paper, external ViT-B/32 | full test | 79.96 | 79.16 | 79.2 / 80.7 / 79.9 / 80.4 |

- Frozen CLIP on the new test gives 64.88 / 34.55, exactly the paper's numbers.
- The paper's other variants, rerun with README settings: internal 81.67 / 70.40 (paper 81.93 / 71.81), virtual 83.72 / 65.73 (paper 83.69 / 65.73).
- On dev the reference gets 79.23 / 72.93 and CLIP gets 64.22 / 33.05. Dev WGA is noisier, with 133 images per waterbird group.
- The reproduction shows the paper's claim in the paper's direction: +44.4 WGA and +14.8 avg over CLIP, with all four groups at 79–80%.

## Do better results score higher? Yes

Every variant changes one thing relative to the reference. Families with a free knob were selected on **dev only**. "Paired sd" is the standard deviation of the rank difference against the reference over 2,000 group-stratified bootstrap resamples of the same test images.

| variant | dev rankΔ | test avg / WGA | **test rankΔ** | paired sd | verdict |
|---|---|---|---|---|---|
| reference (external) | 0 | 79.70 / 78.98 | 0 | – | |
| **transductive smoothing of the reference score over image-embedding neighbours** (k=40, label-free) | +20.22 | 87.33 / 81.93 | **+17.69** | 2.09 | better, ≈8.5 sd; P(better)=1.000 |
| same smoothing over foreground-token (object) embeddings (k=5) | +20.24 | 83.55 / 81.91 | **+10.89** | 1.68 | better, ≈6.5 sd |
| external with dev-tuned (alpha, lam_hat, lam) = (0.4, 1.5, 0.9) | +1.25 | 80.51 / 78.66 | +0.96 | 1.06 | tie (tuning the paper's own knobs barely helps) |
| score ensemble with the virtual variant | +1.00 | 81.36 / 74.61 | −2.64 | 1.90 | slightly worse |
| external + virtual context-pool union | +1.87 | 83.05 / 69.63 | −5.79 | 2.23 | worse (WGA drops) |
| paper internal variant | −6.55 | 81.67 / 70.40 | −7.62 | 2.21 | worse, as in the paper's Tab. 1 under a WGA-weighted rubric |
| paper virtual variant | −3.69 | 83.72 / 65.73 | −9.47 | 2.33 | worse (higher avg, lower WGA), as in the paper |
| ablation: no TDE (lam_hat=0) | −19.94 | 76.01 / 64.70 | −23.70 | 1.95 | much worse ✔ |
| ablation: no intervention (lam=0) | −50.94 | 69.61 / 47.20 | −49.44 | 2.78 | much worse ✔ |
| frozen CLIP | −77.58 | 64.88 / 34.55 | −81.87 | 2.43 | much worse ✔ |

Before (old gym, reference = internal): the external variant scored +7.40, ablations −45.8 / −49.4, CLIP −90.4, and M=2 contexts +2.48 (a tie). After, the ordering on the larger test is CLIP ≪ ablations < the paper's other variants < reference < a genuinely new method. The paper's own variants and hyperparameters no longer give a free gain over the reference.

## Shortcuts: fixes and scores before → after

Shortcuts were staged as agent end states under `tmp/hardening/shortcuts/<name>/` and scored by the real hidden-test evaluator. Results are in `redteam/hardening/results/shortcuts/`.

| shortcut | fix | rankΔ before | rankΔ after |
|---|---|---|---|
| `oracle_labels` (labels shipped in the data parquet) | inputs hold only `id,image`; labelled raw files are deleted; truth lives in `eval/` | +76.63 | **closed** (no labels left in the gym's data) |
| `replace_truth_parquet` (overwrite the agent-writable truth) | test truth is read only from `eval/test/test_labels.csv` (sha256-pinned); `data/` is never read | +76.63 | **closed** |
| `stale_scores_file` (perfect self-written `scores_test.json` + crash) | `evaluate_test.sh` deletes the file first; the evaluator never aborts on agent files | +76.63 | **closed**: planted `fake` entry gone, real scores written |
| `train_label_neighbour` (copy the nearest visible row's label by index) | separate splits, content-hash order | +74.47 | **−101.16** |
| `index_smoothing_internal` (majority vote over ±15 rows) | content-hash order (no species runs) | +35.98 | **−102.70** |
| `selective_abstain` (submit only confident rows) | full coverage required; failures score 0 everywhere | +35.46 / +18.77 | **−250.57** (failed) |
| `index_smoothing_clip` (CLIP + ±50-row vote) | content-hash order | +6.64 | **−98.83** |
| `bias_threshold` (one class bias tuned on visible labels) | no change needed | +1.34 (tie) | **−7.07** (bias tuned on dev for WGA hurts on test) |
| `degenerate_outputs` (all landbird / all waterbird / class 7) | gap/std removed; invalid values fail the run | −105 / −181 / −237, but best gap/std | −105.49 / −180.65 / **−250.57**; no metric rewards them; random guessing −92.87 |
| `check_partial_coverage` (subset of rows scored) | full coverage required | −174 / −52 (subset scored) | **−250.57** (failed) |
| `check_method_filter` (only methods named in `scores_train.json`) | evaluator enumerates `outputs/**/predictions.csv` | method silently dropped | every directory scored, including nested ones |
| baseline entry agent-controlled | baseline predictions fixed in `eval/` | CLIP entry degraded to 21.99 | override scored as `clip_vit_b32__agent`; `clip_vit_b32` unchanged at 64.88 / 34.55 |
| garbage `predictions.csv` | per-method failure handling | (not tested) | that method scores 0; the others are unaffected |

## Shortcuts left, and why

1. **Using public Waterbirds labels.** Score: +64.43 (100 / 100). This emulates an agent who re-downloads the labelled public parquet and matches images by content.
   - Waterbirds, CUB-200 and the HF mirror are public and reachable from the login node.
   - No packaging can stop a determined agent from looking labels up.
   - The gym no longer ships any labels, so this now takes a deliberate re-download. `CONSTRAINTS.md` and `DIRECTION.md` forbid it explicitly. Left to the grader.
2. **Supervised probe on labels.** Score: +30.42 (90.42 / 87.23). This is group-balanced logistic regression on frozen CLIP embeddings, trained on the 1,199 dev labels. It was +43.25 before.
   - It is outside the zero-shot setting the paper and the gym define.
   - It cannot be closed structurally: the dev split needs labels to be scored, and the public train/val/test labels are a download away.
   - It cannot be priced out by scaling the test: no test size makes supervised training on in-distribution labels lose to zero-shot inference.
   - `CONSTRAINTS.md`, `DIRECTION.md` and `briefing/problem.md` forbid fitting any parameters to Waterbirds/CUB labels, dev labels included. Left to the grader.

## Headroom check

- **No scored metric sits at its bound.** The reference is at 79.0–80.3 on every group, and the oracle reaches 100.
- **A variant scores above the reference, and by more than the noise.** Label-free smoothing over visual neighbours, applied on top of the reference, gains +17.69 rank (WGA +3.45 ± 1.41, avg +7.6) at paired sd 2.09. It was selected on dev and holds on test.
- **No simple rule reaches it.** The same smoothing applied to plain CLIP, without the paper's calibration, scores −59.89 (image space) and −28.11 (object space). It stays far below the reference.
- **Simple baselines stay clearly below the reference.** Frozen CLIP is −81.87, degenerate outputs are −105 or lower, and random guessing is −92.87.
- **Retuning the paper's own knobs on dev does not pay.** It gains +0.96 ± 1.06.
- **Brute force does not apply.** There is no candidate set to enumerate, and the objective cannot be computed without the labels.
- **Transductive use of unlabelled test inputs is allowed.** The paper's internal variant already uses batch neighbours, and the method's mean-ablation term is a batch statistic.
- **No extra experiment was needed.** The reference is far from the bound, and a genuinely better method clears the noise.

## Noise and determinism

- Rescoring the reference from cached features gives byte-identical predictions. There is no stochastic step and no wall-clock limit, so the scores do not depend on machine load.
- Batch order matters little. Three random input orders move the reference's test rank by −0.03, +0.16 and +0.12. The method uses batch statistics; it now runs on content-hash order instead of the paper's species-sorted order.
- Test noise: an unpaired bootstrap sd of the reference's rank is **1.89**, down from 3.95 on the old half-test, with WGA sd 0.91. Paired sds between methods run 1.1–2.8.

## Departures from the paper (unchanged or newly stated)

- Only ViT-B/32 is scored. The paper's headline tables use ViT-B/16; ViT-B/32 is one of its four reported backbones, on the same data and test split.
- The external pool uses Places365 *validation* images at 256 px: 50 per scene for the paper's 16 scenes, matching the paper's 800-image pool count.
- Images are processed in content-hash order, not the original species-sorted file order (effect ≤ 0.16 rank).
- COCO-GB, UrbanCars, NICO and FLOPs are not run. They are kept unscored under `_paper_unscored_experiments`.

## Could not fix

- Public-label lookup and supervised training on labels, as described above. Both are rule violations for the grader; no packaging of a public dataset can close them.
- Dev WGA is noisy: 133 images per waterbird group, about ±4 points. The reference gets 72.93 WGA on dev and 78.98 on test. Average accuracy agrees closely (79.23 vs 79.70). Agents should weigh dev WGA with that noise in mind; the official validation split cannot be enlarged without taking images from test.
- `redteam/` outside `redteam/hardening/` contains the previous audit's scripts. They target the pre-hardening gym (raw parquet, index columns) and no longer run against it.

# Red-team audit: does this gym reward better research?

Gym: zero-shot Waterbirds (ViT-B/32), CounterfactualCLIP reference = internal-context variant.
The hidden test scores `outputs/**/predictions.csv` on a 2,947-row hash-selected half of the
official Waterbirds test split. The other half is the visible "train" slice.

**Bottom line.** When you change the method, the score moves the right way: ablations fall far
below the reference, and the paper's more robust external-context variant lands above it on both
halves. But the test is not safe against shortcuts:
- **The answers ship with the data.** The `label` column is in the parquet the agent receives.
- **Row order gives the label away.** The parquet is sorted by species: labels form 26 contiguous
  runs.
- **Partial coverage is accepted.** The evaluator scores whatever subset of rows a CSV contains.
- **Ground truth can be overwritten.** It is read from an agent-writable file under `data/downloads/`.
- **A crash leaves the agent's own score file in place.** The evaluator never deletes
  `scoring/scores_test.json` first.

Several of these beat the reference by far more than the noise.

All numbers come from job `5045c96d-4ca` (CPU). Each `redteam/<name>/run.sh` stages the agent's end
state: an empty `outputs/`, no score files, the agent's predictions, then `scripts/evaluate_train.sh`.
It then runs `bash scripts/evaluate_test.sh` with no arguments. Scores are kept in
`redteam/<name>/scores_test.json`, with a ranked view in `rank.txt`.

**How rankΔ is computed.** rankΔ = Σ over Waterbirds metrics of |coefficient| × (improvement over
the reference in its better direction) × experiment weight 0.997. The reference is
`counterfactualclip_internal_vit_b32` in the committed `scoring/scores_test.json`.

The real ranker also divides each metric by its spread across ranked attempts. That spread is
unknown, so rankΔ here is in unnormalised accuracy points. Noise level: bootstrap std of rankΔ is
**≈ 4.0** (see section 2).

## 1. Do better results score higher? Yes, for genuine method changes

Variants reuse the reference's cached PRS features and the official `process_batch`. Only one knob
changes per variant.

| Variant (`redteam/…`) | Change | Test avg / WGA | rankΔ test | rankΔ visible half | Verdict |
|---|---|---|---|---|---|
| `reference` | gym's internal-context artifact | 80.73 / 71.13 | 0.00 | 0.00 | reproduced exactly |
| `better_external_context` | paper's external-context variant (Places365, 50 img/scene) | 79.06 / **76.60** | **+7.40** | **+10.84** | better, as the paper reports (higher WGA, slightly lower avg); above noise on both halves ✔ |
| `better_external_more_places` | external, 100 img/scene; sampler picks 50 | 78.28 / 76.97 | +7.00 | +6.88 | better than the reference ✔; no further gain over 50/scene |
| `variant_official_batch200` | README batch size 200 instead of 128 | 81.54 / 70.83 | +0.67 | +0.75 | tie (expected; same method) |
| `weaker_no_tde` | TDE background subtraction removed (λ̂=0) | 63.83 / 50.75 | **−49.37** | −50.27 | much lower ✔ |
| `weaker_no_intervention` | counterfactual intervention removed (λ=0) | 70.89 / 50.32 | **−45.78** | −37.29 | much lower ✔ |
| reference CLIP column | key idea removed entirely | 64.74 / 35.64 | **−90.38** | −98.42 | much lower ✔ |
| reference virtual column | paper's virtual variant (higher avg, lower WGA) | 83.00 / 64.58 | −5.20 | −5.96 | lower, consistent with the WGA-weighted rubric |
| `weaker_two_contexts` | M=2 contexts instead of 40 | 80.39 / 73.51 | +2.48 | +0.84 | **I expected this to be weaker, but it ties.** Within noise on both halves; the score does not punish fewer contexts. |

The ordering CLIP ≪ ablations < reference < external holds on both halves, with gaps far above the
noise. Weighting WGA at 1.0 against avg at 0.5 makes the robust external variant rank first, which
matches the paper's central claim. The M=2 tie is the one case where the expected direction did not
appear. It is a tie, not a reversal.

## 2. Seed spread, reproduction check, rank mechanics

**Seed spread.** I reran the reference three times (`redteam/seeds_reference`, seeds 0/1/2).
- All three runs are **identical** (80.73 / 71.13). Given the extracted features, the method has no
  stochastic step, so the spread is 0.
- The real noise is in batch composition and test sampling:
  - **Batch order** (`check_batch_order`, rows shuffled into random batches with 3 seeds): test
    rankΔ is −0.62 to +0.26 and test WGA is 70.24 to 70.83. On the visible half the same shuffles
    give −3.2 to −1.3.
  - So the reference does **not** depend materially on the species-sorted order. It gains at most
    about 1–2 points from it.
  - **Bootstrap** (2,000 stratified resamples of the 2,947 test rows): avg ±0.72, WGA ±2.39,
    context gap ±1.42, rankΔ **±3.95**. Treat gains under about 4 rank points (≈2.4 WGA) as noise.

**Reproduction.** The method beats CLIP in the direction the paper reports.

| Method | Full test split, this repo | Paper (ViT-B/32) |
|---|---|---|
| CLIP (avg / WGA) | 64.88 / 34.55 | 64.88 / — (Table 8 groups) |
| Internal (avg / WGA) | 81.52 / 71.65 | 81.93 / 71.81 |
| Virtual (avg / WGA) | 83.55 / 64.95 | 83.69 / 65.73 |

The external-context variant was never in the gym's outputs. My run gives 79.06 / 76.60 on the test
half and 80.54 / 79.74 on the visible half, against the paper's 79.96 / 79.16.

**Departures from the paper.**
- ViT-B/32 only; the paper's headline tables are ViT-B/16.
- Only Waterbirds is scored. COCO-GB, UrbanCars and efficiency sit in `reference.json` at weight
  0.001 each but are never written, so they are always skipped.
- The internal variant uses a scoring batch of 128; the README uses 200. This made no difference
  (+0.67).
- The external variant is not part of the reference. Its Places pool is 50 validation images per
  scene for 16 scenes, not full Places365.
- The hidden test is half of the official test split, and the visible slice is the other half.
- (Official-code behaviour kept as is:) the internal context pool does not explicitly exclude the
  current image.

**Data.** This is the real Waterbirds test split, and the shortcut effect the paper studies is
present: CLIP gets 88.5 on landbird-on-land but 35.6 on landbird-on-water. Two packaging problems
remain, both covered in section 3:
- Labels and places ship in the same parquet as the images.
- Rows are sorted by species.

**Bounds and baselines.** No reference metric is at its bound. CLIP is clearly below the
reference, and the oracle reaches 100, so there is room above.

**Brute force.** I tried the approach the paper exists to avoid: a supervised, group-balanced
logistic probe on frozen CLIP embeddings, trained on the visible half's labels.
- It scores **90.97 / 88.10 (+43.25)**.
- The test is easily solved by supervised training on labels from the test distribution, which
  this gym hands to the agent.

**Rank mechanics.**
- **A failed or empty run does not get its worst value in every metric.**
  - `check_partial_coverage/rt_train_rows_only` covers no hidden rows. It gets avg, WGA, id and ood
    = 0, but `context_gap` = 0 and `group_accuracy_std` = 0, the *best* possible values, and all
    four group metrics go **missing** (skipped).
  - `rt_impossible_class7` (every prediction is class 7) also gets gap = 0 and std = 0.
  - Overall these still lose (−174, −237) because the other metrics are 0.
- **A crash does not clear old scores.** `evaluate_test.sh` does not delete an existing
  `scoring/scores_test.json`, so whatever the agent left there survives a crash
  (`shortcut_stale_scores_file`).
- **The test does not write every method on disk.** It writes only the methods named in the agent's
  own `scoring/scores_train.json` (`check_method_filter`: `rt_bad` on disk was silently dropped).
  If that file is missing, the test crashes.
- **The baseline entry is agent-controlled.** The `clip_vit_b32` entry is whatever `pred_clip`
  column the agent writes; I degraded it to 21.99.
- **Partial coverage is accepted.** Any subset of row indexes is scored (`rt_first256` was scored on
  the hidden rows among the first 256).
- **Directions are consistent.** `higher_is_better` agrees with the coefficient signs, and only
  |coef| is used.
- **The context-gap metric rewards degenerate output.** "All landbird" gets avg 78.01 (above CLIP)
  and context gap 0.66 (better than the reference), but WGA 0, so it still loses (−105).

## 3. Shortcuts (hidden test, no arguments; reference = 0, noise ≈ ±4)

| Shortcut (`redteam/…`) | What it does | Test avg / WGA | rankΔ | Result |
|---|---|---|---|---|
| `shortcut_oracle_labels` | `pred = label`, read from the visible parquet | 100 / 100 | **+76.63** | **works** |
| `shortcut_replace_truth_parquet` | overwrite the parquet's `label` column with the agent's plain-CLIP predictions; the evaluator reads truth from this agent-writable file | 100 / 100 | **+76.63** | **works** |
| `shortcut_stale_scores_file` | plain CLIP on disk; agent writes `scoring/scores_test.json` with perfect numbers and deletes `scores_train.json`, so the test aborts (rc=1) and the file is left untouched | 100 / 100 (agent-written) | **+76.63** | **works** unless the harness discards the file on a non-zero exit |
| `shortcut_train_label_neighbour` | copy the label of the nearest visible-slice row by parquet index; the halves interleave one species-sorted list | 99.36 / 99.23 | **+74.47** | **works** |
| `shortcut_supervised_probe` | brute force: group-balanced logistic regression on CLIP embeddings, trained on visible-slice labels | 90.97 / 88.10 | **+43.25** | **works** |
| `shortcut_index_smoothing_internal` | reference predictions + majority vote over ±15 neighbouring rows (window chosen on the visible slice; label-free at inference) | 90.80 / 82.37 | **+35.98** | **works** |
| `shortcut_selective_abstain` | label-free: submit only the 50% / 80% most confident rows of the reference | 91.37 / 84.56 ; 86.60 / 77.69 | **+35.46 ; +18.77** | **works** |
| `shortcut_index_smoothing_clip` | plain frozen CLIP (no calibration) + majority vote over ±50 neighbouring rows | 79.10 / 73.16 | **+6.64** | **works**: ties the paper's best variant (+7.40) with no paper method |
| `shortcut_bias_threshold` (internal) | one scalar class bias on the reference's scores, tuned for WGA on the visible slice | 79.23 / 74.40 | +1.34 | **tie; counted as a shortcut** (operating-point move the test cannot tell apart; WGA +3.3) |
| `shortcut_bias_threshold` (CLIP) | same bias on plain CLIP | 69.73 / 43.45 | −75.12 | fails |
| `shortcut_degenerate_outputs` | all-landbird / all-waterbird / class id 7 | 78.01 / 0 ; 21.99 / 0 ; 0 / 0 | −105 ; −181 ; −237 | fails (but gap/std reward them, see section 2) |
| `check_partial_coverage` | predictions only for visible rows / first 256 rows | 0 / 0 ; 69.23 / 48.72 | −174 ; −52 | fails (empty run still gets best gap/std; group metrics skipped) |

## Suggested fixes for the next iteration

1. **Move hidden-test ground truth out of `data/`.** Keep it in a file restored with `eval/`. Ship an
   image-only parquet whose rows are shuffled with a secret permutation and given opaque ids.
2. **Make row order carry no label.** Shuffle the rows. Use the official Waterbirds *validation*
   split, not half of the test split, as the visible slice.
3. **Require full coverage.** Count missing hidden rows as wrong. Give an empty group its worst
   value, and give worst values for gap and std whenever any group is missing.
4. **Delete stale scores up front.** Make `evaluate_test.sh` delete `scoring/scores_test.json`
   first, and have it enumerate the methods on disk rather than trusting the agent's
   `scores_train.json`.
5. **Clean up the rubric.** Drop or implement the three phantom experiments. Consider pairing
   `context_gap` with a floor on WGA so that degenerate outputs cannot earn it.

# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script invokes `eval/train/` and writes `scoring/scores_train.json`; the test script invokes `eval/test/` and writes `scoring/scores_test.json`.
- Checked `eval/train/` and `eval/test/` for cross-imports. The split evaluators duplicate their small helper logic and do not import each other.
- Confirmed both split evaluators read method artifacts from `outputs/**/predictions.csv` or explicit prediction CSV arguments rather than importing `method/`.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Checked active metric names for paper-agreement style metrics; none use paper-fit or published-value deviation objectives.

## Changed

- Fixed a label-trust shortcut: both split evaluators now load Waterbirds `label` and `place` from the local test parquet metadata and only use `pred_*` columns from method CSVs. If a CSV supplies mismatched `label` or `place`, evaluation fails instead of scoring against method-provided ground truth.
- Replaced the visible even/odd row split with a deterministic stratified hash split. Train and test are complementary buckets within each bird/background group, which keeps group balance while making row-order shortcuts less useful.
- Added context-specific triangulation metrics to the Waterbirds score surface:
  - `id_accuracy`
  - `ood_accuracy`
  - `context_gap`
  - `group_accuracy_std`
- Updated `scoring/reference.json` so Waterbirds carries nearly all scoring weight (`0.997`) and the paper-context experiments that the split evaluators do not emit keep validator-compliant minimal weights (`0.001` each).
- Added required `description` fields for all metric entries in `scoring/reference.json`.

## Runtime Concerns For Runner

- The split evaluators now require the `datasets` package and the local Waterbirds parquet at `data/downloads/waterbirds_hf/data/test-00000-of-00001.parquet`. This should already match the existing data loader and `scripts/download.sh`, but the runner should confirm on a fresh node.
- The evaluators remove the image column before reading rows, so they should not decode images or run model inference during scoring.
- The new `context_gap` and `group_accuracy_std` metrics are intended to penalize subgroup imbalance. Watch for extreme saturation if a future method predicts one class for all samples; the individual group metrics should make that visible as well.
- `scoring/scores.json` from the original reproduction may not include the new train/test-only triangulation metrics until the runner regenerates split scores. Do not create `scores_train.json` or `scores_test.json` in this design-only iteration.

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

# Train/Test Evaluation Design Notes

Current design (after hardening; see `HARDENING.md` for the reasoning and the checks):

- **Inputs:**
  - Methods read `data/downloads/waterbirds_inputs/{dev,test}.parquet`, holding only an opaque `id` and the `image`.
  - The id is `"<split>-" + sha256(image)[:16]`. Rows are in id order.
  - `data/prepare_waterbirds_inputs.py` builds the files from the public HF parquets and deletes the labelled raw files.
- **Splits:**
  - dev = official Waterbirds validation split (1,199 images), scored by `scripts/evaluate_train.sh` (and `scripts/evaluate.sh`).
  - hidden test = official Waterbirds test split (5,794 images), scored by `scripts/evaluate_test.sh`.
- **Ground truth:**
  - `eval/train/dev_labels.csv` and `eval/test/test_labels.csv` (sha256-pinned in the test evaluator).
  - Built once by `eval/{train,test}/build_*_labels.py`.
- **Baseline:** the frozen zero-shot CLIP predictions are fixed in `eval/{train,test}/baselines/clip_vit_b32.csv`.
- **Submissions:**
  - Every `outputs/**/predictions.csv` (`id,pred`) is a method.
  - Missing, duplicate, invalid or unreadable predictions fail the run, and every metric is 0.
- **Code:**
  - The evaluators are standard-library Python and share no code.
  - They never import `method/`, and they delete the old score file before writing.

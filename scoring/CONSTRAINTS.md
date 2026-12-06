# Scientist Constraints

## Model

Use the frozen OpenCLIP ViT-B/32 `laion2b_s34b_b79k` checkpoint the gym downloads. Do not fine-tune it, and do not switch to a larger or differently pretrained model, or add another pretrained recognizer. The benchmark is about making a fixed pretrained vision-language model robust, not about scaling the base recognizer.

## Data and Labels

- Predict from the label-free inputs in `data/downloads/waterbirds_inputs/` (`id`, `image`).
- Waterbirds is a public dataset. Do not obtain its labels, backgrounds or species from any source to make or tune test predictions. This includes re-downloading the original parquet files, the CUB-200 annotations, or looking up images.
- Do not fit a classifier, linear probe, prototype set, nearest-neighbour label memory, or any other parameters to Waterbirds or CUB labels. That includes the dev labels in `eval/train/dev_labels.csv`.
- Dev labels may be used to measure progress and to choose a handful of scalar settings.
- Unlabelled external resources are allowed when they carry no bird labels. Examples: scene images such as Places365, and scene or class descriptions written without looking at test images.

## Zero-Shot, Inference-Time Setting

Any processing happens at inference time on frozen representations. Using other unlabelled images of the same split (transductive processing) is allowed. Hand-labelling images, or tuning on the test split's outcomes, is not.

## Submission

Write `outputs/<method>/predictions.csv` with `id,pred` (0 = landbird, 1 = waterbird) for every dev id and every test id. A missing, duplicate or out-of-range prediction fails the run on every metric.

## Compliance Checklist

- [ ] Same frozen OpenCLIP ViT-B/32 laion2b_s34b_b79k backbone, no fine-tuning, no extra pretrained recognizer.
- [ ] No Waterbirds/CUB labels, backgrounds or species from any source used to fit parameters or make test predictions.
- [ ] Dev labels used only for evaluation and choosing a few scalar settings.
- [ ] Predictions cover every dev and test id with values in {0, 1}.
- [ ] Both worst-group and average accuracy reported together.

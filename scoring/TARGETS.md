# Evaluation Targets

## Primary: waterbirds_context_shift

Tests zero-shot bird classification under controlled object-background correlation shift.
- **Metric**: worst_group_accuracy (higher is better)
- **Constraint metric**: average_accuracy (higher is better)
- **Shortcut-reliance metrics**: ood_accuracy and id_accuracy (higher is better), context_gap and group_accuracy_std (lower is better)
- **Diagnostic group metrics**: lb_l_accuracy, lb_w_accuracy, wb_l_accuracy, wb_w_accuracy (higher is better)
- **How to run**: evaluate the frozen zero-shot recognizer on the Waterbirds test split and compute accuracy for each bird/background group plus the overall average.

The paper also reports COCO-GB, UrbanCars, NICO, and inference-overhead results in `reference.json`, but this packaged reproduction currently scores Waterbirds only. Future extensions should add a target here only when `scripts/evaluate.sh` writes the corresponding `scores.json` entry.

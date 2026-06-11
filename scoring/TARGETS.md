# Evaluation Targets

## Primary: waterbirds_context_shift

Tests zero-shot bird classification under controlled object-background correlation shift.
- **Metric**: worst_group_accuracy (higher is better)
- **Constraint metric**: average_accuracy (higher is better)
- **How to run**: evaluate the frozen zero-shot recognizer on the Waterbirds test split and compute accuracy for each bird/background group plus the overall average.

## Primary: cocogb_gender_bias

Tests whether zero-shot person/gender recognition remains accurate across balanced gender-context groups.
- **Metric**: average_accuracy (higher is better)
- **Constraint metric**: gender_gap (lower is better)
- **How to run**: evaluate on COCO-GB v1 and report average, female subgroup, male subgroup, and absolute gender-gap accuracies.

## Primary: urbancars_multi_bias_shift

Tests zero-shot car classification under background and co-occurring-object distribution shifts.
- **Metric**: average_accuracy (higher is better)
- **Constraint metrics**: background_shift_accuracy and coobject_shift_accuracy (higher is better)
- **How to run**: evaluate on UrbanCars test subsets and report overall average accuracy plus I.D., background-shift, and co-object-shift accuracies.

## Constraint: inference_efficiency

Tests whether robustness gains preserve the lightweight inference setting rather than relying on expensive image generation or repeated full-model augmentation.
- **Metric**: flops_delta_g (lower is better)
- **Context metric**: waterbirds_average_accuracy (higher is better)
- **How to run**: measure additional per-image GFLOPs relative to the same frozen CLIP backbone, and report the paired Waterbirds average accuracy for the same setting.

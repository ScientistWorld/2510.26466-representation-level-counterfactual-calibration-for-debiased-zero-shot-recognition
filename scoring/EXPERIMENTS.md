# Experiment Overview

## waterbirds_context_shift (weight 1.0)

This experiment asks whether a frozen zero-shot vision-language recognizer can tell landbirds from waterbirds when birds and backgrounds are deliberately decorrelated. It shows whether the system stays right on the rare bird/background combinations (landbirds on water, waterbirds on land) while keeping strong overall accuracy.

The scores report:
- the worst of the four bird/background groups (the primary robustness target);
- the overall average, which is the constraint: robustness must not be bought by losing ordinary recognition;
- accuracy on familiar and on mismatched pairs;
- each of the four group accuracies.

Together these keep a gain on one group from hiding a collapse on another, and a gain in robustness from hiding a loss in overall accuracy.

The visible dev split (official validation split, 1,199 images) and the hidden test split (official test split, 5,794 images) contain the same four groups in the same proportions. Every method is scored on the same images. A submission must predict every image; an incomplete or invalid submission gets the worst value on every metric.

The paper's other benchmarks (COCO-GB, UrbanCars, inference cost) are not scored. Their reported numbers are kept in `scoring/reference.json` under `_paper_unscored_experiments` for context.

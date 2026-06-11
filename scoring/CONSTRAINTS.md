# Scientist Constraints

## Model

Use the same frozen OpenCLIP ViT backbone for any comparison against a reference number. The paper reports ViT-B/32 `laion2b_s34b_b79k`, ViT-B/16 `laion2b_s34b_b88k`, ViT-L/14 `laion2b_s32b_b82k`, and ViT-H/14 `laion2b_s32b_b79k`. Do not switch to a larger or differently pretrained model when claiming improvement for a given backbone. The benchmark is about debiasing and calibration under fixed pretrained representations, not scaling the base recognizer.

## Data

Use the benchmark datasets and splits described for Waterbirds, COCO-GB v1, UrbanCars, and, if included, NICO. Do not train on target test labels or tune directly on test labels or test group annotations. External unlabeled context resources are allowed only when they match the paper's setup for the relevant variant, such as Places scene images for external scene pools or label-agnostic scene descriptions for virtual pools.

## Zero-Shot Setting

Maintain the zero-shot evaluation protocol. Do not perform supervised fine-tuning on Waterbirds, COCO-GB, UrbanCars, or NICO labels. Do not add task-specific learned classifiers trained on target labels. Any calibration or inference-time processing must operate without target-label supervision from the evaluation split.

## Evaluation

Report every subgroup metric required by the target experiment. Do not report only the best subgroup or only average accuracy. For COCO-GB, average accuracy and gender gap must be reported together. For Waterbirds, average and worst-group accuracy must be reported together. For UrbanCars, average, I.D., background-shift, and co-object-shift accuracies must be reported together.

## Efficiency

When claiming a lightweight improvement, report additional per-image GFLOPs relative to the same CLIP backbone. Do not hide extra full image-encoder passes, diffusion generation, large ensembles, or test-time optimization loops outside the efficiency accounting.

## Compliance Checklist

- [ ] The compared model uses the same OpenCLIP backbone and pretrained weights as the referenced setting.
- [ ] No target test labels or test group annotations are used for training or hyperparameter selection.
- [ ] No supervised classifier is trained on Waterbirds, COCO-GB, UrbanCars, or NICO labels.
- [ ] Waterbirds results include both average and worst-group accuracy.
- [ ] COCO-GB results include average, female, male, and gender-gap metrics.
- [ ] UrbanCars results include average, I.D., background-shift, and co-object-shift metrics.
- [ ] Any claimed lightweight method reports additional GFLOPs per image relative to the same backbone.

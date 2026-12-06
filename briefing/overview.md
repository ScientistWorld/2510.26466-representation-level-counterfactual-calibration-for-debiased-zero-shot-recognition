# Overview

- **Paper ID:** 2510.26466
- **Title:** Representation-Level Counterfactual Calibration for Debiased Zero-Shot Recognition
- **Domain:** Computer Vision / Vision-Language Models / Robust Zero-Shot Recognition
- **TL;DR:** The paper targets object-context shortcut bias in CLIP-style zero-shot recognition and reports large gains in worst-group and average accuracy without retraining the vision-language backbone.

## Short Summary

This paper studies how pretrained vision-language models overuse background, scene, gender, and co-object correlations when making zero-shot predictions. The authors frame these failures as object-context shortcut effects and evaluate on context-sensitive benchmarks where overall accuracy alone can hide brittle subgroup behavior. Their method operates at inference time on frozen CLIP representations and is reported to improve both robustness metrics and average accuracy on Waterbirds, COCO-GB, UrbanCars, and NICO. The main empirical claim is that zero-shot predictions can be made more object-centered without sacrificing ordinary recognition performance or requiring expensive pixel-level generation.

## Key Results

- On Waterbirds, the best reported ViT-B/16 variant reaches 89.47% average accuracy, while the best reported ViT-B/16 worst-group result reaches 82.71%, compared with CLIP at 77.20% average and 50.93% worst-group.
- On COCO-GB v1 with ViT-B/16, the best reported variant reaches 91.40% average accuracy and reduces the gender accuracy gap to 0.80%, compared with CLIP at 88.70% average and 6.20% gap.
- On UrbanCars with ViT-B/16, the best reported variant reaches 71.87% average accuracy, 48.00% background-shift accuracy, and 78.00% co-object-shift accuracy, compared with CLIP at 63.07%, 37.20%, and 70.00%.

## Gym Scope

The gym scores one experiment: zero-shot Waterbirds on OpenCLIP ViT-B/32 (`laion2b_s34b_b79k`). Methods predict on label-free inputs. The visible dev split is the official validation split; the hidden test is the official test split, the same one the paper reports on. The paper's ViT-B/16 COCO-GB, UrbanCars and FLOPs results are kept in `scoring/reference.json` under `_paper_unscored_experiments` for context only.

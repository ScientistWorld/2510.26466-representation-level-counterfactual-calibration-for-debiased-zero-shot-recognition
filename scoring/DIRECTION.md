# Research Direction

## Research Problem

Debiased zero-shot image recognition with a pretrained vision-language model. The central question is whether a frozen CLIP-style recognizer can depend less on object-context shortcuts while keeping the benefits of broad pretraining and ordinary zero-shot accuracy.

## Core Contribution

The contribution area is inference-time correction of context-induced shortcuts in frozen vision-language representations. Improvements should target how predictions become robust to misleading backgrounds without replacing the zero-shot recognition problem.

## Approach Scope

Work on any of these for the frozen OpenCLIP ViT-B/32:
- calibration and representation processing,
- counterfactual or causal inference,
- context disentanglement,
- robust aggregation, including over unlabelled images of the same split,
- uncertainty estimation,
- related inference-time methods.

Changes may alter how visual tokens, image embeddings, text embeddings or context candidates are used, provided the method still classifies the same two categories in the same zero-shot setting.

## Out of Bounds

- Training a classifier, probe or prototype set on Waterbirds/CUB labels, including the dev labels.
- Obtaining Waterbirds labels, backgrounds or species from any source, including the public dataset.
- Replacing or fine-tuning the backbone, or adding a larger or differently pretrained model.
- Prompt engineering tuned on test-set knowledge.
- Optimizing average accuracy while ignoring worst-group accuracy, or the reverse.

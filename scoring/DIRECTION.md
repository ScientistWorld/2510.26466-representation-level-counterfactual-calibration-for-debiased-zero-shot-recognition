# Research Direction

## Research Problem

This paper addresses debiased zero-shot image recognition with pretrained vision-language models. The central question is whether a frozen CLIP-style recognizer can become less dependent on object-context shortcuts while retaining the benefits of broad pretraining and ordinary zero-shot accuracy.

## Core Contribution

The contribution area is inference-time correction of context-induced shortcuts in frozen vision-language representations. Improvements should target how predictions are made more robust to misleading backgrounds, co-occurring objects, or subgroup-associated context without replacing the underlying zero-shot recognition problem.

## Approach Scope

Scientists should work on calibration, representation processing, counterfactual or causal inference, context disentanglement, robust aggregation, or related inference-time methods for frozen CLIP-style models. Changes may alter how visual tokens, image embeddings, text embeddings, context candidates, group-robust scoring, or uncertainty estimates are used at inference time, provided the method still evaluates the same target categories in the same zero-shot setting.

## Out of Bounds

- Switching to a supervised classifier trained on the target benchmark labels.
- Replacing the fixed CLIP-style backbone with a larger or differently pretrained model to obtain gains through scale.
- Converting the benchmark into a prompt-engineering-only task where performance depends on handcrafting target-specific prompts from test set knowledge.
- Using target test labels, test group labels, or held-out test outcomes to tune method hyperparameters.
- Optimizing only average accuracy while ignoring the robustness or fairness metrics that define the paper's claim.

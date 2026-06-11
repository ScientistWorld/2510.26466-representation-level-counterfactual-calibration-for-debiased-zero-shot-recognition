# Problem Definition

This benchmark concerns zero-shot image recognition when the target label is spuriously correlated with contextual cues such as background, scene type, co-occurring objects, or gender-associated objects. A system should predict the intended visual category reliably even when the context differs from the correlations seen during pretraining or dataset construction.

## Research Question

Can a frozen vision-language recognition system make accurate zero-shot predictions under object-context distribution shift while avoiding shortcut reliance on non-causal context? The key gap is that high average accuracy on standard images does not guarantee reliability on minority groups, rare object-context pairings, or fairness-sensitive subgroups.

## Why It Matters

Context shortcuts can make deployed recognition systems fail exactly when scenes deviate from common training co-occurrences. Robust behavior here would make zero-shot recognition more reliable for rare environments, compositional shifts, and subgroup-balanced applications.

## Success Criteria

A successful solution should improve context-shift robustness, measured by worst-group and shifted-subset accuracy, while preserving or improving average zero-shot accuracy. For fairness-sensitive evaluation, it should reduce subgroup gaps without simply lowering performance for the better-performing subgroup. It should also preserve the benchmark's low-resource zero-shot setting: no task-specific supervised training on the target test labels and no switch to a larger or differently pretrained backbone.

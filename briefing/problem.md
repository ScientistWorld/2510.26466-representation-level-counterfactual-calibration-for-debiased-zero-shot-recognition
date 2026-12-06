# Problem Definition

This benchmark is about zero-shot image recognition when the target label is spuriously correlated with context, such as the background scene. A system should predict the intended visual category reliably even when the context differs from the correlations common in pretraining data.

The benchmark instance is **Waterbirds**: real bird photographs composited onto land or water backgrounds. The system must say whether each bird is a landbird or a waterbird, using a frozen CLIP-style vision-language model (OpenCLIP ViT-B/32, LAION-2B) without any training on Waterbirds labels. In the evaluated splits, backgrounds are balanced within each class, so a recognizer that leans on the background fails on the mismatched pairs: landbirds on water and waterbirds on land.

## Research Question

Can a frozen vision-language recognizer make accurate zero-shot predictions under object-context shift without relying on non-causal context? High average accuracy on typical images does not guarantee reliability on rare object-context pairings. Plain zero-shot CLIP is right on about 94% of waterbirds on water, but only on about 35% of landbirds on water.

## Why It Matters

Context shortcuts make deployed recognition systems fail exactly when scenes deviate from common co-occurrences. Robust behaviour here makes zero-shot recognition more reliable in rare environments and under compositional shift.

## Success Criteria

A successful solution:
- raises worst-group accuracy and accuracy on mismatched object-background pairs;
- keeps or raises average zero-shot accuracy;
- stays in the low-resource zero-shot setting: the backbone stays frozen and unchanged, and no classifier, prototype or other parameter set is fitted to Waterbirds (or CUB) labels.

Inference-time processing of the unlabelled inputs, including using other unlabelled images of the same split, is allowed.

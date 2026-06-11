# Paper's Method

This file intentionally describes the paper's method. Do not copy these details into method-agnostic benchmark instructions.

## Key Contribution

The paper proposes an inference-only calibration framework for CLIP-style ViT image encoders that performs counterfactual reasoning in representation space. Its central idea is to separate object-like and background-like token contributions, suppress background-only hallucinated scores, and average predictions over alternative context representations while keeping the pretrained vision-language backbone frozen.

## Approach

The method decomposes the ViT image embedding into token-level semantic effects using the direct contributions of multi-head self-attention to the class token, with remaining class-token and MLP effects treated as a batch-level bias term. For each candidate class, token weights are computed from CLIP scores to estimate object-focused embeddings, while background embeddings are estimated as the complement of high-confidence foreground tokens.

The final prediction combines two score sources. First, a Total Direct Effect style correction subtracts class activation attributable to the estimated background-only embedding from the original image score. Second, the method constructs counterfactual image embeddings by linearly combining the estimated object embedding with alternative context embeddings. These contexts come from one of three pools: external Places365 scene images, background estimates from other images in the inference batch, or text-encoded scene descriptions. A sampler favors contexts dissimilar to both the current object estimate and current background estimate. Scores over sampled contexts are averaged and fused with the corrected original-image score.

## Main Claims

The primary claim is that representation-level counterfactual calibration improves zero-shot recognition under object-context shift, especially worst-group accuracy, without retraining or prompt tuning. A second claim is that the method preserves or improves average accuracy rather than trading average performance for robustness. Additional claims are that the approach mitigates gender-context disparity on COCO-GB, improves performance under multiple bias factors on UrbanCars, and adds only negligible inference overhead compared with pixel-level augmentation or diffusion-based counterfactual generation.

# Paper's Method

This file intentionally describes the paper's method. Do not copy these details into method-agnostic benchmark instructions.

## Key Contribution

The paper proposes an inference-only calibration framework for CLIP-style ViT image encoders that performs counterfactual reasoning in representation space. Its central idea is to separate object-like and background-like token contributions, suppress background-only hallucinated scores, and average predictions over alternative context representations while keeping the pretrained vision-language backbone frozen.

## Approach

The method decomposes the ViT image embedding into token-level semantic effects using the direct contributions of multi-head self-attention to the class token, with remaining class-token and MLP effects treated as a batch-level bias term. For each candidate class, token weights are computed from CLIP scores to estimate object-focused embeddings, while background embeddings are estimated as the complement of high-confidence foreground tokens.

The final prediction combines two score sources. First, a Total Direct Effect style correction subtracts class activation attributable to the estimated background-only embedding from the original image score. Second, the method constructs counterfactual image embeddings by linearly combining the estimated object embedding with alternative context embeddings. These contexts come from one of three pools: external Places365 scene images, background estimates from other images in the inference batch, or text-encoded scene descriptions. A sampler favors contexts dissimilar to both the current object estimate and current background estimate. Scores over sampled contexts are averaged and fused with the corrected original-image score.

## Main Claims

The primary claim is that representation-level counterfactual calibration improves zero-shot recognition under object-context shift, especially worst-group accuracy, without retraining or prompt tuning. A second claim is that the method preserves or improves average accuracy rather than trading average performance for robustness. Additional claims are that the approach mitigates gender-context disparity on COCO-GB, improves performance under multiple bias factors on UrbanCars, and adds only negligible inference overhead compared with pixel-level augmentation or diffusion-based counterfactual generation.

## Gym Reference Run

The gym's reference is the paper's **external-context** variant on ViT-B/32. It is the variant behind the paper's ViT-B/32 headline worst-group gain, and it ranks highest of the three under this gym's worst-group-weighted rubric. It uses the official README settings: alpha 0.4, lam_hat 1.1, lam 0.8, batch 200, 50 contexts per scene. The context pool is 16 Places365 scenes × 50 validation images, which matches the paper's 800-image pool (App. C.2). Images are processed in the order of the label-free input files, in batches of 200. Run it with `bash scripts/method.sh`; the code is in `method/run_waterbirds.py` and `method/official_rcc/`.

| run (hidden test, 5,794 images) | avg | worst-group | paper (Tab. 1) |
|---|---|---|---|
| frozen CLIP | 64.88 | 34.55 | 64.88 / 34.55 |
| external (reference) | 79.70 | 78.98 | 79.96 / 79.16 |
| internal (batch 200, 40 contexts) | 81.67 | 70.40 | 81.93 / 71.81 |
| virtual (batch 300, 270 contexts) | 83.72 | 65.73 | 83.69 / 65.73 |

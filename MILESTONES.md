# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 15:13] - core_claim
- Completed full Waterbirds ViT-B/32 zero-shot evaluation on all 5,794 test images.
- Reproduced CLIP at 64.88% average / 34.55% worst-group accuracy.
- Reproduced the paper's internal-context CounterfactualCLIP algorithm at 81.52% average / 71.65% worst-group accuracy, close to the paper's 81.93% / 71.81%.
- Verified `python validate.py --compare` passes with eval/method separation checks.

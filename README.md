# Representation-Level Counterfactual Calibration for Debiased Zero-Shot Recognition

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.26466"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.26466-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.26466](https://arxiv.org/abs/2510.26466) |
|:---|:---|
| **Domain** | Computer Vision / Vision-Language Models / Robust Zero-Shot Recognition |
| **TL;DR** | The paper targets object-context shortcut bias in CLIP-style zero-shot recognition and reports large gains in worst-group and average accuracy without retraining the vision-language backbone. |

## Summary

This paper studies how pretrained vision-language models overuse background, scene, gender, and co-object correlations when making zero-shot predictions. The authors frame these failures as object-context shortcut effects and evaluate on context-sensitive benchmarks where overall accuracy alone can hide brittle subgroup behavior. Their method operates at inference time on frozen CLIP representations and is reported to improve both robustness metrics and average accuracy on Waterbirds, COCO-GB, UrbanCars, and NICO. The main empirical claim is that zero-shot predictions can be made more object-centered without sacrificing ordinary recognition performance or requiring expensive pixel-level generation.

## Problem

Can a frozen vision-language recognition system make accurate zero-shot predictions under object-context distribution shift while avoiding shortcut reliance on non-causal context? The key gap is that high average accuracy on standard images does not guarantee reliability on minority groups, rare object-context pairings, or fairness-sensitive subgroups.

## The paper's method

The paper proposes an inference-only calibration framework for CLIP-style ViT image encoders that performs counterfactual reasoning in representation space. Its central idea is to separate object-like and background-like token contributions, suppress background-only hallucinated scores, and average predictions over alternative context representations while keeping the pretrained vision-language backbone frozen.

## Key results of the paper

- On Waterbirds, the best reported ViT-B/16 variant reaches 89.47% average accuracy, while the best reported ViT-B/16 worst-group result reaches 82.71%, compared with CLIP at 77.20% average and 50.93% worst-group.
- On COCO-GB v1 with ViT-B/16, the best reported variant reaches 91.40% average accuracy and reduces the gender accuracy gap to 0.80%, compared with CLIP at 88.70% average and 6.20% gap.
- On UrbanCars with ViT-B/16, the best reported variant reaches 71.87% average accuracy, 48.00% background-shift accuracy, and 78.00% co-object-shift accuracy, compared with CLIP at 63.07%, 37.20%, and 70.00%.

## Run it

```bash
pip install sciworld
sw research 2510.26466 --mode innovate --agent claude-code
sw evaluate 2510.26466
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).


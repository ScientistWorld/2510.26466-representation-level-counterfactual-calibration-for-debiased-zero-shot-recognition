# Experiment Overview

## waterbirds_context_shift

Tests whether a zero-shot recognizer can classify birds when object labels and backgrounds are deliberately decorrelated at test time. This experiment is intended to show whether the system succeeds on minority object-background combinations while still maintaining strong overall recognition accuracy.

The score surface reports the overall average, the worst object-background group, and the four group accuracies used to identify that worst case. Those group metrics make the robustness constraint explicit and prevent an improvement from hiding a collapse on one subgroup.

Additional paper experiments are preserved in `scoring/reference.json` for context, but they are not part of the current reproduced score surface until matching evaluators and outputs are added.

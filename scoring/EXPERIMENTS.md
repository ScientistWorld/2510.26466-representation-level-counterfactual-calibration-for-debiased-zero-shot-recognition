# Experiment Overview

## waterbirds_context_shift

Tests whether a zero-shot recognizer can classify birds when object labels and backgrounds are deliberately decorrelated at test time. This experiment is intended to show whether the system succeeds on minority object-background combinations while still maintaining strong overall recognition accuracy.

## cocogb_gender_bias

Tests whether zero-shot recognition remains accurate across balanced gender groups in images with contextual cues that may correlate with gender. This experiment evaluates whether performance is both high on average and balanced between the two reported gender subgroups.

## urbancars_multi_bias_shift

Tests whether a zero-shot recognizer remains reliable when car images are affected by multiple shortcut factors. The experiment separates ordinary co-occurrence examples from background-shifted and co-object-shifted examples so that improvements cannot come only from the easiest subset.

## inference_efficiency

Tests whether any robustness improvement remains compatible with lightweight inference. This experiment is meant to prevent methods from appearing better by relying on expensive generation, repeated full-model inference, or large ensembles without accounting for their computational cost.

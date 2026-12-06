# Evaluation Targets

## Primary: waterbirds_context_shift

Zero-shot landbird/waterbird classification under controlled object-background shift, with frozen OpenCLIP ViT-B/32 (`laion2b_s34b_b79k`).

- **Primary metric:** `worst_group_accuracy` (higher is better; coefficient 1.0)
- **Constraint metric:** `average_accuracy` (higher is better; coefficient 0.5). Robustness must not cost overall accuracy.
- **Shortcut-reliance metrics:** `ood_accuracy` (0.6) and `id_accuracy` (0.25), both higher is better
- **Group metrics:** `lb_l_accuracy`, `lb_w_accuracy`, `wb_l_accuracy`, `wb_w_accuracy` (0.2 each; higher is better)
- **Validity constraint:** every id of the scored split gets exactly one prediction in {0, 1}; otherwise every metric is 0.
- **How to run:**
  1. Write `outputs/<method>/predictions.csv` (`id,pred`) for the label-free dev and test inputs.
  2. Run `bash scripts/evaluate_train.sh` to score the dev split.
  3. The hidden test runs `bash scripts/evaluate_test.sh`, which scores the test split.

### Reference levels (hidden test)

| entry | avg | worst-group | source |
|---|---|---|---|
| frozen zero-shot CLIP (`clip_vit_b32`) | 64.88 | 34.55 | fixed baseline in `eval/` (paper: 64.88 / 34.55) |
| reference run (`counterfactualclip_external_vit_b32`) | 79.70 | 78.98 | paper: 79.96 / 79.16 |

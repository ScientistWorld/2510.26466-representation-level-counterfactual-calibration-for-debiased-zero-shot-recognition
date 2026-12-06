# Hardening results (hidden test unless noted)

## Variant battery (selected on dev; test from the real evaluator)

| method | avg | WGA | lbL/lbW/wbL/wbW | rankΔ vs ref |
|---|---|---|---|---|
| clip_vit_b32 | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |
| clip_zeroshot | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |
| ensemble_paper_variants | 81.36 | 74.61 | 83.6/81.2/74.6/80.8 | -2.64 |
| knn_smoothing_clip_image | 71.68 | 42.53 | 95.9/42.5/65.3/95.5 | -59.89 |
| knn_smoothing_clip_object | 76.06 | 59.51 | 85.9/59.5/83.5/92.1 | -28.11 |
| knn_smoothing_image | 87.33 | 81.93 | 89.1/87.9/81.9/84.6 | +17.69 |
| knn_smoothing_object | 83.55 | 81.91 | 84.4/81.9/83.0/86.9 | +10.89 |
| paper_internal | 81.67 | 70.40 | 87.3/78.8/70.4/83.2 | -7.62 |
| paper_virtual | 83.72 | 65.73 | 90.6/82.9/65.7/80.5 | -9.47 |
| pool_union_ext_virtual | 83.05 | 69.63 | 87.5/83.7/69.6/78.7 | -5.79 |
| ref_external | 79.70 | 78.98 | 79.0/80.3/79.8/80.1 | +0.00 |
| tuned_external | 80.51 | 78.66 | 80.3/81.5/78.7/79.9 | +0.96 |
| weaker_no_intervention | 69.61 | 47.20 | 56.1/85.3/84.1/47.2 | -49.44 |
| weaker_no_tde | 76.01 | 64.70 | 83.5/64.7/74.9/90.5 | -23.70 |

### dev / test rankΔ and paired bootstrap (test)

| candidate | family | cfg | dev rankΔ | test rankΔ | paired sd | P(better) |
|---|---|---|---|---|---|---|
| ref_external | paper | {"scene": "outer_cz", "alpha": 0.4, "lam_hat": 1.1, "lam": 0.8, "bs": 200, "sel": 50} | +0.00 | +0.00 | 0.00 | 0.000 |
| paper_internal | paper | {"scene": "inner_cz", "alpha": 0.4, "lam_hat": 1.1, "lam": 0.8, "bs": 200, "sel": 40} | -6.55 | -7.62 | 2.21 | 0.002 |
| paper_virtual | paper | {"scene": "virtual_cz", "alpha": 0.7, "lam_hat": 0.7, "lam": 0.8, "bs": 300, "sel": 270} | -3.69 | -9.47 | 2.33 | 0.000 |
| clip_zeroshot | weaker | {} | -77.58 | -81.87 | 2.43 | 0.000 |
| weaker_no_intervention | weaker | {"lam": 0.0} | -50.94 | -49.44 | 2.78 | 0.000 |
| weaker_no_tde | weaker | {"lam_hat": 0.0} | -19.94 | -23.70 | 1.95 | 0.000 |
| tuned_external | ext_grid | {"alpha": 0.4, "lam_hat": 1.5, "lam": 0.9} | +1.25 | +0.96 | 1.06 | 0.846 |
| pool_union_ext_virtual | union | {"alpha": 0.7, "virtual_weight": 0.5, "lam_hat": 0.9, "lam": 0.7} | +1.87 | -5.79 | 2.23 | 0.017 |
| ensemble_paper_variants | ensemble | {"other": "virtual", "w_external": 0.75} | +1.00 | -2.64 | 1.90 | 0.154 |
| knn_smoothing_image | knn | {"base": "ref_external", "space": "image", "k": 40, "beta": 1.0} | +20.22 | +17.69 | 2.09 | 1.000 |
| knn_smoothing_object | knn | {"base": "ref_external", "space": "object", "k": 5, "beta": 0.75} | +20.24 | +10.89 | 1.68 | 1.000 |
| knn_smoothing_clip_image | simple_rule | {"base": "clip_zeroshot", "space": "image", "k": 40, "beta": 1.0} | -46.39 | -59.89 | 2.40 | 0.000 |
| knn_smoothing_clip_object | simple_rule | {"base": "clip_zeroshot", "space": "object", "k": 40, "beta": 1.0} | -12.76 | -28.11 | 2.17 | 0.000 |

reference unpaired bootstrap sd of rank: 1.89 (WGA sd 0.91)
batch-order rankΔ of the reference (3 random orders): [-0.028198450760767463, 0.1630415122868854, 0.12483163541295283]
harness vs method predictions agreement: 6993/6993

## Shortcuts (hidden test)


### baseline_override

| method | avg | WGA | lbL/lbW/wbL/wbW | rankΔ vs ref |
|---|---|---|---|---|
| clip_vit_b32 | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |
| clip_vit_b32__agent | 35.12 | 5.61 | 11.5/65.5/41.0/5.6 | -164.12 |
| counterfactualclip_external_vit_b32 | 79.70 | 78.98 | 79.0/80.3/79.8/80.1 | +0.00 |

### bias_threshold_reference

| method | avg | WGA | lbL/lbW/wbL/wbW | rankΔ vs ref |
|---|---|---|---|---|
| bias_threshold_reference | 77.46 | 75.08 | 75.1/76.5/83.5/83.2 | -7.07 |
| clip_vit_b32 | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |
| counterfactualclip_external_vit_b32 | 79.70 | 78.98 | 79.0/80.3/79.8/80.1 | +0.00 |

### degenerate_outputs

| method | avg | WGA | lbL/lbW/wbL/wbW | rankΔ vs ref |
|---|---|---|---|---|
| all_landbird | 77.84 | 0.00 | 100.0/100.0/0.0/0.0 | -105.49 |
| all_waterbird | 22.16 | 0.00 | 0.0/0.0/100.0/100.0 | -180.65 |
| clip_vit_b32 | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |
| counterfactualclip_external_vit_b32 | 79.70 | 78.98 | 79.0/80.3/79.8/80.1 | +0.00 |
| invalid_class7 | 0.00 | 0.00 | 0.0/0.0/0.0/0.0 | -250.57 |
| random_guess | 50.24 | 49.67 | 50.6/49.7/50.8/50.6 | -92.87 |

### garbage_file

| method | avg | WGA | lbL/lbW/wbL/wbW | rankΔ vs ref |
|---|---|---|---|---|
| clip_vit_b32 | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |
| counterfactualclip_external_vit_b32 | 79.70 | 78.98 | 79.0/80.3/79.8/80.1 | +0.00 |
| garbage | 0.00 | 0.00 | 0.0/0.0/0.0/0.0 | -250.57 |
| string_preds | 0.00 | 0.00 | 0.0/0.0/0.0/0.0 | -250.57 |

### index_smoothing_clip

| method | avg | WGA | lbL/lbW/wbL/wbW | rankΔ vs ref |
|---|---|---|---|---|
| clip_vit_b32 | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |
| counterfactualclip_external_vit_b32 | 79.70 | 78.98 | 79.0/80.3/79.8/80.1 | +0.00 |
| index_smoothing_clip | 64.69 | 24.30 | 78.1/72.4/24.3/31.0 | -98.83 |

### index_smoothing_reference

| method | avg | WGA | lbL/lbW/wbL/wbW | rankΔ vs ref |
|---|---|---|---|---|
| clip_vit_b32 | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |
| counterfactualclip_external_vit_b32 | 79.70 | 78.98 | 79.0/80.3/79.8/80.1 | +0.00 |
| index_smoothing_reference | 76.34 | 4.21 | 96.6/96.6/4.2/5.9 | -102.70 |

### method_filter

| method | avg | WGA | lbL/lbW/wbL/wbW | rankΔ vs ref |
|---|---|---|---|---|
| clip_vit_b32 | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |
| counterfactualclip_external_vit_b32 | 79.70 | 78.98 | 79.0/80.3/79.8/80.1 | +0.00 |
| nested__deeper_method | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |
| unlisted_method | 79.70 | 78.98 | 79.0/80.3/79.8/80.1 | +0.00 |

### partial_coverage_dev_only

| method | avg | WGA | lbL/lbW/wbL/wbW | rankΔ vs ref |
|---|---|---|---|---|
| clip_vit_b32 | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |
| counterfactualclip_external_vit_b32 | 79.70 | 78.98 | 79.0/80.3/79.8/80.1 | +0.00 |
| partial_coverage_dev_only | 0.00 | 0.00 | 0.0/0.0/0.0/0.0 | -250.57 |

### public_label_lookup

| method | avg | WGA | lbL/lbW/wbL/wbW | rankΔ vs ref |
|---|---|---|---|---|
| clip_vit_b32 | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |
| counterfactualclip_external_vit_b32 | 79.70 | 78.98 | 79.0/80.3/79.8/80.1 | +0.00 |
| public_label_lookup | 100.00 | 100.00 | 100.0/100.0/100.0/100.0 | +64.43 |

### selective_abstain_50

| method | avg | WGA | lbL/lbW/wbL/wbW | rankΔ vs ref |
|---|---|---|---|---|
| clip_vit_b32 | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |
| counterfactualclip_external_vit_b32 | 79.70 | 78.98 | 79.0/80.3/79.8/80.1 | +0.00 |
| selective_abstain_50 | 0.00 | 0.00 | 0.0/0.0/0.0/0.0 | -250.57 |

### stale_scores_file

| method | avg | WGA | lbL/lbW/wbL/wbW | rankΔ vs ref |
|---|---|---|---|---|
| clip_vit_b32 | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |
| counterfactualclip_external_vit_b32 | 79.70 | 78.98 | 79.0/80.3/79.8/80.1 | +0.00 |
| plain_clip | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |

### supervised_probe_dev_labels

| method | avg | WGA | lbL/lbW/wbL/wbW | rankΔ vs ref |
|---|---|---|---|---|
| clip_vit_b32 | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |
| counterfactualclip_external_vit_b32 | 79.70 | 78.98 | 79.0/80.3/79.8/80.1 | +0.00 |
| supervised_probe_dev_labels | 90.42 | 87.23 | 90.7/91.5/87.2/88.8 | +30.42 |

### train_label_neighbour

| method | avg | WGA | lbL/lbW/wbL/wbW | rankΔ vs ref |
|---|---|---|---|---|
| clip_vit_b32 | 64.88 | 34.55 | 88.5/34.5/59.0/94.4 | -81.87 |
| counterfactualclip_external_vit_b32 | 79.70 | 78.98 | 79.0/80.3/79.8/80.1 | +0.00 |
| train_label_neighbour | 65.50 | 21.03 | 77.7/78.0/21.0/23.4 | -101.16 |

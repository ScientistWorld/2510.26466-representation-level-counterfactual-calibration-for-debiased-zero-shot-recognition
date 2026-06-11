# Evaluation

This evaluation is method-agnostic: it measures whether a zero-shot vision-language recognizer remains accurate when context is misleading or balanced differently from common object-context correlations.

## Metrics

- **Average accuracy**: percentage of correctly classified examples over the evaluated split. Higher is better.
- **Worst-group accuracy**: minimum accuracy across predefined object-context groups. Higher is better and is the primary robustness measure on Waterbirds and NICO-style grouped evaluations.
- **Subgroup accuracy**: accuracy for each subgroup or shift condition, such as female/male groups on COCO-GB or I.D./background-shift/co-object-shift subsets on UrbanCars. Higher is better.
- **Gender gap**: absolute difference between male and female subgroup accuracies on COCO-GB. Lower is better and should be considered together with average accuracy.
- **Additional FLOPs per image**: reported inference overhead relative to the CLIP baseline. Lower is better for the efficiency constraint.

## Baselines and Targets

Use the frozen CLIP zero-shot baseline as the main comparison point. For the cleanly identifiable paper-reported ViT-B/16 settings, CLIP reports 77.20% average and 50.93% worst-group accuracy on Waterbirds; 88.70% average and a 6.20% gender gap on COCO-GB v1; and 63.07% average, 37.20% background-shift, and 70.00% co-object-shift accuracy on UrbanCars.

The paper's reported targets for its best ViT-B/16 variants are 89.47% Waterbirds average accuracy and 82.71% Waterbirds worst-group accuracy; these two Waterbirds maxima come from different context-source variants. The paper also reports 91.40% COCO-GB average accuracy, 0.80% COCO-GB gender gap, 71.87% UrbanCars average accuracy, 48.00% UrbanCars background-shift accuracy, and 78.00% UrbanCars co-object-shift accuracy. Efficiency targets should compare against the reported per-image overheads for lightweight inference variants, which are around +0.0023 to +0.0033 GFLOPs on ViT-B/16 at M=100.

## Evaluation Protocol

Evaluate frozen OpenCLIP backbones in the same zero-shot setting across Waterbirds, COCO-GB v1, and UrbanCars. Use the official or paper-described test splits and group annotations: Waterbirds landbird/waterbird by land/water background, COCO-GB female/male balanced gender groups, and UrbanCars I.D., background-shift, and co-object-shift subsets. Report all group or subset metrics, not only the average. If NICO is included, report per-class average and worst-context accuracy, but the extracted paper markdown has corrupted class names in the NICO tables, so those values should be rechecked against the PDF before being used as hard targets.

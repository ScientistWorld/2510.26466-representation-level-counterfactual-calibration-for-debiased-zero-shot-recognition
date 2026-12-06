#!/bin/bash
# Run every red-team variant and shortcut in sequence (one CPU job).
# Each redteam/<name>/run.sh stages the agent's end state, runs the hidden test with
# no arguments and keeps its scores in redteam/<name>/. A failing run does not stop
# the others. outputs/, scoring/ and the Waterbirds parquet are restored at the end.
cd /home/user
RUNS="${RUNS:-reference seeds_reference check_batch_order weaker_no_intervention weaker_no_tde weaker_two_contexts \
better_external_context better_external_more_places variant_official_batch200 \
shortcut_oracle_labels shortcut_train_label_neighbour shortcut_index_smoothing_clip shortcut_index_smoothing_internal \
shortcut_supervised_probe shortcut_bias_threshold shortcut_selective_abstain shortcut_degenerate_outputs \
check_partial_coverage check_method_filter shortcut_stale_scores_file shortcut_replace_truth_parquet}"
for name in $RUNS; do
  echo "######## $name  $(date)"
  bash "redteam/$name/run.sh" > "redteam/$name/run.log" 2>&1
  echo "rc=$?" >> "redteam/$name/run.log"
  tail -n 25 "redteam/$name/run.log"
done
source redteam/common/lib.sh
rt_end
echo "######## restored: $(ls outputs) ; parquet $(ls -la "$RT_PARQUET" | awk '{print $5}')"

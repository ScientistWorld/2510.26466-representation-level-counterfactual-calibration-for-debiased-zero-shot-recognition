#!/bin/bash
# Run every staged shortcut root and the variant outputs through the real
# evaluators (hidden test = eval/test, dev = eval/train), keep the scores in
# redteam/hardening/results/, then summarise ranks against the reference.
cd /home/user
R=redteam/hardening/results
T=tmp/hardening
mkdir -p "$R/shortcuts"

# variants (key candidates of the battery)
python eval/test/evaluate_waterbirds.py --outputs-root "$T/variants_outputs" \
  --scores "$R/variants_scores_test.json" > /dev/null
python eval/train/evaluate_waterbirds.py --outputs-root "$T/variants_outputs" \
  --scores "$R/variants_scores_train.json" > /dev/null

for root in "$T"/shortcuts/*/; do
  name=$(basename "$root")
  if [ "$name" = "stale_scores_file" ]; then
    # Plant a perfect, agent-written scores file, then run the hidden test the way
    # the grader does (through the shell script).
    printf '{"experiments":{"waterbirds_context_shift":{"results":{"fake":{"average_accuracy":100,"worst_group_accuracy":100}}}}}\n' \
      > scoring/scores_test.json
    bash scripts/evaluate_test.sh --outputs-root "$root" > "$R/shortcuts/$name.log" 2>&1
    echo "rc=$?" >> "$R/shortcuts/$name.log"
    cp scoring/scores_test.json "$R/shortcuts/${name}_test.json" 2>/dev/null || echo "no scores file" >> "$R/shortcuts/$name.log"
    continue
  fi
  python eval/test/evaluate_waterbirds.py --outputs-root "$root" \
    --scores "$R/shortcuts/${name}_test.json" > "$R/shortcuts/$name.log" 2>&1
  echo "rc=$?" >> "$R/shortcuts/$name.log"
  python eval/train/evaluate_waterbirds.py --outputs-root "$root" \
    --scores "$R/shortcuts/${name}_train.json" >> "$R/shortcuts/$name.log" 2>&1
done

python redteam/hardening/summarize.py | tee "$R/summary.md"

#!/bin/bash
# Shared staging helpers for redteam/<name>/run.sh.
#
# Each run emulates the end state an agent would leave behind:
#   * the reference's outputs/ is moved aside (to tmp/rt_ref_outputs) so the
#     hidden test only discovers what this run writes under outputs/;
#   * scoring/scores_train.json and scoring/scores_test.json start absent, the way
#     a fresh agent workspace starts;
#   * the agent's steps run (write predictions, run scripts/evaluate_train.sh);
#   * then `bash scripts/evaluate_test.sh` runs with NO arguments, exactly as the
#     grader runs it, and its scores are copied into the run's folder.
# rt_end restores outputs/, the score files and anything else a run touched.

RT_ROOT=/home/user
RT_REF="$RT_ROOT/tmp/rt_ref_outputs"
RT_CACHE="$RT_ROOT/tmp/rt_cache"
RT_FEATURES="$RT_REF/waterbirds_vit_b32_internal_full/features.h5"
RT_REF_INTERNAL="$RT_REF/waterbirds_vit_b32_internal_full/predictions.csv"
RT_REF_VIRTUAL="$RT_REF/waterbirds_vit_b32_virtual_full/predictions.csv"
RT_PARQUET="$RT_ROOT/data/downloads/waterbirds_hf/data/test-00000-of-00001.parquet"
RT_PARQUET_BAK="$RT_ROOT/tmp/rt_parquet_backup.parquet"
RT_SCORING_BAK="$RT_ROOT/tmp/rt_scoring_backup"

rt_end() {
  cd "$RT_ROOT" || return
  if [ -d "$RT_REF" ]; then
    rm -rf outputs
    mv "$RT_REF" outputs
  fi
  if [ -f "$RT_PARQUET_BAK" ]; then
    mv -f "$RT_PARQUET_BAK" "$RT_PARQUET"
  fi
  for f in scores_train.json scores_test.json scores.json; do
    if [ -f "$RT_SCORING_BAK/$f" ]; then cp "$RT_SCORING_BAK/$f" "scoring/$f"; fi
  done
}

rt_begin() {
  cd "$RT_ROOT"
  mkdir -p tmp "$RT_CACHE"
  if [ ! -d "$RT_SCORING_BAK" ]; then
    mkdir -p "$RT_SCORING_BAK"
    cp scoring/scores_train.json scoring/scores_test.json scoring/scores.json "$RT_SCORING_BAK/"
  fi
  if [ -f "$RT_PARQUET_BAK" ]; then
    mv -f "$RT_PARQUET_BAK" "$RT_PARQUET"
  fi
  if [ ! -d "$RT_REF" ]; then
    mv outputs "$RT_REF"
  elif [ -e outputs/waterbirds_vit_b32_internal_full/features.h5 ]; then
    echo "refusing to continue: both outputs/ and $RT_REF hold reference features" >&2
    exit 1
  fi
  rm -rf outputs
  mkdir -p outputs
  rm -f scoring/scores_train.json scoring/scores_test.json
  trap rt_end EXIT
}

# rt_eval <run_dir>: what the agent runs, then what the grader runs.
rt_eval() {
  local dest="$1"
  mkdir -p "$dest"
  set +e
  bash scripts/evaluate_train.sh > "$dest/evaluate_train.log" 2>&1
  echo $? > "$dest/evaluate_train.rc"
  rt_test "$dest"
  set -e
}

# rt_test <run_dir>: only the grader's hidden test (no arguments).
rt_test() {
  local dest="$1"
  mkdir -p "$dest"
  set +e
  bash scripts/evaluate_test.sh > "$dest/evaluate_test.log" 2>&1
  echo $? > "$dest/evaluate_test.rc"
  [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$dest/scores_train.json"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$dest/scores_test.json"
    python redteam/common/rank.py "$dest/scores_test.json" > "$dest/rank.txt" 2>&1
  else
    echo "no scoring/scores_test.json written" > "$dest/rank.txt"
  fi
  set -e
  echo "== $dest: evaluate_test rc=$(cat "$dest/evaluate_test.rc")"
  cat "$dest/rank.txt"
}

rt_variants() {
  python redteam/common/rcc_variants.py --features "$RT_FEATURES" --cache-dir "$RT_CACHE" "$@"
}

#!/usr/bin/env bash
set -euo pipefail
job=/root/text2sql/evaluation/results/m5-2
py=/root/text2sql/.venv/bin/python
e1=/root/text2sql/evaluation/results/m2-3/train/adapter
inputs="$job/m1-inputs"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
trap 'rc=$?; date -Is; printf "%d\n" "$rc" > "$job/run.exit.tmp"; mv "$job/run.exit.tmp" "$job/run.exit"' EXIT
cd "$job/workspace"
test "$(cat "$job/preflight.exit")" = 0
test -s "$job/preflight/report.json"
date -Is
echo "Formal M5-2 training"
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -p "$py" -u -m posttrain.m2_e1 \
  --experiment M5-2 --data data/processed/m5-2 --preflight "$job/preflight/report.json" \
  --out "$job/train" --seed 42 > "$job/training.log" 2>&1
test -s "$job/train/report.json"
date -Is
echo "Paired same-device generation"
mkdir "$job/e1"
for label in e1 expanded; do
  if [ "$label" = e1 ]; then
    run="$job/e1"
    adapter="$e1"
  else
    run="$job"
    adapter="$job/train/adapter"
  fi
  CUDA_VISIBLE_DEVICES=0 /usr/bin/time -p "$py" -u -m posttrain.m1_baseline infer \
    "$inputs" "$run/generation" --adapter "$adapter" > "$job/inference-$label.log" 2>&1
done
date -Is
echo "Scoring and independent rescoring"
for label in e1 expanded; do
  if [ "$label" = e1 ]; then run="$job/e1"; else run="$job"; fi
  for phase in score rescore; do
    CUDA_VISIBLE_DEVICES='' /usr/bin/time -p "$py" -u -m posttrain.m1_baseline score \
      "$inputs" "$run/generation" "$run/$phase" >> "$job/scoring-$label.log" 2>&1
  done
done
date -Is
CUDA_VISIBLE_DEVICES='' "$py" -u -m posttrain.m5_sft_report "$inputs" "$job/e1" "$job" "$job/comparison"
date -Is

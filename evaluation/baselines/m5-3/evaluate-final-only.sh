#!/usr/bin/env bash
set -euo pipefail
job=/root/text2sql/evaluation/results/m5-3
py=/root/text2sql/.venv/bin/python
inputs="$job/m1-inputs"
baseline=/root/text2sql/evaluation/results/m5-2/e1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
cd "$job/workspace"
# Wait until the original runner finishes training and its checkpoint catalog.
while [ ! -s "$job/run.exit" ]; do sleep 15; done
rc=$(cat "$job/run.exit")
test "$rc" = 75
test -s "$job/train/report.json"
test -s "$job/catalog/checkpoints.json"
mv "$job/run.exit" "$job/training-only.exit"
trap 'rc=$?; date -Is; printf "%d\n" "$rc" > "$job/run.exit.tmp"; mv "$job/run.exit.tmp" "$job/run.exit"' EXIT
date -Is
echo "Final-model-only generation; reuse archived E1"
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -p "$py" -u -m posttrain.m1_baseline infer \
  "$inputs" "$job/generation" --adapter "$job/train/adapter" > "$job/inference-final.log" 2>&1
for phase in score rescore; do
  CUDA_VISIBLE_DEVICES='' /usr/bin/time -p "$py" -u -m posttrain.m1_baseline score \
    "$inputs" "$job/generation" "$job/$phase" >> "$job/scoring-final.log" 2>&1
done
CUDA_VISIBLE_DEVICES='' "$py" -u -m posttrain.m5_grpo_report compare-final "$inputs" "$baseline" "$job/train" \
  "$job" "$job/catalog" "$job/comparison"
date -Is

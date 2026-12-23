#!/usr/bin/env bash
set -euo pipefail
job=/root/text2sql/evaluation/results/m5-3
py=/root/text2sql/.venv/bin/python
data=/root/text2sql/data/processed/m2-1
e1=/root/text2sql/evaluation/results/m2-3/train
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
trap 'rc=$?; date -Is; printf "%d\n" "$rc" > "$job/pilot-5090.exit.tmp"; mv "$job/pilot-5090.exit.tmp" "$job/pilot-5090.exit"' EXIT
cd "$job/workspace"
date -Is
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -p "$py" -u -m posttrain.m3_grpo \
  --data "$data" --e1 "$e1" --out "$job/pilot-5090" --plan evaluation/baselines/m5-3/pilot \
  --seed 43 --temperature 1.0 --pause-at-batch 2
test -s "$job/pilot-5090/checkpoint-0002/state.pt"
test ! -e "$job/pilot-5090/report.json"
date -Is
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -p "$py" -u -m posttrain.m3_grpo \
  --data "$data" --e1 "$e1" --out "$job/pilot-5090" --plan evaluation/baselines/m5-3/pilot \
  --seed 43 --temperature 1.0 --resume "$job/pilot-5090/checkpoint-0002"
test -s "$job/pilot-5090/report.json"
CUDA_VISIBLE_DEVICES='' "$py" -u -m posttrain.m5_grpo_report pilot-report "$job/pilot-5090" "$job/pilot-5090-summary.json"
date -Is

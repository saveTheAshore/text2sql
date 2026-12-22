#!/usr/bin/env bash
set -euo pipefail
job="$1"
previous="$2"
root=/root/text2sql
trap 'rc=$?; date -Is; printf "%s\n" "$rc" > "$job/exit_status.tmp"; mv "$job/exit_status.tmp" "$job/exit_status"' EXIT
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
py="$root/.venv/bin/python"
cd "$root/evaluation/results/m2-1/workspace"
while [ ! -s "$previous/exit_status" ]; do
  sleep 6
done
date -Is
CUDA_VISIBLE_DEVICES="" "$py" -u -m posttrain.m3_grpo --data "$root/data/processed/m2-1" \
  --e1 "$root/evaluation/results/m2-3/train" --out "$job/preflight" --seed 42 --preflight-only
cmp "$previous/preflight/members.jsonl" "$job/preflight/members.jsonl"
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version,compute_cap --format=csv
for temperature in 1.0 1.1; do
  date -Is
  CUDA_VISIBLE_DEVICES=0 /usr/bin/time -p "$py" -u -m posttrain.m3_grpo --data "$root/data/processed/m2-1" \
    --e1 "$root/evaluation/results/m2-3/train" --out "$job/t$temperature" --seed 42 --temperature "$temperature" \
    > "$job/temperature-$temperature.log" 2>&1
  cmp "$job/preflight/members.jsonl" "$job/t$temperature/members.jsonl"
  printf 'Temperature %s complete\n' "$temperature"
done
CUDA_VISIBLE_DEVICES="" "$py" -u -m posttrain.m3_grpo_report "$job/t1.0" "$job/t1.1" "$job/comparison"

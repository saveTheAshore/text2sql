#!/usr/bin/env bash
set -euo pipefail
job=/root/text2sql/evaluation/results/m5-2
py=/root/text2sql/.venv/bin/python
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
trap 'rc=$?; date -Is; printf "%d\n" "$rc" > "$job/preflight.exit.tmp"; mv "$job/preflight.exit.tmp" "$job/preflight.exit"' EXIT
cd "$job/workspace"
date -Is
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -p "$py" -u -m posttrain.m2_sft --data data/processed/m5-2 --out "$job/preflight" --seed 42
test -s "$job/preflight/report.json"
date -Is

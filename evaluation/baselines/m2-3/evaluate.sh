#!/usr/bin/env bash
set -euo pipefail
job="$1"
root=/root/text2sql
base="$root/evaluation/results/m1-2-e0"
trap 'rc=$?; date -Is; printf "%s\n" "$rc" > "$job/eval.exit.tmp"; mv "$job/eval.exit.tmp" "$job/eval.exit"' EXIT
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
cd "$job/eval-workspace"
inputs=evaluation/results/m1-1-bf16-inputs
py="$root/.venv/bin/python"
while [ ! -s "$job/train.exit" ]; do
  if ! kill -0 "$(cat "$job/train.pid")" 2>/dev/null && [ ! -s "$job/train.exit" ]; then
    printf '%s\n' "Training process disappeared"
    exit 1
  fi
  sleep 10
done
test "$(cat "$job/train.exit")" = 0
date -Is
"$py" - "$job/train" "$root/data/processed/m2-1" <<'PY'
from collections import Counter
import math
from pathlib import Path
import sys

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import read_json, read_rows

train, data = map(Path, sys.argv[1:])
report = read_json(train / "report.json")
order_path, steps_path = train / "order.jsonl", train / "steps.jsonl"
order, steps = read_rows(order_path), read_rows(steps_path)
assert sha256_file(order_path) == report["order_sha256"]
assert sha256_file(steps_path) == report["steps_sha256"]
assert sha256_file(train / "adapter/adapter_model.safetensors") == report["adapter_sha256"]
assert sha256_file(train / "adapter/adapter_config.json") == report["adapter_config_sha256"]
assert sha256_file(data / "sft.jsonl") == report["sft_sha256"]
assert report["experiment"] == "E1" and report["epochs"] == 1
ids = Counter(sample for group in order for sample in group["sample_ids"])
assert ids == Counter(row["sample_id"] for row in read_rows(data / "sft.jsonl"))
assert len(steps) == len(order) == report["steps"] == 1644
assert len(ids) == report["samples"] == 6573
assert all(row["step"] == group["step"] == step for step, (row, group)
           in enumerate(zip(steps, order, strict=True), 1))
assert all(math.isfinite(row["loss"]) and math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0 for row in steps)
assert sum(row["targets"] for row in steps) == report["supervised_tokens"]
assert any((train / "swanlab").glob("run-*/*.swanlab"))
print("Verified E1 adapter, 6,573 unique training rows, 1,644 effective updates and SwanLab")
PY
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -p "$py" -u -m posttrain.m1_baseline infer \
  "$inputs" "$job/generation" --model-path "$root/models/Qwen2.5-Coder-7B-Instruct" --adapter "$job/train/adapter" \
  > "$job/inference.log" 2>&1
date -Is
CUDA_VISIBLE_DEVICES="" /usr/bin/time -p "$py" -u -m posttrain.m1_baseline score \
  "$inputs" "$job/generation" "$job/score" > "$job/scoring.log" 2>&1
CUDA_VISIBLE_DEVICES="" /usr/bin/time -p "$py" -u -m posttrain.m1_baseline score \
  "$inputs" "$job/generation" "$job/rescore" >> "$job/scoring.log" 2>&1
CUDA_VISIBLE_DEVICES="" "$py" -u -m posttrain.m2_e1_report "$inputs" "$base" "$job" "$job/comparison"

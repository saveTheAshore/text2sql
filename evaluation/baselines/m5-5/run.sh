#!/usr/bin/env bash
set -euo pipefail
job=$(cd "$(dirname "$0")" && pwd)
root=${TEXT2SQL_ROOT:-/root/text2sql}
py="$root/.venv/bin/python"
data="$root/data/processed/m2-1"
e1="$root/evaluation/results/m2-3/train"
inputs="$root/evaluation/results/m5-3/m1-inputs"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
cd "$job/workspace"
exec 9>"$job/run.lock"
flock -n 9

status() {
  printf '%s\n' "$*" > "$job/status.tmp"
  mv "$job/status.tmp" "$job/status"
  date -Is
  cat "$job/status"
}
trap 'rc=$?; if (( rc != 0 )); then status "failed $rc"; fi' EXIT
test "$(cat "$job/pilot.exit")" = 0
"$py" - <<'PY'
import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit("Expected a CUDA GPU with native BF16")
PY

plan=evaluation/baselines/m5-5/plan
for arm in tiered adaptive; do
  dest="$job/$arm"
  if [[ -e "$job/pause.request" ]]; then
    status "paused before $arm"
    exit 0
  fi
  if [[ -s "$dest/train/report.json" ]]; then
    continue
  fi
  mkdir -p "$dest"
  resume=()
  if [[ -d "$dest/train" ]]; then
    shopt -s nullglob
    checkpoints=("$dest"/train/checkpoint-????)
    if (( ${#checkpoints[@]} == 0 )); then
      mv "$dest/train" "$dest/train-incomplete-$(date +%Y%m%dT%H%M%S)"
    else
      resume=(--resume "${checkpoints[-1]}")
      if [[ ${M5_ALLOW_MIGRATION:-0} == 1 ]]; then resume+=(--allow-device-migration); fi
    fi
    shopt -u nullglob
  fi
  status "training $arm"
  /usr/bin/time -p "$py" -u -m posttrain.m3_grpo --data "$data" --e1 "$e1" \
    --out "$dest/train" --plan "$plan" --seed 43 --temperature 1.0 --ablation "$arm" \
    --pause-request "$job/pause.request" "${resume[@]}" >> "$dest/train.log" 2>&1
  if [[ ! -s "$dest/train/report.json" ]]; then
    if [[ -e "$job/pause.request" ]]; then
      status "paused $arm"
      exit 0
    fi
    status "missing report $arm"
    exit 1
  fi
done

if [[ ${M5_TRAIN_ONLY:-0} == 1 ]]; then
  status "missing arms trained"
  exit 0
fi

if [[ -e "$job/pause.request" ]]; then
  status "paused before evaluation"
  exit 0
fi
if [[ ! -s "$job/selection.json" ]]; then
  "$py" -m posttrain.grpo_ablation_report select "$job" "$job/selection.json"
fi
device=$("$py" - <<'PY'
import json
from importlib.metadata import version

import torch

properties = torch.cuda.get_device_properties(0)
print(json.dumps([properties.name, properties.total_memory, torch.version.cuda,
                  *(version(name) for name in ("torch", "transformers", "accelerate", "peft"))]))
PY
)
if [[ -s "$job/evaluation-device" && "$device" != "$(cat "$job/evaluation-device")" ]]; then
  stamp=$(date +%Y%m%dT%H%M%S)
  for arm in standard tiered adaptive combined; do
    if [[ -d "$job/$arm/eval" ]]; then
      mv "$job/$arm/eval" "$job/$arm/eval-$stamp"
    fi
  done
  if [[ -d "$job/comparison" ]]; then mv "$job/comparison" "$job/comparison-$stamp"; fi
fi
printf '%s\n' "$device" > "$job/evaluation-device"
"$py" - "$job/selection.json" <<'PY' > "$job/evaluation-queue.tsv"
import json
import sys

with open(sys.argv[1]) as stream:
    selected = json.load(stream)["selected"]
for arm, points in selected.items():
    for checkpoint in sorted({point["checkpoint"] for point in points.values()}):
        print(arm, checkpoint, sep="\t")
PY
while IFS=$'\t' read -r arm checkpoint; do
  if [[ -e "$job/pause.request" ]]; then
    status "paused evaluation"
    exit 0
  fi
  status "evaluating $arm $checkpoint"
  case "$arm" in
    standard) train="$job/../m5-3/train" ;;
    combined) train="$job/../m3-4/train" ;;
    *) train="$job/$arm/train" ;;
  esac
  dest="$job/$arm/eval/$checkpoint"
  mkdir -p "$dest"
  if [[ ! -s "$dest/generation/run.json" ]]; then
    if [[ -d "$dest/generation" ]]; then mv "$dest/generation" "$dest/generation-partial-$(date +%s)"; fi
    /usr/bin/time -p "$py" -u -m posttrain.m1_baseline infer "$inputs" "$dest/generation" \
      --adapter "$train/$checkpoint/adapter" >> "$dest/generation.log" 2>&1
  fi
  for pass in score rescore; do
    if [[ -s "$dest/$pass/report.json" ]]; then continue; fi
    if [[ -d "$dest/$pass" ]]; then mv "$dest/$pass" "$dest/$pass-partial-$(date +%s)"; fi
    CUDA_VISIBLE_DEVICES='' /usr/bin/time -p "$py" -u -m posttrain.m1_baseline score \
      "$inputs" "$dest/generation" "$dest/$pass" >> "$dest/scoring.log" 2>&1
  done
done < "$job/evaluation-queue.tsv"
if [[ ! -s "$job/comparison/summary.json" ]]; then
  if [[ -d "$job/comparison" ]]; then mv "$job/comparison" "$job/comparison-partial-$(date +%s)"; fi
  CUDA_VISIBLE_DEVICES='' "$py" -m posttrain.grpo_ablation_report report "$job" "$inputs" "$job/comparison"
fi
status "complete"

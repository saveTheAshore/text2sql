#!/usr/bin/env bash
set -euo pipefail
job=/root/text2sql/evaluation/results/m5-3
py=/root/text2sql/.venv/bin/python
data=/root/text2sql/data/processed/m2-1
e1=/root/text2sql/evaluation/results/m2-3/train
inputs="$job/m1-inputs"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
cd "$job/workspace"
test "$(cat "$job/pilot-5090.exit")" = 0
if [ -f "$job/run.exit" ]; then
  if [ ! -e "$job/pause.run.exit" ] && [ "$(cat "$job/run.exit")" = 143 ]; then
    mv "$job/run.exit" "$job/pause.run.exit"
  else
    mv "$job/run.exit" "$job/previous-run-$(date +%Y%m%dT%H%M%S).exit"
  fi
fi
trap 'rc=$?; date -Is; printf "%d\n" "$rc" > "$job/run.exit.tmp"; mv "$job/run.exit.tmp" "$job/run.exit"' EXIT
checkpoint_name="${1:-}"
if [ -z "$checkpoint_name" ]; then
  if [ -s "$job/train/device-migration.json" ]; then
    checkpoint_name=$(find "$job/train" -maxdepth 1 -type d -name 'checkpoint-[0-9][0-9][0-9][0-9]' -printf '%f\n' | sort | tail -1)
  else
    checkpoint_name=checkpoint-0080
  fi
fi
case "$checkpoint_name" in checkpoint-[0-9][0-9][0-9][0-9]) ;; *) exit 2 ;; esac
test -s "$job/train/$checkpoint_name/state.pt"
test -s "$job/pause.json"
date -Is
echo "Resume M5-3 standard GRPO on RTX 5090 from $checkpoint_name"
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -p "$py" -u -m posttrain.m3_grpo \
  --data "$data" --e1 "$e1" --out "$job/train" --plan evaluation/baselines/m5-3 \
  --seed 43 --temperature 1.0 --resume "$job/train/$checkpoint_name" --allow-device-migration >> "$job/training.log" 2>&1
test -s "$job/train/report.json"
CUDA_VISIBLE_DEVICES='' "$py" -u -m posttrain.m5_grpo_report catalog "$job/train" "$job/catalog"
date -Is
echo "Paired generation and scoring"
mkdir "$job/e1" "$job/evaluations"
evaluate() {
  local candidate="$1" adapter="$2" label="$3"
  CUDA_VISIBLE_DEVICES=0 /usr/bin/time -p "$py" -u -m posttrain.m1_baseline infer \
    "$inputs" "$candidate/generation" --adapter "$adapter" > "$job/inference-$label.log" 2>&1
  for phase in score rescore; do
    CUDA_VISIBLE_DEVICES='' /usr/bin/time -p "$py" -u -m posttrain.m1_baseline score \
      "$inputs" "$candidate/generation" "$candidate/$phase" >> "$job/scoring-$label.log" 2>&1
  done
}
evaluate "$job/e1" "$e1/adapter" e1
for batch in 64 128 192 256 320 377; do
  label=$(printf "checkpoint-%04d" "$batch")
  mkdir "$job/evaluations/$label"
  date -Is
  echo "Evaluating $label"
  evaluate "$job/evaluations/$label" "$job/train/$label/adapter" "$label"
done
CUDA_VISIBLE_DEVICES='' "$py" -u -m posttrain.m5_grpo_report compare "$inputs" "$job/e1" "$job/train" \
  "$job/evaluations" "$job/catalog" "$job/comparison"
date -Is

#!/usr/bin/env bash
set -euo pipefail
job=/root/text2sql/evaluation/results/m5-5
py=/root/text2sql/.venv/bin/python
inputs=/root/text2sql/evaluation/results/m5-3/m1-inputs
cd "$job/workspace"
exec 9>"$job/run.lock"
flock -n 9
status() {
  printf '%s\n' "$*" > "$job/eval-status.tmp"
  mv "$job/eval-status.tmp" "$job/status"
}
trap 'rc=$?; if ((rc)); then status "evaluation failed ($rc)"; fi' EXIT
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
for entry in tiered:checkpoint-0064 adaptive:checkpoint-0028; do
  if [[ -e "$job/pause.request" ]]; then status "paused evaluation"; exit 0; fi
  arm=${entry%:*}
  ck=${entry#*:}
  dest="$job/$arm/eval/$ck"
  mkdir -p "$dest"
  status "evaluating $arm $ck"
  if [[ ! -s "$dest/generation/run.json" ]]; then
    if [[ -e "$dest/generation" ]]; then mv "$dest/generation" "$dest/generation-partial-$(date +%s)"; fi
    /usr/bin/time -p "$py" -u -m posttrain.m1_baseline infer "$inputs" "$dest/generation" --adapter "$job/$arm/train/$ck/adapter" >> "$dest/generation.log" 2>&1
  fi
  for pass in score rescore; do
    if [[ -s "$dest/$pass/report.json" ]]; then continue; fi
    if [[ -e "$dest/$pass" ]]; then mv "$dest/$pass" "$dest/$pass-partial-$(date +%s)"; fi
    CUDA_VISIBLE_DEVICES='' /usr/bin/time -p "$py" -u -m posttrain.m1_baseline score "$inputs" "$dest/generation" "$dest/$pass" >> "$dest/scoring.log" 2>&1
  done
done
status "new final checkpoints evaluated"

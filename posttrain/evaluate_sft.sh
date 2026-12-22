#!/usr/bin/env bash
# Wait for the optional training process before using the same card.
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
if [[ $# == 1 ]]; then
    while kill -0 "$1" 2>/dev/null; do sleep 15; done
fi
for seed in 42 43; do
    test -s "training/runs/sft-$seed/report.json" || { echo "Missing training report $seed"; exit 1; }
done
for group in base sft-42 sft-43; do
    echo "Generating $group at $(date -Is)"
    .venv/bin/python -u -m posttrain.sft_generate "$group"
done

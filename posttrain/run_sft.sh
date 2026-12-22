#!/usr/bin/env bash
# Run from the project root, after the successful smoke run. Never resume a smoke adapter.
set -euo pipefail
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
runs=training/runs
.venv/bin/python - <<'PY'
from pathlib import Path
import json
from data.convert_datasets import sha256_file
from posttrain.sft_data import DATA
r = json.loads(Path("training/runs/sft-smoke/report.json").read_text())
if not (r["smoke"] and r["samples"] == 16 and r["max_length"] == 3055 and r["reload_match"]
        and r["after"]["loss"] < r["before"]["loss"] and r["sft_sha256"] == sha256_file(DATA)
        and r["script_sha256"] == sha256_file(Path("posttrain/train_sft.py"))):
    raise ValueError("Run the current smoke test successfully first")
PY
for seed in 42 43; do
    run="$runs/sft-$seed"
    test ! -e "$run" && test ! -e "$run.log" || exit 1
    echo "Starting $run at $(date -Is)"
    .venv/bin/python -u -m posttrain.train_sft --seed "$seed" --out "$run" >"$run.log" 2>&1
    test -s "$run/report.json"
    echo "Completed $run at $(date -Is)"
done

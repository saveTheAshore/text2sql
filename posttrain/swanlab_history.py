"""Replay verified training history in SwanLab with no cloud connection."""

import argparse
import json
from pathlib import Path

from data.convert_datasets import ROOT, sha256_file

ARCHIVE = ROOT / "evaluation/baselines/pt2-3"
DEFAULT_LOG = ROOT / "training/runs/swanlab-pt2-3"


def metrics(row, lr):
    return {"train/loss": row["loss"], "train/grad_norm": row["grad_norm"],
            "train/learning_rate": lr, "tokens/supervised": row["targets"],
            "tokens/batch_including_padding": row["padded"],
            "time/step_seconds": row["seconds"], "time/elapsed_seconds": row["elapsed"],
            "memory/peak_allocated_gib": row["peak_bytes"] / 2**30}


def import_run(group, out, comparison, *, mode="local"):
    import swanlab
    from posttrain.sft_report import validate_training

    folder = ARCHIVE / group / "training"
    for name in ("steps.jsonl", "report.json"):
        if sha256_file(folder / name) != comparison["artifacts_sha256"][f"{group}/training/{name}"]:
            raise ValueError(f"Changed archive: {group}/{name}")
    report = validate_training(folder, int(group[-2:]))
    steps = list(map(json.loads, (folder / "steps.jsonl").read_text().splitlines()))
    if report["script_sha256"] != sha256_file(ARCHIVE / "train_sft.py.txt"):
        raise ValueError("Unexpected trainer version")
    result = comparison[group]
    final = {"dev/ex_pct": result["raw"]["ex"] * 100,
             "dev/ex_without_fence_pct": result["without_fence"]["ex"] * 100,
             "dev/executable_pct": result["raw"]["valid_sql_rate"] * 100,
             "dev/gain_pp": result["paired"]["delta_pp"],
             "dev/base_ex_pct": comparison["base"]["raw"]["ex"] * 100,
             "dev/both_correct_pct": 100 * result["pairs"]["both"] / result["pairs"]["pairs"],
             "final/train_seconds": report["train_seconds"], "final/mean_loss": report["mean_loss"],
             "final/peak_reserved_gib": report["peak_reserved"] / 2**30}
    config = {k: v for k, v in report.items() if k not in ("probe_generated", "probe")}
    settings = swanlab.Settings(interactive=False, probe=dict(
        monitor=False, hardware=False, git=False, runtime=False, requirements=False))
    run = swanlab.init(project="text2sql", name=group, job_type="SFT", mode=mode,
                       log_dir=str(out), config={**config, "historical_import": True}, settings=settings,
                       description="A5000 QLoRA · historical steps, dev measured only after training")
    try:
        for row in steps:
            values = metrics(row, report["lr"])
            if row["step"] == report["steps"]:
                values.update(final)
            run.log(values, step=row["step"])
    except BaseException:
        run.finish(state="crashed")
        raise
    run.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--mode", choices=("offline", "local"), default="local")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    comparison = json.loads((ARCHIVE / "comparison.json").read_text())
    for group in ("sft-42", "sft-43"):
        import_run(group, args.out, comparison, mode=args.mode)


if __name__ == "__main__":
    main()

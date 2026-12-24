"""Rebuild the published M5 comparison from the frozen CPU archives."""

import argparse
from collections import Counter
from pathlib import Path

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import read_json, read_rows, save_json
from posttrain.m2_e1_report import compare_predictions, load_run
from posttrain.m3_e2_report import verify_score_replay
from posttrain.m5_grpo_report import compare_final, verify_train


ARCHIVE = Path("evaluation/baselines")


def rebuild(inputs, out):
    full, ablation = ARCHIVE / "m5-3", ARCHIVE / "m5-5"
    e1 = ARCHIVE / "m5-2/e1"
    freeze = sha256_file(inputs / "freeze.json")
    _, e1_scores = load_run(e1, freeze)
    run, expanded_scores = load_run(e1.parent, freeze)
    expanded_report = read_json(e1.parent / "train/report.json")
    if run["adapter_sha256"] != expanded_report["adapter_sha256"]:
        raise ValueError("Expanded SFT adapter differs from the training report")
    target = out / "sft"
    target.mkdir(parents=True)
    paired = compare_predictions(inputs, e1, e1.parent, e1_scores, expanded_scores,
                                 target, ("e1", "expanded"))
    if paired != read_json(e1.parent / "comparison/comparison.json")["splits"]:
        raise ValueError("Published SFT pairing differs")
    compare_final(inputs, e1, full / "train", full, full / "catalog", out / "full")

    plan, report, metrics, _, steps, groups = verify_train(full / "train", full)
    catalog = read_json(full / "catalog/checkpoints.json")
    if catalog["train_report_sha256"] != sha256_file(full / "train/report.json"):
        raise ValueError("Checkpoint catalog links to a different run")
    if len(catalog["checkpoints"]) != len(plan["checkpoints"]):
        raise ValueError("Incomplete checkpoint catalog")
    stages = []
    for spec, checkpoint in zip(plan["checkpoints"], catalog["checkpoints"], strict=True):
        n, batch = spec["questions"], spec["batch"]
        stage = {
            "questions": n, "batch": batch,
            "effective_updates": steps[batch - 1]["effective_updates"],
            "generated_tokens": sum(row["generated_tokens"] for row in steps[:batch]),
            "groups": dict(Counter(row["skip"] or "active" for row in groups[:n])),
        }
        if any(stage[key] != checkpoint[key] for key in stage):
            raise ValueError(f"Incorrect checkpoint accounting at batch {batch}")
        stage["checkpoint"] = checkpoint["checkpoint"]
        stage["training_loop_seconds"] = checkpoint["training_loop_seconds"]
        stages.append(stage)
    stages[-1]["training_loop_seconds"] = report["train_seconds"]
    save_json(out / "training-scale.json", {
        "stages": stages, "device_segments": metrics["training_device_segments"],
        "scored_checkpoints": [stages[-1]["checkpoint"]],
    })

    frozen = read_json(ablation / "final-comparison.json")
    freeze = sha256_file(inputs / "freeze.json")
    if freeze != frozen["freeze_sha256"]:
        raise ValueError("Incorrect evaluation freeze")
    members_sha = sha256_file(ablation / "plan/members.jsonl")
    paths = {
        "standard": (ARCHIVE / "m4/e2", ARCHIVE / "m4/e2/train"),
        "tiered": (ablation / "tiered/eval/checkpoint-0064", ablation / "tiered/train"),
        "adaptive": (ablation / "adaptive/eval/checkpoint-0028", ablation / "adaptive/train"),
        "combined": (ARCHIVE / "m4/e3", ARCHIVE / "m4/e3/train"),
    }
    result = {}
    baseline, baseline_train = paths["standard"]
    e1_start = read_json(baseline_train / "report.json")["e1_adapter_sha256"]
    _, baseline_scores = load_run(baseline, freeze)
    for arm, (evaluation, train) in paths.items():
        generation, scores = load_run(evaluation, freeze)
        training = read_json(train / "report.json")
        if (training["members_sha256"] != members_sha or training["questions"] != 256
                or training["e1_adapter_sha256"] != e1_start
                or any(generation[key] != training[key] for key in ("adapter_sha256", "adapter_config_sha256"))):
            raise ValueError(f"Invalid training or adapter identity for {arm}")
        replay = verify_score_replay(evaluation)
        original = frozen["runs"][arm]
        if original["scores"] != scores:
            raise ValueError(f"Published ablation scores differ for {arm}")
        record = {
            "evaluation_device": generation["device"], "training_device": training["device"],
            "training": {key: training[key] for key in (
                "effective_updates", "generated_tokens", "groups", "train_seconds")},
            "score": scores, "score_replay": replay,
        }
        if arm in ("tiered", "adaptive"):
            path = train / "steps.jsonl"
            steps = read_rows(path)
            if (sha256_file(path) != training["steps_sha256"]
                    or sum(row["generated_tokens"] for row in steps) != training["generated_tokens"]
                    or steps[-1]["effective_updates"] != training["effective_updates"]):
                raise ValueError(f"Step accounting differs for {arm}")
            record["training"]["refill_tokens"] = sum(row.get("refill_tokens", 0) for row in steps)
            record["training"]["refill_questions"] = sum(
                round_["questions"] for step in steps for round_ in step.get("sampling_rounds", [])[1:])
        target = out / "ablation" / arm
        target.mkdir(parents=True)
        paired = compare_predictions(inputs, baseline, evaluation, baseline_scores, scores,
                                     target, ("baseline", arm))
        if arm != "standard":
            published = original["paired_against_historical_e2"]
            if any(paired[split]["paired"] != published[split]["paired"] for split in paired):
                raise ValueError(f"Published paired results differ for {arm}")
        record["paired"] = paired
        result[arm] = record
    save_json(out / "ablation.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rebuild(args.inputs, args.out)

"""Compare E1 and E2 on the same CUDA card and verify archived score replay."""

import argparse
from collections import Counter
from math import isfinite
from pathlib import Path

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import SPLITS, read_json, read_rows, save_json
from posttrain.m2_e1_report import compare_predictions, load_run
from posttrain.m3_grpo_report import checked_metrics


def verify_score_replay(run):
    primary = read_json(run / "score/report.json")
    replay = read_json(run / "rescore/report.json")
    differences = {}
    for split in SPLITS:
        file = f"{split}_predictions.jsonl"
        left, right = (run / phase / file for phase in ("score", "rescore"))
        for path, report in ((left, primary), (right, replay)):
            if sha256_file(path) != report["splits"][split]["predictions_sha256"]:
                raise ValueError(f"Unexpected {split} predictions in {path.parent}")
        changed = []
        identity = ("sample_id", "prompt_sha256", "sql", "finish_reason")
        for a, b in zip(read_rows(left), read_rows(right), strict=True):
            if a == b:
                continue
            if ("timeout" not in (a["status"], b["status"])
                    or any(a[key] != b[key] for key in identity)):
                raise ValueError(f"Non-timeout CPU replay difference for {split} in {run}")
            changed.append({"sample_id": a["sample_id"], "score_status": a["status"],
                            "rescore_status": b["status"]})
        differences[split] = {"changed": changed, "rescore_correct": replay["splits"][split]["correct"],
                              "rescore_executable": replay["splits"][split]["executable"]}
        if split == "bird":
            differences[split]["rescore_bird_correct"] = replay["splits"][split]["bird_correct"]
    return differences


def verify_training(train, report):
    plan = report["plan"]
    groups, steps = (read_rows(train / name) for name in ("groups.jsonl", "steps.jsonl"))
    sampled = {group["sample_id"] for group in groups}
    if (len(groups) != plan["questions"] or len(sampled) != len(groups)
            or sampled.intersection(plan["excluded_reference_ids"])
            or len(steps) != plan["batches"]
            or report["generated_tokens"] > plan["max_generated_tokens"]
            or report["train_seconds"] > plan["training_loop_limit_seconds"]):
        raise ValueError("E2 schedule or budget differs from its freeze")
    backends = Counter(step.get("rollout_backend", "transformers") for step in steps)
    if backends != report["rollout_batches_by_backend"]:
        raise ValueError("Recorded rollout backend counts differ")
    last_digest = None
    previous_step = None
    for step in steps:
        if step.get("rollout_backend") != "vllm" or not step["generated_candidates"]:
            previous_step = step
            continue
        digest = step["rollout_adapter_sha256"]
        if not digest or (last_digest and previous_step
                          and previous_step["updated"] == (last_digest == digest)):
            raise ValueError("Rollout adapter revision does not follow the optimizer")
        last_digest = digest
        previous_step = step
    behavior_tokens = 0
    for group in groups:
        if steps[group["batch"] - 1].get("rollout_backend") != "vllm":
            continue
        for candidate in group["candidates"]:
            values = candidate["sampling_logprobs"]
            if len(values) != len(candidate["tokens"]) or any(not isfinite(x) or x > 0 for x in values):
                raise ValueError("Invalid behavior log probabilities")
            behavior_tokens += len(values)
    return {"backends": dict(backends), "behavior_tokens_verified": behavior_tokens}


def compare(folder, e1_training, e1, e2, out):
    freeze = sha256_file(folder / "freeze.json")
    baseline, score1 = load_run(e1, freeze)
    candidate, score2 = load_run(e2, freeze)
    matched_settings = ("backend", "dtype", "device", "cuda", "packages", "adapter_application", "peft")
    if any(baseline[key] != candidate[key] for key in matched_settings):
        raise ValueError("Matched E1 and E2 evaluation settings differ")
    e1_report = read_json(e1_training / "report.json")
    train = e2 / "train"
    e2_report, metrics, _ = checked_metrics(train, read_rows(train / "members.jsonl"))
    if e2_report["experiment"] != "E2" or e2_report["e1_adapter_sha256"] != e1_report["adapter_sha256"]:
        raise ValueError("Unexpected E2 starting point")
    rollout_verification = verify_training(train, e2_report)
    for evaluation, training in ((baseline, e1_report), (candidate, e2_report)):
        if any(evaluation[key] != training[key] for key in ("adapter_sha256", "adapter_config_sha256")):
            raise ValueError("Evaluation adapter differs from training report")
    replay = {label: verify_score_replay(run) for label, run in (("e1", e1), ("e2", e2))}
    out.mkdir(parents=True, exist_ok=False)
    result = {
        "freeze_sha256": freeze, "e1_run_sha256": sha256_file(e1 / "generation/run.json"),
        "e2_run_sha256": sha256_file(e2 / "generation/run.json"),
        "e2_train_sha256": sha256_file(train / "report.json"), "training": metrics,
        "rollout_verification": rollout_verification,
        "splits": compare_predictions(folder, e1, e2, score1, score2, out, ("e1", "e2")),
        "score_replay_identical": not any(split["changed"] for model in replay.values() for split in model.values()),
        "score_replay": replay,
    }
    save_json(out / "comparison.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "e1_training", "e1", "e2", "out"):
        parser.add_argument(key, type=Path)
    compare(**vars(parser.parse_args()))

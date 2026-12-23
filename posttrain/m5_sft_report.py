"""Verify and compare the expanded SFT run against the original E1 on the same GPU."""

import argparse
from pathlib import Path

from data.convert_datasets import ROOT, sha256_file
from posttrain.m1_baseline import read_json, read_rows, save_json
from posttrain.m2_e1_report import compare_predictions, load_run
from posttrain.m3_e2_report import verify_score_replay

MANIFEST = ROOT / "evaluation/baselines/m5-2/manifest.json"
E1_REPORT = ROOT / "evaluation/baselines/m2-3/train/report.json"


def verify_training(run):
    train = run / "train"
    report = read_json(train / "report.json")
    manifest = read_json(MANIFEST)
    spec = manifest["outputs"]["sft"]
    if (report["experiment"] != "M5-2" or report["epochs"] != 1
            or report["sft_manifest_sha256"] != sha256_file(MANIFEST)
            or report["sft_sha256"] != spec["sha256"]
            or report["samples"] != spec["rows"]
            or report["input_tokens"] != spec["sequence_tokens"]["total"]
            or report["supervised_tokens"] != spec["sql_target_with_eos_tokens"]["total"]):
        raise ValueError("Expanded SFT run differs from the frozen training set")
    for file, key in (("steps.jsonl", "steps_sha256"), ("order.jsonl", "order_sha256"),
                      ("adapter/adapter_model.safetensors", "adapter_sha256"),
                      ("adapter/adapter_config.json", "adapter_config_sha256")):
        if sha256_file(train / file) != report[key]:
            raise ValueError(f"Expanded SFT training artifact differs: {file}")
    members_path = MANIFEST.with_name("members.jsonl")
    if sha256_file(members_path) != manifest["members_sha256"]:
        raise ValueError("Expanded SFT membership archive differs")
    members = {row["sample_id"] for row in read_rows(members_path)}
    order = read_rows(train / "order.jsonl")
    steps = read_rows(train / "steps.jsonl")
    ids = [sid for group in order for sid in group["sample_ids"]]
    if (len(ids) != len(set(ids)) or set(ids) != members
            or len(order) != len(steps) or len(steps) != report["steps"]
            or sum(step["samples"] for step in steps) != report["samples"]
            or sum(step["targets"] for step in steps) != report["supervised_tokens"]
            or sum(step["input_tokens"] for step in steps) != report["input_tokens"]):
        raise ValueError("Expanded SFT membership, steps or token accounting differs")
    return report


def compare(folder, baseline, candidate, out):
    freeze = sha256_file(folder / "freeze.json")
    run0, score0 = load_run(baseline, freeze)
    run1, score1 = load_run(candidate, freeze)
    settings = ("backend", "dtype", "device", "cuda", "packages", "adapter_application", "peft")
    if any(run0[key] != run1[key] for key in settings):
        raise ValueError("Original and expanded SFT evaluation settings differ")
    e1 = read_json(E1_REPORT)
    expanded = verify_training(candidate)
    for evaluation, training in ((run0, e1), (run1, expanded)):
        if any(evaluation[key] != training[key] for key in ("adapter_sha256", "adapter_config_sha256")):
            raise ValueError("Evaluation used a different adapter from the training report")
    replay = {"expanded": verify_score_replay(candidate)}
    if (baseline / "rescore/report.json").is_file():
        replay["e1"] = verify_score_replay(baseline)
    out.mkdir(parents=True, exist_ok=False)
    result = {
        "freeze_sha256": freeze, "e1_training_sha256": sha256_file(E1_REPORT),
        "expanded_training_sha256": sha256_file(candidate / "train/report.json"),
        "e1_generation_sha256": sha256_file(baseline / "generation/run.json"),
        "expanded_generation_sha256": sha256_file(candidate / "generation/run.json"),
        "splits": compare_predictions(folder, baseline, candidate, score0, score1, out, ("e1", "expanded")),
        "score_replay": replay,
    }
    save_json(out / "comparison.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "baseline", "candidate", "out"):
        parser.add_argument(name, type=Path)
    compare(**vars(parser.parse_args()))

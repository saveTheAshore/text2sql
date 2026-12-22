"""Verify the full E0 and E1 archives and record their paired prediction changes."""

import argparse
from collections import Counter
from pathlib import Path

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import SPLITS, checked_inputs, read_json, read_rows, save_json, save_rows


def load_run(root, freeze_digest):
    run = read_json(root / "generation/run.json")
    score = read_json(root / "score/report.json")
    if run["freeze_sha256"] != freeze_digest or run["smoke"] or score["smoke"]:
        raise ValueError(f"Expected a full run of the frozen protocol: {root}")
    return run, score["splits"]


def predictions(root, split, inputs, score):
    file = root / "score" / f"{split}_predictions.jsonl"
    rows = read_rows(file)
    if (sha256_file(file) != score["predictions_sha256"] or len(rows) != len(inputs)
            or len(rows) != score["total"]):
        raise ValueError(f"Unexpected {split} predictions in {root}")
    for row, prompt in zip(rows, inputs, strict=True):
        if (row["sample_id"], row["prompt_sha256"]) != (prompt["sample_id"], prompt["prompt_sha256"]):
            raise ValueError(f"Incorrect alignment for {row['sample_id']}")
    status = Counter(row["status"] for row in rows)
    if (status != score["status"] or status["correct"] != score["correct"]
            or sum(row["sql_executable"] for row in rows) != score["executable"]):
        raise ValueError(f"Incorrect aggregated metrics for {split} in {root}")
    if split == "bird" and sum(row["bird_reward"] for row in rows) != score["bird_correct"]:
        raise ValueError(f"Incorrect BIRD collection metrics in {root}")
    return rows


def compare(folder, e0, e1, out):
    digest = sha256_file(folder / "freeze.json")
    run0, score0 = load_run(e0, digest)
    run1, score1 = load_run(e1, digest)
    training_path = e1 / "train/report.json"
    training = read_json(training_path)
    if "adapter_sha256" in run0 or any(run0[key] != run1[key] for key in ("backend", "dtype", "device", "cuda", "packages")):
        raise ValueError("E0 and E1 environment or evaluation identity differs")
    if any(run1[key] != training[key] for key in ("adapter_sha256", "adapter_config_sha256")):
        raise ValueError("E1 predictions use a different adapter")

    out.mkdir(parents=True, exist_ok=False)
    result = {
        "freeze_sha256": digest, "e1_training_sha256": sha256_file(training_path),
        "e0_run_sha256": sha256_file(e0 / "generation/run.json"),
        "e1_run_sha256": sha256_file(e1 / "generation/run.json"),
        "splits": {},
    }
    result["splits"] = compare_predictions(folder, e0, e1, score0, score1, out, ("e0", "e1"))
    save_json(out / "comparison.json", result)


def compare_predictions(folder, baseline, candidate, baseline_scores, candidate_scores, out, labels):
    """Pair two already verified runs by frozen prompt and sample ID."""
    baseline_label, candidate_label = labels
    result = {}
    for split in SPLITS:
        inputs = checked_inputs(folder, split, False)
        left = predictions(baseline, split, inputs, baseline_scores[split])
        right = predictions(candidate, split, inputs, candidate_scores[split])
        counts, changes = Counter(), []
        for before, after in zip(left, right, strict=True):
            flags = before["status"] == "correct", after["status"] == "correct"
            category = {
                (False, True): "improved", (True, False): "regressed",
                (False, False): "both_wrong", (True, True): "both_correct",
            }[flags]
            counts[category] += 1
            changes.append({
                "sample_id": before["sample_id"], "db_id": before["db_id"],
                "prompt_sha256": before["prompt_sha256"], "change": category,
                baseline_label: before, candidate_label: after,
            })
        before, after = baseline_scores[split], candidate_scores[split]
        net = after["correct"] - before["correct"]
        if net != counts["improved"] - counts["regressed"] or sum(counts.values()) != len(inputs):
            raise ValueError(f"Incorrect paired counts for {split}")
        split_result = {
            "total": len(inputs), baseline_label: before, candidate_label: after, "paired": dict(counts),
            "delta_correct": net, "delta_ex_pp": 100 * net / len(inputs),
            "delta_executable_pp": 100 * (after["executable"] - before["executable"]) / len(inputs),
            "pairs_sha256": save_rows(out / f"{split}_pairs.jsonl", changes),
        }
        if split == "bird":
            split_result["delta_bird_ex_pp"] = 100 * (after["bird_correct"] - before["bird_correct"]) / len(inputs)
        result[split] = split_result
        print(split, before["correct"], after["correct"], dict(counts), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "e0", "e1", "out"):
        parser.add_argument(name, type=Path)
    compare(**vars(parser.parse_args()))

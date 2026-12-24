"""Rebuild M5-4 paired counts and the deterministic development review sample."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import SPLITS, checked_inputs, read_json, read_rows, save_json, save_rows
from posttrain.m2_e1_report import compare_predictions, load_run


ARCHIVE = Path("evaluation/baselines")
RUNS = {
    "e1_4090": "m5-2/e1",
    "expanded_sft": "m5-2",
    "e1_a5000": "m4/e1-a5000",
    "historical_e2": "m4/e2",
    "full_grpo": "m5-3",
}
PAIRS = (
    ("e1_4090", "expanded_sft"),
    ("e1_a5000", "historical_e2"),
    ("e1_4090", "full_grpo"),
    ("historical_e2", "full_grpo"),
)
WRONG_SIDE = {"improved": 0, "regressed": 1, "both_wrong": 1}
SEED = 43
PER_STRATUM = 2
HISTORICAL_COMPARISON = ("historical_e2", "full_grpo")


def rank(row):
    return sha256(f"{SEED}/{row['sample_id']}".encode()).digest()


def summarize(inputs, out):
    freeze_path = inputs / "freeze.json"
    freeze_digest = sha256_file(freeze_path)
    if freeze_digest != sha256_file(ARCHIVE / "m1-1/freeze.json"):
        raise ValueError("Expected the published M1 freeze")
    freeze = read_json(freeze_path)
    roots = {name: ARCHIVE / path for name, path in RUNS.items()}
    loaded = {name: load_run(path, freeze_digest) for name, path in roots.items()}
    training = {name: read_json(roots[name] / "train/report.json")
                for name in ("expanded_sft", "historical_e2", "full_grpo")}
    identity_keys = ("adapter_sha256", "adapter_config_sha256")
    for name, report in training.items():
        if any(loaded[name][0][key] != report[key] for key in identity_keys):
            raise ValueError(f"Wrong evaluated adapter: {name}")
    start = loaded["e1_4090"][0]
    selection = training["full_grpo"]["plan"]["starting_point"]
    if (any(start[key] != loaded["e1_a5000"][0][key]
            or start[key] != selection[f"selected_{key}"] for key in identity_keys)
            or any(training[name]["e1_adapter_sha256"] != start["adapter_sha256"]
                   for name in ("historical_e2", "full_grpo"))):
        raise ValueError("GRPO starting adapter differs from the selected E1")

    references = {}
    for split in SPLITS:
        path = inputs / f"{split}_references.jsonl"
        if sha256_file(path) != freeze["splits"][split]["references_sha256"]:
            raise ValueError(f"Wrong references: {split}")
        rows = read_rows(path)
        references[split] = {row["sample_id"]: row for row in rows}
        if (len(references[split]) != len(rows)
                or references[split].keys() != {
                    row["sample_id"] for row in checked_inputs(inputs, split, False)
                }):
            raise ValueError(f"Reference membership mismatch: {split}")

    out.mkdir(parents=True, exist_ok=False)
    comparisons, sample = {}, []
    with TemporaryDirectory() as work:
        for baseline, candidate in PAIRS:
            pair = f"{baseline}_to_{candidate}"
            target = Path(work) / pair
            target.mkdir()
            metrics = compare_predictions(
                inputs, roots[baseline], roots[candidate], loaded[baseline][1],
                loaded[candidate][1], target, (baseline, candidate),
            )
            comparisons[pair] = metrics
            for split in SPLITS:
                rows = read_rows(target / f"{split}_pairs.jsonl")
                sample_split(rows, references[split], split, baseline, candidate, metrics[split], sample)
                del metrics[split]["pairs_sha256"]

    save_json(out / "summary.json", {
        "freeze_sha256": freeze_digest,
        "selected_start": "e1_4090",
        "runs": {name: {
            "archive": RUNS[name],
            "device": run["device"],
            "adapter_sha256": run["adapter_sha256"],
            "score_sha256": sha256_file(roots[name] / "score/report.json"),
        } for name, (run, _) in loaded.items()},
        "sample_seed": SEED,
        "sample_cap_per_stratum": PER_STRATUM,
        "comparisons": comparisons,
        "review_manifest_sha256": save_rows(out / "review_sample.jsonl", sample),
    })


def sample_split(rows, refs, split, baseline, candidate, metrics, sample):
    labels = (baseline, candidate)
    eligible = {change: [] for change in WRONG_SIDE}
    status_pairs = Counter()
    for row in rows:
        ref = refs[row["sample_id"]]
        for label in labels:
            prediction = row[label]
            if (prediction["dataset"] != split or prediction["db_id"] != ref["database"]["db_id"]
                    or prediction.get("candidate_index", 0) != 0
                    or prediction.get("difficulty", ref["difficulty"]) != ref["difficulty"]):
                raise ValueError(f"Prediction identity mismatch: {row['sample_id']}/{label}")
        status_pairs[f"{row[baseline]['status']} -> {row[candidate]['status']}"] += 1
        change = row["change"]
        if change in WRONG_SIDE and row[labels[WRONG_SIDE[change]]]["status"] == "different_result":
            eligible[change].append(row)
    metrics["status_pairs"] = dict(status_pairs)
    metrics["review_strata"] = {}
    pair = f"{baseline}_to_{candidate}"
    for change, population in eligible.items():
        chosen = [] if (baseline, candidate) == HISTORICAL_COMPARISON else sorted(population, key=rank)[:PER_STRATUM]
        metrics["review_strata"][change] = {
            "transition_total": metrics["paired"].get(change, 0),
            "different_result": len(population),
            "sampled": len(chosen),
        }
        subject = labels[WRONG_SIDE[change]]
        for row in chosen:
            ref = refs[row["sample_id"]]
            sample.append({
                "split": split, "pair": pair, "change": change,
                "sample_id": row["sample_id"], "db_id": ref["database"]["db_id"],
                "difficulty": ref["difficulty"], "reviewed_run": subject,
                "reference_sql": ref["reference_sql"],
                "baseline": {key: row[baseline].get(key) for key in ("status", "sql", "result_sha256")},
                "candidate": {key: row[candidate].get(key) for key in ("status", "sql", "result_sha256")},
            })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summarize(args.inputs, args.out)

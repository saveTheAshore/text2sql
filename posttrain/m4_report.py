"""Combine the same-device comparisons for the 7B evaluation report."""

import argparse
from pathlib import Path

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import SPLITS, read_json, save_json
from posttrain.m2_e1_report import compare_predictions, load_run


def summarize(folder, e0, e1, e1_a5000, e2, out, e3=None):
    freeze_path = folder / "freeze.json"
    freeze_digest = sha256_file(freeze_path)
    runs = {"e0": e0, "e1_4090": e1, "e1_a5000": e1_a5000, "e2": e2}
    if e3 is not None:
        runs["e3"] = e3
    metadata, scores = {}, {}
    for label, root in runs.items():
        run, scores[label] = load_run(root, freeze_digest)
        for split in SPLITS:
            score = scores[label][split]
            if (score["generation"] != run["splits"][split]
                    or score["ex"] != score["correct"] / score["total"]
                    or score["valid_sql_rate"] != score["executable"] / score["total"]):
                raise ValueError(f"Invalid score or generation metadata for {label}/{split}")
        metadata[label] = {
            "generation": run,
            "generation_sha256": sha256_file(root / "generation/run.json"),
            "score_sha256": sha256_file(root / "score/report.json"),
        }

    training_paths = {"e1": e1 / "train/report.json", "e2": e2 / "train/report.json"}
    if e3 is not None:
        training_paths["e3"] = e3 / "train/report.json"
    training = {label: read_json(path) for label, path in training_paths.items()}
    training1, training2 = training["e1"], training["e2"]
    if "adapter_sha256" in metadata["e0"]["generation"]:
        raise ValueError("Expected an unadapted E0 base model")
    adapter_runs = {"e1_4090": "e1", "e1_a5000": "e1", "e2": "e2"}
    if e3 is not None:
        adapter_runs["e3"] = "e3"
    for label, source in adapter_runs.items():
        run = metadata[label]["generation"]
        if any(run[key] != training[source][key] for key in ("adapter_sha256", "adapter_config_sha256")):
            raise ValueError(f"Evaluation uses a different adapter for {label}")
    if (training2["e1_adapter_sha256"] != training1["adapter_sha256"]
            or training2["rollout_batches_by_backend"] != {"transformers": training2["plan"]["batches"]}):
        raise ValueError("Expected the full Transformers E2 descended from E1")

    adapter_settings = ("adapter_application", "peft")
    pairs = [
        ("e1_minus_e0", "e0", "e1_4090", ()),
        ("e2_minus_e1", "e1_a5000", "e2", adapter_settings),
    ]
    if e3 is not None:
        training3 = training["e3"]
        if (training3["experiment"] != "E3"
                or training3["e1_adapter_sha256"] != training1["adapter_sha256"]
                or training3["e2_plan_sha256"] != training2["plan_sha256"]):
            raise ValueError("Expected the formal E3 descended from E1 with the E2 plan")
        pairs.append(("e3_minus_e2", "e2", "e3", adapter_settings))
    comparisons = {}
    for name, baseline, candidate, adapter_settings in pairs:
        keys = ("backend", "dtype", "device", "cuda", "packages", *adapter_settings)
        before, after = (metadata[label]["generation"] for label in (baseline, candidate))
        if any(before[key] != after[key] for key in keys):
            raise ValueError(f"Mismatched evaluation environment for {name}")
        target = out / name
        target.mkdir(parents=True, exist_ok=False)
        comparisons[name] = {
            "baseline": baseline,
            "candidate": candidate,
            "splits": compare_predictions(folder, runs[baseline], runs[candidate], scores[baseline],
                                          scores[candidate], target, (baseline, candidate)),
        }

    save_json(out / "summary.json", {
        "freeze_sha256": freeze_digest,
        "runs": metadata,
        "training_sha256": {label: sha256_file(path) for label, path in training_paths.items()},
        "comparisons": comparisons,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "e0", "e1", "e1_a5000", "e2", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--e3", type=Path, help="Include the formal E3 run and its comparison with E2")
    summarize(**vars(parser.parse_args()))

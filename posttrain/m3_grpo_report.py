"""Recompute GRPO sample and update statistics and compare two temperatures."""

import argparse
from collections import Counter
from math import ceil, isfinite
from pathlib import Path
from random import Random

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import read_json, read_rows, save_json, save_rows
from posttrain.m3_grpo import group_advantages


def checked_metrics(run, members):
    report = read_json(run / "report.json")
    groups = read_rows(run / "groups.jsonl")
    steps = read_rows(run / "steps.jsonl")
    adapter = run / "adapter/adapter_model.safetensors"
    if ([row["sample_id"] for row in groups] != [row["sample_id"] for row in members]
            or any(sha256_file(run / name) != report[key] for name, key in (
                ("groups.jsonl", "groups_sha256"), ("steps.jsonl", "steps_sha256"),
                ("members.jsonl", "members_sha256"),
            ))
            or (adapter.exists() and sha256_file(adapter) != report["adapter_sha256"])):
        raise ValueError(f"Invalid group, update or adapter archive at {run}")
    sources, status, reasons, selected = Counter(), Counter(), Counter(), []
    positive_slots = generated = generated_tokens = 0
    active_by_batch = Counter()
    eligible_positives = 0
    for group in groups:
        candidates = group["candidates"]
        if group["reference_issue"]:
            if candidates or group["skip"] != "reference_unavailable":
                raise ValueError("Unavailable reference used to generate or update")
        else:
            reason, values = group_advantages(candidates)
            if reason != group["skip"] or values != group["advantages"]:
                raise ValueError("Group advantage does not recompute")
            generated += len(candidates)
            generated_tokens += sum(len(row["tokens"]) for row in candidates)
            for slot, (row, value) in enumerate(zip(candidates, values, strict=True)):
                status[row["status"]] += 1
                if row["reward"] != int(row["status"] == "correct") or (value > 0 and row["reward"] != 1):
                    raise ValueError("Non-binary or inconsistent reward and advantage")
                if row["reward"]:
                    positive_slots += 1
                    selected.append((group, slot, value))
                eligible_positives += value > 0
        group_status = group["skip"] or "active"
        reasons[group_status] += 1
        if group_status == "active":
            sources[group["source"]] += 1
            active_by_batch[group["batch"]] += 1
    for step in steps:
        active = active_by_batch[step["batch"]]
        if step["updated"] != bool(active) or step["groups"].get("active", 0) != active:
            raise ValueError("Optimizer update does not agree with the filtered batch")
        if active and (not isfinite(step["loss"]) or not isfinite(step["grad_norm"]) or step["grad_norm"] <= 0):
            raise ValueError("Invalid effective update")
    if ([step["batch"] for step in steps] != list(range(1, len(steps) + 1))
            or len(steps) != ceil(len(members) / report["questions_per_update"])
            or len(active_by_batch) != report["effective_updates"] or not report["reload_match"]
            or report["parameter_changes"]["changed_tensors"] <= 0 or dict(reasons) != report["groups"]
            or dict(status) != report["candidate_status"] or generated_tokens != report["generated_tokens"]
            or generated != report["generated"]):
        raise ValueError("Run statistics do not match the archived sampling and updates")

    metrics = {
        "groups": dict(reasons), "active_by_source": dict(sources), "candidate_status": dict(status),
        "generated": generated, "generated_tokens": generated_tokens,
        "positive_slots": positive_slots, "positive_advantage_slots": eligible_positives,
        "active_per_10k_tokens": 10000 * reasons["active"] / generated_tokens,
        "positive_advantage_per_10k_tokens": 10000 * eligible_positives / generated_tokens,
        "effective_updates": len(active_by_batch), "seconds_per_effective_update": report["train_seconds"] / len(active_by_batch),
        "generation_tokens_per_second": generated_tokens / report["generation_seconds"],
        "generation_peak_reserved": report["generation_peak_reserved"], "update_peak_reserved": report["update_peak_reserved"],
    }
    return report, metrics, selected


def audit_sample(positives, seed):
    rng = Random(seed)
    # Draw from each source, prioritizing distinct questions and preserving both
    # positive advantages and positives in excluded or uniform groups.
    by_source = {dataset: [] for dataset in ("spider", "bird", "synsql")}
    for item in positives:
        by_source[item[0]["source"]].append(item)
    output = []
    for source, candidates in by_source.items():
        used = set()
        for positive_advantage in (True, False):
            options = [item for item in candidates if (item[2] > 0) == positive_advantage]
            rng.shuffle(options)
            count = 0
            for group, index, value in options:
                if group["sample_id"] in used:
                    continue
                used.add(group["sample_id"])
                output.append({key: group[key] for key in ("sample_id", "source", "database", "question",
                                                            "reference_sql", "skip")} |
                              {"candidate_index": index, "candidate": group["candidates"][index], "advantage": value})
                count += 1
                if count == 2:
                    break
    return output


def compare(t10, t11, out):
    members = read_rows(t10 / "members.jsonl")
    if members != read_rows(t11 / "members.jsonl") or len({row["sample_id"] for row in members}) != len(members):
        raise ValueError("Temperature trials require the same ordered unique members")
    first, low, low_positives = checked_metrics(t10, members)
    second, high, high_positives = checked_metrics(t11, members)
    excluded = {"temperature"}
    if (any(first[key] != second[key] for key in read_json(t10 / "config.json") if key not in excluded)
            or (first["temperature"], second["temperature"]) != (1.0, 1.1)
            or first["parameter_changes"]["initial_sha256"] != second["parameter_changes"]["initial_sha256"]):
        raise ValueError("Temperature trial settings or E1 initialization differ")
    scores = {"1.0": low, "1.1": high}
    qualifying = {key: item for key, item in scores.items() if item["effective_updates"] >= 10}
    if not qualifying:
        raise ValueError("Neither temperature reached ten effective updates")
    selection = max(qualifying, key=lambda key: (qualifying[key]["active_per_10k_tokens"],
                                                  qualifying[key]["effective_updates"], -float(key)))
    out.mkdir(parents=True, exist_ok=False)
    records = [{"temperature": temperature, **item}
               for temperature, positives in ((1.0, low_positives), (1.1, high_positives))
               for item in audit_sample(positives, first["seed"])]
    save_rows(out / "positive_review.jsonl", records)
    save_json(out / "comparison.json", {"trials": scores, "members": len(members), "selected_temperature": float(selection),
                                        "selection": "at least 10 effective updates, then active groups per 10000 generated tokens",
                                        "audit_sample": len(records)})
    print("Selected temperature", selection, scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("t10", "t11", "out"):
        parser.add_argument(name, type=Path)
    compare(**vars(parser.parse_args()))

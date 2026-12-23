"""Bind the confirmed M5-1 GRPO schedule to the M5-2-selected SFT adapter."""

import argparse
from collections import Counter
from pathlib import Path
from shutil import copyfile
import math

from data.convert_datasets import ROOT, sha256_file
from posttrain.m1_baseline import read_json, read_rows, save_json, save_rows
from posttrain.m2_data import LEVELS

BASELINES = ROOT / "evaluation/baselines"
SOURCE = BASELINES / "m5-1"
SELECTION = BASELINES / "m5-2/selection.json"
E1 = BASELINES / "m2-3/train/report.json"
DESTINATION = BASELINES / "m5-3"


def source_identity():
    original = read_json(SOURCE / "plan.json")
    selection = read_json(SELECTION)
    report = read_json(E1)
    if (original["experiment"] != "M5-2" or selection["selected_start"] != "E1"
            or selection["selected_training_report_sha256"] != sha256_file(E1)
            or selection["comparison_sha256"] != sha256_file(SELECTION.parent / "comparison/comparison.json")):
        raise ValueError("M5-1 schedule or M5-2 selection differs")
    for key in ("adapter_sha256", "adapter_config_sha256"):
        if report[key] != selection[f"selected_{key}"] or report[key] != original["sources"][f"e1_{key}"]:
            raise ValueError("Selected adapter identity is different from the frozen start")
    if sha256_file(E1) != original["sources"]["e1_report_sha256"]:
        raise ValueError("Original E1 report differs")
    return original, selection


def quotas(members):
    by = Counter((row["source"], row["difficulty"]) for row in members)
    return {source: [by[source, level] for level in LEVELS] for source in ("spider", "bird", "synsql")}


def build(data, adapter, out):
    from posttrain.m3_grpo import membership, select_questions

    original, selection = source_identity()
    source_members = SOURCE / "members.jsonl"
    if sha256_file(source_members) != original["members_sha256"]:
        raise ValueError("Frozen M5-1 member order differs")
    members = read_rows(source_members)
    for name, key in (("adapter_model.safetensors", "adapter_sha256"),
                      ("adapter_config.json", "adapter_config_sha256")):
        if sha256_file(adapter / name) != selection[f"selected_{key}"]:
            raise ValueError(f"Selected E1 adapter differs: {name}")
    rows = select_questions(data, original["seed"], members=members,
                            excluded=set(original["excluded_reference_ids"]))
    if len(rows) != original["questions"] or len(rows) != 1507:
        raise ValueError("Full expanded question schedule differs")
    identity = {"m5_1_plan_sha256": sha256_file(SOURCE / "plan.json"),
                "m5_2_selection_sha256": sha256_file(SELECTION),
                "selected_training_report_sha256": sha256_file(E1),
                "selected_adapter_sha256": selection["selected_adapter_sha256"],
                "selected_adapter_config_sha256": selection["selected_adapter_config_sha256"]}
    plan = original | {"experiment": "M5-3", "starting_point": identity}
    out.mkdir(parents=True, exist_ok=False)
    copyfile(source_members, out / "members.jsonl")
    save_json(out / "plan.json", plan)
    # A short independent run covers typical prefix prompts and the longest
    # four available prompts without changing the formal training schedule.
    longest = sorted(rows[12:], key=lambda row: (-len(row["input_ids"]), row["sample_id"]))[:4]
    pilot_rows = rows[:12] + longest
    pilot_members = membership(pilot_rows)
    pilot = out / "pilot"
    pilot.mkdir()
    pilot_digest = save_rows(pilot / "members.jsonl", pilot_members)
    pilot_plan = {key: plan[key] for key in (
        "seed", "temperature", "candidates", "questions_per_update", "completion_microbatch",
        "lr", "beta", "epsilon", "max_completion_length", "m3_1_audit_sha256",
        "excluded_reference_ids", "starting_point")}
    pilot_plan.update(experiment="M5-3-pilot", questions=len(pilot_rows), batches=4,
                      last_batch_questions=4, checkpoint_interval=2, quotas=quotas(pilot_members),
                      members_sha256=pilot_digest, max_generated_tokens=16 * 4 * 256,
                      training_loop_limit_seconds=900)
    save_json(pilot / "plan.json", pilot_plan)
    print("Frozen M5-3:", len(members), plan["batches"], "batches; pilot:", len(pilot_members))


def verify_plan(folder):
    plan = read_json(folder / "plan.json")
    original, selection = source_identity()
    if plan["experiment"] not in ("M5-3", "M5-3-pilot"):
        raise ValueError("Not an M5-3 plan")
    locked = DESTINATION if plan["experiment"] == "M5-3" else DESTINATION / "pilot"
    if (sha256_file(folder / "plan.json") != sha256_file(locked / "plan.json")
            or sha256_file(folder / "members.jsonl") != plan["members_sha256"]):
        raise ValueError("M5-3 plan or membership differs from the locked schedule")
    ident = plan["starting_point"]
    if (ident["m5_1_plan_sha256"] != sha256_file(SOURCE / "plan.json")
            or ident["m5_2_selection_sha256"] != sha256_file(SELECTION)
            or ident["selected_training_report_sha256"] != sha256_file(E1)
            or ident["selected_adapter_sha256"] != selection["selected_adapter_sha256"]
            or ident["selected_adapter_config_sha256"] != selection["selected_adapter_config_sha256"]):
        raise ValueError("M5-3 starting point identity differs")
    for key in ("seed", "temperature", "candidates", "questions_per_update", "completion_microbatch",
                "lr", "beta", "epsilon", "max_completion_length", "m3_1_audit_sha256", "excluded_reference_ids"):
        if plan[key] != original[key]:
            raise ValueError(f"M5-3 changes frozen GRPO setting: {key}")
    members = read_rows(folder / "members.jsonl")
    size = plan["questions_per_update"]
    if (len(members) != plan["questions"] or plan["batches"] != math.ceil(len(members) / size)
            or plan["last_batch_questions"] != (len(members) % size or size)
            or plan["max_generated_tokens"] != len(members) * plan["candidates"] * plan["max_completion_length"]):
        raise ValueError("M5-3 batch or token accounting is inconsistent")
    if plan["experiment"] == "M5-3":
        if plan["members_sha256"] != original["members_sha256"] or plan["checkpoints"] != original["checkpoints"]:
            raise ValueError("M5-3 full membership or evaluation checkpoints differ")
    else:
        full = {row["sample_id"]: row for row in read_rows(SOURCE / "members.jsonl")}
        if len(members) != 16 or any(full.get(row["sample_id"]) != row for row in members):
            raise ValueError("M5-3 pilot leaves the training-side pool")
    return plan, members


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DESTINATION)
    args = parser.parse_args()
    build(args.data, args.adapter, args.out)

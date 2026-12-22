"""Verify the formal adaptive GRPO run and compare its M1 scores with E2."""

import argparse
from collections import Counter
from itertools import groupby
from math import isfinite
from operator import itemgetter
from pathlib import Path

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import read_json, read_rows, save_json, save_rows
from posttrain.m2_e1_report import compare_predictions, load_run
from posttrain.m3_e2_report import verify_score_replay, verify_training
from posttrain.m3_e3 import MAX_REFILL_ROUNDS, REWARDS, tiered_advantages
from posttrain.m3_grpo_report import audit_sample, checked_metrics


def adaptive_metrics(train, report, members):
    for name in ("groups", "steps", "members"):
        if sha256_file(train / f"{name}.jsonl") != report[f"{name}_sha256"]:
            raise ValueError(f"E3 {name} digest differs")
    adapter = train / "adapter"
    if (sha256_file(adapter / "adapter_model.safetensors") != report["adapter_sha256"]
            or sha256_file(adapter / "adapter_config.json") != report["adapter_config_sha256"]):
        raise ValueError("E3 final adapter differs")

    groups, steps = (read_rows(train / f"{name}.jsonl") for name in ("groups", "steps"))
    if [row["sample_id"] for row in groups] != [member["sample_id"] for member in members]:
        raise ValueError("E3 did not consume the full frozen pool in order")
    config = report["adaptive_sampling"]
    reasons, statuses, initial, refill = Counter(), Counter(), Counter(), Counter()
    updates = generated = tokens = 0
    positives = []
    for step, (batch, batch_groups) in zip(steps, groupby(groups, key=itemgetter("batch")), strict=True):
        counts, rounds = Counter(), []
        if batch != step["batch"] or step["rollout_backend"] != "transformers":
            raise ValueError("Invalid E3 batch or rollout backend")
        missing = config["target_groups"]
        for index, (round_id, sampled) in enumerate(groupby(batch_groups, key=itemgetter("sampling_round"))):
            sampled = list(sampled)
            if index != round_id or not 0 < len(sampled) <= missing or index > config["max_refill_rounds"]:
                raise ValueError("Invalid refill order or size")
            active = round_tokens = 0
            for group in sampled:
                if group["policy_updates"] != updates:
                    raise ValueError("Policy changed inside a sampling batch")
                candidates = group["candidates"]
                if group["reference_issue"]:
                    reason, rewards, values = "reference_unavailable", [], []
                else:
                    reason, rewards, values = tiered_advantages(candidates)
                if (reason != group["skip"] or values != group["advantages"]
                        or rewards != [row["tiered_reward"] for row in candidates]):
                    raise ValueError("E3 reward or filter failed replay")
                for slot, (row, value) in enumerate(zip(candidates, values, strict=True)):
                    if row["reward"]:
                        positives.append((group, slot, value))
                    statuses[row["status"]] += 1
                    round_tokens += len(row["tokens"])
                generated += len(candidates)
                active += reason is None
                counts[reason or "active"] += 1
            bucket = refill if index else initial
            bucket.update(questions=len(sampled), active=active, tokens=round_tokens)
            rounds.append({"round": index, "questions": len(sampled), "active": active, "generated_tokens": round_tokens})
            missing -= active
        batch_tokens = sum(round_data["generated_tokens"] for round_data in rounds)
        refill_tokens = sum(round_data["generated_tokens"] for round_data in rounds[1:])
        updated = bool(counts["active"])
        updates += updated
        if (counts != step["groups"] or rounds != step["sampling_rounds"]
                or batch_tokens != step["generated_tokens"] or refill_tokens != step["refill_tokens"]
                or updated != step["updated"] or updates != step["effective_updates"]
                or step["target_met"] != (missing == 0)):
            raise ValueError("E3 update or refill journal differs")
        if updated and not (isfinite(step["loss"]) and isfinite(step["grad_norm"]) and step["grad_norm"] > 0):
            raise ValueError("Invalid E3 gradient")
        reasons.update(counts)
        tokens += batch_tokens

    if (not report["reload_match"] or not report["parameter_changes"]["changed_tensors"]
            or tokens != report["generated_tokens"] or generated != report["generated"]
            or reasons != report["groups"] or statuses != report["candidate_status"]
            or not updates or updates != report["effective_updates"]
            or tokens > config["max_generated_tokens"] or report["train_seconds"] > config["training_loop_limit_seconds"]
            or report["rollout_batches_by_backend"] != {"transformers": len(steps)}
            or [step["batch"] for step in steps] != list(range(1, len(steps) + 1))):
        raise ValueError("Invalid E3 training totals or resource limits")
    return {
        "groups": dict(reasons), "candidate_status": dict(statuses), "batches": len(steps),
        "effective_updates": updates, "empty_batches": len(steps) - updates,
        "target_met_batches": sum(step["target_met"] for step in steps),
        "generated": generated, "generated_tokens": tokens, "initial": dict(initial), "refill": dict(refill),
        "refill_token_fraction": refill["tokens"] / tokens,
    }, audit_sample(positives, report["seed"])


def cost(report, metrics, command_seconds=None):
    active = metrics["groups"]["active"]
    hours = report["train_seconds"] / 3600
    result = {
        "training_loop_gpu_hours": hours, "active_per_gpu_hour": active / hours,
        "active_per_10k_tokens": 10000 * active / metrics["generated_tokens"],
        "training_loop_gpu_hours_per_active_group": hours / active,
    }
    if command_seconds is not None:
        command_hours = command_seconds / 3600
        result.update(training_command_gpu_hours=command_hours,
                      training_command_gpu_hours_per_active_group=command_hours / active)
    return result


def compare(folder, e2, e3, out):
    digest = sha256_file(folder / "freeze.json")
    run2, score2 = load_run(e2, digest)
    run3, score3 = load_run(e3, digest)
    keys = ("backend", "dtype", "device", "cuda", "packages", "adapter_application", "peft")
    if any(run2[key] != run3[key] for key in keys):
        raise ValueError("E2 and E3 evaluation settings differ")
    train2, train3 = e2 / "train", e3 / "train"
    members = read_rows(train2 / "members.jsonl")
    if members != read_rows(train3 / "members.jsonl"):
        raise ValueError("Expected the same ordered questions in E2 and E3")
    report2, metrics2, _ = checked_metrics(train2, members)
    report3 = read_json(train3 / "report.json")
    keys = ("base", "seed", "temperature", "e1_adapter_sha256", "pool_sha256", "members_sha256",
            "candidates", "questions_per_update", "completion_microbatch", "max_new_tokens", "top_p",
            "top_k", "execution", "loss_type", "beta", "epsilon", "learning_rate", "gradient_checkpointing",
            "device", "device_memory_bytes", "cuda", "packages")
    if (report2["experiment"] != "E2" or report3["experiment"] != "E3"
            or report2["rollout_batches_by_backend"] != {"transformers": report2["plan"]["batches"]}
            or any(report2[key] != report3[key] for key in keys)
            or report2["plan_sha256"] != report3["e2_plan_sha256"]
            or report2["parameter_changes"]["initial_sha256"] != report3["parameter_changes"]["initial_sha256"]):
        raise ValueError("E3 differs from the frozen E2 training comparison")
    config = report3["adaptive_sampling"]
    if (config["rewards"] != REWARDS or config["max_refill_rounds"] != MAX_REFILL_ROUNDS
            or config["target_groups"] != report2["questions_per_update"]
            or any(config[key] != report2["plan"][key] for key in
                   ("training_loop_limit_seconds", "max_generated_tokens", "checkpoint_interval"))):
        raise ValueError("E3 sampling or budget differs from the protocol")
    verify_training(train2, report2)
    metrics3, positives = adaptive_metrics(train3, report3, members)
    for run, report in ((run2, report2), (run3, report3)):
        if any(run[key] != report[key] for key in ("adapter_sha256", "adapter_config_sha256")):
            raise ValueError("Evaluation used a different adapter")
    replay = {label: verify_score_replay(run) for label, run in (("e2", e2), ("e3", e3))}
    command_seconds = sum(float(line.split()[1]) for line in (e3 / "train.time").read_text().splitlines()
                          if line.startswith("real "))
    if command_seconds <= 0:
        raise ValueError("Missing E3 training command timing")
    out.mkdir(parents=True, exist_ok=False)
    save_rows(out / "positive_review.jsonl", positives)
    splits = compare_predictions(folder, e2, e3, score2, score3, out, ("e2", "e3"))
    save_json(out / "comparison.json", {
        "freeze_sha256": digest, "e2_train_sha256": sha256_file(train2 / "report.json"),
        "e3_train_sha256": sha256_file(train3 / "report.json"),
        "training": {"e2": metrics2 | cost(report2, metrics2), "e3": metrics3 | cost(report3, metrics3, command_seconds)},
        "splits": splits, "score_replay": replay,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "e2", "e3", "out"):
        parser.add_argument(name, type=Path)
    compare(**vars(parser.parse_args()))

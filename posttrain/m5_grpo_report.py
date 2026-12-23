"""Verify M5-3 checkpoints, training statistics, and six paired development evaluations."""

import argparse
from collections import Counter
from pathlib import Path
from math import isfinite
import csv

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import read_json, read_rows, save_json, save_rows
from posttrain.m2_e1_report import compare_predictions, load_run
from posttrain.m3_e2_report import verify_score_replay
from posttrain.m3_grpo_report import audit_sample, checked_metrics
from posttrain.m5_grpo_plan import DESTINATION, E1, verify_plan


def verify_train(train, plan_folder):
    plan, members = verify_plan(plan_folder)
    report, metrics, positives = checked_metrics(train, members)
    if (report["experiment"] != plan["experiment"] or report["plan"] != plan
            or report["plan_sha256"] != sha256_file(plan_folder / "plan.json")
            or report["e1_adapter_sha256"] != plan["starting_point"]["selected_adapter_sha256"]
            or report["e1_report_sha256"] != plan["starting_point"]["selected_training_report_sha256"]
            or report["rollout_batches_by_backend"] != {"transformers": plan["batches"]}
            or report["generated_tokens"] > plan["max_generated_tokens"]):
        raise ValueError("Training report differs from the frozen M5-3 run")
    steps = read_rows(train / "steps.jsonl")
    groups = read_rows(train / "groups.jsonl")
    for index, step in enumerate(steps, 1):
        batch = groups[(index - 1) * plan["questions_per_update"]:index * plan["questions_per_update"]]
        expected = min(plan["questions_per_update"], len(members) - (index - 1) * plan["questions_per_update"])
        if (len(batch) != expected or any(row["batch"] != index for row in batch)
                or Counter(row["skip"] or "active" for row in batch) != step["groups"]
                or sum(len(row["candidates"]) for row in batch) != step["generated_candidates"]
                or sum(len(c["tokens"]) for row in batch for c in row["candidates"]) != step["generated_tokens"]
                or step["effective_updates"] != sum(s["updated"] for s in steps[:index])
                or any(c["reward"] == 0 and a > 0 for row in batch
                       for c, a in zip(row["candidates"], row["advantages"], strict=True))):
            raise ValueError(f"Batch {index} accounting differs")
    if any(not isfinite(step["elapsed"]) or step["elapsed"] <= 0 for step in steps):
        raise ValueError("Invalid training elapsed time")
    # The time cap is checked before starting a new batch, so a last
    # in-flight batch can exceed the cap by its observed duration.
    if any(steps[index - 1]["elapsed"] >= plan["training_loop_limit_seconds"]
           for index in range(1, len(steps))):
        raise ValueError("A new batch started after the frozen time cap")
    migrations = report.get("device_migrations") or ([report["device_migration"]] if report.get("device_migration") else [])
    if migrations:
        paths = [train / "device-migration.json"] + sorted(train.glob("device-migration-[0-9][0-9][0-9][0-9].json"))
        if [read_json(path) for path in paths] != migrations:
            raise ValueError("Recorded migration history differs from final run")
        segments = []
        device = migrations[0]["from"]
        last_batch = last_tokens = last_updates = 0
        last_elapsed = 0.0
        for migration in migrations:
            cut = migration["after_batch"]
            if (migration["config_sha256"] != sha256_file(train / "config.json")
                    or migration["from"] != device or not last_batch < cut < len(steps)
                    or migration["after_questions"] != sum(sum(r["groups"].values()) for r in steps[:cut])
                    or migration["after_effective_updates"] != steps[cut - 1]["effective_updates"]
                    or migration["after_generated_tokens"] != sum(r["generated_tokens"] for r in steps[:cut])
                    or migration["after_elapsed_seconds"] < last_elapsed):
                raise ValueError("Recorded cross-device continuation differs from the final run")
            segments.append({"device": device["device"], "first_batch": last_batch + 1, "last_batch": cut,
                             "training_seconds": migration["after_elapsed_seconds"] - last_elapsed,
                             "generated_tokens": migration["after_generated_tokens"] - last_tokens,
                             "effective_updates": migration["after_effective_updates"] - last_updates})
            device = migration["to"]
            last_batch, last_tokens, last_updates, last_elapsed = (cut, migration["after_generated_tokens"],
                migration["after_effective_updates"], migration["after_elapsed_seconds"])
        if device["device"] != report["device"]:
            raise ValueError("Final device differs from recorded migration")
        segments.append({"device": device["device"], "first_batch": last_batch + 1, "last_batch": len(steps),
                         "training_seconds": report["train_seconds"] - last_elapsed,
                         "generated_tokens": report["generated_tokens"] - last_tokens,
                         "effective_updates": report["effective_updates"] - last_updates})
        metrics["device_migrations"] = migrations
        metrics["training_device_segments"] = segments
    return plan, report, metrics, positives, steps, groups


def pilot_report(train, out):
    plan, report, metrics, _, steps, groups = verify_train(train, DESTINATION / "pilot")
    full = read_json(DESTINATION / "plan.json")
    result = {
        "device": report["device"], "questions": len(groups), "steps": len(steps),
        "metrics": metrics, "training_loop_seconds": report["train_seconds"],
        "pilot_scaled_full_seconds": report["train_seconds"] / len(steps) * full["batches"],
        "mean_completion_tokens": report["generated_tokens"] / max(1, report["generated"]),
        "active_group_fraction": metrics["groups"].get("active", 0) / len(groups),
        "training_loop_limit_seconds": full["training_loop_limit_seconds"],
        "report_sha256": sha256_file(train / "report.json"),
    }
    save_json(out, result)
    print(result, flush=True)


def prefix_offsets(path, count):
    with path.open("rb") as stream:
        for _ in range(count):
            if not stream.readline():
                raise ValueError(f"Missing committed records in {path}")
        return stream.tell()


def catalog(train, out):
    from posttrain.m3_e2 import load_checkpoint

    plan, report, metrics, positives, steps, groups = verify_train(train, DESTINATION)
    entries = []
    for spec in plan["checkpoints"]:
        n, batch = spec["questions"], spec["batch"]
        checkpoint = train / f"checkpoint-{batch:04d}"
        state = load_checkpoint(train, checkpoint)
        if (state["batch"] != batch or state["group_offset"] != prefix_offsets(train / "groups.jsonl", n)
                or state["step_offset"] != prefix_offsets(train / "steps.jsonl", batch)
                or not state["optimizer"]["state"] or not state["cpu_rng"].numel()
                or not state["cuda_rng"].numel()):
            raise ValueError(f"Checkpoint does not cover frozen prefix: {checkpoint.name}")
        entries.append({
            "checkpoint": checkpoint.name, "questions": n, "batch": batch,
            "adapter_sha256": state["adapter_sha256"],
            "adapter_config_sha256": sha256_file(checkpoint / "adapter/adapter_config.json"),
            "state_sha256": sha256_file(checkpoint / "state.pt"),
            "config_sha256": state["config_sha256"],
            "effective_updates": steps[batch - 1]["effective_updates"],
            "generated_tokens": sum(row["generated_tokens"] for row in steps[:batch]),
            "groups": dict(Counter(row["skip"] or "active" for row in groups[:n])),
            "training_loop_seconds": state["elapsed"],
        })
        del state
    if entries[-1]["adapter_sha256"] != report["adapter_sha256"]:
        raise ValueError("Final checkpoint and reloaded final adapter differ")
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "checkpoints.json", {"train_report_sha256": sha256_file(train / "report.json"), "checkpoints": entries})
    save_json(out / "training_metrics.json", metrics)
    save_rows(out / "positive_review.jsonl", audit_sample(positives, plan["seed"]))


def compare(folder, baseline, train, evaluations, archive, out):
    plan, report, metrics, _, steps, groups = verify_train(train, DESTINATION)
    table = read_json(archive / "checkpoints.json")
    if (table["train_report_sha256"] != sha256_file(train / "report.json")
            or [(x["questions"], x["batch"]) for x in table["checkpoints"]] !=
            [(x["questions"], x["batch"]) for x in plan["checkpoints"]]
            or table["checkpoints"][-1]["adapter_sha256"] != report["adapter_sha256"]):
        raise ValueError("Checkpoint catalog differs from verified training")
    freeze = sha256_file(folder / "freeze.json")
    base_run, base_score = load_run(baseline, freeze)
    e1 = read_json(E1)
    if any(base_run[k] != e1[k] for k in ("adapter_sha256", "adapter_config_sha256")):
        raise ValueError("Baseline did not use selected E1")
    settings = ("backend", "dtype", "device", "cuda", "packages", "adapter_application", "peft")
    if base_run["device"] != report["device"]:
        raise ValueError("Training and same-card E1 use different devices")
    out.mkdir(parents=True, exist_ok=False)
    replay = {"E1": verify_score_replay(baseline)}
    points = []
    first_eval = first_scores = None
    for entry in table["checkpoints"]:
        name, batch, n = entry["checkpoint"], entry["batch"], entry["questions"]
        if (entry["config_sha256"] != sha256_file(train / "config.json")
                or entry["effective_updates"] != steps[batch - 1]["effective_updates"]
                or entry["generated_tokens"] != sum(row["generated_tokens"] for row in steps[:batch])
                or entry["groups"] != Counter(row["skip"] or "active" for row in groups[:n])):
            raise ValueError(f"Checkpoint statistics differ at {name}")
        candidate = evaluations / name
        run, score = load_run(candidate, freeze)
        if (any(run[k] != base_run[k] for k in settings)
                or any(run[k] != entry[k] for k in ("adapter_sha256", "adapter_config_sha256"))):
            raise ValueError(f"Checkpoint evaluation settings or adapter differ: {name}")
        replay[name] = verify_score_replay(candidate)
        path = out / name
        path.mkdir()
        vs_e1 = compare_predictions(folder, baseline, candidate, base_score, score, path, ("e1", "candidate"))
        if first_eval is None:
            first_eval, first_scores = candidate, score
            vs_256 = None
        else:
            prefix_path = path / "vs-256"
            prefix_path.mkdir()
            vs_256 = compare_predictions(folder, first_eval, candidate, first_scores, score,
                                         prefix_path, ("prefix256", "candidate"))
        points.append(entry | {"vs_e1": vs_e1, "vs_256": vs_256,
                               "generation_run_sha256": sha256_file(candidate / "generation/run.json"),
                               "eval_generation_seconds": sum(v["seconds"] for v in run["splits"].values())})
    best = {split: max(points, key=lambda point: point["vs_e1"][split]["candidate"]["correct"])["questions"]
            for split in ("spider", "bird")}
    save_json(out / "comparison.json", {
        "freeze_sha256": freeze, "training_report_sha256": table["train_report_sha256"],
        "e1_generation_run_sha256": sha256_file(baseline / "generation/run.json"),
        "training_metrics": metrics, "best_questions": best, "checkpoints": points, "score_replay": replay,
    })
    with (out / "curve.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("questions", "effective_updates", "active_groups", "generated_tokens",
                         "training_loop_seconds", "spider_ex", "bird_ex"))
        writer.writerow((0, 0, 0, 0, 0, base_score["spider"]["ex"], base_score["bird"]["ex"]))
        for point in points:
            writer.writerow((point["questions"], point["effective_updates"], point["groups"].get("active", 0),
                             point["generated_tokens"], point["training_loop_seconds"],
                             point["vs_e1"]["spider"]["candidate"]["ex"],
                             point["vs_e1"]["bird"]["candidate"]["ex"]))
    print("Best checkpoints by dataset:", best, flush=True)


def compare_final(folder, baseline, train, candidate, archive, out):
    """Single final evaluation with previously verified, compatible E1 predictions."""
    plan, report, metrics, _, steps, groups = verify_train(train, DESTINATION)
    table = read_json(archive / "checkpoints.json")
    final = table["checkpoints"][-1]
    if (table["train_report_sha256"] != sha256_file(train / "report.json")
            or [(x["questions"], x["batch"]) for x in table["checkpoints"]] !=
            [(x["questions"], x["batch"]) for x in plan["checkpoints"]]
            or final["adapter_sha256"] != report["adapter_sha256"]
            or final["adapter_config_sha256"] != report["adapter_config_sha256"]):
        raise ValueError("Final checkpoint catalog differs from verified training")
    freeze = sha256_file(folder / "freeze.json")
    base_run, base_score = load_run(baseline, freeze)
    run, score = load_run(candidate, freeze)
    e1 = read_json(E1)
    identities = ("adapter_sha256", "adapter_config_sha256")
    settings = ("backend", "dtype", "device", "cuda", "packages", "adapter_application", "peft")
    if (any(base_run[k] != e1[k] for k in identities)
            or any(run[k] != report[k] for k in identities)
            or any(run[k] != base_run[k] for k in settings)
            or run["device"] != report["device"]):
        raise ValueError("Final evaluation and archived E1 identity/settings differ")
    replay = {"E1_reused": verify_score_replay(baseline), "final": verify_score_replay(candidate)}
    out.mkdir(parents=True, exist_ok=False)
    splits = compare_predictions(folder, baseline, candidate, base_score, score, out, ("e1", "final"))
    save_json(out / "comparison.json", {
        "freeze_sha256": freeze, "training_report_sha256": table["train_report_sha256"],
        "evaluation_scope": "final-only; archived E1 reused by user request",
        "e1_generation_run_sha256": sha256_file(baseline / "generation/run.json"),
        "final_generation_run_sha256": sha256_file(candidate / "generation/run.json"),
        "training_metrics": metrics, "checkpoint": final,
        "unscored_checkpoints": [x["checkpoint"] for x in table["checkpoints"][:-1]],
        "splits": splits, "score_replay": replay,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("pilot-report", "catalog"):
        sub = commands.add_parser(command)
        sub.add_argument("train", type=Path)
        sub.add_argument("out", type=Path)
    sub = commands.add_parser("compare")
    for key in ("folder", "baseline", "train", "evaluations", "archive", "out"):
        sub.add_argument(key, type=Path)
    sub = commands.add_parser("compare-final")
    for key in ("folder", "baseline", "train", "candidate", "archive", "out"):
        sub.add_argument(key, type=Path)
    args = vars(parser.parse_args())
    command = args.pop("command")
    {"pilot-report": pilot_report, "catalog": catalog, "compare": compare, "compare-final": compare_final}[command](**args)
    # An explicit request from the user changes the running shell's post-training
    # evaluation scope without modifying or interrupting the trainer.
    if command == "catalog" and (args["train"].parent / "final-only.request").is_file():
        print("Catalog complete; stop original multi-checkpoint evaluation by user request", flush=True)
        raise SystemExit(75)

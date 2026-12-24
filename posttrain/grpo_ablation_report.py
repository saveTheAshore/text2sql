"""Select comparable M5-5 checkpoints and verify the frozen development scores."""

import argparse
from collections import Counter
from pathlib import Path

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import SPLITS, checked_inputs, read_json, read_rows, save_json
from posttrain.m2_e1_report import compare_predictions, load_run, predictions
from posttrain.m5_grpo_migration import environment


ARMS = {"standard": (False, False), "tiered": (True, False),
        "adaptive": (False, True), "combined": (True, True)}
BUDGETS = ("generated_tokens", "effective_updates")
SHARED = ("seed", "base", "e1_adapter_sha256", "pool_sha256", "members_sha256",
          "questions", "candidates", "questions_per_update", "completion_microbatch",
          "max_new_tokens", "temperature", "top_p", "top_k", "execution", "loss_type", "beta",
          "epsilon", "learning_rate", "gradient_checkpointing", "plan_sha256")
METHOD_PACKAGES = ("trl", "transformers", "peft", "accelerate")


def training_path(work, arm):
    if arm == "standard":
        return work.parent / "m5-3/train"
    if arm == "combined":
        return work.parent / "m3-4/train"
    return work / arm / "train"


def inventory(work, arm, plan):
    from posttrain.m3_e3 import tiered_advantages
    from posttrain.m3_grpo import group_advantages

    train = training_path(work, arm)
    report = read_json(train / "report.json")
    config = report.get("ablation", {})
    if arm == "standard" and report["experiment"] != "M5-3":
        raise ValueError("Expected the M5-3 standard GRPO run")
    if arm == "combined" and report["experiment"] != "E3":
        raise ValueError("Expected the formal E3 combined run")
    flags = (config.get("tiered_rewards", arm == "combined"), bool(report.get("adaptive_sampling")))
    if flags != ARMS[arm] or (arm in ("tiered", "adaptive") and config["arm"] != arm):
        raise ValueError(f"Wrong ablation mode: {arm}")
    if not report["reload_match"] or (arm != "standard" and report["questions"] != plan["questions"]):
        raise ValueError(f"Incomplete training: {arm}")
    steps = read_rows(train / "steps.jsonl")
    groups = read_rows(train / "groups.jsonl")
    members = read_rows(work / "workspace/evaluation/baselines/m5-5/plan/members.jsonl")
    for name, key in (("steps", "steps_sha256"), ("groups", "groups_sha256"), ("members", "members_sha256")):
        if sha256_file(train / f"{name}.jsonl") != report[key]:
            raise ValueError(f"Invalid journal digest: {arm}/{name}")
    if report["rollout_batches_by_backend"] != {"transformers": len(steps)}:
        raise ValueError(f"Incorrect rollout backend: {arm}")
    if arm == "standard":
        prefix_batches = plan["questions"] // plan["questions_per_update"]
        steps = steps[:prefix_batches]
        groups = groups[:plan["questions"]]
        report["questions"] = plan["questions"]
        report["groups"] = dict(Counter(group["skip"] or "active" for group in groups))
        report["effective_updates"] = steps[-1]["effective_updates"]
        report["generated_tokens"] = sum(step["generated_tokens"] for step in steps)
        report["generated"] = sum(step["generated_candidates"] for step in steps)
        catalog = read_json(work.parent / "m5-3/catalog/checkpoints.json")
        point, = [row for row in catalog["checkpoints"] if row["questions"] == plan["questions"]]
        if any(point[key] != report[key] for key in ("questions", "groups", *BUDGETS)):
            raise ValueError("M5-3 prefix differs from the published checkpoint catalog")
        for filename, key in (("state.pt", "state_sha256"),
                              ("adapter/adapter_model.safetensors", "adapter_sha256"),
                              ("adapter/adapter_config.json", "adapter_config_sha256")):
            if sha256_file(train / point["checkpoint"] / filename) != point[key]:
                raise ValueError(f"M5-3 checkpoint file differs: {filename}")
        for key in ("adapter_sha256", "adapter_config_sha256"):
            report[key] = point[key]
        report["members_sha256"] = report["plan"]["e2_prefix_sha256"]
        report["plan_sha256"] = report["plan"].get("e2_plan_sha256", plan_digest(work))
    elif arm == "combined":
        report["plan_sha256"] = report["e2_plan_sha256"]
    if ([row["sample_id"] for row in groups] != [row["sample_id"] for row in members]
            or report["members_sha256"] != plan["members_sha256"]):
        raise ValueError(f"Incorrect training schedule: {arm}")

    audit = Counter()
    group_counts = Counter()
    for group in groups:
        candidates = group["candidates"]
        if group["reference_issue"]:
            expected = "reference_unavailable", []
            if candidates:
                raise ValueError(f"Sampled an unavailable reference: {arm}/{group['sample_id']}")
        elif flags[0]:
            reason, rewards, values = tiered_advantages(candidates)
            if rewards != [row["tiered_reward"] for row in candidates]:
                raise ValueError(f"Incorrect tiered rewards: {arm}/{group['sample_id']}")
            expected = reason, values
        else:
            expected = group_advantages(candidates)
        if expected != (group["skip"], group["advantages"]):
            raise ValueError(f"Incorrect advantage: {arm}/{group['sample_id']}")
        group_counts[group["skip"] or "active"] += 1
        audit["binary_positive"] += sum(row["reward"] for row in candidates)
        audit["positive_advantage"] += sum(value > 0 for value in group["advantages"])
        audit["disputed_positive"] += sum(bool(row["risk"]) for row in candidates)
        for candidate, value in zip(candidates, group["advantages"], strict=True):
            if value > 0 and (candidate["reward"] != 1 or candidate["risk"]):
                raise ValueError(f"Invalid positive advantage: {arm}/{group['sample_id']}")
    if group_counts != report["groups"]:
        raise ValueError(f"Training filter counts differ: {arm}")

    running = Counter()
    checkpoints = []
    for step in steps:
        batch = step["batch"]
        running.update(step["groups"])
        for key in ("generated_tokens", "generated_candidates", "refill_tokens"):
            running[key] += step.get(key, 0)
        running["refill_questions"] += sum(row["questions"] for row in step.get("sampling_rounds", [])[1:])
        path = train / f"checkpoint-{batch:04d}"
        if path.is_dir():
            checkpoints.append({
                "batch": batch,
                "checkpoint": path.name,
                "questions": sum(running[key] for key in report["groups"]),
                "active": running["active"],
                "effective_updates": step["effective_updates"],
                "generated_tokens": running["generated_tokens"],
                "generated_candidates": running["generated_candidates"],
                "refill_tokens": running["refill_tokens"],
                "refill_questions": running["refill_questions"],
                "train_seconds": step["elapsed"],
                "adapter_sha256": sha256_file(path / "adapter/adapter_model.safetensors"),
                "adapter_config_sha256": sha256_file(path / "adapter/adapter_config.json"),
            })
    if not checkpoints or checkpoints[-1]["batch"] != steps[-1]["batch"]:
        raise ValueError(f"Missing final checkpoint: {arm}")
    final = checkpoints[-1]
    if (any(final[key] != report[key] for key in (
            "questions", *BUDGETS, "adapter_sha256", "adapter_config_sha256"))
            or final["active"] != report["groups"]["active"]
            or final["generated_candidates"] != report["generated"]):
        raise ValueError(f"Final checkpoint and report disagree: {arm}")
    return report, checkpoints, dict(audit)


def plan_digest(work):
    return sha256_file(work / "workspace/evaluation/baselines/m5-5/plan/plan.json")


def select(work):
    plan_path = work / "workspace/evaluation/baselines/m5-5/plan/plan.json"
    plan = read_json(plan_path)
    loaded = {arm: inventory(work, arm, plan) for arm in ARMS}
    baseline = loaded["standard"][0]
    if any(report[key] != baseline[key] for report, _, _ in loaded.values() for key in SHARED):
        raise ValueError("Frozen training identity differs across the ablation")
    if any(report["packages"][key] != baseline["packages"][key]
           for report, _, _ in loaded.values() for key in METHOD_PACKAGES):
        raise ValueError("Training method packages differ across the ablation")
    if baseline["plan_sha256"] != sha256_file(plan_path):
        raise ValueError("Ablation plan differs from the frozen prefix")
    targets = {key: min(points[-1][key] for _, points, _ in loaded.values()) for key in BUDGETS}
    selected = {}
    for arm, (_, points, _) in loaded.items():
        selected[arm] = {"fixed_questions": points[-1]}
        for key, target in targets.items():
            selected[arm][key] = min(points, key=lambda row: (
                abs(row[key] - target), row[key] > target, row["batch"],
            ))
    return {
        "training_sources": {arm: str(training_path(work, arm).relative_to(work.parent)) for arm in ARMS},
        "targets": targets, "selected": selected,
        "checkpoints": {arm: points for arm, (_, points, _) in loaded.items()},
        "advantages": {arm: audit for arm, (_, _, audit) in loaded.items()},
        "shared_training": {key: baseline[key] for key in SHARED},
        "training_environments": {arm: {
            "initial": environment(read_json(training_path(work, arm) / "config.json")),
            "final": environment(read_json(training_path(work, arm) / "config.json"))
            if arm == "standard" else environment(report),
            "migrations": [] if arm == "standard" else report.get("device_migrations", []),
        } for arm, (report, _, _) in loaded.items()},
    }


def verify_score(root, inputs, freeze_digest, identity):
    run, score = load_run(root, freeze_digest)
    if any(run[key] != identity[key] for key in ("adapter_sha256", "adapter_config_sha256")):
        raise ValueError(f"Evaluation used a different adapter: {root}")
    rescore = read_json(root / "rescore/report.json")["splits"]
    verification = {}
    for split in SPLITS:
        prompts = checked_inputs(inputs, split, False)
        rows = predictions(root, split, prompts, score[split])
        other = read_rows(root / "rescore" / f"{split}_predictions.jsonl")
        if (sha256_file(root / "rescore" / f"{split}_predictions.jsonl") != rescore[split]["predictions_sha256"]
                or len(rows) != len(other)):
            raise ValueError(f"Invalid rescored predictions: {root}/{split}")
        differences = []
        for a, b in zip(rows, other, strict=True):
            if (a["sample_id"], a["prompt_sha256"], a["sql"]) != (b["sample_id"], b["prompt_sha256"], b["sql"]):
                raise ValueError(f"Prediction changed during rescoring: {root}/{split}")
            if a != b:
                differences.append({"sample_id": a["sample_id"], "score": a["status"], "rescore": b["status"]})
        verification[split] = {"changed": differences, "rescore_correct": rescore[split]["correct"]}
    return run, score, verification


def summarize(work, inputs, out):
    selection = select(work)
    if selection != read_json(work / "selection.json"):
        raise ValueError("Budget comparison changed after evaluation")
    freeze_digest = sha256_file(inputs / "freeze.json")
    caches = {}
    for arm, pairs in selection["selected"].items():
        for point in pairs.values():
            key = arm, point["checkpoint"]
            if key not in caches:
                path = work / arm / "eval" / point["checkpoint"]
                caches[key] = verify_score(path, inputs, freeze_digest, point)

    common = ("device", "cuda", "packages", "backend", "dtype", "adapter_application")
    first = next(iter(caches.values()))[0]
    if any(run[k] != first[k] for run, *_ in caches.values() for k in common):
        raise ValueError("Evaluation hardware or settings differ across arms")
    comparisons = {}
    for budget in ("fixed_questions", *BUDGETS):
        baseline = selection["selected"]["standard"][budget]["checkpoint"]
        baseline_root = work / "standard/eval" / baseline
        baseline_scores = caches["standard", baseline][1]
        for arm in ("tiered", "adaptive", "combined"):
            point = selection["selected"][arm][budget]["checkpoint"]
            root = work / arm / "eval" / point
            target = out / budget / arm
            target.mkdir(parents=True, exist_ok=False)
            comparisons.setdefault(budget, {})[arm] = compare_predictions(
                inputs, baseline_root, root, baseline_scores, caches[arm, point][1],
                target, ("standard", arm),
            )

    save_json(out / "summary.json", {
        **selection, "freeze_sha256": freeze_digest, "comparisons": comparisons,
        "evaluation_environment": {key: first[key] for key in common},
        "evaluations": {f"{arm}/{key}": {"score": score, "rescore": verification}
                        for (arm, key), (_, score, verification) in caches.items()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    choose = commands.add_parser("select")
    choose.add_argument("work", type=Path)
    choose.add_argument("out", type=Path)
    report = commands.add_parser("report")
    report.add_argument("work", type=Path)
    report.add_argument("inputs", type=Path)
    report.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "select":
        save_json(args.out, select(args.work))
    else:
        summarize(args.work, args.inputs, args.out)

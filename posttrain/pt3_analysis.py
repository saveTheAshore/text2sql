"""Analyze the sealed PT3-2 allocations and rewards without generating candidates."""

import argparse
from collections import Counter, defaultdict
from itertools import chain, islice
import json
from pathlib import Path
from statistics import mean, median

from data.convert_datasets import ROOT, sha256_file
from posttrain import pt3_replay as replay


SOURCE = ROOT / "evaluation/baselines/pt3-2"
PLAN = ROOT / "posttrain/pt3.lock.json"
OUTPUT = ROOT / "evaluation/baselines/pt3-3"
HALVES = ("diagnostic", "holdout")
RULES = ("fixed", "random", "variance", "execution", "without_execution")
COMPARISONS = ("fixed", "random", "variance", "without_execution")


def read_json(path):
    return json.loads(path.read_text())


def group_state(candidates):
    rewards = {candidate["reward"] for candidate in candidates}
    return "mixed" if len(rewards) == 2 else "all_correct" if 1 in rewards else "all_wrong"


def read_predictions(source, batches, offset):
    rows = list(chain.from_iterable(batches))
    count = len(rows) * replay.EXPANDED_SIZE
    groups = {}
    with (source / "predictions.jsonl").open() as stream:
        selected = islice(stream, offset * replay.BATCH_SIZE * replay.EXPANDED_SIZE,
                          offset * replay.BATCH_SIZE * replay.EXPANDED_SIZE + count)
        for position, line in enumerate(selected):
            key = rows[position // replay.EXPANDED_SIZE]
            index = position % replay.EXPANDED_SIZE
            candidate = json.loads(line)
            if (candidate["sample_id"] != key or candidate["candidate_index"] != index
                    or candidate["reward"] != int(candidate["status"] == "correct")
                    or not 1 <= candidate["generated_tokens"] <= replay.MAX_NEW_TOKENS):
                raise ValueError(f"Invalid scored candidate for {key} at index {index}")
            groups.setdefault(key, []).append(candidate)
    if len(groups) != len(rows) or any(len(group) != replay.EXPANDED_SIZE for group in groups.values()):
        raise ValueError("Incomplete candidate archive")
    return groups


def read_audit(source, predictions):
    key = read_json(source / "blind_review_key.json")
    audit = {}
    with (source / "blind_judgments.jsonl").open() as stream:
        for line in stream:
            judgment = json.loads(line)
            target = key[judgment["review_id"]]
            sample = target["sample_id"]
            index = target["candidate_index"]
            if sample in predictions:
                candidate = predictions[sample][index]
                if (candidate["reward"] != target["reward"] or index >= replay.FIXED_SIZE
                        or (sample, index) in audit):
                    raise ValueError("Blind review key differs from frozen fixed group")
                audit[sample, index] = f"reward_{target['reward']}_{judgment['verdict']}"
    return audit


def compute_draw(batches, allocations, predictions, audit):
    selected = {rule: {} for rule in RULES}
    for batch, decisions in zip(batches, allocations, strict=True):
        if decisions.keys() != set(RULES) or len(batch) != replay.BATCH_SIZE:
            raise ValueError("Unexpected batch or allocation rules")
        for rule, sizes in decisions.items():
            expected = ([replay.FIXED_SIZE] * replay.BATCH_SIZE if rule == "fixed" else
                        [replay.PREFIX_SIZE] * (replay.BATCH_SIZE - replay.EXPANDED_QUESTIONS)
                        + [replay.EXPANDED_SIZE] * replay.EXPANDED_QUESTIONS)
            if sorted(sizes) != expected or sum(sizes) != replay.BATCH_COMPLETIONS:
                raise ValueError(f"Invalid batch allocation for {rule}")
            selected[rule].update(zip(batch, sizes, strict=True))

    summaries, mixed, token_cost = {}, {}, {}
    prefix = {key: group_state(group[:replay.PREFIX_SIZE]) for key, group in predictions.items()}
    origin = Counter(prefix.values())
    for rule, sizes in selected.items():
        transitions, statuses, reviewed, lengths = Counter(), Counter(), Counter(), []
        mixed[rule], token_cost[rule] = {}, {}
        for key, size in sizes.items():
            group = predictions[key][:size]
            state = group_state(group)
            mixed[rule][key] = state == "mixed"
            transitions[prefix[key], state] += 1
            statuses.update(candidate["status"] for candidate in group)
            reviewed.update(audit[key, i] for i in range(size) if (key, i) in audit)
            tokens = [candidate["generated_tokens"] for candidate in group]
            lengths.extend(tokens)
            token_cost[rule][key] = sum(tokens)

        mixed_count = sum(mixed[rule].values())
        new_from_correct = transitions["all_correct", "mixed"]
        new_from_wrong = transitions["all_wrong", "mixed"]
        summaries[rule] = {
            "completions": len(lengths), "generated_tokens": sum(lengths),
            "median_completion_tokens": median(lengths), "mean_completion_tokens": mean(lengths),
            "mixed_groups": mixed_count, "mixed_per_10000_tokens": 10_000 * mixed_count / sum(lengths),
            "new_mixed_groups": new_from_correct + new_from_wrong,
            "all_correct_to_mixed_rate": new_from_correct / origin["all_correct"] if origin["all_correct"] else None,
            "all_wrong_to_mixed_rate": new_from_wrong / origin["all_wrong"] if origin["all_wrong"] else None,
            "statuses": statuses, "reviewed_candidates": reviewed,
        }
    return summaries, mixed, token_cost, selected


def comparison(baseline, mixed, costs, keys):
    return {
        "mixed_gains": sum(mixed["execution"][key] and not mixed[baseline][key] for key in keys),
        "mixed_losses": sum(mixed[baseline][key] and not mixed["execution"][key] for key in keys),
        "token_delta": sum(costs["execution"][key] - costs[baseline][key] for key in keys),
    }


def average_counts(values):
    return {key: mean(value.get(key, 0) for value in values) for key in sorted(set().union(*values))}


def analyze(batches, allocations, predictions, audit, seeds):
    if len(allocations) != len(batches) or any(len(batch) != len(seeds) for batch in allocations):
        raise ValueError("Incomplete sealed allocation draws")
    by_db = defaultdict(list)
    for key, group in predictions.items():
        db = group[0]["db_id"]
        if any(candidate["db_id"] != db for candidate in group):
            raise ValueError(f"Candidates use different databases for {key}")
        by_db[db].append(key)
    draws, paired = [], defaultdict(list)
    changed_draws = 0
    for seed, decisions in zip(seeds, zip(*allocations, strict=True), strict=True):
        summaries, mixed, costs, selected = compute_draw(batches, decisions, predictions, audit)
        changed = sum(selected["execution"][key] != selected["without_execution"][key] for key in predictions)
        changed_draws += bool(changed)
        draws.append({"seed": seed, "questions_with_changed_allocation": changed, "rules": summaries})
        for db, keys in by_db.items():
            paired[db].append({rule: comparison(rule, mixed, costs, keys) for rule in COMPARISONS})

    aggregates = {}
    for rule in RULES:
        values = [draw["rules"][rule] for draw in draws]
        averages = {}
        for key in values[0]:
            items = [value[key] for value in values]
            if isinstance(items[0], dict):
                averages[key] = average_counts(items)
            else:
                averages[key] = None if items[0] is None else mean(items)
        ratios = [value["mixed_per_10000_tokens"] for value in values]
        averages["mixed_per_10000_tokens_range"] = [min(ratios), max(ratios)]
        aggregates[rule] = averages
    return {
        "questions": len(predictions), "databases": len(by_db), "batches": len(batches),
        "prefix_groups": Counter(group_state(group[:replay.PREFIX_SIZE]) for group in predictions.values()),
        "execution_differs_from_ablation_draws": changed_draws,
        "rules": aggregates, "draws": draws,
        "by_database": {
            db: {"questions": len(keys), "execution_vs": {
                rule: average_counts([draw[rule] for draw in paired[db]]) for rule in COMPARISONS
            }} for db, keys in sorted(by_db.items())
        },
    }


def decision(result, reward_passed):
    scores = {rule: value["mixed_per_10000_tokens"] for rule, value in result["rules"].items()}
    execution = scores["execution"]
    contrasts = {
        rule: {"absolute_delta": execution - scores[rule],
               "relative_delta": execution / scores[rule] - 1 if scores[rule] else None}
        for rule in COMPARISONS
    }
    checks = {
        "nonzero_controls": all(scores[rule] > 0 for rule in COMPARISONS),
        "execution_changes_allocation": result["execution_differs_from_ablation_draws"] > 0,
        "at_least_20_percent_over_fixed": scores["fixed"] > 0 and execution >= scores["fixed"] * 1.2,
        "at_least_20_percent_over_random": scores["random"] > 0 and execution >= scores["random"] * 1.2,
        "above_ablation": execution > scores["without_execution"],
    }
    replay_passed = all(checks.values())
    return {"contrasts": contrasts, "replay_checks": checks, "passes_replay_gate": replay_passed,
            "passes_reward_gate": reward_passed, "train_execution_grpo": replay_passed and reward_passed}


def build(source, half, diagnostic_path):
    manifest_path = source / "manifest.json"
    manifest = read_json(manifest_path)
    inputs = ("allocations.json", "predictions.jsonl", "blind_review_key.json", "blind_judgments.jsonl",
              "reward_gate.json", "summary.json", "candidates.jsonl", "run.json")
    for name in inputs:
        if sha256_file(source / name) != manifest[name]:
            raise ValueError(f"PT3-2 archive hash mismatch for {name}")
    plan = read_json(PLAN)
    run = read_json(source / "run.json")
    seal = read_json(source / "allocations.json")
    if (run["plan_sha256"] != sha256_file(PLAN)
            or manifest["allocations.json"] != read_json(source / "summary.json")["allocations_sha256"]
            or seal["candidate_sha256"] != run["candidate_sha256"]
            or seal["candidate_sha256"] != manifest["candidates.jsonl"]
            or seal["seeds"] != plan["replay_seeds"] or seal["seeds"] != list(replay.REPLAY_SEEDS)):
        raise ValueError("PT3-2 archive differs from the frozen replay inputs")
    if plan["code_sha256"]["posttrain/pt3_replay.py"] != sha256_file(Path(replay.__file__)):
        raise ValueError("Frozen allocator code changed")
    provenance = {"pt3_2_manifest_sha256": sha256_file(manifest_path), "plan_sha256": sha256_file(PLAN),
                  "analysis_sha256": sha256_file(Path(__file__))}
    if half == "holdout":
        diagnostic = read_json(diagnostic_path)
        if diagnostic["half"] != "diagnostic" or diagnostic["provenance"] != provenance:
            raise ValueError("Archive the diagnostic report with the same code and inputs before opening holdout")

    offset = 0 if half == "diagnostic" else len(plan["plan"]["diagnostic"]["batches"])
    batches = plan["plan"][half]["batches"]
    if len(seal["batches"]) != sum(len(plan["plan"][name]["batches"]) for name in HALVES):
        raise ValueError("Unexpected number of sealed batches")
    predictions = read_predictions(source, batches, offset)
    db_counts = Counter(group[0]["db_id"] for group in predictions.values())
    if db_counts != plan["plan"][half]["by_database"]:
        raise ValueError("Scored candidates differ from frozen database membership")
    audit = read_audit(source, predictions)
    result = analyze(batches, seal["batches"][offset:offset + len(batches)], predictions, audit, seal["seeds"])
    result.update(half=half, provenance=provenance)
    if half == "holdout":
        result["diagnostic_report_sha256"] = sha256_file(diagnostic_path)
        result["decision"] = decision(result, read_json(source / "reward_gate.json")["passes_reward_gate"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("half", choices=HALVES)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = build(args.source, args.half, args.out / "diagnostic.json")
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f"{args.half}.json"
    if dest.exists():
        if dest.read_text() != payload:
            raise ValueError(f"Replay differs from archived report: {dest}")
    else:
        with dest.open("x") as stream:
            stream.write(payload)
    print(json.dumps({rule: metrics["mixed_per_10000_tokens"] for rule, metrics in result["rules"].items()}))


if __name__ == "__main__":
    main()

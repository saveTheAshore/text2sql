"""Rebuild Spider evidence for the frozen BIRD precheck, using CPU only."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import sqlglot
from sqlglot import exp

from data.convert_datasets import ROOT, sha256_file
from posttrain import pt3_analysis as analysis, pt3_replay as replay, pt3_score, spider
from posttrain.protocol import score


OUTPUT = ROOT / "evaluation/baselines/r1-2/spider.json"


def difficulty(sql):
    tree = sqlglot.parse_one(sql, read="sqlite")
    joins = sum(1 for _ in tree.find_all(exp.Join))
    selects = sum(1 for _ in tree.find_all(exp.Select))
    if tree.find(exp.SetOperation, exp.Having) or selects >= 2 or joins >= 2:
        return "complex"
    if joins or tree.find(exp.Group, exp.AggFunc):
        return "intermediate"
    return "basic"


def oracle(batches, predictions):
    """Minimize tokens at each attainable mixed count, under the batch quotas."""
    frontier = {0: 0}
    for batch in batches:
        if len(batch) != replay.BATCH_SIZE:
            raise ValueError("Incomplete frozen batch")
        choices = {}
        for key in batch:
            group = predictions[key]
            choices[key] = {
                size: (int(analysis.group_state(group[:size]) == "mixed"),
                       sum(item["generated_tokens"] for item in group[:size]))
                for size in (replay.PREFIX_SIZE, replay.EXPANDED_SIZE)
            }
        batch_frontier = {}
        for expanded in combinations(batch, replay.EXPANDED_QUESTIONS):
            selected = [sizes[replay.EXPANDED_SIZE if key in expanded else replay.PREFIX_SIZE]
                        for key, sizes in choices.items()]
            mixed = sum(count for count, _ in selected)
            tokens = sum(cost for _, cost in selected)
            batch_frontier[mixed] = min(tokens, batch_frontier.get(mixed, tokens))
        totals = {}
        for mixed, tokens in frontier.items():
            for extra_mixed, extra_tokens in batch_frontier.items():
                count, cost = mixed + extra_mixed, tokens + extra_tokens
                totals[count] = min(cost, totals.get(count, cost))
        frontier = totals
    best = max(frontier, key=lambda count: (Fraction(count, frontier[count]), count))
    return {"mixed_groups": best, "generated_tokens": frontier[best],
            "max_mixed_groups": max(frontier), "per_10000_tokens": 10_000 * best / frontier[best],
            "minimum_tokens_by_mixed_count": frontier}


def counts(keys, observations):
    result = Counter()
    for key in keys:
        result.update(observations[key])
    return result


def half_report(batches, predictions, rows, triggered):
    observations, by_database, by_difficulty = {}, defaultdict(list), defaultdict(list)
    for key, group in predictions.items():
        row = rows[key]
        by_database[row["database"]["db_id"]].append(key)
        by_difficulty[difficulty(row["reference_sql"])].append(key)
        result = Counter(questions=1)
        for size in (2, 4, 6):
            result[f"{analysis.group_state(group[:size])}_{size}"] += 1
            result[f"positive_candidates_{size}"] += sum(candidate["reward"] for candidate in group[:size])
        if result["all_wrong_2"]:
            if key in triggered:
                result["execution_trigger"] += 1
                result["trigger_to_mixed_6"] += result["mixed_6"]
            elif all(item["result"] and not item["result"]["truncated"] for item in group[:2]):
                result["both_wrong_same_result"] += 1
            else:
                result["both_wrong_incomplete"] += 1
        observations[key] = result
    return {"all": counts(predictions, observations),
            "by_database": {db: counts(keys, observations) for db, keys in by_database.items()},
            "by_difficulty": {name: {"databases": len({rows[key]["database"]["db_id"] for key in keys}),
                                     **counts(keys, observations)} for name, keys in by_difficulty.items()},
            "oracle": oracle(batches, predictions)}


def classify_triggers(predictions, rows):
    from evaluation.result_comparison import compare_results
    from posttrain.protocol import EXECUTION
    from runtime.sql_execution import execute_sql

    triggered = set()
    for key, group in predictions.items():
        pair = group[:replay.PREFIX_SIZE]
        if any(item["reward"] or not item["result"] or item["result"]["truncated"] for item in pair):
            continue
        row = rows[key]
        first, second = [execute_sql(ROOT / row["database"]["path"], item["sql"], **EXECUTION)
                         for item in pair]
        if first.truncated or second.truncated:
            raise ValueError(f"Archived complete execution now truncated for {key}")
        if compare_results("spider", first, second, reference_sql=row["reference_sql"]) is False:
            triggered.add(key)
    return triggered


def audit_advantages(predictions, advantages):
    audited = analysis.read_audit(analysis.SOURCE, predictions)
    signs, magnitudes, wrong_questions = Counter(), defaultdict(list), set()
    for (key, index), label in audited.items():
        value = advantages[key]["advantages"][index]
        sign = "positive" if value > 0 else "negative" if value < 0 else "zero"
        signs[f"{label}_{sign}"] += 1
        magnitudes[f"{label}_{sign}"].append(abs(value))
        if label == "reward_1_model_error":
            wrong_questions.add(key)
    return {"audited_candidates": len(audited), "counts_by_reward_verdict_sign": signs,
            "absolute_advantage_by_reward_verdict_sign": {key: math.fsum(values) for key, values in magnitudes.items()},
            "questions_with_confirmed_false_positive": len(wrong_questions)}


def excluded_order(rows, exclusions):
    results, features, levels, by_database = Counter(), Counter(), Counter(), defaultdict(Counter)
    for key, excluded in exclusions.items():
        if excluded["reason"] != "ordering_limit_or_window":
            continue
        row = rows[key]
        sql = row["reference_sql"]
        tree = sqlglot.parse_one(sql, read="sqlite")
        for node in (exp.Order, exp.Limit, exp.Offset, exp.Window):
            if tree.find(node):
                features[node.key] += 1
        levels[difficulty(sql)] += 1
        statuses = [score(row, sql, finish_reason="stop", prompt_sha256="")["status"] for _ in range(2)]
        disposition = "matched_twice" if statuses == ["correct", "correct"] else "/".join(statuses)
        results[disposition] += 1
        by_database[row["database"]["db_id"]][disposition] += 1
    return {"questions": sum(results.values()), "by_difficulty": levels, "features": features,
            "replay": results, "by_database": by_database}


def build():
    source = analysis.SOURCE
    manifest = analysis.read_json(source / "manifest.json")
    for name, digest in manifest.items():
        if sha256_file(source / name) != digest:
            raise ValueError(f"PT3-2 archive mismatch for {name}")
    with TemporaryDirectory() as tmp:
        rebuilt = Path(tmp) / "scored"
        pt3_score.run(source, rebuilt)
        for name in ("allocations.json", "predictions.jsonl", "fixed_advantages.jsonl",
                     "blind_review.jsonl", "blind_review_key.json", "summary.json"):
            if sha256_file(rebuilt / name) != manifest[name]:
                raise ValueError(f"Rebuilt PT3-2 artifact differs: {name}")
        pt3_score.finish_review(rebuilt, source / "blind_judgments.jsonl", rebuilt / "reward_gate.json")
        if sha256_file(rebuilt / "reward_gate.json") != manifest["reward_gate.json"]:
            raise ValueError("Rebuilt PT3-2 reward gate differs")

    plan = analysis.read_json(analysis.PLAN)
    rows = {row["sample_id"]: row for row in spider.load_split("feedback")}
    with (source / "fixed_advantages.jsonl").open() as stream:
        advantages = {item["sample_id"]: item for item in map(json.loads, stream)}
    halves, all_predictions = {}, {}
    offset = 0
    for name in analysis.HALVES:
        batches = plan["plan"][name]["batches"]
        predictions = analysis.read_predictions(source, batches, offset)
        all_predictions.update(predictions)
        half = half_report(batches, predictions, rows, classify_triggers(predictions, rows))
        archived = analysis.read_json(analysis.OUTPUT / f"{name}.json")
        if (half["all"]["mixed_4"] != archived["rules"]["fixed"]["mixed_groups"]
                or half["all"]["questions"] != archived["questions"]):
            raise ValueError(f"PT3-3 fixed totals differ for {name}")
        scores = archived["rules"]
        half["target_from_fixed_and_random"] = 1.2 * max(
            scores["fixed"]["mixed_per_10000_tokens"], scores["random"]["mixed_per_10000_tokens"])
        halves[name] = half
        offset += len(batches)
    return {"inputs": {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in (
                source / "manifest.json", analysis.PLAN, spider.LOCK,
                ROOT / "docs/experiments/difficulty.md", ROOT / "data/bird_train.lock.json",
                *(analysis.OUTPUT / f"{name}.json" for name in analysis.HALVES),
                Path(__file__).resolve())},
            "halves": halves, "blind_audit": audit_advantages(all_predictions, advantages),
            "ordering_exclusions": excluded_order(rows, plan["audit"]["exclusions"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    payload = json.dumps(build(), indent=2, sort_keys=True) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        if args.out.read_text() != payload:
            raise ValueError(f"R1-2 report differs from {args.out}")
    else:
        with args.out.open("x") as stream:
            stream.write(payload)


if __name__ == "__main__":
    main()

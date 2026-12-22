"""CPU scoring and replay for the frozen BIRD R1-4 diagnostic sample."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev
import sqlglot
from sqlglot import exp

from data.convert_datasets import ROOT, json_cell, sha256_file
from evaluation.result_comparison import compare_results
from posttrain.check_protocol import LOCK as PROTOCOL_LOCK
from posttrain.protocol import DECODE, EXECUTION, MODEL, decode_completion
from posttrain.r1_bird_sample import ADAPTER_SHA256, BATCH_SIZE, CANDIDATES, SEED
from runtime.sql_execution import SQLExecutionError, SQLExecutionTimeout, execute_sql
from runtime.sql_validation import SQLValidationError

OUTPUT = ROOT / "evaluation/baselines/r1-4"
PREFIX, FIXED, EXPANDED, CHOSEN = 2, 4, 6, 4
DIAGNOSTIC_QUESTIONS = 128


def difficulty(sql):
    tree = sqlglot.parse_one(sql, read="sqlite")
    joins = sum(1 for _ in tree.find_all(exp.Join))
    selects = sum(1 for _ in tree.find_all(exp.Select))
    if tree.find(exp.SetOperation, exp.Having) or selects >= 2 or joins >= 2:
        return "complex"
    if joins or tree.find(exp.Group, exp.AggFunc):
        return "intermediate"
    return "basic"


def read_json(path):
    return json.loads(path.read_text())


def tie_order(seed, batch_index):
    indices = list(range(BATCH_SIZE))
    Random(f"pt3-replay:{seed}:{batch_index}").shuffle(indices)
    return tuple(indices)


def read_candidates(path, sample_ids):
    result = defaultdict(list)
    expected = [(sample_id, index) for sample_id in sample_ids for index in range(CANDIDATES)]
    with path.open(encoding="utf-8") as stream:
        lines = list(stream)
    if len(lines) != len(expected):
        raise ValueError(f"Expected {len(expected)} candidates, got {len(lines)}")
    for position, (line, (sample_id, index)) in enumerate(zip(lines, expected, strict=True)):
        row = json.loads(line)
        batch_seed = SEED + position // (BATCH_SIZE * CANDIDATES)
        tokens = row["tokens"]
        eoses = [offset for offset, token in enumerate(tokens) if token in DECODE["eos_token_id"]]
        stop = bool(eoses)
        if (row["sample_id"], row["candidate_index"], row["sampling_seed"]) != (sample_id, index, batch_seed):
            raise ValueError(f"Unexpected candidate order or seed at {sample_id}:{index}")
        if not tokens or len(tokens) > DECODE["max_new_tokens"]:
            raise ValueError(f"Invalid token count at {sample_id}:{index}")
        if (eoses and eoses != [len(tokens) - 1]) or (not eoses and len(tokens) != 256):
            raise ValueError(f"Invalid EOS or length stop at {sample_id}:{index}")
        if row["finish_reason"] != ("stop" if stop else "length"):
            raise ValueError(f"Finish reason mismatch at {sample_id}:{index}")
        result[sample_id].append(row)
    return result


def score_candidate(item, sample, tokenizer):
    sql, finish = decode_completion(item["tokens"], tokenizer)
    query_result, status, executable = None, finish, False
    spider_reward = bird_reward = 0
    if finish == "stop":
        try:
            query_result = execute_sql(ROOT / sample["database"]["path"], sql, **EXECUTION)
        except SQLValidationError:
            status = "validation_error"
        except SQLExecutionTimeout:
            status = "timeout"
        except SQLExecutionError:
            status = "execution_error"
        else:
            executable = True
            if query_result.truncated:
                status = "truncated"
            else:
                spider_reward = int(compare_results(
                    "spider", query_result, sample["reference_result"],
                    reference_sql=sample["reference_sql"]) is True)
                bird_reward = int(compare_results(
                    "bird", query_result, sample["reference_result"],
                    reference_sql=sample["reference_sql"]) is True)
                status = "correct" if spider_reward else "different_result"
    result_digest = None
    if query_result is not None:
        values = [[json_cell(cell) for cell in row] for row in query_result.rows]
        payload = json.dumps([query_result.columns, values], ensure_ascii=False, separators=(",", ":"))
        result_digest = sha256(payload.encode()).hexdigest()
    record = {
        "dataset": "bird", "sample_id": item["sample_id"], "db_id": sample["database"]["db_id"],
        "candidate_index": item["candidate_index"], "sampling_seed": item["sampling_seed"],
        "sql": sql, "finish_reason": finish, "generated_tokens": len(item["tokens"]),
        "sql_executable": executable, "status": status, "reward": spider_reward,
        "bird_reward": bird_reward, "comparator_differs": spider_reward != bird_reward,
        "result_sha256": result_digest,
    }
    return {"record": record, "result": query_result}


def mixed(group):
    return len({item["record"]["reward"] for item in group}) == 2


def allocation(prefix, gold_sql, permutation):
    reward_difference, spider_difference, bird_difference = [], [], []
    for pair, sql in zip(prefix, gold_sql, strict=True):
        first, second = pair
        reward_difference.append(first["record"]["reward"] != second["record"]["reward"])
        complete = all(item["result"] is not None and not item["result"].truncated for item in pair)
        spider_difference.append(complete and compare_results(
            "spider", first["result"], second["result"], reference_sql=sql) is False)
        bird_difference.append(complete and compare_results(
            "bird", first["result"], second["result"], reference_sql=sql) is False)

    def expanded(ranking):
        selected = set(ranking[:CHOSEN])
        return tuple(EXPANDED if index in selected else PREFIX for index in range(BATCH_SIZE))

    variance = sorted(permutation, key=lambda index: not reward_difference[index])
    execution = sorted(permutation, key=lambda index: (
        2 if reward_difference[index] else 0 if spider_difference[index] else 1))
    without_execution = sorted(permutation, key=lambda index: reward_difference[index])
    bird_execution = sorted(permutation, key=lambda index: (
        2 if reward_difference[index] else 0 if bird_difference[index] else 1))
    return {
        "fixed": (FIXED,) * BATCH_SIZE,
        "random": expanded(permutation),
        "variance": expanded(variance),
        "execution": expanded(execution),
        "without_execution": expanded(without_execution),
        "bird_execution": expanded(bird_execution),
    }


def advantage(rewards):
    if len(set(rewards)) < 2:
        return [0.0] * len(rewards)
    center = mean(rewards)
    scale = stdev(rewards) + 0.0001
    return [(reward - center) / scale for reward in rewards]


def seal_allocations(batches, prefixes, references):
    sealed_batches = []
    for batch_index, batch in enumerate(batches):
        sealed_batches.append([
            allocation([prefixes[key] for key in batch],
                       [references[key] for key in batch],
                       tie_order(seed, batch_index))
            for seed in range(100)
        ])
    seal = {"seeds": list(range(100)), "batches": sealed_batches}
    seal_sha = sha256(json.dumps(
        seal, ensure_ascii=False, indent=2, sort_keys=True).encode()).hexdigest()
    return seal, seal_sha


def replay_metrics(batches, prefixes, tails, sealed_batches, references):
    summaries = {}
    for rule in ("fixed", "random", "variance", "execution", "without_execution", "bird_execution"):
        mixed_counts, token_counts, trigger_counts, feature_changes = [], [], [], []
        per_database = defaultdict(lambda: {"mixed": [], "tokens": []})
        for batch_index, batch in enumerate(batches):
            for draw in sealed_batches[batch_index]:
                sizes = draw[rule]
                row_mixed, row_tokens = [], []
                for key, size in zip(batch, sizes, strict=True):
                    group = prefixes[key] + tails[key][:size - PREFIX]
                    is_mixed = mixed(group)
                    cost = sum(item["record"]["generated_tokens"] for item in group)
                    row_mixed.append(int(is_mixed))
                    row_tokens.append(cost)
                    per_database[group[0]["record"]["db_id"]]["mixed"].append(int(is_mixed))
                    per_database[group[0]["record"]["db_id"]]["tokens"].append(cost)
                mixed_counts.append(sum(row_mixed))
                token_counts.append(sum(row_tokens))
                trigger_counts.append(sum(
                    prefixes[key][0]["record"]["reward"] == prefixes[key][1]["record"]["reward"] == 0
                    and prefixes[key][0]["result"] is not None and prefixes[key][1]["result"] is not None
                    and not prefixes[key][0]["result"].truncated and not prefixes[key][1]["result"].truncated
                    and compare_results(
                        "bird" if rule == "bird_execution" else "spider",
                        prefixes[key][0]["result"], prefixes[key][1]["result"],
                        reference_sql=references[key]) is False for key in batch))
                feature_changes.append(sum(
                    draw["execution"][index] != draw["without_execution"][index]
                    for index in range(BATCH_SIZE)))
        average_mixed, average_tokens = mean(mixed_counts), mean(token_counts)
        summaries[rule] = {
            "completions_per_draw": BATCH_SIZE * FIXED,
            "mean_mixed_groups": average_mixed,
            "mean_generated_tokens": average_tokens,
            "mixed_groups_per_10000_tokens": 10000 * average_mixed / average_tokens,
            "mean_execution_triggers_per_batch": mean(trigger_counts),
            "draws_where_execution_feature_changed_a_selection": sum(count > 0 for count in feature_changes),
            "by_database": {
                db: {"mixed_groups": mean(values["mixed"]), "generated_tokens": mean(values["tokens"])}
                for db, values in sorted(per_database.items())
            },
        }
    return summaries


def question_summary(groups):
    records = [item["record"] for group in groups for item in group]
    return {
        "questions": len(groups), "candidates": len(records),
        "positive_rewards": sum(item["reward"] for item in records),
        "bird_comparator_positive_rewards": sum(item["bird_reward"] for item in records),
        "comparator_disagreements": sum(item["comparator_differs"] for item in records),
        "executable_candidates": sum(item["sql_executable"] for item in records),
        "statuses": Counter(item["status"] for item in records),
        "generated_tokens": sum(item["generated_tokens"] for item in records),
        "mixed_groups": sum(mixed(group) for group in groups),
        "all_correct_groups": sum(all(item["record"]["reward"] for item in group) for group in groups),
        "all_wrong_groups": sum(not any(item["record"]["reward"] for item in group) for group in groups),
        "unique_sql": sum(len({item["record"]["sql"] for item in group}) for group in groups),
        "unique_executable_results": sum(
            len({item["record"]["result_sha256"] for item in group
                 if item["record"]["sql_executable"]}) for group in groups),
    }


def length_summary(values):
    ordered = sorted(values)
    return {"min": ordered[0], "median": mean(ordered[len(ordered)//2-1:len(ordered)//2+1]),
            "p95": ordered[(95 * (len(ordered) - 1) + 99) // 100], "max": ordered[-1]}


def run(raw, output):
    from transformers import AutoTokenizer

    metadata = read_json(raw / "run.json")
    inputs_path = ROOT / "evaluation/results/r1-4-inputs/inputs.jsonl"
    diagnostic_path = ROOT / "data/processed/r1_bird/diagnostic.jsonl"
    if (metadata["inputs_sha256"] != sha256_file(inputs_path)
            or metadata["candidate_sha256"] != sha256_file(raw / "candidates.jsonl")
            or metadata["protocol_sha256"] != sha256_file(PROTOCOL_LOCK)
            or metadata["adapter_sha256"] != ADAPTER_SHA256
            or metadata["worker_sha256"] != sha256_file(ROOT / "posttrain/r1_bird_sample.py")
            or metadata["questions"] != DIAGNOSTIC_QUESTIONS
            or metadata["candidates_per_question"] != CANDIDATES):
        raise ValueError("GPU sampling provenance differs from frozen inputs")
    with inputs_path.open(encoding="utf-8") as stream:
        prompt_rows = list(map(json.loads, stream))
    ids = [row["sample_id"] for row in prompt_rows]
    with diagnostic_path.open(encoding="utf-8") as stream:
        diagnostic = list(map(json.loads, stream))
    diagnostic_ids = [item["sample"]["sample_id"] for item in diagnostic]
    if ids != diagnostic_ids or len(set(ids)) != DIAGNOSTIC_QUESTIONS:
        raise ValueError("Prompt inputs differ from the frozen diagnostic archive")
    samples = {item["sample"]["sample_id"]: item["sample"] for item in diagnostic}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    generated = read_candidates(raw / "candidates.jsonl", ids)
    scored, prefixes, tails = {}, {}, {}
    references = {key: samples[key]["reference_sql"] for key in ids}
    for key in ids:
        prefix = [score_candidate(item, samples[key], tokenizer) for item in generated[key][:PREFIX]]
        prefixes[key], scored[key] = prefix, list(prefix)
    batches = [ids[index:index + BATCH_SIZE] for index in range(0, len(ids), BATCH_SIZE)]
    if any(len(batch) != BATCH_SIZE for batch in batches):
        raise ValueError("Diagnostic input does not form complete batches")
    allocations, allocation_sha = seal_allocations(batches, prefixes, references)
    check = sha256(json.dumps(
        allocations, ensure_ascii=False, indent=2, sort_keys=True).encode()).hexdigest()
    if check != allocation_sha:
        raise ValueError("Allocation seal changed before tail scoring")
    for key in ids:
        tail = [score_candidate(item, samples[key], tokenizer) for item in generated[key][PREFIX:]]
        tails[key] = tail
        scored[key].extend(tail)
    replay_summary = replay_metrics(batches, prefixes, tails, allocations["batches"], references)
    check = sha256(json.dumps(
        allocations, ensure_ascii=False, indent=2, sort_keys=True).encode()).hexdigest()
    if check != allocation_sha:
        raise ValueError("Allocation seal changed after tail scoring")
    fixed = {
        key: {"rewards": [item["record"]["reward"] for item in scored[key][:FIXED]],
              "advantages": advantage([item["record"]["reward"] for item in scored[key][:FIXED]]),
              "generated_tokens": [item["record"]["generated_tokens"] for item in scored[key][:FIXED]]}
        for key in ids
    }
    all_groups = [scored[key] for key in ids]
    fixed_groups = [scored[key][:FIXED] for key in ids]
    prefix_groups = {
        str(size): question_summary([scored[key][:size] for key in ids])
        for size in (PREFIX, FIXED, EXPANDED)
    }
    by_database, by_layer = defaultdict(list), defaultdict(list)
    for key in ids:
        by_database[samples[key]["database"]["db_id"]].append(scored[key])
        by_layer[difficulty(samples[key]["reference_sql"])].append(scored[key])
    summary = {
        "fixed_group": question_summary(fixed_groups),
        "six_candidates": question_summary(all_groups),
        "prefixes": prefix_groups,
        "input_tokens": length_summary([len(row["input_ids"]) for row in prompt_rows]),
        "execution_triggers": {
            "spider_comparator": sum(
                pair[0]["record"]["reward"] == pair[1]["record"]["reward"] == 0
                and pair[0]["result"] is not None and pair[1]["result"] is not None
                and not pair[0]["result"].truncated and not pair[1]["result"].truncated
                and compare_results("spider", pair[0]["result"], pair[1]["result"],
                                    reference_sql=references[key]) is False
                for key, pair in prefixes.items()),
            "bird_comparator": sum(
                pair[0]["record"]["reward"] == pair[1]["record"]["reward"] == 0
                and pair[0]["result"] is not None and pair[1]["result"] is not None
                and not pair[0]["result"].truncated and not pair[1]["result"].truncated
                and compare_results("bird", pair[0]["result"], pair[1]["result"],
                                    reference_sql=references[key]) is False
                for key, pair in prefixes.items()),
        },
        "by_database": {db: question_summary(groups) for db, groups in sorted(by_database.items())},
        "by_difficulty": {layer: question_summary(groups) for layer, groups in sorted(by_layer.items())},
        "fixed_advantages": {
            "groups_with_positive_advantage": sum(any(value > 0 for value in group["advantages"])
                                                  for group in fixed.values()),
            "groups_with_negative_advantage": sum(any(value < 0 for value in group["advantages"])
                                                  for group in fixed.values()),
            "positive_entries": sum(value > 0 for group in fixed.values() for value in group["advantages"]),
            "negative_entries": sum(value < 0 for group in fixed.values() for value in group["advantages"]),
            "zero_advantage_groups": sum(len(set(group["rewards"])) == 1 for group in fixed.values()),
        },
        "replay": replay_summary, "sampling_run": metadata,
        "diagnostic_sha256": sha256_file(diagnostic_path), "allocation_seal_sha256": allocation_sha,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "allocations.json").write_text(json.dumps(
        allocations, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    predictions = [item["record"] for key in ids for item in scored[key]]
    (output / "predictions.jsonl").write_text("".join(
        json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in predictions))
    (output / "fixed_advantages.jsonl").write_text("".join(
        json.dumps({"sample_id": key, **value}, separators=(",", ":")) + "\n" for key, value in fixed.items()))
    (output / "candidates.jsonl").write_bytes((raw / "candidates.jsonl").read_bytes())
    (output / "run.json").write_bytes((raw / "run.json").read_bytes())
    (output / "summary.json").write_text(json.dumps(
        summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.raw, args.out)


if __name__ == "__main__":
    main()

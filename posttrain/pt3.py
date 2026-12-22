"""Audit Spider feedback and verify the frozen PT3 plan without model inference."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from random import Random

import sqlglot
from sqlglot import exp
from transformers import AutoTokenizer

from data.convert_datasets import ROOT, sha256_file
from posttrain import pt3_replay as replay, spider
from posttrain.base_report import tags
from posttrain.check_protocol import LOCK as PROTOCOL_LOCK, check_settings
from posttrain.protocol import EXECUTION, MODEL, PromptTooLong, make_prompt, score
from posttrain.sft_data import Excluded, encode, target_sql
from runtime.schema_retrieval import SchemaIndex


LOCK = Path(__file__).with_name("pt3.lock.json")
SEED = 42
PRECHECK_PER_HALF = 64
TRAIN_LIMIT = 512
STAGES = ("feedback", "deduplicated", "nonempty", "stable_order", "reference_replay", "supervised_target")
UNSTABLE_FUNCTIONS = {
    "current_date", "current_time", "current_timestamp", "date", "datetime", "julianday",
    "time", "strftime", "unixepoch", "timediff", "random", "rand", "randomblob", "group_concat",
}


def fingerprint(value) -> str:
    return sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def order_exclusion(sql: str) -> str | None:
    tree = sqlglot.parse_one(sql, read="sqlite")
    if tree.find(exp.Order, exp.Limit, exp.Offset, exp.Window) or "order by" in sql.lower():
        return "ordering_limit_or_window"
    for function in tree.find_all(exp.Func):
        name = function.name if isinstance(function, exp.Anonymous) else function.sql_name()
        if name.lower() in UNSTABLE_FUNCTIONS:
            return "time_or_unstable_function"
    return None


def audit_feedback(rows, tokenizer, expected_prompt_sha256):
    indexes, prompts = {}, {}
    prompt_digest = sha256()
    for row in rows:
        db = row["database"]["db_id"]
        key = row["sample_id"]
        if db not in indexes:
            indexes[db] = SchemaIndex(row["schema"])
        try:
            prompt = make_prompt(row["question"], indexes[db], tokenizer)
        except PromptTooLong as exc:
            raise ValueError(f"Locked feedback input no longer fits: {key}") from exc
        prompts[key] = prompt
        prompt_digest.update(f"{key} {prompt.sha256}\n".encode())
    if prompt_digest.hexdigest() != expected_prompt_sha256:
        raise ValueError("Feedback prompts differ from PT1-2")

    by_stage = defaultdict(list)
    excluded, eligible, targets = {}, {}, {}
    canonical = {}
    for row in sorted(rows, key=lambda row: row["sample_id"]):
        key = row["sample_id"]
        canonical_key = spider.sql_key(row)
        sql = row["reference_sql"]
        by_stage["feedback"].append(row)
        if canonical_key in canonical:
            excluded[key] = {"reason": "duplicate_sql", "representative": canonical[canonical_key]}
            continue
        canonical[canonical_key] = key
        by_stage["deduplicated"].append(row)
        result_rows = row["reference_result"]["rows"]
        if not result_rows:
            excluded[key] = {"reason": "empty_reference"}
            continue
        by_stage["nonempty"].append(row)
        reason = order_exclusion(sql)
        if reason:
            excluded[key] = {"reason": reason}
            continue
        by_stage["stable_order"].append(row)
        prompt = prompts[key]
        if len(result_rows) > EXECUTION["max_rows"]:
            excluded[key] = {"reason": "reference_row_budget"}
            continue
        status = score(row, sql, finish_reason="stop", prompt_sha256=prompt.sha256)["status"]
        if status != "correct":
            excluded[key] = {"reason": f"reference_{status}"}
            continue
        by_stage["reference_replay"].append(row)
        try:
            target = target_sql(sql, row["schema"])
            encoded = encode(prompt, target, tokenizer)
        except Excluded as exc:
            excluded[key] = {"reason": f"target_{exc}"}
            continue
        status = score(row, target, finish_reason="stop", prompt_sha256=prompt.sha256)["status"]
        if status != "correct":
            excluded[key] = {"reason": f"target_{status}"}
            continue
        by_stage["supervised_target"].append(row)
        eligible[key] = canonical_key
        targets[key] = [target, encoded["labels"][len(prompt.input_ids):]]

    if len(eligible) + len(excluded) != len(rows):
        raise ValueError("Feedback audit accounting mismatch")
    report = {
        "stages": {stage: composition(by_stage[stage]) for stage in STAGES},
        "excluded_counts": Counter(entry["reason"] for entry in excluded.values()),
        "exclusions": excluded,
        "prompt_sha256": expected_prompt_sha256,
        "eligible_targets_sha256": fingerprint(targets),
    }
    return eligible, report


def composition(rows) -> dict:
    counts = Counter(r["database"]["db_id"] for r in rows)
    features = Counter()
    for row in rows:
        features.update(tags(row["reference_sql"]) or ["none_of_listed_features"])
    return {"rows": len(rows), "by_database": counts, "features": features}


def round_robin(databases, pools):
    queues = [deque(pools[db]) for db in databases if pools[db]]
    while queues:
        active = []
        for queue in queues:
            yield queue.popleft()
            if queue:
                active.append(queue)
        queues = active


def make_plan(eligible: dict[str, tuple[str, str]]) -> dict:
    if len(set(eligible.values())) != len(eligible):
        raise ValueError("Eligible rows contain repeated same-database SQL")
    pools = defaultdict(list)
    for key, (db, _) in sorted(eligible.items()):
        pools[db].append(key)
    rng = Random(SEED)
    databases = sorted(pools)
    rng.shuffle(databases)
    for db in databases:
        rng.shuffle(pools[db])
    groups = {}
    for half, dbs in (("diagnostic", databases[::2]), ("holdout", databases[1::2])):
        members = list(islice(round_robin(dbs, pools), PRECHECK_PER_HALF))
        if len(members) != PRECHECK_PER_HALF:
            raise ValueError(f"PT3 {half} needs {PRECHECK_PER_HALF} questions, found {len(members)}")
        groups[half] = members
    precheck = set(groups["diagnostic"]) | set(groups["holdout"])
    remainder = {db: [key for key in pools[db] if key not in precheck] for db in databases}
    training = list(islice(round_robin(databases, remainder), TRAIN_LIMIT))
    training = training[:len(training) // replay.BATCH_SIZE * replay.BATCH_SIZE]
    if not training:
        raise ValueError(f"PT3 has fewer than {replay.BATCH_SIZE} training questions after precheck")
    groups["train"] = training
    assigned = precheck | set(training)
    plan = {}
    for group, keys in groups.items():
        plan[group] = {
            "by_database": Counter(eligible[key][0] for key in keys),
            "batches": [keys[i:i + replay.BATCH_SIZE] for i in range(0, len(keys), replay.BATCH_SIZE)],
        }
    plan["unused_eligible"] = sorted(eligible.keys() - assigned)
    plan["shuffled_databases"] = databases
    return plan


def budget(plan):
    half_batches = len(plan["diagnostic"]["batches"])
    precheck_questions = 2 * half_batches * replay.BATCH_SIZE
    training_batches = len(plan["train"]["batches"])
    generated = precheck_questions * replay.EXPANDED_SIZE
    per_half = half_batches * replay.BATCH_COMPLETIONS
    per_train_arm = training_batches * replay.BATCH_COMPLETIONS
    return {
        "batch_questions": replay.BATCH_SIZE,
        "fixed_candidates_per_question": replay.FIXED_SIZE,
        "adaptive_prefix_per_question": replay.PREFIX_SIZE,
        "adaptive_expanded_candidates_per_question": replay.EXPANDED_SIZE,
        "adaptive_expanded_questions": replay.EXPANDED_QUESTIONS,
        "completions_per_batch": replay.BATCH_COMPLETIONS,
        "max_new_tokens_per_candidate": replay.MAX_NEW_TOKENS,
        "precheck_generation": {"completions": generated, "max_new_tokens": generated * replay.MAX_NEW_TOKENS},
        "replay_per_half_per_rule": {"completions": per_half, "max_new_tokens": per_half * replay.MAX_NEW_TOKENS},
        "train_per_arm_per_seed": {
            "batches": training_batches, "completions": per_train_arm,
            "max_new_tokens": per_train_arm * replay.MAX_NEW_TOKENS,
        },
    }


def build() -> dict:
    check_settings()
    rows = spider.load_split("feedback")
    protocol = json.loads(PROTOCOL_LOCK.read_text())
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    eligible, audit = audit_feedback(rows, tokenizer, protocol["prompts"]["feedback"]["ordered_sha256"])
    plan = make_plan(eligible)
    batch_count = len(plan["diagnostic"]["batches"]) + len(plan["holdout"]["batches"])
    permutations = [
        [replay.tie_order(seed, batch_index) for batch_index in range(batch_count)]
        for seed in replay.REPLAY_SEEDS
    ]
    return {
        "version": 1, "split": "feedback", "selection_seed": SEED, "plan": plan,
        "spider_lock_sha256": sha256_file(spider.LOCK), "protocol_lock_sha256": sha256_file(PROTOCOL_LOCK),
        "code_sha256": {path: sha256_file(ROOT / path) for path in (
            "posttrain/pt3.py", "posttrain/pt3_replay.py", "posttrain/spider.py", "posttrain/check_protocol.py",
            "posttrain/sft_data.py", "posttrain/base_report.py", "tests/test_pt3.py",
        )},
        "replay_seeds": list(replay.REPLAY_SEEDS),
        "precheck_tie_orders_sha256": fingerprint(permutations),
        "budget": budget(plan), "audit": audit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-lock", action="store_true", help="Print a rebuilt plan without updating the lock")
    args = parser.parse_args()
    rebuilt = json.dumps(build(), indent=2, sort_keys=True) + "\n"
    if args.print_lock:
        print(rebuilt, end="")
    elif rebuilt != LOCK.read_text():
        raise ValueError("PT3 plan drift. Compare --print-lock with pt3.lock.json.")
    else:
        print("Verified feedback audit, disjoint precheck databases, batch budgets and replay permutations.")
        print(sha256_file(LOCK))


if __name__ == "__main__":
    main()

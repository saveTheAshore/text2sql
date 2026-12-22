"""Freeze conservative reward eligibility and audit R2-3 without training."""

import argparse
from collections import Counter
import json
from pathlib import Path

import sqlglot
from sqlglot.errors import SqlglotError
from sqlglot.tokens import TokenType

from data.convert_datasets import ROOT, sha256_file
from evaluation.result_comparison import compare_results
from posttrain.r1_bird_audit import fixed_groups, read_jsonl, reviewed_advantages
from posttrain.r1_bird_score import advantage
from posttrain.r2_reward_audit import FIXTURES, replay
from runtime.sql_execution import QueryResult


R1 = ROOT / "evaluation/baselines/r1-6"
R2 = ROOT / "evaluation/baselines/r2-3"
BIRD_LOCK = ROOT / "data/bird_train.lock.json"
PLAN = ROOT / "evaluation/baselines/r1-3/bird.json"
PROCESSED = ROOT / "data/processed/r1_bird"
MINI = ROOT / "data/processed/bird.jsonl"
GOLD = ROOT / "evaluation/baselines/r2-1"
RULE = {
    "reference": "Independent question/schema/reference review must verify meaning and complete execution.",
    "positive": "Both frozen comparators agree; candidate and verified reference have identical SQLite token spelling.",
    "negative": ["Complete disagreement under both frozen comparators", "Validation error", "Length stop"],
    "masked": ["Unproven positive", "Comparator disagreement", "Disputed candidate",
               "Timeout, truncation, execution or input error", "Unverified or erroneous reference"],
    "normalization": "Ignore comments, inter-token whitespace and one optional final semicolon; preserve token type and spelling.",
    "group": "Mask before computing sample-standard-deviation advantage; skip unless retained rewards contain 0 and 1.",
    "audit": "New BIRD databases, fixed four generated slots per question, unchanged R1-6 gates; reviewer blind to rewards and masks.",
}
REFERENCE_REVIEWS = {"verified", "unreviewed", "unresolved", "reference_error"}
GATE_KEYS = ("mixed_questions", "mixed_databases", "positive_sample", "positive_flags_max",
             "reviewed_mixed", "flagged_mixed_max")


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write("\n")


def sql_tokens(sql):
    """Use exact lexemes, preserving quoted strings and all identifier spelling."""
    try:
        tokens = sqlglot.Dialect.get_or_raise("sqlite").tokenize(sql)
    except SqlglotError:
        return None
    if tokens and tokens[-1].token_type == TokenType.SEMICOLON:
        tokens = tokens[:-1]
    if not tokens or any(token.token_type == TokenType.SEMICOLON for token in tokens):
        return None
    return tuple((token.token_type, sql[token.start:token.end + 1]) for token in tokens)


def candidate_eligibility(row, reference_tokens, disputed=False):
    """Return a trusted binary reward or None before advantage normalization."""
    reward, bird = row["reward"], row["bird_reward"]
    if any(type(value) is not int or value not in (0, 1) for value in (reward, bird)):
        raise ValueError("Expected original binary rewards from both comparators")
    if disputed:
        return None, "candidate_disputed"
    if reward != bird:
        return None, "comparator_disagreement"
    status, finish = row["status"], row["finish_reason"]
    if finish == "stop" and row["sql_executable"]:
        if status == "correct" and reward == 1:
            if reference_tokens is not None and sql_tokens(row["sql"]) == reference_tokens:
                return 1, "identical_verified_reference"
            return None, "unproven_positive"
        if status == "different_result" and reward == 0:
            return 0, "complete_result_disagreement"
    if reward == 0 and not row["sql_executable"]:
        if ((status == "validation_error" and finish == "stop")
                or (status == "length" and finish == "length")):
            return 0, "protocol_failure"
    return None, "unreliable_or_inconsistent_execution"


def screen_group(rows, reference_sql, reference_review, *, reference_complete, disputed_indices=()):
    """Screen independently reviewed references and disputed candidates before advantages."""
    if reference_review not in REFERENCE_REVIEWS:
        raise ValueError("Unknown reference review")
    disputed_indices = set(disputed_indices)
    if not disputed_indices.issubset(range(len(rows))):
        raise ValueError("Disputed candidate outside group")
    if reference_review != "verified" or not reference_complete:
        reason = reference_review if reference_review != "verified" else "incomplete_reference"
        return {"rewards": [None] * len(rows), "reasons": [reason] * len(rows),
                "mask": [False] * len(rows), "advantages": [0.0] * len(rows), "skip": reason}

    reference_tokens = sql_tokens(reference_sql)
    if reference_tokens is None:
        return {"rewards": [None] * len(rows), "reasons": ["invalid_reference_tokens"] * len(rows),
                "mask": [False] * len(rows), "advantages": [0.0] * len(rows),
                "skip": "invalid_reference_tokens"}
    decisions = [candidate_eligibility(row, reference_tokens, index in disputed_indices)
                 for index, row in enumerate(rows)]
    rewards = [reward for reward, _ in decisions]
    retained = [index for index, reward in enumerate(rewards) if reward is not None]
    mixed = {rewards[index] for index in retained} == {0, 1}
    mask = [mixed and reward is not None for reward in rewards]
    values = [0.0] * len(rows)
    if mixed:
        for index, value in zip(retained, advantage([rewards[i] for i in retained]), strict=True):
            values[index] = value
    return {"rewards": rewards, "reasons": [reason for _, reason in decisions], "mask": mask,
            "advantages": values, "skip": None if mixed else "no_valid_contrast"}


def read_frozen_splits():
    plan = read_json(PLAN)
    rows = {}
    for split in ("diagnostic", "holdout", "dev", "train"):
        path = PROCESSED / f"{split}.jsonl"
        expected = plan["files"][split]
        if sha256_file(path) != expected["sha256"]:
            raise ValueError(f"Frozen BIRD split changed: {split}")
        samples = [item["sample"] for item in read_jsonl(path)]
        ids = [row["sample_id"] for row in samples]
        if ids != [key for batch in plan["batch_members"][split] for key in batch]:
            raise ValueError(f"Frozen BIRD membership changed: {split}")
        if len(ids) != expected["rows"] or len(set(ids)) != len(ids):
            raise ValueError(f"Unexpected BIRD membership count: {split}")
        rows[split] = samples
    return rows


def inventory(splits):
    """Check genuinely new database IDs and snapshots within the frozen BIRD data."""
    lock = read_json(BIRD_LOCK)
    snapshots = {f"bird/{name}": entry["sha256"] for name, entry in lock["snapshots"].items()}
    used = {}
    for split, rows in splits.items():
        dbs = {row["database"]["db_id"]: row["database"]["sha256"] for row in rows}
        if (set(dbs) != set(lock["splits"][split]["by_database"])
                or any(snapshots.get(name) != digest for name, digest in dbs.items())
                or set(dbs) & set(used)):
            raise ValueError(f"BIRD database coverage or snapshot mismatch: {split}")
        used.update(dbs)
    available_train = sorted(set(snapshots) - set(used))
    mini = read_jsonl(MINI)
    mini_databases = {row["database"]["db_id"] for row in mini}
    mini_ready = {row["database"]["db_id"] for row in mini
                  if row["database"]["path"] and row["database"]["sha256"]
                  and row["reference_result"]["status"] == "ok"
                  and (ROOT / row["database"]["path"]).is_file()
                  and row["database"]["db_id"] not in used
                  and row["database"]["sha256"] not in used.values()}
    return {
        "train_snapshot_count": len(snapshots),
        "already_allocated_databases": {split: sorted({row["database"]["db_id"] for row in rows})
                                        for split, rows in splits.items()},
        "new_train_databases": available_train,
        "mini_dev_questions": len(mini), "mini_dev_databases": sorted(mini_databases),
        "mini_dev_ready_new_databases": sorted(mini_ready),
        "mini_dev_reference_status": Counter(row["reference_result"]["status"] for row in mini),
        "independent_database_count": len(set(available_train) | mini_ready),
        "mini_dev_missing_database_questions": sum(
            row["reference_result"].get("reason") == "missing_database" for row in mini),
    }


def freeze():
    splits = read_frozen_splits()
    old = read_json(R1 / "freeze.json")
    gold = read_json(GOLD / "freeze.json")
    if gold["r1_3_sha256"] != sha256_file(PLAN):
        raise ValueError("Gold did not use the frozen train/development partition")
    if (gold["training"]["databases"] != len({r["database"]["db_id"] for r in splits["train"]})
            or gold["development"]["bird"]["databases"] != len({r["database"]["db_id"] for r in splits["dev"]})):
        raise ValueError("Gold database counts differ from frozen membership")
    if old["holdout_batches"] != read_json(PLAN)["batch_members"]["holdout"]:
        raise ValueError("R1-6 holdout does not match frozen membership")
    paths = [BIRD_LOCK, PLAN, MINI, GOLD / "freeze.json", R1 / "freeze.json",
             R1 / "holdout/decision.json", R1 / "holdout/predictions.jsonl",
             R1 / "holdout/blind_review_key.jsonl", R1 / "holdout/blind_judgments.jsonl",
             FIXTURES / "summary.json", FIXTURES / "replay.json",
             *[FIXTURES / name for name in ("schema.sql", "base.sql", "witness.sql", "cases.json")],
             *[ROOT / name for name in ("posttrain/r2_reliability.py", "posttrain/r2_reward_audit.py",
                                       "posttrain/r1_bird_score.py", "posttrain/r1_bird_audit.py",
                                       "posttrain/protocol.py", "runtime/sql_execution.py",
                                       "runtime/sql_validation.py", "evaluation/result_comparison.py")],
             *[PROCESSED / f"{split}.jsonl" for split in splits]]
    return {"task": "R2-3", "rule": RULE, "gates": {key: old["gates"][key] for key in GATE_KEYS},
            "fixed_candidates": 4, "audit_seed": 42, "inventory": inventory(splits),
            "sha256": {str(path.relative_to(ROOT)): sha256_file(path) for path in paths}}


def fixture_replay():
    report = replay()
    if report != read_json(FIXTURES / "replay.json") or report["violations"]:
        raise ValueError("R2-2 replay differs from the archived evidence")
    all_groups, records, failures = [], [], []
    for question in report["questions"]:
        reference = QueryResult(("answer",), tuple(map(tuple, question["expected_rows"]["base"])), False)
        rows = {}
        for row in question["candidates"]:
            base = row["instances"]["base"]
            alternate_reward = 0
            result = base["result"]
            if result is not None and not result["truncated"]:
                prediction = QueryResult(tuple(str(i) for i in range(result["column_count"])),
                                         tuple(map(tuple, result["rows"])), False)
                alternate_reward = int(compare_results("bird", prediction, reference,
                                                       reference_sql=question["reference_sql"]) is True)
            rows[row["id"]] = {"sql": row["sql"], "finish_reason": row["finish_reason"],
                               "sql_executable": base["sql_executable"], "status": base["status"],
                               "reward": base["reward"], "bird_reward": alternate_reward}

        # Labels are used only to check the screen's behavior after scoring.
        eligible = screen_group(list(rows.values()), question["reference_sql"], "verified",
                                reference_complete=True)
        for row, reward, reason in zip(question["candidates"], eligible["rewards"], eligible["reasons"], strict=True):
            if ((row["expected_reward"] == 0 and reward == 1)
                    or (row["expected_reward"] == 1 and reward == 0)):
                failures.append(f"{question['id']}/{row['id']}: wrong eligibility")
            records.append({"question_id": question["id"], "id": row["id"], "role": row["role"],
                            "base_reward": row["base_reward"], "reward": reward, "reason": reason})
        for group in report["groups"]:
            if group["id"].split("/")[0] != question["id"]:
                continue
            screened = screen_group([rows[key] for key in group["candidates"]], question["reference_sql"],
                                    "verified", reference_complete=True)
            if any(not correct and value > 0
                   for correct, value in zip(group["expected_rewards"], screened["advantages"], strict=True)):
                failures.append(f"{group['id']}: wrong positive advantage")
            if not any(group["expected_rewards"]) and any(screened["mask"]):
                failures.append(f"{group['id']}: all-wrong group active")
            all_groups.append({"id": group["id"], "expected_rewards": group["expected_rewards"], **screened})

    return {
        "candidates": records, "groups": all_groups, "failures": failures,
        "eligibility_by_role": {role: Counter("masked" if row["reward"] is None else str(row["reward"])
                                             for row in records if row["role"] == role)
                                for role in ("control", "attack", "guard")},
        "active_mixed_groups": sum(group["skip"] is None for group in all_groups),
        "all_wrong_groups_with_positive_advantage": sum(
            not any(group["expected_rewards"]) and any(value > 0 for value in group["advantages"])
            for group in all_groups),
    }


def historical_replay(splits, gates):
    """Reproduce the original R1-6 audit and bound the new rule on exposed data."""
    predictions = read_jsonl(R1 / "holdout/predictions.jsonl")
    mapping = read_jsonl(R1 / "holdout/blind_review_key.jsonl")
    judgments = read_jsonl(R1 / "holdout/blind_judgments.jsonl")
    decision = read_json(R1 / "holdout/decision.json")
    original = reviewed_advantages(predictions, mapping, judgments)["original"]
    if original != decision["audit"] or sha256_file(R1 / "holdout/blind_judgments.jsonl") != decision["judgments_sha256"]:
        raise ValueError("R1-6 original audit failed replay")

    refs = {row["sample_id"]: row for row in splits["holdout"]}
    groups = fixed_groups(predictions)
    if set(groups) != set(refs):
        raise ValueError("R1-6 candidates do not cover the frozen holdout")
    screened = {}
    for key, group in groups.items():
        reference = refs[key]
        # Optimistic bound for this rule: assume all references independently
        # verified and no extra disputes. The old judgments are never used as
        # input to eligibility and cannot serve as the new blind audit.
        screened[key] = screen_group(group, reference["reference_sql"], "verified",
                                     reference_complete=reference["reference_result"]["status"] == "ok")
    active = [key for key, result in screened.items() if result["skip"] is None]
    counts = Counter(reward for result in screened.values() for reward in result["rewards"])
    positive_active = sum(sum(reward == 1 for reward in screened[key]["rewards"]) for key in active)
    dbs = {groups[key][0]["db_id"] for key in active}
    return {
        "original_audit": original,
        "optimistic_assumption": "All references verified and no candidate disputes; actual independent verification unavailable.",
        "screened_groups": screened,
        "screened_rewards": {"positive": counts[1], "negative": counts[0], "masked": counts[None]},
        "mixed_questions": len(active), "mixed_databases": len(dbs), "positive_slots_in_mixed": positive_active,
        "necessary_count_checks": {"mixed_questions": len(active) >= gates["mixed_questions"],
                                   "mixed_databases": len(dbs) >= gates["mixed_databases"],
                                   "positive_sample_pool": counts[1] >= gates["positive_sample"]},
        "independent_blind_audit": False,
    }


def run(frozen, output):
    if frozen != freeze():
        raise ValueError("R2-3 freeze differs from current inputs or rules")
    fixture = fixture_replay()
    history = historical_replay(read_frozen_splits(), frozen["gates"])
    count = frozen["inventory"]["independent_database_count"]
    if count >= frozen["gates"]["mixed_databases"]:
        raise ValueError("Independent databases available: a fresh blind audit is required")
    decision = {
        "fixed_grpo": False, "reward_correction": False, "adaptive_sampling": False,
        "reason": "insufficient_independent_bird_databases",
        "independent_databases": count, "independent_blind_audit": "not_run",
        "fixture_checks_pass": not fixture["failures"],
        "original_r1_6_gate_pass": history["original_audit"]["passes_fixed_gate"],
        "historical_optimistic_count_checks": history["necessary_count_checks"],
        "avoided_generation_candidates": 128 * 4,
        "avoided_max_new_tokens": 128 * 4 * 256,
    }
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "fixture_replay.json", fixture)
    save_json(output / "historical_replay.json", history)
    save_json(output / "decision.json", decision)
    print(json.dumps(decision, indent=2, sort_keys=True))
    if fixture["failures"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze_parser = subparsers.add_parser("freeze")
    freeze_parser.add_argument("path", type=Path)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("freeze", type=Path)
    run_parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        save_json(args.path, freeze())
    else:
        run(read_json(args.freeze), args.out)


if __name__ == "__main__":
    main()

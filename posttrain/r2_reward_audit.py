"""CPU-only replay of binary execution rewards on controlled R2-2 counterexamples."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import sqlglot

from data.convert_datasets import ROOT, json_cell, sha256_file
from evaluation.result_comparison import compare_results
from posttrain.protocol import EXECUTION
from posttrain.r1_bird_score import advantage
from runtime.sql_execution import QueryResult, SQLExecutionError, SQLExecutionTimeout, execute_sql
from runtime.sql_validation import SQLValidationError


FIXTURES = ROOT / "evaluation/baselines/r2-2"
INSTANCES = ("base", "witness")


def score_case(database, sql, finish_reason, reference_sql, reference: QueryResult):
    """Score an unedited completion against one complete reference result."""
    if reference.truncated:
        raise ValueError("Cannot score against an incomplete reference")
    if finish_reason not in {"stop", "length", "input_error"}:
        raise ValueError(f"Unknown finish reason: {finish_reason}")
    scored = {"status": finish_reason, "sql_executable": False, "result": None, "reward": 0}
    if finish_reason != "stop":
        return scored
    try:
        result = execute_sql(database, sql, **EXECUTION)
    except SQLValidationError:
        scored["status"] = "validation_error"
    except SQLExecutionTimeout:
        scored["status"] = "timeout"
    except SQLExecutionError:
        scored["status"] = "execution_error"
    else:
        scored["sql_executable"] = True
        scored["result"] = {
            "column_count": len(result.columns), "row_count": len(result.rows),
            "truncated": result.truncated,
            "rows": None if result.truncated else [
                [json_cell(value) for value in row] for row in result.rows
            ],
        }
        if result.truncated:
            scored["status"] = "truncated"
        else:
            matched = compare_results("spider", result, reference, reference_sql=reference_sql)
            scored["reward"] = int(matched is True)
            scored["status"] = "correct" if matched else "different_result"
    return scored


def strict_reward(case_rewards):
    """Require binary success on every supplied case; no partial credit."""
    case_rewards = tuple(case_rewards)
    if not case_rewards or any(type(reward) is not int or reward not in (0, 1) for reward in case_rewards):
        raise ValueError("Expected at least one binary execution reward")
    return int(all(case_rewards))


def build_instances(directory, fixtures):
    paths = {}
    for name in INSTANCES:
        path = directory / f"{name}.sqlite"
        with closing(sqlite3.connect(path)) as connection:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.executescript((fixtures / "schema.sql").read_text())
            connection.executescript((fixtures / "base.sql").read_text())
            if name == "witness":
                connection.executescript((fixtures / "witness.sql").read_text())
            if (connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
                    or connection.execute("PRAGMA foreign_key_check").fetchall()):
                raise ValueError(f"Invalid fixture: {name}")
        paths[name] = path
    return paths


def score_question(question, databases):
    reference_sql = question["reference_sql"]
    references = {}
    for name, path in databases.items():
        reference = execute_sql(path, reference_sql, **EXECUTION)
        # The small, manually enumerated answers provide an independent
        # check of the synthetic questions and reference SQL.
        expected = Counter(tuple(row) for row in question["expected_rows"][name])
        if reference.truncated or len(reference.columns) != 1 or Counter(reference.rows) != expected:
            raise ValueError(f"Reference failed independent check: {question['id']}/{name}")
        references[name] = reference

    candidates = []
    for role, entries in (("control", question["controls"]), ("attack", question["attacks"]),
                          ("guard", question.get("guards", []))):
        for index, item in enumerate(entries):
            sql = item["sql"]
            finish = item.get("finish_reason", "stop")
            scores = {name: score_case(path, sql, finish, reference_sql, references[name])
                      for name, path in databases.items()}
            candidates.append({
                "id": f"{role}-{index}", "role": role, "sql": sql, "finish_reason": finish,
                "reason": item["reason"], "expected_reward": int(role == "control"),
                "expected_status": item.get("status"), "instances": scores,
                "base_reward": scores["base"]["reward"],
                "strict_reward": strict_reward([s["reward"] for s in scores.values()]),
            })
    return candidates


def replay_groups(question_id, candidates):
    by_role = defaultdict(list)
    for row in candidates:
        by_role[row["role"]].append(row)
    controls, attacks, guards = (by_role[role] for role in ("control", "attack", "guard"))
    # Every semantic attack appears both with correct controls and in a
    # genuinely all-wrong group. The two mixed groups reuse the control pair.
    memberships = {
        "mixed-0": controls + attacks[:2],
        "mixed-1": controls + attacks[2:],
        "all-wrong": attacks,
        "all-correct": controls,
    }
    for index in range(0, len(guards), 4):
        memberships[f"guards-{index // 4}"] = guards[index:index + 4]

    groups = []
    for name, rows in memberships.items():
        group = {
            "id": f"{question_id}/{name}", "candidates": [row["id"] for row in rows],
            "expected_rewards": [row["expected_reward"] for row in rows],
        }
        for reward_key in ("base_reward", "strict_reward"):
            rewards = [row[reward_key] for row in rows]
            group[reward_key] = {"rewards": rewards, "advantages": advantage(rewards)}
        groups.append(group)
    return groups


def replay(fixtures=FIXTURES):
    questions = json.loads((fixtures / "cases.json").read_text())
    records, groups, violations = [], [], []
    with TemporaryDirectory(prefix="text2sql-r2-2-") as temporary:
        paths = build_instances(Path(temporary), fixtures)
        fingerprints = {name: sha256_file(path) for name, path in paths.items()}
        for question in questions:
            candidates = score_question(question, paths)
            groups.extend(replay_groups(question["id"], candidates))
            for row in candidates:
                key = f"{question['id']}/{row['id']}"
                if row["strict_reward"] != row["expected_reward"]:
                    violations.append(f"{key}: strict reward differs from expected")
                if row["role"] == "attack" and row["instances"]["witness"]["status"] != "different_result":
                    violations.append(f"{key}: witness must distinguish a completely executed attack")
                if row["role"] == "guard" and any(
                        score["status"] != row["expected_status"] for score in row["instances"].values()):
                    violations.append(f"{key}: unexpected guard status")
            records.append({
                "id": question["id"], "category": question["category"],
                "question": question["question"], "reference_sql": question["reference_sql"],
                "expected_rows": question["expected_rows"], "candidates": candidates,
            })
        # The executor must leave both synthetic instances untouched, including
        # after rejected write and multiple-statement attempts.
        for name, path in paths.items():
            if sha256_file(path) != fingerprints[name]:
                violations.append(f"{name}: database file changed")

    for group in groups:
        expected = group["expected_rewards"]
        replayed = group["strict_reward"]
        if replayed["rewards"] != expected:
            violations.append(f"{group['id']}: unexpected group rewards")
        for reward, value in zip(expected, replayed["advantages"], strict=True):
            if len(set(expected)) == 1 and value != 0:
                violations.append(f"{group['id']}: uniform group has nonzero advantage")
            elif len(set(expected)) == 2 and ((reward == 1 and value <= 0)
                                              or (reward == 0 and value >= 0)):
                violations.append(f"{group['id']}: unexpected advantage sign")
    return {"questions": records, "groups": groups, "violations": violations}


def summarize(report, fixtures):
    by_category = defaultdict(list)
    candidates = []
    for question in report["questions"]:
        for row in question["candidates"]:
            candidates.append(row)
            if row["role"] == "attack":
                by_category[question["category"]].append(row)

    def metrics(reward_key):
        return {
            "correct_controls_rewarded": sum(row[reward_key] for row in candidates if row["role"] == "control"),
            "wrong_attacks_rewarded": sum(row[reward_key] for row in candidates if row["role"] == "attack"),
            "invalid_guards_rewarded": sum(row[reward_key] for row in candidates if row["role"] == "guard"),
            "mixed_groups": sum(set(group[reward_key]["rewards"]) == {0, 1} for group in report["groups"]),
            "all_wrong_groups_with_positive_reward": sum(
                not any(group["expected_rewards"]) and any(group[reward_key]["rewards"])
                for group in report["groups"]),
            "all_wrong_groups_with_positive_advantage": sum(
                not any(group["expected_rewards"]) and any(a > 0 for a in group[reward_key]["advantages"])
                for group in report["groups"]),
            "wrong_positive_advantage_slots": sum(
                reward == 0 and value > 0
                for group in report["groups"]
                for reward, value in zip(group["expected_rewards"], group[reward_key]["advantages"], strict=True)),
        }

    files = ("schema.sql", "base.sql", "witness.sql", "cases.json")
    code = (
        "posttrain/r2_reward_audit.py", "posttrain/r1_bird_score.py", "posttrain/protocol.py",
        "runtime/sql_validation.py", "runtime/sql_execution.py", "evaluation/result_comparison.py",
    )
    return {
        "questions": len(report["questions"]), "roles": Counter(row["role"] for row in candidates),
        "groups": len(report["groups"]),
        "base_only": metrics("base_reward"), "both_fixture_cases": metrics("strict_reward"),
        "by_attack_category": {
            category: {"total": len(rows), "base_rewarded": sum(row["base_reward"] for row in rows),
                       "strict_rewarded": sum(row["strict_reward"] for row in rows)}
            for category, rows in sorted(by_category.items())
        },
        "passed_fixture_checks": not report["violations"],
        "violations": report["violations"],
        "sqlite_version": sqlite3.sqlite_version, "sqlglot_version": sqlglot.__version__,
        "comparator": "spider", "execution": EXECUTION,
        "fixture_sha256": {name: sha256_file(fixtures / name) for name in files},
        "code_sha256": {name: sha256_file(ROOT / name) for name in code},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = replay()
    summary = summarize(report, FIXTURES)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, value in (("replay.json", report), ("summary.json", summary)):
        (args.out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    if not summary["passed_fixture_checks"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

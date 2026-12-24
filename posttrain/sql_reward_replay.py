"""Replay selected M5-3 positive advantages on training snapshots and fixtures."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import read_json, read_rows, save_json
from posttrain.protocol import EXECUTION
from posttrain.r2_reward_audit import score_case, strict_reward
from runtime.sql_execution import execute_sql


def replay(archive):
    reviewed = read_rows(archive / "m5-3/catalog/positive_review.jsonl")
    cases = []
    with TemporaryDirectory() as work:
        for fixture in read_json(archive / "m5-4/training_fixtures.json"):
            row, = (row for row in reviewed if row["sample_id"].endswith("/" + fixture["record"]))
            if row["advantage"] <= 0 or row["candidate"]["reward"] != 1:
                raise ValueError(f"Expected a known positive advantage: {row['sample_id']}")
            database = Path(work) / (row["database"].split("/")[1] + ".sqlite")
            with closing(sqlite3.connect(database)) as connection:
                connection.execute("PRAGMA foreign_keys = ON")
                connection.executescript("\n".join(fixture["schema_and_rows"]))
            snapshot = Path(fixture["snapshot"])
            reference_sql = row["reference_sql"]
            candidates = {"archived": row["candidate"]["sql"], "equivalent_control": fixture["control_sql"]}
            scores, references = {}, {}
            for label, path in (("snapshot", snapshot), ("fixture", database)):
                reference = execute_sql(path, reference_sql, **EXECUTION)
                references[label] = [list(values) for values in reference.rows]
                scores[label] = {
                    name: score_case(path, sql, "stop", reference_sql, reference)
                    for name, sql in candidates.items()
                }
            expected_base = fixture.get("base_rows", references["snapshot"])
            if (references["snapshot"] != expected_base
                    or references["fixture"] != fixture["reference_rows"]
                    or scores["fixture"]["archived"]["result"]["rows"] != fixture["candidate_rows"]
                    or scores["fixture"]["archived"]["status"] != "different_result"
                    or scores["snapshot"]["archived"]["reward"] != 1):
                raise ValueError(f"Unexpected replay results: {row['sample_id']}")
            strict = {name: strict_reward(result[name]["reward"] for result in scores.values())
                      for name in candidates}
            if strict != {"archived": 0, "equivalent_control": 1}:
                raise ValueError(f"Unexpected binary reward: {row['sample_id']}")
            cases.append({
                "sample_id": row["sample_id"], "original_advantage": row["advantage"],
                "snapshot_sha256": sha256_file(snapshot), "reference_rows": references,
                "queries": {"reference": reference_sql, **candidates},
                "scores": scores, "strict_reward": strict,
            })
    return {"cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    save_json(args.out, replay(Path("evaluation/baselines")))

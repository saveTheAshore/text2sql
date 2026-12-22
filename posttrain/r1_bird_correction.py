"""Probe R1-6 positives on at most two deterministic SQLite variants per database."""

from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import monotonic, process_time

from data.convert_datasets import ROOT, json_cell, sha256_file
from evaluation.result_comparison import compare_results
from posttrain.pilot_instances import change, prune, schema
from posttrain.protocol import EXECUTION
from posttrain.r1_bird_audit import candidate_key, read_jsonl
from runtime.sql_execution import SQLExecutionError, execute_sql
from runtime.sql_validation import SQLValidationError


VARIANTS = (("slice", 42), ("edge_repeat", 43))
MAX_DATABASE_BYTES = 128 * 1024**2
BUILD_SECONDS = 25


def build_variant(source, destination, rule, seed):
    deadline = monotonic() + BUILD_SECONDS

    def check_backup(*_):
        if monotonic() >= deadline:
            raise ValueError("variant build exceeded deadline")

    uri = source.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as original, closing(sqlite3.connect(destination)) as db:
        original.backup(db, pages=512, progress=check_backup)
        db.set_progress_handler(lambda: monotonic() >= deadline, 1000)
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA foreign_keys=OFF")
        columns = schema(db)
        source_orphans = prune(db)
        before = db.total_changes
        change(db, columns, rule, seed)
        mutations = db.total_changes - before
        if not mutations:
            raise ValueError("no variant mutations")
        pruned = prune(db)
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("failed integrity check")
        if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise ValueError("failed foreign-key check")
        db.commit()
    return {"source_orphans_pruned": source_orphans, "mutations": mutations,
            "variant_orphans_pruned": pruned, "variant_sha256": sha256_file(destination)}


def digest(result):
    rows = [[json_cell(value) for value in row] for row in result.rows]
    return sha256(json.dumps([result.columns, rows], ensure_ascii=False).encode()).hexdigest()


def execute_complete(path, sql):
    try:
        result = execute_sql(path, sql, **EXECUTION)
    except (SQLExecutionError, SQLValidationError) as exc:
        return None, type(exc).__name__
    return (None, "truncated") if result.truncated else (result, "complete")


def probe(predictions, samples):
    started, cpu = monotonic(), process_time()
    databases = defaultdict(lambda: defaultdict(list))
    for row in predictions:
        if row["reward"] == 1:
            databases[row["db_id"]][row["sample_id"]].append(row)
    demotions, ledger = {}, []
    for db_id, questions in sorted(databases.items()):
        database = samples[next(iter(questions))]["database"]
        source = ROOT / database["path"]
        size = source.stat().st_size
        record = {"db_id": db_id, "source_sha256": database["sha256"], "source_bytes": size,
                  "positive_questions": len(questions),
                  "positive_candidates": sum(map(len, questions.values())), "attempts": []}
        ledger.append(record)
        if size > MAX_DATABASE_BYTES:
            record["skip_reason"] = "source exceeds variant size budget"
            continue
        if sha256_file(source) != database["sha256"]:
            raise ValueError(f"source database changed: {db_id}")
        for rule, seed in VARIANTS:
            start = process_time()
            attempt = {"rule": rule, "seed": seed}
            ledger[-1]["attempts"].append(attempt)
            with TemporaryDirectory(prefix="text2sql-r1-6-") as temporary:
                path = Path(temporary) / "variant.sqlite"
                try:
                    attempt.update(build_variant(source, path, rule, seed))
                except (ValueError, sqlite3.Error) as exc:
                    attempt["error"] = str(exc)
                else:
                    counts = Counter()
                    for key, rows in questions.items():
                        pending = [row for row in rows if candidate_key(row) not in demotions]
                        if not pending:
                            continue
                        reference_sql = samples[key]["reference_sql"]
                        reference, status = execute_complete(path, reference_sql)
                        if reference is None:
                            counts[f"reference_{status}"] += len(pending)
                            continue
                        for row in pending:
                            candidate, status = execute_complete(path, row["sql"])
                            if candidate is None:
                                counts[f"candidate_{status}"] += 1
                            elif compare_results("spider", candidate, reference, reference_sql=reference_sql) is False:
                                counts["difference"] += 1
                                demotions[candidate_key(row)] = {
                                    "sample_id": key, "candidate_index": row["candidate_index"],
                                    "db_id": db_id, "rule": rule, "seed": seed,
                                    "reference_result_sha256": digest(reference),
                                    "candidate_result_sha256": digest(candidate),
                                    "reference_rows": len(reference.rows), "candidate_rows": len(candidate.rows),
                                }
                            else:
                                counts["match"] += 1
                    attempt["candidate_checks"] = counts
            attempt["cpu_seconds"] = process_time() - start
    return {"size_limit_bytes": MAX_DATABASE_BYTES, "build_seconds_limit": BUILD_SECONDS,
            "databases": ledger, "demotions": list(demotions.values()),
            "cpu_seconds": process_time() - cpu, "wall_seconds": monotonic() - started}


if __name__ == "__main__":
    archive = ROOT / "evaluation/baselines"
    diagnostic = archive / "r1-6/diagnostic"
    data = read_jsonl(ROOT / "data/processed/r1_bird/diagnostic.jsonl")
    samples = {row["sample"]["sample_id"]: row["sample"] for row in data}
    report = probe(read_jsonl(archive / "r1-4/predictions.jsonl"), samples)
    with (diagnostic / "correction_probe.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")

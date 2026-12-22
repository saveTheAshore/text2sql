"""Prepare replayable, database-disjoint SynSQL candidates from a pinned release."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
import random
import re
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from sqlglot import exp, parse_one
from sqlglot.errors import ParseError

from data.convert_datasets import FORMAT_VERSION, ROOT, database_schema, json_cell, sha256_file
from posttrain.protocol import EXECUTION
from posttrain.spider import question_key
from runtime.sql_execution import SQLExecutionError, execute_sql
from runtime.sql_validation import SQLValidationError

REVISION = "cca2c84cc3b41afa6b51534762a6a3a4a420baca"
DATABASE_SHA256 = "a7ef413ae80a830b8b1c5b54a271e0c49657482fb69ae49479876b45a03dba83"
PREFIX_BYTES = 32 * 1024 * 1024
PREFIX_SHA256 = "d6773018aa8f923b4107195279495fb378630e80543a2f92a843e75a5c6f0000"
SEED = 42
DIFFICULTIES = ("Simple", "Moderate", "Complex", "Highly Complex")
QUOTAS = {"sft": 200, "grpo": 80}
DESTINATION = ROOT / "data/raw/synsql/subset-v1"
SPACE = re.compile(r"\s*")
CLOCK_FUNCTIONS = {"DATE", "TIME", "DATETIME", "JULIANDAY", "STRFTIME", "TIME_TO_STR", "UNIXEPOCH"}


def needs_runtime_state(query: exp.Expression) -> bool:
    for function in query.find_all(exp.Func):
        name = function.name.upper() if isinstance(function, exp.Anonymous) else function.sql_name()
        if name in {"CURRENT_DATE", "CURRENT_TIME", "CURRENT_TIMESTAMP", "RAND", "RANDOM",
                    "RANDOMBLOB", "CHANGES", "TOTAL_CHANGES", "LAST_INSERT_ROWID"}:
            return True
        if name in CLOCK_FUNCTIONS:
            if not list(function.iter_expressions()):
                return True
            if any(literal.is_string and literal.this.casefold() in {"now", "subsec", "subsecond", "localtime"}
                   for literal in function.find_all(exp.Literal)):
                return True
    return False


def read_prefix(prefix: bytes):
    # The HTTP range can end inside a UTF-8 character or a JSON object.
    content = prefix.decode("utf-8", errors="ignore")
    if not content.startswith("["):
        raise ValueError("Expected the start of the upstream JSON array")
    decoder = json.JSONDecoder()
    position = 1
    while True:
        position = SPACE.match(content, position).end()
        try:
            row, end = decoder.raw_decode(content, position)
        except json.JSONDecodeError:
            return
        yield row
        position = SPACE.match(content, end).end()
        if content[position:position + 1] != ",":
            return
        position += 1


def existing_keys():
    processed = ROOT / "data/processed"
    paths = [processed / "spider.jsonl", processed / "bird.jsonl"]
    paths.extend(processed / "bird_train" / f"{split}.jsonl"
                 for split in ("train", "dev", "diagnostic", "holdout"))
    questions, db_names, db_hashes = set(), set(), set()
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                database = row["database"]
                questions.add(question_key(row))
                db_names.add(database["db_id"].rsplit("/", 1)[-1].casefold())
                if database["sha256"]:
                    db_hashes.add(database["sha256"])
    return questions, db_names, db_hashes, {
        path.relative_to(ROOT).as_posix(): sha256_file(path) for path in paths
    }


def build(database_archive: Path, ranges: list[Path]):
    archive_size = database_archive.stat().st_size
    if sha256_file(database_archive) != DATABASE_SHA256:
        raise ValueError("Unexpected SynSQL database archive SHA-256")
    prefix = b"".join(part.read_bytes() for part in ranges)
    if len(prefix) != PREFIX_BYTES or sha256(prefix).hexdigest() != PREFIX_SHA256:
        raise ValueError(f"Expected the pinned first {PREFIX_BYTES} bytes of data.json")
    by_database = defaultdict(list)
    for index, row in enumerate(read_prefix(prefix)):
        by_database[row["db_id"]].append((index, row))
    databases = sorted(by_database)
    rng = random.Random(SEED)
    rng.shuffle(databases)
    db_groups = {"sft": databases[:45], "grpo": databases[45:]}
    questions, db_names, db_hashes, sources = existing_keys()
    sql_keys = set()
    counters = Counter()

    if DESTINATION.exists():
        raise FileExistsError(DESTINATION)
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DESTINATION.parent) as staging, ZipFile(database_archive) as archive:
        staging = Path(staging)
        payload = staging / DESTINATION.name
        payload.mkdir()
        snapshots = staging / "snapshots"
        snapshots.mkdir()
        counts = {}
        database_files = set()
        for group, names in db_groups.items():
            candidates = defaultdict(list)
            for name in names:
                if name.casefold() in db_names or not re.fullmatch(r"[\w-]+", name):
                    counters["excluded_database_name"] += 1
                    continue
                member = f"databases/{name}/{name}.sqlite"
                temporary_db = snapshots / f"{name}.sqlite"
                try:
                    with archive.open(member) as source, temporary_db.open("wb") as destination:
                        shutil.copyfileobj(source, destination)
                except KeyError:
                    counters["missing_snapshot"] += 1
                    continue
                digest = sha256_file(temporary_db)
                if digest in db_hashes:
                    counters["excluded_duplicate_snapshot"] += 1
                    continue
                db_hashes.add(digest)
                schema = database_schema(str(temporary_db))
                shuffled = by_database[name].copy()
                rng.shuffle(shuffled)
                for difficulty in DIFFICULTIES:
                    candidates[difficulty].append([
                        (name, temporary_db, digest, schema, index, row)
                        for index, row in shuffled if row["sql_complexity"] == difficulty
                    ])

            selected = []
            difficulty_counts = Counter()
            for difficulty in DIFFICULTIES:
                for round_of_rows in zip_longest(*candidates[difficulty]):
                    for item in round_of_rows:
                        if item is None or difficulty_counts[difficulty] >= QUOTAS[group]:
                            continue
                        name, path, digest, schema, index, source = item
                        relative_db = f"databases/{name}/{name}.sqlite"
                        record_id = f"json_index:{index}"
                        row = {
                            "format_version": FORMAT_VERSION,
                            "sample_id": f"synsql/{REVISION}/train/{record_id}",
                            "source": {"dataset": "synsql", "revision": REVISION,
                                       "split": "train", "record_id": record_id},
                            "question": source["question"].strip(),
                            "language": "en",
                            "database": {"db_id": f"synsql/{name}", "dialect": "sqlite",
                                         "path": (DESTINATION / relative_db).relative_to(ROOT).as_posix(),
                                         "sha256": digest},
                            "schema": schema,
                            "context": (source.get("external_knowledge") or "").strip(),
                            "reference_sql": source["sql"].strip(),
                            "difficulty": {"scheme": "synsql", "label": difficulty},
                        }
                        question = question_key(row)
                        if not question or question in questions:
                            counters["duplicate_or_empty_question"] += 1
                            continue
                        try:
                            query = parse_one(row["reference_sql"], read="sqlite")
                            if needs_runtime_state(query):
                                counters["runtime_dependent_sql"] += 1
                                continue
                            normalized_sql = (row["database"]["db_id"],
                                              query.sql(normalize=True, comments=False))
                            if normalized_sql in sql_keys:
                                counters["duplicate_sql_in_database"] += 1
                                continue
                            result = execute_sql(path, row["reference_sql"], **EXECUTION)
                        except (ParseError, SQLExecutionError, SQLValidationError) as exc:
                            counters[type(exc).__name__] += 1
                            continue
                        if result.truncated:
                            counters["truncated_result"] += 1
                            continue
                        row["reference_result"] = {
                            "status": "ok", "columns": list(result.columns),
                            "rows": [[json_cell(value) for value in values] for values in result.rows],
                        }
                        questions.add(question)
                        sql_keys.add(normalized_sql)
                        if relative_db not in database_files:
                            target = payload / relative_db
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(path, target)
                            database_files.add(relative_db)
                        difficulty_counts[difficulty] += 1
                        selected.append(row)
                    if difficulty_counts[difficulty] >= QUOTAS[group]:
                        break
            target = payload / f"{group}_candidates.jsonl"
            with target.open("w", encoding="utf-8") as stream:
                for row in selected:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            counts[group] = {
                "samples": len(selected), "difficulty": dict(difficulty_counts),
                "databases": len({row["database"]["db_id"] for row in selected}),
            }
        manifest = {
            "dataset": "seeklhy/SynSQL-2.5M", "license": "Apache-2.0", "revision": REVISION,
            "source_prefix_bytes": len(prefix), "source_prefix_sha256": PREFIX_SHA256,
            "source_complete_records": sum(map(len, by_database.values())),
            "source_archive_bytes": archive_size, "source_archive_sha256": DATABASE_SHA256,
            "seed": SEED, "quota_per_difficulty": QUOTAS, "execution": EXECUTION,
            "counts": counts, "excluded": dict(counters), "overlap_check_sources": sources,
        }
        (payload / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        files = sorted(path for path in payload.rglob("*") if path.is_file())
        (payload / "SHA256SUMS").write_text("".join(
            f"{sha256_file(path)}  {path.relative_to(payload).as_posix()}\n" for path in files
        ), encoding="utf-8")
        payload.rename(DESTINATION)
    print(json.dumps(manifest, indent=2, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database_archive", type=Path)
    parser.add_argument("ranges", type=Path, nargs="+", help="Contiguous ranges from offset zero")
    args = parser.parse_args()
    build(args.database_archive, args.ranges)


if __name__ == "__main__":
    main()

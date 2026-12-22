"""Prepare and verify the official BIRD Train SQLite partitions for R1."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
from shutil import copyfileobj, disk_usage
import sqlite3
from tempfile import TemporaryDirectory
import unicodedata
from zipfile import ZipFile

from sqlglot.errors import SqlglotError

from data.convert_datasets import FORMAT_VERSION, RAW, ROOT, schema_from_connection, sha256_file, validate_sample
from posttrain.spider import SOURCE as SPIDER, check_isolation, question_key, sql_key


ARCHIVE = RAW / "bird/train.zip"
SNAPSHOTS = RAW / "bird/train"
MINI_DEV = ROOT / "data/processed/bird.jsonl"
OUTPUT = ROOT / "data/processed/bird_train"
LOCK = Path(__file__).with_name("bird_train.lock.json")
URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip"
ARCHIVE_BYTES = 8_919_543_554
ANNOTATION_COUNT = 9_428
SEED = 42
SPLITS = ("diagnostic", "holdout", "dev", "train")
MINIMUMS = {"diagnostic": (8, 128), "holdout": (8, 128), "dev": (10, 256), "train": (1, 512)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archive_digest():
    if not ARCHIVE.is_file() or ARCHIVE.stat().st_size != ARCHIVE_BYTES:
        raise ValueError(f"Expected the complete {ARCHIVE_BYTES}-byte official archive at {ARCHIVE}")
    return sha256_file(ARCHIVE)


def snapshot_member(path):
    parts = PurePosixPath(path).parts
    if len(parts) < 2:
        return None
    db = parts[-2]
    if re.fullmatch(r"[A-Za-z0-9_-]+", db) and parts[-1] == f"{db}.sqlite":
        return db
    return None


def extract(digest):
    """Extract the published annotations and database files with ZIP CRC verification."""
    with TemporaryDirectory(dir=ARCHIVE.parent) as tmp, ZipFile(ARCHIVE) as outer:
        stage = Path(tmp)
        db_zip = outer.getinfo("train/train_databases.zip")
        annotations = outer.getinfo("train/train.json")
        if disk_usage(stage).free < db_zip.file_size + annotations.file_size:
            raise OSError("Insufficient space to unpack the BIRD database archive")
        for entry in (annotations, db_zip):
            with outer.open(entry) as src, (stage / PurePosixPath(entry.filename).name).open("xb") as dst:
                copyfileobj(src, dst, 1024 * 1024)
        (stage / "databases").mkdir()
        with ZipFile(stage / "train_databases.zip") as inner:
            files = []
            for entry in inner.infolist():
                if entry.filename.startswith("__MACOSX/"):
                    continue
                db = snapshot_member(entry.filename)
                if db:
                    files.append((db, entry))
            if not files or disk_usage(stage).free < sum(entry.file_size for _, entry in files):
                raise OSError("Missing BIRD database members or insufficient extraction space")
            for db, entry in files:
                with inner.open(entry) as src, (stage / "databases" / f"{db}.sqlite").open("xb") as dst:
                    copyfileobj(src, dst, 1024 * 1024)
        (stage / "train_databases.zip").unlink()
        (stage / "archive.sha256").write_text(digest + "\n")
        stage.rename(SNAPSHOTS)


def normalize_db(name):
    return unicodedata.normalize("NFKC", name.rsplit("/", 1)[-1]).casefold()


def inspect_snapshots(db_ids):
    expected = {f"{name}.sqlite" for name in db_ids}
    available = {path.name for path in (SNAPSHOTS / "databases").glob("*.sqlite")}
    if expected != available:
        raise ValueError(f"Database/annotation mismatch: missing={sorted(expected - available)}, "
                         f"extra={sorted(available - expected)}")
    snapshots, schemas = {}, {}
    for name in sorted(db_ids):
        path = SNAPSHOTS / "databases" / f"{name}.sqlite"
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as connection:
            if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError(f"SQLite quick_check failed for {name}")
            schemas[name] = schema_from_connection(connection)
        if not schemas[name]["tables"]:
            raise ValueError(f"No tables in snapshot {name}")
        snapshots[name] = {"path": path.relative_to(ROOT).as_posix(),
                           "bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return snapshots, schemas


def overlap_keys(paths):
    names, hashes, questions = set(), set(), set()
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                sample = json.loads(line)
                db = sample["database"]
                names.add(normalize_db(db["db_id"]))
                if db["sha256"]:
                    hashes.add(db["sha256"])
                questions.add(question_key(sample))
    return names, hashes, questions


def partition(annotations, snapshots, schemas, revision, protected):
    names, hashes, protected_questions = protected
    kept_db, excluded_db = {}, {}
    used_names, used_hashes = set(), set()
    for db, snapshot in snapshots.items():
        name, digest = normalize_db(db), snapshot["sha256"]
        if name in names or digest in hashes:
            excluded_db[db] = "external_database_overlap"
        elif name in used_names or digest in used_hashes:
            excluded_db[db] = "duplicate_database_snapshot_or_name"
        else:
            kept_db[db] = []
            used_names.add(name)
            used_hashes.add(digest)

    counts, seen_questions, seen_sql, ids = Counter(), set(), set(), set()
    for index, row in enumerate(annotations):
        db = row["db_id"]
        if db in excluded_db:
            counts[excluded_db[db]] += 1
            continue
        question = question_key(row)
        if not question or not row["SQL"].strip():
            counts["missing_question_or_sql"] += 1
            continue
        if question in protected_questions:
            counts["external_question_overlap"] += 1
            continue
        if question in seen_questions:
            counts["duplicate_question"] += 1
            continue
        record_id = f"train_index:{index:05d}"
        snapshot = snapshots[db]
        sample = {
            "format_version": FORMAT_VERSION, "sample_id": f"bird/{revision}/train/{record_id}",
            "source": {"dataset": "bird", "revision": revision, "split": "train", "record_id": record_id},
            "question": row["question"], "language": "en",
            "database": {"db_id": f"bird/{db}", "dialect": "sqlite",
                         "path": snapshot["path"], "sha256": snapshot["sha256"]},
            "schema": schemas[db], "context": row.get("evidence") or "",
            "reference_sql": row["SQL"],
            "reference_result": {"status": "not_executed", "reason": "pending_reference_replay"},
            "difficulty": {"scheme": "bird", "label": row["difficulty"]} if row.get("difficulty") else None,
        }
        try:
            query = sql_key(sample)
        except SqlglotError:
            counts["sql_parse_error"] += 1
            continue
        if query in seen_sql:
            counts["duplicate_sql_in_database"] += 1
            continue
        validate_sample(sample, ids)
        kept_db[db].append(sample)
        seen_questions.add(question)
        seen_sql.add(query)

    ranked = sorted((db for db, rows in kept_db.items() if rows),
                    key=lambda db: (sha256(f"{SEED}:{normalize_db(db)}".encode()).digest(), db))
    borders = [len(ranked) * i // 5 for i in range(4)] + [len(ranked)]
    parts = {
        name: [sample for db in ranked[start:end] for sample in kept_db[db]]
        for name, start, end in zip(SPLITS, borders[:-1], borders[1:], strict=True)
    }
    check_isolation(parts)
    if counts.total() + sum(map(len, parts.values())) != len(annotations):
        raise ValueError("BIRD Train row accounting mismatch")
    return parts, counts, excluded_db


def build(digest):
    if (SNAPSHOTS / "archive.sha256").read_text().strip() != digest:
        raise ValueError("Extracted snapshots claim a different source archive")
    path = SNAPSHOTS / "train.json"
    annotations = read_json(path)
    if len(annotations) != ANNOTATION_COUNT:
        raise ValueError(f"Expected {ANNOTATION_COUNT} annotations, found {len(annotations)}")
    snapshots, schemas = inspect_snapshots({row["db_id"] for row in annotations})
    annotation_sha = sha256_file(path)
    reference_sets = (SPIDER, MINI_DEV)
    parts, excluded, excluded_db = partition(
        annotations, snapshots, schemas, f"sha256:{annotation_sha}", overlap_keys(reference_sets))
    report = {
        "version": 1, "seed": SEED, "url": URL, "license": "CC-BY-SA-4.0",
        "archive_bytes": ARCHIVE_BYTES, "archive_sha256": digest, "annotation_sha256": annotation_sha,
        "reference_sets": {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in reference_sets},
        "input_rows": len(annotations), "snapshots": snapshots, "excluded_rows": excluded,
        "excluded_databases": excluded_db, "splits": {},
    }
    return parts, report


def write_outputs(parts, report, staging):
    for name, rows in parts.items():
        path = staging / f"{name}.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        dbs = Counter(row["database"]["db_id"] for row in rows)
        min_dbs, min_rows = MINIMUMS[name]
        report["splits"][name] = {
            "rows": len(rows), "by_database": dbs, "sha256": sha256_file(path),
            "meets_minimum": len(dbs) >= min_dbs and len(rows) >= min_rows,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-lock", action="store_true", help="Build and print a candidate lock")
    args = parser.parse_args()
    digest = archive_digest()
    if not args.print_lock and LOCK.is_file() and read_json(LOCK)["archive_sha256"] != digest:
        raise ValueError("Official archive differs from the frozen revision")
    if not SNAPSHOTS.exists():
        extract(digest)
    parts, report = build(digest)
    with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        stage = Path(tmp)
        write_outputs(parts, report, stage)
        if args.print_lock:
            print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
            return
        if report != read_json(LOCK):
            raise ValueError("BIRD Train inputs or partition files differ from the lock")
        if OUTPUT.exists():
            for name, metadata in report["splits"].items():
                if sha256_file(OUTPUT / f"{name}.jsonl") != metadata["sha256"]:
                    raise ValueError(f"Existing {name} split differs from the lock")
        else:
            stage.rename(OUTPUT)
    print(json.dumps({name: {"rows": s["rows"], "databases": len(s["by_database"]),
                             "meets_minimum": s["meets_minimum"]} for name, s in report["splits"].items()}))


if __name__ == "__main__":
    main()

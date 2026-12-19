"""Convert local Spider and BIRD SQLite annotations to JSONL v1.0."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from functools import cache
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
DEFAULT_OUTPUT = ROOT / "data/processed"
FORMAT_VERSION = "1.0"
MAX_REFERENCE_ROWS = 10_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_revision(paths: Iterable[Path]) -> str:
    manifest = "\n".join(
        f"{path.relative_to(ROOT).as_posix()}  {sha256_file(path)}"
        for path in sorted(paths)
    )
    return "sha256:" + hashlib.sha256(manifest.encode("utf-8")).hexdigest()


def database_path(path: Path | None) -> str | None:
    if path is None:
        return None
    return path.relative_to(ROOT).as_posix()


@cache
def database_hash(path_string: str) -> str:
    return sha256_file(ROOT / path_string)


def json_cell(value: Any) -> Any:
    if value is None or type(value) in (str, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        if math.isnan(value):
            label = "nan"
        else:
            label = "+inf" if value > 0 else "-inf"
        return {"type": "nonfinite", "value": label}
    if isinstance(value, bytes):
        return {"type": "blob", "hex": value.hex()}
    raise TypeError(f"Unsupported SQLite value: {type(value).__name__}")


def schema_from_connection(connection: sqlite3.Connection) -> dict[str, list[dict[str, Any]]]:
    tables = []
    names = [
        row[1]
        for row in connection.execute("PRAGMA main.table_list")
        if row[2] == "table" and not row[1].startswith("sqlite_")
    ]
    for name in sorted(names):
        quoted_name = '"' + name.replace('"', '""') + '"'
        column_info = connection.execute(f"PRAGMA table_info({quoted_name})").fetchall()
        foreign_info = connection.execute(f"PRAGMA foreign_key_list({quoted_name})").fetchall()
        foreign_keys = []
        for key_id in sorted({row[0] for row in foreign_info}):
            key_rows = sorted((row for row in foreign_info if row[0] == key_id), key=lambda row: row[1])
            referenced_columns = [row[4] for row in key_rows]
            if any(column is None for column in referenced_columns):
                target_name = key_rows[0][2]
                quoted_target = '"' + target_name.replace('"', '""') + '"'
                target_info = connection.execute(f"PRAGMA table_info({quoted_target})").fetchall()
                primary_columns = [row[1] for row in sorted(target_info, key=lambda row: row[5]) if row[5]]
                referenced_columns = [primary_columns[row[1]] if column is None else column
                                      for row, column in zip(key_rows, referenced_columns, strict=True)]
            foreign_keys.append({
                "columns": [row[3] for row in key_rows],
                "referenced_table": key_rows[0][2],
                "referenced_columns": referenced_columns,
            })
        tables.append({
            "name": name,
            "description": "",
            "columns": [
                {
                    "name": row[1],
                    "data_type": row[2] or "",
                    "description": "",
                    "nullable": None if row[2] is None else not bool(row[3] or row[5]),
                }
                for row in column_info
            ],
            "primary_key": [row[1] for row in sorted(column_info, key=lambda row: row[5]) if row[5]],
            "foreign_keys": foreign_keys,
        })
    return {"tables": tables}


@cache
def database_schema(path_string: str) -> dict[str, list[dict[str, Any]]]:
    uri = (ROOT / path_string).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.execute("PRAGMA query_only=ON")
        return schema_from_connection(connection)


def schema_from_ddl(ddl_by_database: dict[str, str]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    result = {}
    for db_id, ddl in sorted(ddl_by_database.items()):
        with closing(sqlite3.connect(":memory:")) as connection:
            connection.executescript(ddl)
            result[db_id] = schema_from_connection(connection)
    return result


def reference_result(
    path: Path | None,
    sql: str,
) -> dict[str, Any]:
    if path is None:
        return {"status": "not_executed", "reason": "missing_database"}
    try:
        uri = path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=2.0)) as connection:
            connection.execute("PRAGMA query_only=ON")
            with closing(connection.execute(sql)) as cursor:
                columns = [column[0] for column in cursor.description]
                rows = cursor.fetchmany(MAX_REFERENCE_ROWS + 1)
                if len(rows) > MAX_REFERENCE_ROWS:
                    return {"status": "error", "reason": f"result_exceeds_{MAX_REFERENCE_ROWS}_rows"}
                return {
                    "status": "ok",
                    "columns": columns,
                    "rows": [[json_cell(cell) for cell in row] for row in rows],
                }
    except (sqlite3.Error, UnicodeError, TypeError, ValueError, OverflowError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        return {"status": "error", "reason": reason[:1000]}


def make_sample(
    *,
    dataset: str,
    revision: str,
    split: str,
    record_id: str,
    question: str,
    language: str,
    db_id: str,
    db_path: Path | None,
    schema: dict[str, list[dict[str, Any]]],
    context: str,
    reference_sql: str,
    difficulty: dict[str, str] | None,
) -> dict[str, Any]:
    relative_db = database_path(db_path)
    result = reference_result(db_path, reference_sql)
    db_hash = database_hash(relative_db) if result["status"] == "ok" and relative_db else None
    return {
        "format_version": FORMAT_VERSION,
        "sample_id": f"{dataset}/{revision}/{split}/{record_id}",
        "source": {
            "dataset": dataset,
            "revision": revision,
            "split": split,
            "record_id": record_id,
        },
        "question": question,
        "language": language,
        "database": {
            "db_id": db_id,
            "path": relative_db,
            "sha256": db_hash,
            "dialect": "sqlite",
        },
        "schema": schema,
        "context": context,
        "reference_sql": reference_sql,
        "reference_result": result,
        "difficulty": difficulty,
    }


def spider_samples() -> Iterable[dict[str, Any]]:
    root = RAW / "spider/spider_data"
    table_metadata = json.loads((root / "tables.json").read_text(encoding="utf-8"))
    tables_by_db = {row["db_id"]: row for row in table_metadata}
    splits = {
        "train": [("train_spider", "train_spider.json"), ("train_others", "train_others.json")],
        "dev": [("dev", "dev.json")],
        "test": [("test", "test.json")],
    }
    revision_files = [root / "tables.json"] + [root / filename for pairs in splits.values() for _, filename in pairs]
    revision = source_revision(revision_files)
    for split, sources in splits.items():
        for source_name, filename in sources:
            rows = json.loads((root / filename).read_text(encoding="utf-8"))
            for index, row in enumerate(rows):
                db_id = row["db_id"]
                path = root / "database" / db_id / f"{db_id}.sqlite"
                if split == "test" and not path.is_file():
                    path = root / "test_database" / db_id / f"{db_id}.sqlite"
                db_path = path if path.is_file() else None
                yield make_sample(
                    dataset="spider",
                    revision=revision,
                    split=split,
                    record_id=f"{source_name}:{index:06d}",
                    question=row["question"],
                    language="en",
                    db_id=f"spider/{db_id}",
                    db_path=db_path,
                    schema=database_schema(database_path(path)) if db_path else spider_metadata_schema(tables_by_db[db_id]),
                    context="",
                    reference_sql=row["query"],
                    difficulty=None,
                )


def spider_metadata_schema(metadata: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    tables = []
    columns_by_table: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(metadata["table_names_original"]))}
    for (table_index, column_name), column_type in zip(metadata["column_names_original"], metadata["column_types"], strict=True):
        if table_index < 0:
            continue
        columns_by_table[table_index].append({
            "name": column_name,
            "data_type": column_type,
            "description": "",
            "nullable": None,
        })
    primary_by_table: dict[int, list[str]] = {i: [] for i in range(len(metadata["table_names_original"]))}
    for column_index in metadata["primary_keys"]:
        table_index, column_name = metadata["column_names_original"][column_index]
        primary_by_table[table_index].append(column_name)
    foreign_by_table: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(metadata["table_names_original"]))}
    for source_index, target_index in metadata["foreign_keys"]:
        source_table, source_column = metadata["column_names_original"][source_index]
        target_table, target_column = metadata["column_names_original"][target_index]
        foreign_by_table[source_table].append({
            "columns": [source_column],
            "referenced_table": metadata["table_names_original"][target_table],
            "referenced_columns": [target_column],
        })
    for index, table_name in enumerate(metadata["table_names_original"]):
        tables.append({
            "name": table_name,
            "description": "",
            "columns": columns_by_table[index],
            "primary_key": primary_by_table[index],
            "foreign_keys": foreign_by_table[index],
        })
    return {"tables": tables}


def bird_samples() -> Iterable[dict[str, Any]]:
    root = RAW / "bird/bird_mini_dev"
    manifest_path = root / "data/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    annotation_path = root / manifest["files"]["sqlite"]["path"]
    schema_path = root / "baseline_inference/schemas/sqlite.json"
    revision = source_revision([manifest_path, annotation_path, schema_path])
    schemas = schema_from_ddl(json.loads(schema_path.read_text(encoding="utf-8")))
    with annotation_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            db_id = row["db_id"]
            difficulty = row.get("difficulty")
            yield make_sample(
                dataset="bird",
                revision=revision,
                split="dev",
                record_id=f"question_id:{row['question_id']}",
                question=row["question"],
                language="en",
                db_id=f"bird/{db_id}",
                db_path=None,
                schema=schemas[db_id],
                context=row.get("evidence", ""),
                reference_sql=row["SQL"],
                difficulty={"scheme": "bird", "label": difficulty} if difficulty else None,
            )


def source_rows(dataset: str) -> Iterable[dict[str, Any]]:
    if dataset == "spider":
        yield from spider_samples()
    elif dataset == "bird":
        yield from bird_samples()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def validate_sample(sample: dict[str, Any], seen_ids: set[str]) -> list[str]:
    required_top = {
        "format_version", "sample_id", "source", "question", "language", "database", "schema",
        "context", "reference_sql", "reference_result", "difficulty",
    }
    if set(sample) != required_top:
        raise ValueError(f"Invalid top-level fields in {sample.get('sample_id')}")
    if sample["format_version"] != FORMAT_VERSION or not sample["question"].strip() or not sample["reference_sql"].strip():
        raise ValueError(f"Invalid required text in {sample['sample_id']}")
    sample_id = sample["sample_id"]
    if sample_id in seen_ids:
        raise ValueError(f"Duplicate sample ID: {sample_id}")
    seen_ids.add(sample_id)
    db = sample["database"]
    if db["path"] is not None:
        path = Path(db["path"])
        if path.is_absolute() or ".." in path.parts or not (ROOT / path).is_file():
            raise ValueError(f"Invalid or missing database path for {sample_id}: {db['path']}")
        if sample["reference_result"]["status"] == "ok" and db["sha256"] != database_hash(db["path"]):
            raise ValueError(f"Database hash mismatch for {sample_id}")
    elif db["sha256"] is not None:
        raise ValueError(f"Database hash without a database for {sample_id}")
    tables = sample["schema"]["tables"]
    warnings = []
    table_names = [table["name"].casefold() for table in tables]
    if len(table_names) != len(set(table_names)):
        raise ValueError(f"Duplicate table names in {sample_id}")
    by_name = {table["name"].casefold(): table for table in tables}
    for table in tables:
        column_names = [column["name"].casefold() for column in table["columns"]]
        if len(column_names) != len(set(column_names)):
            raise ValueError(f"Duplicate columns in {sample_id}:{table['name']}")
        if not {name.casefold() for name in table["primary_key"]} <= {column["name"].casefold() for column in table["columns"]}:
            raise ValueError(f"Unknown primary key column in {sample_id}:{table['name']}")
        for foreign_key in table["foreign_keys"]:
            target = by_name.get(foreign_key["referenced_table"].casefold())
            if target is None or len(foreign_key["columns"]) != len(foreign_key["referenced_columns"]):
                raise ValueError(f"Invalid foreign key in {sample_id}:{table['name']}")
            source_columns = {column["name"].casefold() for column in table["columns"]}
            target_columns = {column["name"].casefold() for column in target["columns"]}
            if not {name.casefold() for name in foreign_key["columns"]} <= source_columns:
                raise ValueError(f"Foreign key references unknown column in {sample_id}:{table['name']}")
            missing_targets = sorted(
                name for name in foreign_key["referenced_columns"] if name.casefold() not in target_columns
            )
            if missing_targets:
                warnings.append(
                    f"{sample_id}:{table['name']} foreign key target "
                    f"{foreign_key['referenced_table']}.{','.join(missing_targets)} is absent from source schema"
                )
    result = sample["reference_result"]
    if result["status"] == "ok" and any(len(row) != len(result["columns"]) for row in result["rows"]):
        raise ValueError(f"Reference result width mismatch in {sample_id}")
    return warnings


def convert(dataset: str, output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{dataset}.jsonl"
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    schema_warnings: list[str] = []
    with target.open("w", encoding="utf-8", newline="\n") as stream:
        for sample in source_rows(dataset):
            schema_warnings.extend(validate_sample(sample, seen))
            status = sample["reference_result"]["status"]
            statuses[status] += 1
            counts[sample["source"]["split"]] += 1
            stream.write(json.dumps(sample, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    return {"dataset": dataset, "output": str(target.relative_to(ROOT)), "samples": len(seen),
            "splits": dict(counts), "reference_results": dict(statuses),
            "schema_warning_count": len(schema_warnings),
            "schema_warning_examples": list(dict.fromkeys(schema_warnings))[:5],
            "sha256": sha256_file(target)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("spider", "bird", "all"), nargs="?", default="all")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    datasets = ("spider", "bird") if args.dataset == "all" else (args.dataset,)
    summaries = [convert(dataset, output) for dataset in datasets]
    print(json.dumps({"format_version": FORMAT_VERSION, "datasets": summaries}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

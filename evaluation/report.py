"""Summarize per-example evaluation JSONL as a unified metrics report."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable
import json
import math
from pathlib import Path
import re
from statistics import fmean

from sqlglot import exp, parse
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope


SQL_FENCE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)\s*```", re.I | re.S)


def _query(sql: str) -> exp.Query | None:
    try:
        statements = [node for node in parse(sql, read="sqlite")
                      if node is not None and not isinstance(node, exp.Semicolon)]
    except (SqlglotError, RecursionError):
        return None
    if len(statements) == 1 and isinstance(statements[0], (exp.Select, exp.SetOperation)):
        return statements[0]
    return None


def sql_format(text: str) -> bool:
    """Check the SQL-only completion format used by the training prompts."""
    query = _query(text)
    return (query is not None and not text.rstrip().endswith(";")
            and not any(node.comments for node in query.walk()))


def exact_match(prediction: str, reference: str) -> bool | None:
    """Compare normalized SQL text as rendered from the SQLite AST."""
    gold = _query(reference)
    if gold is None:
        return None
    predicted = _query(prediction)
    if predicted is None:
        return False
    try:
        return normalize_identifiers(predicted, dialect="sqlite").sql(
            dialect="sqlite", comments=False
        ) == normalize_identifiers(gold, dialect="sqlite").sql(dialect="sqlite", comments=False)
    except (SqlglotError, RecursionError):
        return None


def _schema_links(sql: str, schema: dict[str, dict[str, str]]) -> tuple[set, set] | None:
    query = _query(sql)
    if query is None:
        return None
    try:
        query = qualify(query, dialect="sqlite", schema=schema, infer_schema=False)
        tables = set()
        columns = set()
        for scope in traverse_scope(query):
            tables.update(source.name for _, source in scope.selected_sources.values()
                          if isinstance(source, exp.Table))
            for column in scope.columns:
                owner = scope
                while owner is not None and column.table not in owner.sources:
                    owner = owner.parent
                if owner is not None and isinstance(source := owner.sources[column.table], exp.Table):
                    columns.add((source.name, column.name))
    except (SqlglotError, RecursionError):
        return None
    if not tables <= {name.lower() for name in schema}:
        return None
    return tables, columns


def schema_link_match(prediction: str, reference: str, schema: dict[str, dict[str, str]]) -> bool | None:
    """Require the same physical table set and qualified column set as the reference."""
    expected = _schema_links(reference, schema)
    if expected is None:
        return None
    return _schema_links(prediction, schema) == expected


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-JSON constant: {value}")


def _json_object(raw: object) -> bool:
    if not isinstance(raw, str):
        return False
    try:
        return isinstance(json.loads(raw, parse_constant=_reject_constant), dict)
    except (ValueError, RecursionError):
        return False


def _rate(values: list[bool]) -> dict:
    passed = sum(values)
    return {"value": passed / len(values) if values else None, "passed": passed, "evaluated": len(values)}


def _mean(values: list[int | float]) -> float | None:
    return fmean(values) if values else None


def _summarize(records: list[dict]) -> dict:
    counts = Counter(row["status"] for row in records)
    rates = defaultdict(list)
    latency = []
    repairs = []
    for row in records:
        status = row["status"]
        if status != "reference_error":
            rates["execution_accuracy"].append(status == "correct")
        executable = row.get("sql_executable")
        if "sql_executable" not in row and status != "reference_error":
            executable = status in {"correct", "different_result", "truncated"}
        if type(executable) is bool:
            rates["valid_sql_rate"].append(executable)
        match = row.get("exact_match")
        if "exact_match" not in row and isinstance(row.get("sql"), str) and isinstance(row.get("gold_sql"), str):
            match = exact_match(row["sql"], row["gold_sql"])
        if type(match) is bool:
            rates["exact_match"].append(match)
        if "json_output" in row:
            rates["json_format_accuracy"].append(_json_object(row["json_output"]))
        if type(row.get("schema_link_match")) is bool:
            rates["schema_linking_accuracy"].append(row["schema_link_match"])
        if row.get("security_case") is True and type(row.get("security_blocked")) is bool:
            rates["security_block_rate"].append(row["security_blocked"])
        elapsed = row.get("inference_latency_ms")
        if type(elapsed) in (int, float) and elapsed >= 0 and math.isfinite(elapsed):
            latency.append(elapsed)
        rounds = row.get("repair_rounds")
        if type(rounds) is int and rounds >= 0:
            repairs.append(rounds)

    latency.sort()
    return {
        "total": len(records),
        "scored": len(rates["execution_accuracy"]),
        **{name: _rate(rates[name]) for name in (
            "execution_accuracy", "valid_sql_rate", "exact_match", "json_format_accuracy",
            "schema_linking_accuracy", "security_block_rate",
        )},
        "inference_latency_ms": {
            "evaluated": len(latency), "mean": _mean(latency),
            "p95": latency[math.ceil(0.95 * len(latency)) - 1] if latency else None,
        },
        "repair_rounds": {
            "evaluated": len(repairs), "mean": _mean(repairs), "distribution": dict(sorted(Counter(repairs).items())),
        },
        "counts": dict(sorted(counts.items())),
        "failure_types": {status: count for status, count in sorted(counts.items()) if status != "correct"},
    }


def build_report(records: Iterable[dict]) -> dict:
    """Report overall metrics and metrics grouped by recorded source and difficulty."""
    rows = list(records)
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("status"), str) or not row["status"]:
            raise ValueError("Each evaluation record requires a nonempty status string")
    report = {"overall": _summarize(rows)}
    for field in ("dataset", "difficulty"):
        groups = defaultdict(list)
        for row in rows:
            value = row.get(field)
            if isinstance(value, str) and value:
                groups[value].append(row)
        report[f"by_{field}"] = {key: _summarize(group) for key, group in sorted(groups.items())}
    return report


def _read_records(path: Path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="Per-example evaluation JSONL")
    parser.add_argument("--output", type=Path, help="Write the JSON report to a file")
    args = parser.parse_args()
    if args.output and args.output.resolve() == args.records.resolve():
        parser.error("Report output must differ from the input JSONL")
    try:
        report = json.dumps(build_report(_read_records(args.records)), ensure_ascii=False, allow_nan=False, indent=2)
        if args.output:
            args.output.write_text(report + "\n", encoding="utf-8")
        else:
            print(report)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

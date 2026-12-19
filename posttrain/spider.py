"""Verify a reproducible Spider split for supervised and execution-feedback training."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

import sqlglot

from data.convert_datasets import ROOT, database_hash, sha256_file, validate_sample


SOURCE = ROOT / "data/processed/spider.jsonl"
SEEN = Path(__file__).with_name("seen_test.txt")
LOCK = Path(__file__).with_name("spider.lock.json")
SEED = 42
FEEDBACK_DATABASES = 28
SPLITS = ("sft", "feedback", "dev", "reserve")
ORIGINS = {"train_spider": "train", "train_others": "train", "dev": "dev", "test": "test"}


def question_key(row: dict) -> str:
    text = unicodedata.normalize("NFKC", row["question"]).casefold()
    return " ".join(re.findall(r"\w+", text))


def sql_key(row: dict) -> tuple[str, str]:
    tree = sqlglot.parse_one(row["reference_sql"], read="sqlite")
    return row["database"]["db_id"], tree.sql(normalize=True, comments=False)


def check_isolation(parts: dict[str, list[dict]]) -> None:
    for field, key in (
        ("id", lambda r: r["sample_id"]),
        ("database", lambda r: r["database"]["db_id"]),
        ("snapshot", lambda r: r["database"]["sha256"]),
        ("question", question_key),
    ):
        seen = set()
        for name, rows in parts.items():
            values = {key(r) for r in rows}
            if not values or None in values or "" in values or seen.intersection(values):
                raise ValueError(f"Empty, invalid or overlapping {field} in {name}")
            seen.update(values)


def partition(rows: list[dict], previous: set[str], *, feedback_count: int = FEEDBACK_DATABASES):
    groups = {name: [] for name in ORIGINS}
    excluded = Counter()
    for row in rows:
        source = row["source"]
        origin = source["record_id"].split(":")[0]
        if (source["dataset"] != "spider" or row["language"] != "en"
                or origin not in ORIGINS or source["split"] != ORIGINS[origin]
                or row["sample_id"] != f"spider/{source['revision']}/{source['split']}/{source['record_id']}"):
            raise ValueError(f"Unexpected source for {row['sample_id']}")
        groups[origin].append(row)

    # Protect the full public evaluation inputs, even when a gold query failed.
    protected = {question_key(r) for r in groups["dev"] + groups["test"]}
    parts = {name: [] for name in SPLITS}
    excluded["train_others"] = len(groups["train_others"])
    db_ids = {r["database"]["db_id"] for r in groups["train_spider"]}
    ranked = sorted(db_ids, key=lambda db: sha256(f"{SEED}:{db}".encode()).digest())
    feedback = set(ranked[:feedback_count])

    used = set()
    for row in sorted(groups["train_spider"], key=lambda r: r["sample_id"]):
        key = question_key(row)
        if row["reference_result"]["status"] != "ok":
            excluded["train_reference"] += 1
        elif key in protected:
            excluded["train_eval_question"] += 1
        elif key in used:
            excluded["train_repeat_question"] += 1
        else:
            used.add(key)
            name = "feedback" if row["database"]["db_id"] in feedback else "sft"
            parts[name].append(row)

    parts["dev"] = [r for r in groups["dev"] if r["reference_result"]["status"] == "ok"]
    excluded["dev_reference"] = len(groups["dev"]) - len(parts["dev"])

    old = [r for r in groups["test"] if r["source"]["record_id"] in previous]
    if len(old) != len(previous):
        raise ValueError("Legacy test membership does not match Spider")
    old_sql = {sql_key(r) for r in old}
    blocked = {question_key(r) for r in old + groups["dev"]}
    for row in groups["test"]:
        if row["source"]["record_id"] in previous:
            excluded["test_seen"] += 1
        elif row["reference_result"]["status"] != "ok":
            excluded["test_reference"] += 1
        elif question_key(row) in blocked or sql_key(row) in old_sql:
            excluded["test_overlap"] += 1
        else:
            parts["reserve"].append(row)

    check_isolation(parts)
    return parts, excluded


def build():
    # The converter caches per-file hashes. Recheck snapshots on each independent load.
    database_hash.cache_clear()
    previous = SEEN.read_text().splitlines()
    if len(previous) != 360 or len(set(previous)) != 360:
        raise ValueError("Expected 360 distinct historical Spider records")
    ids = set()
    rows = []
    digest = sha256()
    warnings = set()
    with SOURCE.open("rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            if validate_sample(row, ids):
                warnings.add(row["sample_id"])
            rows.append(row)

    parts, excluded = partition(rows, set(previous))
    if sum(map(len, parts.values())) + excluded.total() != len(rows):
        raise ValueError("Spider row accounting mismatch")
    report = {
        "version": 1,
        "seed": SEED,
        "source_sha256": digest.hexdigest(),
        "seen_test_sha256": sha256_file(SEEN),
        "input_rows": len(rows),
        "excluded": excluded,
        "splits": {},
    }
    for name, members in parts.items():
        member_ids = "".join(r["sample_id"] + "\n" for r in members)
        report["splits"][name] = {
            "rows": len(members),
            "databases": sorted({r["database"]["db_id"] for r in members}),
            "members_sha256": sha256(member_ids.encode()).hexdigest(),
            "schema_warnings": sum(r["sample_id"] in warnings for r in members),
            "empty_results": sum(not r["reference_result"]["rows"] for r in members),
            "over_1000_rows": sum(len(r["reference_result"]["rows"]) > 1000 for r in members),
        }
    return parts, report


def verify(report: dict) -> None:
    if report != json.loads(LOCK.read_text()):
        raise ValueError("Spider inputs or partitions changed. Compare --print-lock with spider.lock.json.")


def load_split(name: str) -> list[dict]:
    """Return only the requested partition after checking dataset and membership hashes."""
    if name not in SPLITS:
        raise ValueError(f"Unknown Spider partition: {name}")
    parts, report = build()
    verify(report)
    return parts[name]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-lock", action="store_true", help="Print a candidate manifest without updating the lock")
    args = parser.parse_args()
    _, report = build()
    if args.print_lock:
        print(json.dumps(report, indent=2, sort_keys=True))
        return
    verify(report)
    for name, stats in report["splits"].items():
        print(f"{name:10} {stats['rows']:5} rows  {len(stats['databases']):3} databases")
    print("Verified source, database snapshots, split isolation and locked membership.")


if __name__ == "__main__":
    main()

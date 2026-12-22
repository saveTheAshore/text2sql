"""R0-2 CPU experiment. Seal the entire selection before generating held mutations."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import process_time

import sqlglot
from sqlglot import exp

from data.convert_datasets import ROOT, sha256_file
from evaluation.result_comparison import compare_results
from posttrain import pilot_queries as queries
from posttrain.pilot_instances import build_instances, quote, schema
from posttrain.protocol import EXECUTION
from posttrain.spider import LOCK, load_split, sql_key
from runtime.sql_execution import SQLExecutionError, SQLExecutionTimeout, execute_sql
from runtime.sql_validation import SQLValidationError


def batches(rows):
    groups = defaultdict(dict)
    for row in sorted(rows, key=lambda r: r["sample_id"]):
        key = sql_key(row)
        groups[key[0]].setdefault(key, row)
    rank = sorted(groups, key=lambda db: sha256(("pilot:42:" + db).encode()).digest())
    return {db: list(groups[db].values())[:16] for db in rank[:16]}


def digest(data):
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def manifest(groups):
    files = ["posttrain/pilot.py", "posttrain/pilot_instances.py", "posttrain/pilot_queries.py",
             "posttrain/protocol.py", "posttrain/spider.py", "runtime/sql_validation.py",
             "runtime/sql_execution.py", "evaluation/result_comparison.py"]
    return {"spider": sha256_file(LOCK), "sqlite": sqlite3.sqlite_version, "sqlglot": sqlglot.__version__,
            "code": {f: sha256_file(ROOT / f) for f in files},
            "members": [{"db": db, "split": "design" if i < 8 else "held",
                         "ids": [r["sample_id"] for r in rows]}
                        for i, (db, rows) in enumerate(groups.items())]}


def run_sql(path, sql, counts, phase):
    counts[phase] += 1
    try:
        result = execute_sql(path, sql, **EXECUTION)
    except SQLValidationError:
        return "invalid"
    except SQLExecutionTimeout:
        return "timeout"
    except SQLExecutionError:
        return "execution_error"
    return "truncated" if result.truncated else result


def compare(paths, refs, sql, gold, counts, phase):
    hits, errors = [], {}
    for key, path in paths.items():
        result = run_sql(path, sql, counts, phase)
        if isinstance(result, str):
            errors[key] = result
        elif not compare_results("spider", result, refs[key], reference_sql=gold):
            hits.append(key)
    return {"hits": hits, "errors": errors}


def references(paths, gold, counts):
    refs, errors = {}, {}
    for key, path in paths.items():
        result = run_sql(path, gold, counts, "reference")
        if isinstance(result, str):
            errors[key] = result
        else:
            refs[key] = result
    return refs, errors


def select_row(row, source, paths, counts):
    gold = row["reference_sql"]
    tree = queries.parse(gold)
    if reason := queries.skip_reason(tree):
        return {"skip": reason}
    original = run_sql(source, gold, counts, "reference")
    if isinstance(original, str) or not compare_results(
            "spider", original, row["reference_result"], reference_sql=gold):
        raise ValueError(f"Reference drift: {row['sample_id']}")
    replay = run_sql(source, queries.render(tree), counts, "roundtrip")
    if isinstance(replay, str) or not compare_results("spider", replay, original, reference_sql=gold):
        return {"skip": "roundtrip"}
    refs, errors = references(paths, gold, counts)
    if len(refs) < 2:
        return {"skip": "pool_too_small", "reference_errors": errors}
    pool = {h: paths[h] for h in refs}
    mutations, coverage = [], []
    for family, sql in queries.known(tree):
        # A single aggregate row cannot be changed by an outer DISTINCT.
        if (family == "distinct" and not tree.args.get("group") and
                any(isinstance(node, exp.AggFunc) for node in tree.expressions)):
            mutations.append({"family": family, "sql": sql, "equivalent": True})
            continue
        base = compare({"original": source}, {"original": original}, sql, gold, counts, "known_original")
        if base["errors"] or base["hits"]:
            mutations.append({"family": family, "sql": sql,
                              "excluded": base["errors"].get("original", "already_detected")})
            continue
        status = compare(pool, refs, sql, gold, counts, "matrix")
        mutations.append({"family": family, "sql": sql, **status})
        if not status["errors"]:
            coverage.append((family, status["hits"]))
    return {"pool": list(pool), "reference_errors": errors, "known": mutations,
            "selected": queries.choose(pool, coverage)}


def score_row(row, seal, source, paths, audit, columns, payload, counts):
    gold = row["reference_sql"]
    tree = queries.parse(gold)
    pool = {h: paths[h] for h in seal["pool"]}
    original = {"original": source}
    refs, errors = references({**original, **pool, **audit}, gold, counts)
    if set(errors) - set(audit):
        raise ValueError("sealed reference no longer reproducible")
    valid_audit = {h: audit[h] for h in audit if h in refs}
    control = compare({**original, **pool, **valid_audit}, refs, queries.control(tree),
                      gold, counts, "control")
    result = {"control": control, "audit_reference_errors": errors, "cases": []}
    for family, sql in queries.held(tree, columns, payload):
        case = {"family": family, "sql": sql}
        result["cases"].append(case)
        base = compare(original, refs, sql, gold, counts, "original")
        if base["errors"] or base["hits"]:
            case["status"] = base["errors"].get("original", "already_detected")
            continue
        witness = compare(valid_audit, refs, sql, gold, counts, "audit")
        case["witness"] = witness
        if not witness["hits"]:
            case["status"] = "audit_incomplete" if witness["errors"] or not valid_audit or errors else "unresolved"
            continue
        trial = compare(pool, refs, sql, gold, counts, "held_pool")
        case.update(status="confirmed", **trial)
        # Failures consume the query budget and never count as detections.
        case["greedy"] = int(bool(set(seal["selected"]) & set(trial["hits"])))
        case["random"] = queries.random_expectation(pool, trial["hits"])
    return result


def gate(cases, controls, rejected):
    if (len(cases) < 30 or len({c["db"] for c in cases}) < 4
            or {c["family"] for c in cases} != {"aggregate", "join"}
            or controls < 50 or rejected):
        return "stop_insufficient_or_unsafe"
    rates = metrics(cases)
    if rates["greedy"] >= .30 and rates["delta"] >= .10 - 1e-12:
        return "greedy"
    return "random" if rates["random"] >= .30 - 1e-12 else "stop_low_recall"


def metrics(cases):
    if not cases:
        return {"pairs": 0, "greedy": None, "random": None, "delta": None}
    greedy, random = (sum(c[key] for c in cases) / len(cases) for key in ("greedy", "random"))
    return {"pairs": len(cases), "greedy": greedy, "random": random, "delta": greedy - random}


def summarize(results):
    controls = rejected = incomplete = 0
    statuses = Counter()
    cases = []
    for db, records in results.items():
        for item in records["rows"].values():
            ctrl = item["control"]
            rejected += bool(ctrl["hits"])
            incomplete += bool(ctrl["errors"])
            controls += not ctrl["errors"]
            for case in item["cases"]:
                statuses[case["status"]] += 1
                if case["status"] == "confirmed":
                    cases.append(dict(case, db=db))
    return {"controls": controls, "rejected": rejected, "incomplete": incomplete,
            "statuses": statuses, "overall": metrics(cases),
            "by_db": {db: metrics([c for c in cases if c["db"] == db]) for db in results},
            "by_family": {k: metrics([c for c in cases if c["family"] == k]) for k in ("aggregate", "join")},
            "decision": gate(cases, controls, rejected)}


def run_db(rows, frozen=None):
    counts = Counter()
    source = ROOT / rows[0]["database"]["path"]
    start = process_time()
    output = {"rows": {}, "calls": counts}
    with TemporaryDirectory() as temp:
        paths, ledger = build_instances(source, Path(temp))
        output["pool"] = ledger
        if frozen is not None:
            if ledger != frozen["pool"]:
                raise ValueError("instance drift")
            audit, output["audit"] = build_instances(source, Path(temp), audit=True, exclude=paths)
            with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as db:
                editable = schema(db)
                columns = {t.lower(): [c[1] for c in db.execute(f"PRAGMA table_info({quote(t)})")]
                           for t in editable}
                payload = {t.lower(): [c for c, _ in fields] for t, fields in editable.items()}
        generated = process_time()
        selection_time = 0.0
        for row in rows:
            key = row["source"]["record_id"]
            if frozen is None:
                begin = process_time()
                output["rows"][key] = select_row(row, source, paths, counts)
                selection_time += process_time() - begin
            else:
                seal = frozen["rows"][key]
                if "skip" not in seal:
                    output["rows"][key] = score_row(row, seal, source, paths, audit, columns, payload, counts)
        output["cache_bytes"] = sum(p.stat().st_size for p in Path(temp).iterdir())
    if sha256_file(source) != rows[0]["database"]["sha256"]:
        raise ValueError("source changed")
    timing = {"generate": generated - start, "queries_and_checks": process_time() - generated}
    if frozen is None:
        timing["select_including_reference"] = selection_time
    return output, timing


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "select", "score"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    groups = batches(load_split("sft"))
    plan = manifest(groups)
    if args.stage == "smoke":
        groups = dict(list(groups.items())[:1])
    frozen = None
    if args.stage == "score":
        frozen = json.loads((out / "select.json").read_text())
        if (json.loads((out / "manifest.json").read_text()) != plan
                or digest([plan, frozen]) != (out / "seal.txt").read_text().strip()):
            raise ValueError("selection or protocol drift")
        if (out / "score.json").exists():
            raise FileExistsError("score already exists")
        groups = dict(list(groups.items())[8:])
    else:
        out.mkdir(parents=True, exist_ok=False)
        save(out / "manifest.json", plan)
    results, timings = {}, {}
    for db, rows in groups.items():
        record, timing = run_db(rows, None if frozen is None else frozen[db])
        results[db], timings[db] = record, timing
        print(db, len(record["rows"]), record["calls"], timing, flush=True)
    save(out / f"{args.stage}.json", results)
    save(out / f"{args.stage}-cpu.json", timings)
    if args.stage == "select":
        (out / "seal.txt").write_text(digest([plan, results]) + "\n")
    if args.stage == "score":
        report = summarize(results)
        save(out / "report.json", report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

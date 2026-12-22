"""Replay BIRD references and freeze comparable CPU-prepared R1 inputs."""

import argparse
from collections import Counter, defaultdict
from itertools import islice
import json
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory

from transformers import AutoTokenizer

from data import bird_train
from data.convert_datasets import ROOT, json_cell, sha256_file
from evaluation.result_comparison import compare_results
from posttrain import pt3, sft_data
from posttrain.check_protocol import LOCK as PROTOCOL_LOCK, check_settings
from posttrain.protocol import EXECUTION, MODEL, PromptTooLong, make_prompt
from posttrain.r1_spider import difficulty
from posttrain.spider import check_isolation
from runtime.schema_retrieval import SchemaIndex
from runtime.sql_execution import SQLExecutionError, SQLExecutionTimeout, execute_sql
from runtime.sql_validation import SQLValidationError


LOCK = ROOT / "evaluation/baselines/r1-3/bird.json"
OUTPUT = ROOT / "data/processed/r1_bird"
R1_2 = ROOT / "evaluation/baselines/r1-2/spider.json"
SEED = 42
BATCH_SIZE = 8
LIMITS = {"diagnostic": 128, "holdout": 128, "dev": 512, "train": 512}


def read_json(path):
    return json.loads(path.read_text())


def replay(path, sql, phase):
    try:
        result = execute_sql(path, sql, **EXECUTION)
    except SQLValidationError:
        raise sft_data.Excluded(f"{phase}_validation_error") from None
    except SQLExecutionTimeout:
        raise sft_data.Excluded(f"{phase}_timeout") from None
    except (SQLExecutionError, UnicodeError, OverflowError):
        raise sft_data.Excluded(f"{phase}_execution_error") from None
    if result.truncated:
        raise sft_data.Excluded(f"{phase}_truncated")
    return result


def prepare(row, tokenizer, indexes, metrics):
    sql = row["reference_sql"]
    reason = pt3.order_exclusion(sql)
    if reason:
        raise sft_data.Excluded(reason)
    db = row["database"]["db_id"]
    path = ROOT / row["database"]["path"]
    reference = replay(path, sql, "reference")
    if not reference.rows:
        raise sft_data.Excluded("empty_reference")
    if db not in indexes:
        indexes[db] = SchemaIndex(row["schema"])
    try:
        prompt = make_prompt(row["question"], indexes[db], tokenizer)
    except PromptTooLong:
        raise sft_data.Excluded("prompt_length") from None
    target = sft_data.target_sql(sql, row["schema"])
    encoded = sft_data.encode(prompt, target, tokenizer)
    actual = replay(path, target, "target")
    primary, secondary = (compare_results(dataset, actual, reference, reference_sql=sql)
                          for dataset in ("spider", "bird"))
    metrics[f"spider_{int(primary)}_bird_{int(secondary)}"] += 1
    if not primary:
        raise sft_data.Excluded("target_result_mismatch")
    row["reference_result"] = {
        "status": "ok", "columns": reference.columns,
        "rows": [[json_cell(cell) for cell in values] for values in reference.rows],
    }
    return {
        "sample": row, "difficulty": difficulty(sql), "prompt_sha256": prompt.sha256,
        "prompt_tokens": len(prompt.input_ids), "schema_mode": prompt.schema_mode,
        "target_sql": target, **encoded,
    }


def audit(rows, tokenizer):
    indexes, eligible, excluded, comparisons = {}, [], {}, Counter()
    by_difficulty = defaultdict(Counter)
    for row in rows:
        layer = difficulty(row["reference_sql"])
        try:
            record = prepare(row, tokenizer, indexes, comparisons)
        except sft_data.Excluded as exc:
            excluded[row["sample_id"]] = str(exc)
            by_difficulty[layer][str(exc)] += 1
        else:
            eligible.append(record)
            by_difficulty[layer]["eligible"] += 1
    return eligible, {
        "input": len(eligible) + len(excluded), "eligible": len(eligible),
        "excluded": dict(sorted(excluded.items())),
        "exclusion_counts": Counter(excluded.values()),
        "by_difficulty": by_difficulty, "comparator_pairs": comparisons,
    }


def round_robin(records, cap, stream):
    pools = defaultdict(list)
    for record in records:
        pools[record["sample"]["database"]["db_id"]].append(record)
    rng = Random(f"r1-bird:{SEED}:{stream}")
    databases = sorted(pools)
    rng.shuffle(databases)
    for db in databases:
        rng.shuffle(pools[db])
    return list(islice(pt3.round_robin(databases, pools), cap))


def summary(records):
    by_difficulty = defaultdict(list)
    for entry in records:
        by_difficulty[entry["difficulty"]].append(entry)
    return {
        layer: {
            "questions": len(entries),
            "databases": len({entry["sample"]["database"]["db_id"] for entry in entries}),
            "prompt_tokens": sft_data.lengths([entry["prompt_tokens"] for entry in entries]),
            "retrieved_schema": sum(entry["schema_mode"] != "full" for entry in entries),
            "reference_rows": sft_data.lengths([len(entry["sample"]["reference_result"]["rows"])
                                                for entry in entries]),
        }
        for layer, entries in sorted(by_difficulty.items())
    }


def sft_record(entry):
    return {"sample_id": entry["sample"]["sample_id"], "db_id": entry["sample"]["database"]["db_id"],
            "prompt_sha256": entry["prompt_sha256"], "sql": entry["target_sql"],
            "input_ids": entry["input_ids"], "labels": entry["labels"]}


def sft_controls(reserve):
    source = []
    with sft_data.DATA.open() as stream:
        for line, checked in zip(stream, sft_data.training_rows(), strict=True):
            row = json.loads(line)
            if any(row[key] != value for key, value in checked.items()):
                raise ValueError("Locked Spider tokens changed")
            source.append(row)
    spider = Random(SEED).sample(source, 512)
    if len(reserve) != 256:
        return {}
    mixed = spider[:256] + [sft_record(entry) for entry in reserve]
    order = list(range(512))
    Random(SEED).shuffle(order)
    return {"spider_rehearsal": [spider[i] for i in order], "mixed_sft": [mixed[i] for i in order]}


def write_records(path, records):
    with path.open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    return {"rows": len(records), "sha256": sha256_file(path)}


def read_split(split, source):
    path = bird_train.OUTPUT / f"{split}.jsonl"
    if sha256_file(path) != source["splits"][split]["sha256"]:
        raise ValueError(f"R1-1 split changed: {split}")
    with path.open(encoding="utf-8") as stream:
        return list(map(json.loads, stream))


def verify_snapshots(source):
    for snapshot in source["snapshots"].values():
        if sha256_file(ROOT / snapshot["path"]) != snapshot["sha256"]:
            raise ValueError(f"SQLite snapshot changed: {snapshot['path']}")


def confirm_picks(eligible, split, tokenizer, audit_report):
    """Confirm archived results under the scoring budget before fixing membership."""
    indexes = {}
    checked = set()
    while True:
        chosen = round_robin(eligible, LIMITS[split], split)
        if split != "dev":
            chosen = chosen[:len(chosen) // BATCH_SIZE * BATCH_SIZE]
        reserve = []
        if split == "train":
            keys = {entry["sample"]["sample_id"] for entry in chosen}
            reserve = round_robin(
                [entry for entry in eligible if entry["sample"]["sample_id"] not in keys],
                256, "bird-reserve")
        rejected = set()
        for entry in chosen + reserve:
            row = entry["sample"]
            key = row["sample_id"]
            if key in checked:
                continue
            try:
                replayed = prepare(dict(row), tokenizer, indexes, Counter())
                if replayed != entry:
                    raise sft_data.Excluded("result_changed")
            except sft_data.Excluded as exc:
                reason = f"confirmation_{exc}"
                audit_report["excluded"][key] = reason
                audit_report["exclusion_counts"][reason] += 1
                audit_report["eligible"] -= 1
                audit_report["by_difficulty"][entry["difficulty"]]["eligible"] -= 1
                audit_report["by_difficulty"][entry["difficulty"]][reason] += 1
                rejected.add(key)
            else:
                checked.add(key)
        if not rejected:
            return chosen, reserve, eligible
        eligible = [entry for entry in eligible if entry["sample"]["sample_id"] not in rejected]


def build(stage):
    check_settings()
    historical = read_json(R1_2)
    for name, digest in historical["inputs"].items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError(f"R1-2 input differs from frozen version: {name}")
    source = read_json(bird_train.LOCK)
    verify_snapshots(source)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    picks, audits, files, batches, profiles = {}, {}, {}, {}, {}
    for split in bird_train.SPLITS:
        eligible, audits[split] = audit(read_split(split, source), tokenizer)
        picks[split], backup, eligible = confirm_picks(eligible, split, tokenizer, audits[split])
        if split == "train":
            reserve = backup
        profiles[split] = summary(picks[split])
        audits[split]["eligible_profile"] = summary(eligible)
        print(f"{split}: {len(eligible)}/{audits[split]['input']} eligible, "
              f"{len(picks[split])} confirmed", file=sys.stderr, flush=True)
    check_isolation({name: [entry["sample"] for entry in entries] for name, entries in picks.items() if entries})
    checks = {}
    for split, entries in picks.items():
        min_databases, min_questions = bird_train.MINIMUMS[split]
        checks[split] = (len(entries) >= min_questions
                         and len({entry["sample"]["database"]["db_id"] for entry in entries}) >= min_databases)
        ids = [entry["sample"]["sample_id"] for entry in entries]
        batches[split] = [ids[i:i + BATCH_SIZE] for i in range(0, len(ids), BATCH_SIZE)]
        files[split] = write_records(stage / f"{split}.jsonl", entries)
    files["bird_reserve"] = write_records(stage / "bird_reserve.jsonl", reserve)
    controls = sft_controls(reserve)
    for name, entries in controls.items():
        files[name] = write_records(stage / f"{name}.jsonl", entries)
        files[name]["steps"] = len(entries) // 4
        files[name]["supervised_tokens"] = sum(sum(label != sft_data.IGNORE for label in row["labels"])
                                               for row in entries)
    spider_profile = {half: counts["by_difficulty"] for half, counts in historical["halves"].items()}
    comparisons = {
        half: [layer for layer, bird in profiles[half].items()
               if bird["questions"] >= 20 and bird["databases"] >= 4
               and spider_profile[half].get(layer, {}).get("questions", 0) >= 20
               and spider_profile[half][layer]["databases"] >= 4]
        for half in ("diagnostic", "holdout")
    }
    shared = ({entry["sample"]["database"]["db_id"] for entry in reserve}
              & {entry["sample"]["database"]["db_id"] for entry in picks["train"]})
    return {
        "version": 1, "seed": SEED, "inputs": {path.relative_to(ROOT).as_posix(): sha256_file(path)
                 for path in (R1_2, bird_train.LOCK, PROTOCOL_LOCK, sft_data.LOCK, Path(__file__).resolve())},
        "audit": audits, "profiles": profiles, "comparison_layers": comparisons,
        "meets_minimum": checks, "batch_members": batches, "files": files,
        "reserve_shared_training_databases": sorted(shared), "mixed_sft_ready": bool(controls),
    }


def restore(stage, report, source):
    """Replay frozen members without letting machine load change membership."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    indexes = {}
    for split in bird_train.SPLITS:
        rows = {row["sample_id"]: row for row in read_split(split, source)}
        keys = [key for batch in report["batch_members"][split] for key in batch]
        write_records(stage / f"{split}.jsonl",
                      [prepare(rows[key], tokenizer, indexes, Counter()) for key in keys])
        if split == "train":
            excluded = set(keys) | report["audit"][split]["excluded"].keys()
            pool = [{"sample": row} for key, row in rows.items() if key not in excluded]
            reserve = [prepare(entry["sample"], tokenizer, indexes, Counter())
                       for entry in round_robin(pool, 256, "bird-reserve")]
            write_records(stage / "bird_reserve.jsonl", reserve)
            for name, control in sft_controls(reserve).items():
                write_records(stage / f"{name}.jsonl", control)
        print(f"Replayed {split}: {len(keys)} frozen questions", file=sys.stderr, flush=True)


def verify_files(directory, report):
    for name, spec in report["files"].items():
        if sha256_file(directory / f"{name}.jsonl") != spec["sha256"]:
            raise ValueError(f"Frozen {name} output differs from the lock")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--print-lock", action="store_true")
    modes.add_argument("--freeze", action="store_true", help="Build a new lock and publish confirmed inputs")
    args = parser.parse_args()
    if args.freeze and (LOCK.exists() or OUTPUT.exists()):
        raise FileExistsError("R1-3 lock or output already exists")
    if not args.print_lock and not args.freeze:
        check_settings()
        report = read_json(LOCK)
        for name, digest in report["inputs"].items():
            if sha256_file(ROOT / name) != digest:
                raise ValueError(f"R1-3 input differs from lock: {name}")
        source = read_json(bird_train.LOCK)
        verify_snapshots(source)
        if OUTPUT.exists():
            verify_files(OUTPUT, report)
            print(json.dumps(report["meets_minimum"]))
            return
    with TemporaryDirectory(dir=OUTPUT.parent) as temp:
        stage = Path(temp) / OUTPUT.name
        stage.mkdir()
        if args.print_lock:
            print(json.dumps(build(stage), ensure_ascii=False, indent=2, sort_keys=True))
            return
        if args.freeze:
            report = build(stage)
            LOCK.parent.mkdir(parents=True, exist_ok=True)
            with LOCK.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True)
                stream.write("\n")
            stage.rename(OUTPUT)
            print(json.dumps(report["meets_minimum"]))
            return
        restore(stage, report, source)
        verify_files(stage, report)
        stage.rename(OUTPUT)
    print(json.dumps(report["meets_minimum"]))


if __name__ == "__main__":
    main()

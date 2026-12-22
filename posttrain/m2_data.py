"""Build or replay the locked three-source 7B SFT and GRPO training data."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from sqlglot import parse_one
from sqlglot.errors import SqlglotError
from transformers import AutoTokenizer

from data import bird_train, synsql_subset
from data.convert_datasets import ROOT, json_cell, sha256_file
from evaluation.result_comparison import compare_results
from posttrain import sft_data, spider
from posttrain.m1_baseline import MODEL_FILES, MODEL_PATH, MODEL_REPO, REVISION, read_json, read_rows, save_json, save_rows
from posttrain.protocol import DECODE, EXECUTION, MAX_INPUT, PromptTooLong, make_prompt
from posttrain.r1_bird import replay
from posttrain.r1_spider import difficulty
from runtime.schema_retrieval import SchemaIndex


DESTINATION = ROOT / "data/processed/m2-1"
FREEZE = ROOT / "evaluation/baselines/m1-1/freeze.json"
PROTOCOL = Path(__file__).with_name("protocol.lock.json")
SYNSQL_CHECKSUMS = "5924c224b100ae8aed7b3a2e001a8738b29f5c695cbfecca1226093ae3bb2365"
SEED = 42
BIRD_SNAPSHOT_LIMIT = 300 * 2**20
LEVELS = ("basic", "intermediate", "complex")
QUOTAS = {
    "grpo": {"spider": (160, 280, 160), "bird": (96, 320, 184), "synsql": (40, 46, 234)},
    "sft": {"spider": (1250, 1750, 1000), "bird": (200, 1000, 600), "synsql": (95, 150, 555)},
}


def verified(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"Input differs from locked SHA-256: {path}")
    return read_rows(path)


def load_inputs():
    spider_lock = read_json(spider.LOCK)
    bird_lock = read_json(bird_train.LOCK)
    synsql = synsql_subset.DESTINATION
    synsql_lock = read_json(synsql / "manifest.json")
    if (synsql_lock["dataset"], synsql_lock["revision"], synsql_lock["license"],
            synsql_lock["source_archive_sha256"], synsql_lock["source_prefix_sha256"]) != (
            "seeklhy/SynSQL-2.5M", synsql_subset.REVISION, "Apache-2.0",
            synsql_subset.DATABASE_SHA256, synsql_subset.PREFIX_SHA256):
        raise ValueError("Unexpected SynSQL candidate release")
    checksum_file = synsql / "SHA256SUMS"
    if sha256_file(checksum_file) != SYNSQL_CHECKSUMS:
        raise ValueError("SynSQL candidate checksums changed")
    synsql_digests = dict(line.split("  ", 1)[::-1] for line in checksum_file.read_text().splitlines())
    if sha256_file(synsql / "manifest.json") != synsql_digests["manifest.json"]:
        raise ValueError("SynSQL provenance manifest changed")

    spider_rows = verified(spider.SOURCE, spider_lock["source_sha256"])
    if sha256_file(spider.SEEN) != spider_lock["seen_test_sha256"]:
        raise ValueError("Historical Spider membership changed")
    spider_parts, excluded = spider.partition(spider_rows, set(spider.SEEN.read_text().splitlines()))
    if excluded != spider_lock["excluded"]:
        raise ValueError("Spider exclusion counts changed")
    for split, rows in spider_parts.items():
        spec = spider_lock["splits"][split]
        ids = "".join(row["sample_id"] + "\n" for row in rows)
        if len(rows) != spec["rows"] or sha256(ids.encode()).hexdigest() != spec["members_sha256"]:
            raise ValueError(f"Spider membership changed: {split}")

    legacy_lock = read_json(sft_data.LOCK)
    legacy_rows = verified(sft_data.DATA, legacy_lock["output_sha256"])
    legacy = {row["sample_id"]: row for row in legacy_rows}
    spider_sft = [row for row in spider_parts["sft"]
                  if row["source"]["record_id"] not in legacy_lock["excluded"]]
    if (len(spider_sft) != len(legacy_rows) or len(legacy_rows) != legacy_lock["included"]
            or {row["sample_id"] for row in spider_sft} != legacy.keys()
            or any(legacy[row["sample_id"]]["db_id"] != row["database"]["db_id"] for row in spider_sft)):
        raise ValueError("Historical Spider SFT IDs or databases differ from the frozen inputs")

    bird_parts = {split: verified(bird_train.OUTPUT / f"{split}.jsonl", spec["sha256"])
                  for split, spec in bird_lock["splits"].items()}
    bird_sizes = bird_lock["snapshots"]
    bird_candidates, bird_omitted = [], Counter()
    for row in bird_parts["train"]:
        db = row["database"]
        spec = bird_sizes[db["db_id"].split("/", 1)[1]]
        if (db["path"], db["sha256"]) != (spec["path"], spec["sha256"]):
            raise ValueError(f"BIRD database differs from the locked snapshot: {db['db_id']}")
        if spec["bytes"] > BIRD_SNAPSHOT_LIMIT:
            bird_omitted[db["db_id"]] += 1
        else:
            bird_candidates.append(row)
    mini_dev = verified(bird_train.MINI_DEV, bird_lock["reference_sets"][
        bird_train.MINI_DEV.relative_to(ROOT).as_posix()])
    for path, digest in synsql_lock["overlap_check_sources"].items():
        if sha256_file(ROOT / path) != digest:
            raise ValueError(f"SynSQL overlap inputs changed: {path}")
    synsql_parts = {}
    for pool in QUOTAS:
        name = f"{pool}_candidates.jsonl"
        rows = verified(synsql / name, synsql_digests[name])
        if len(rows) != synsql_lock["counts"][pool]["samples"]:
            raise ValueError(f"SynSQL candidate count changed: {pool}")
        for row in rows:
            db = row["database"]
            db_name = (ROOT / db["path"]).relative_to(synsql).as_posix()
            if db["sha256"] != synsql_digests[db_name] or row["source"]["revision"] != synsql_subset.REVISION:
                raise ValueError(f"SynSQL snapshot or revision differs: {row['sample_id']}")
        synsql_parts[pool] = rows

    protected = (spider_parts["dev"] + spider_parts["reserve"] + mini_dev
                 + bird_parts["dev"] + bird_parts["diagnostic"] + bird_parts["holdout"])
    pools = {
        "grpo": {"spider": ("feedback", spider_parts["feedback"]),
                 "bird": ("bird_train/train", bird_candidates),
                 "synsql": ("synsql/grpo", synsql_parts["grpo"])},
        "sft": {"spider": ("sft", spider_sft),
                "bird": ("bird_train/train", bird_candidates),
                "synsql": ("synsql/sft", synsql_parts["sft"])},
    }
    fingerprints = {
        path.relative_to(ROOT).as_posix(): sha256_file(path) for path in (
            spider.LOCK, sft_data.LOCK, bird_train.LOCK, checksum_file, synsql / "manifest.json", FREEZE, PROTOCOL,
        )
    }
    return pools, protected, legacy, fingerprints, dict(bird_omitted)


def load_tokenizer():
    freeze = read_json(FREEZE)
    model = freeze["model"]
    if ((model["repository"], model["revision"]) != (MODEL_REPO, REVISION)
            or freeze["protocol_sha256"] != sha256_file(PROTOCOL)
            or freeze["decode"] != DECODE or freeze["execution"] != EXECUTION):
        raise ValueError("M1 model, prompt, or execution protocol changed")
    for name in MODEL_FILES:
        if sha256_file(MODEL_PATH / name) != model["files_sha256"][name]:
            raise ValueError(f"Frozen 7B tokenizer or config changed: {name}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    if tokenizer.eos_token_id != DECODE["eos_token_id"][0] or tokenizer.pad_token_id != DECODE["pad_token_id"]:
        raise ValueError("Unexpected 7B special tokens")
    return tokenizer


def verify_training_snapshots(pools, protected):
    protected_names = {bird_train.normalize_db(row["database"]["db_id"]) for row in protected}
    protected_hashes = {row["database"]["sha256"] for row in protected}
    snapshots, blocked = {}, set()
    for pool in pools.values():
        for source, (_, rows) in pool.items():
            for row in rows:
                db = row["database"]
                if (row["source"]["dataset"] != source or row["source"]["split"] != "train"
                        or row["language"] != "en" or db["dialect"] != "sqlite"):
                    raise ValueError(f"Training source boundary changed: {row['sample_id']}")
                if (bird_train.normalize_db(db["db_id"]) in protected_names
                        or db["sha256"] in protected_hashes):
                    blocked.add(db["db_id"])
                    continue
                if snapshots.setdefault(db["path"], db) != db:
                    raise ValueError(f"Inconsistent training database identity: {db['path']}")
    for path, db in sorted(snapshots.items()):
        if sha256_file(ROOT / path) != db["sha256"]:
            raise ValueError(f"Training SQLite snapshot changed: {path}")
    print(f"Verified {len(snapshots)} training SQLite snapshots", flush=True)
    return snapshots, blocked


def sql_digest(database, sql):
    _, key = spider.sql_key({"database": database, "reference_sql": sql})
    return sha256(f"{database['sha256']}\n{key}".encode()).hexdigest()


def matches(result, reference, row):
    comparators = ("spider", "bird") if row["source"]["dataset"] == "bird" else ("spider",)
    return all(compare_results(name, result, reference, reference_sql=row["reference_sql"]) is True
               for name in comparators)


def prepare(row, partition, level, pool, tokenizer, indexes, historical, reserved_sql):
    database = row["database"]
    sql = row["reference_sql"]
    if synsql_subset.needs_runtime_state(parse_one(sql, read="sqlite")):
        raise sft_data.Excluded("runtime_dependent_sql")
    target = sft_data.target_sql(sql, row["schema"])
    sql_keys = sorted({sql_digest(database, sql), sql_digest(database, target)})
    if reserved_sql.intersection(sql_keys):
        raise sft_data.Excluded("grpo_sql_overlap")

    key = database["sha256"]
    if key not in indexes:
        indexes[key] = SchemaIndex(row["schema"])
    try:
        prompt = make_prompt(row["question"], indexes[key], tokenizer)
    except PromptTooLong:
        raise sft_data.Excluded("prompt_length") from None
    encoded = sft_data.encode(prompt, target, tokenizer)
    if historical and (prompt.sha256 != historical["prompt_sha256"] or target != historical["sql"]):
        raise ValueError(f"Historical Spider SFT target or 7B input changed: {row['sample_id']}")

    path = ROOT / database["path"]
    for attempt in range(2):
        try:
            reference = replay(path, sql, "reference")
            actual = reference if target == sql else replay(path, target, "target")
        except sft_data.Excluded as exc:
            if attempt == 0 and str(exc).endswith("_timeout"):
                continue
            raise
        break
    frozen = row["reference_result"]
    if frozen["status"] == "ok" and not matches(reference, frozen, row):
        raise sft_data.Excluded("source_reference_mismatch")
    if not matches(actual, reference, row):
        raise sft_data.Excluded("target_reference_mismatch")
    if frozen["status"] != "ok":
        if row["source"]["dataset"] != "bird" or frozen["status"] != "not_executed":
            raise ValueError(f"Unexpected source reference status: {row['sample_id']}")
        frozen = {"status": "ok", "columns": list(reference.columns),
                  "rows": [[json_cell(cell) for cell in values] for values in reference.rows]}
    reference_hash = sha256(json.dumps(frozen, ensure_ascii=False, sort_keys=True,
                                       separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    record = {
        "sample_id": row["sample_id"], "source": row["source"], "source_partition": partition,
        "database": database, "difficulty": level, "source_difficulty": row["difficulty"],
        "question_sha256": sha256(spider.question_key(row).encode()).hexdigest(),
        "normalized_sql_sha256": sql_keys, "reference_result_sha256": reference_hash,
        "prompt_sha256": prompt.sha256, "prompt_tokens": len(prompt.input_ids),
        "target_tokens": len(encoded["input_ids"]) - len(prompt.input_ids),
        "schema_mode": prompt.schema_mode,
    }
    if pool == "sft":
        return record | {"sql": target, **encoded}
    return record | {"question": row["question"], "schema": row["schema"], "reference_sql": sql,
                     "reference_result": frozen, "input_ids": prompt.input_ids}


def ordered(rows, seed):
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda row: row["sample_id"]):
        groups[row["database"]["db_id"]].append(row)
    rng = Random(seed)
    names = sorted(groups)
    rng.shuffle(names)
    for name in names:
        rng.shuffle(groups[name])
    return deque(row for batch in zip_longest(*(groups[name] for name in names))
                 for row in batch if row is not None)


def fingerprints(records):
    return (
        {row["sample_id"] for row in records},
        {row["question_sha256"] for row in records},
        {key for row in records for key in row["normalized_sql_sha256"]},
    )


def select(pool, sources, protected_questions, blocked_databases, tokenizer, indexes, historical, reserved):
    reserved_ids, reserved_questions, reserved_sql = fingerprints(reserved)
    used_ids, used_questions, used_sql = set(), set(), set()
    selected, reports = [], {}
    for source, (partition, rows) in sources.items():
        groups = {level: [] for level in LEVELS}
        excluded = Counter()
        for row in rows:
            if row["database"]["db_id"] in blocked_databases:
                excluded["protected_database_overlap"] += 1
                continue
            question = spider.question_key(row)
            if question in protected_questions:
                excluded["protected_question_overlap"] += 1
                continue
            if row["sample_id"] in reserved_ids or sha256(question.encode()).hexdigest() in reserved_questions:
                excluded["grpo_id_or_question_overlap"] += 1
                continue
            try:
                groups[difficulty(row["reference_sql"])].append(row)
            except SqlglotError:
                excluded["sql_parse_error"] += 1
        pending = {level: ordered(group, f"{SEED}:{pool}:{source}:{level}")
                   for level, group in groups.items()}

        def take(level):
            while pending[level]:
                row = pending[level].popleft()
                sample_id = row["sample_id"]
                question = sha256(spider.question_key(row).encode()).hexdigest()
                if sample_id in used_ids or question in used_questions:
                    excluded["duplicate_id_or_question"] += 1
                    continue
                try:
                    record = prepare(row, partition, level, pool, tokenizer, indexes,
                                     historical.get(sample_id), reserved_sql)
                except (sft_data.Excluded, SqlglotError) as exc:
                    excluded[str(exc) if isinstance(exc, sft_data.Excluded) else "sql_parse_error"] += 1
                    continue
                keys = record["normalized_sql_sha256"]
                if pool == "grpo" and used_sql.intersection(keys):
                    excluded["duplicate_grpo_sql"] += 1
                    continue
                used_ids.add(sample_id)
                used_questions.add(question)
                used_sql.update(keys)
                return record
            return None

        requested = QUOTAS[pool][source]
        picks = []
        for level, quota in zip(LEVELS, requested, strict=True):
            for _ in range(quota):
                record = take(level)
                if record is None:
                    break
                picks.append(record)
        while len(picks) < sum(requested) and any(pending.values()):
            for level in LEVELS:
                if len(picks) == sum(requested):
                    break
                record = take(level)
                if record is not None:
                    picks.append(record)
        excluded["outside_quota"] = sum(map(len, pending.values()))
        if len(picks) + excluded.total() != len(rows):
            raise ValueError(f"{pool}/{source} candidate accounting mismatch")
        reports[source] = {
            "partition": partition, "candidates": len(rows), "included": len(picks),
            "candidate_difficulty": {level: len(group) for level, group in groups.items()},
            "requested": dict(zip(LEVELS, requested, strict=True)),
            "selected_difficulty": dict(Counter(row["difficulty"] for row in picks)),
            "excluded": dict(excluded),
        }
        print(pool, source, reports[source], flush=True)
        selected.extend(picks)
    Random(f"{SEED}:{pool}:final").shuffle(selected)
    return selected, reports


def summarize(records, pool, output):
    target_lens = [row["target_tokens"] for row in records]
    prompt_lens = [row["prompt_tokens"] for row in records]
    for row in records:
        ids, start = row["input_ids"], row["prompt_tokens"]
        if not 0 < start <= MAX_INPUT or not 1 < row["target_tokens"] <= sft_data.MAX_TARGET:
            raise ValueError(f"Invalid prompt or SQL target length: {row['sample_id']}")
        if pool == "sft":
            if (row["labels"] != [sft_data.IGNORE] * start + ids[start:]
                    or ids[-1] != DECODE["eos_token_id"][0]
                    or len(ids) != start + row["target_tokens"]):
                raise ValueError(f"Invalid assistant-only labels: {row['sample_id']}")
        elif len(ids) != start:
            raise ValueError(f"GRPO input includes tokens beyond the prompt: {row['sample_id']}")
    return {
        "rows": len(records), "sha256": save_rows(output, records),
        "by_database": dict(Counter(row["database"]["db_id"] for row in records)),
        "prompt_tokens": sft_data.lengths(prompt_lens), "sql_target_with_eos_tokens": sft_data.lengths(target_lens),
        "sequence_tokens": sft_data.lengths([p + t for p, t in zip(prompt_lens, target_lens, strict=True)]),
    }


def build(out, frozen=None):
    pools, protected, history, inputs, bird_omitted = load_inputs()
    snapshots, blocked_databases = verify_training_snapshots(pools, protected)
    tokenizer = load_tokenizer()
    protected_questions = {spider.question_key(row) for row in protected}
    manifest = {
        "version": 1, "seed": SEED, "model_repository": MODEL_REPO, "model_revision": REVISION,
        "execution": EXECUTION, "inputs_sha256": inputs, "source_snapshots": snapshots,
        "blocked_training_databases": sorted(blocked_databases),
        "bird_snapshot_max_bytes": BIRD_SNAPSHOT_LIMIT, "bird_rows_omitted_by_database": bird_omitted,
        "historical_spider_sft_rows": len(history), "pool_sources": {}, "outputs": {},
        "max_prompt_tokens": MAX_INPUT, "max_target_tokens": sft_data.MAX_TARGET,
        "eos_token_id": tokenizer.eos_token_id, "ignore_index": sft_data.IGNORE,
    }
    locked = read_json(frozen / "manifest.json") if frozen else None
    members = verified(frozen / "members.jsonl", locked["members_sha256"]) if frozen else []
    if locked and (inputs != locked["inputs_sha256"] or snapshots != locked["source_snapshots"]):
        raise ValueError("Frozen M2 inputs changed")
    chosen, index = {}, {}
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "payload"
        stage.mkdir()
        for pool, sources in pools.items():
            reserved = chosen.get("grpo", [])
            if locked:
                lookup = {row["sample_id"]: (partition, row)
                          for partition, rows in sources.values() for row in rows}
                reserved_sql = fingerprints(reserved)[2]
                records = []
                for member in (row for row in members if row["pool"] == pool):
                    partition, row = lookup[member["sample_id"]]
                    if (row["database"]["db_id"] in blocked_databases
                            or spider.question_key(row) in protected_questions):
                        raise ValueError(f"Frozen training sample overlaps a protected partition: {member}")
                    records.append(prepare(row, partition, difficulty(row["reference_sql"]), pool,
                                           tokenizer, index, history.get(row["sample_id"]), reserved_sql))
                source_report = locked["pool_sources"][pool]
            else:
                records, source_report = select(pool, sources, protected_questions, blocked_databases,
                                                tokenizer, index, history, reserved)
            chosen[pool] = records
            manifest["pool_sources"][pool] = source_report
            manifest["outputs"][pool] = summarize(records, pool, stage / f"{pool}.jsonl")
            print(f"{pool}: {len(records)} rows, {manifest['outputs'][pool]['sha256']}", flush=True)
        left, right = map(fingerprints, (chosen["grpo"], chosen["sft"]))
        overlap = [len(a & b) for a, b in zip(left, right, strict=True)]
        if any(overlap) or any(len(keys[0]) != len(records) or len(keys[1]) != len(records)
                               for keys, records in ((left, chosen["grpo"]), (right, chosen["sft"]))):
            raise ValueError("Duplicate IDs or questions, or overlap between SFT and GRPO")
        for pool, reports in manifest["pool_sources"].items():
            for source, report in reports.items():
                if set(report["selected_difficulty"]) != set(LEVELS):
                    raise ValueError(f"{pool}/{source} does not cover all difficulty levels")
        if not 1000 <= len(chosen["grpo"]) <= 3000:
            raise ValueError("GRPO reservation is outside the requested size")
        manifest["overlap"] = dict(zip(("sample_id", "question", "same_snapshot_sql"), overlap, strict=True))
        manifest["members_sha256"] = save_rows(stage / "members.jsonl", [
            {"pool": pool, "sample_id": row["sample_id"]} for pool, rows in chosen.items() for row in rows
        ])
        if locked and manifest != locked:
            raise ValueError("Rebuilt M2 pack differs from the archived manifest")
        save_json(stage / "manifest.json", manifest)
        stage.rename(out)


def training_rows(folder=DESTINATION):
    """Yield the already tokenized assistant-only SFT records after hash verification."""
    manifest = read_json(folder / "manifest.json")
    for row in verified(folder / "sft.jsonl", manifest["outputs"]["sft"]["sha256"]):
        yield {"input_ids": row["input_ids"], "labels": row["labels"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=DESTINATION)
    parser.add_argument("--frozen", type=Path, help="Rebuild from an archived manifest and ordered members")
    args = parser.parse_args()
    build(args.output, args.frozen)

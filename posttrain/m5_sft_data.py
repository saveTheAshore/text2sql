"""Expand the frozen SFT set on CPU while preserving the entire M2-1 GRPO pool."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from sqlglot import parse_one
from sqlglot.errors import SqlglotError

from data import bird_train, synsql_subset
from data.convert_datasets import FORMAT_VERSION, ROOT, json_cell, sha256_file
from posttrain import m2_data as m2, sft_data, spider
from posttrain.m1_baseline import read_json, read_rows, save_json, save_rows
from posttrain.r1_bird import replay
from posttrain.r1_spider import difficulty
from posttrain.protocol import decode_completion

BASELINE = ROOT / "evaluation/baselines/m2-1"
SEED = 42
SYNSQL_TARGET = 4000


def load_original(folder):
    manifest = read_json(BASELINE / "manifest.json")
    if sha256_file(folder / "manifest.json") != sha256_file(BASELINE / "manifest.json"):
        raise ValueError("M2-1 manifest differs")
    pools = {name: m2.verified(folder / f"{name}.jsonl", spec["sha256"])
             for name, spec in manifest["outputs"].items()}
    if any(len(rows) != manifest["outputs"][name]["rows"] for name, rows in pools.items()):
        raise ValueError("M2-1 row count differs")
    members = m2.verified(folder / "members.jsonl", manifest["members_sha256"])
    if members != [{"pool": pool, "sample_id": row["sample_id"]}
                   for pool in ("grpo", "sft") for row in pools[pool]]:
        raise ValueError("M2-1 membership differs")
    return manifest, pools


def synsql_candidates(prefix_files, originals):
    prefix = b"".join(path.read_bytes() for path in prefix_files)
    if len(prefix) != synsql_subset.PREFIX_BYTES or sha256(prefix).hexdigest() != synsql_subset.PREFIX_SHA256:
        raise ValueError("SynSQL prefix differs from the pinned M2-1 source")
    databases = {row["database"]["db_id"]: (row["database"], row["schema"]) for row in originals}
    known = {row["sample_id"] for row in originals}
    other_questions, _, _, _ = synsql_subset.existing_keys()
    candidates = []
    for index, source in enumerate(synsql_subset.read_prefix(prefix)):
        name = "synsql/" + source["db_id"]
        if name not in databases:
            continue
        record_id = f"json_index:{index}"
        sample_id = f"synsql/{synsql_subset.REVISION}/train/{record_id}"
        if sample_id in known:
            continue
        db, schema = databases[name]
        candidates.append({
            "format_version": FORMAT_VERSION, "sample_id": sample_id,
            "source": {"dataset": "synsql", "revision": synsql_subset.REVISION,
                       "split": "train", "record_id": record_id},
            "language": "en", "question": source["question"].strip(), "database": db,
            "schema": schema, "reference_sql": source["sql"].strip(),
            "context": (source.get("external_knowledge") or "").strip(),
            "difficulty": {"scheme": "synsql", "label": source["sql_complexity"]},
        })
    return candidates, other_questions


def prepare_candidate(row, partition, tokenizer, indexes, history, reserved_sql):
    level = difficulty(row["reference_sql"])
    if row["source"]["dataset"] == "synsql" and "reference_result" not in row:
        if synsql_subset.needs_runtime_state(parse_one(row["reference_sql"], read="sqlite")):
            raise sft_data.Excluded("runtime_dependent_sql")
        result = replay(ROOT / row["database"]["path"], row["reference_sql"], "reference")
        row = row | {"reference_result": {
            "status": "ok", "columns": list(result.columns),
            "rows": [[json_cell(cell) for cell in values] for values in result.rows],
        }}
    return m2.prepare(row, partition, level, "sft", tokenizer, indexes,
                      history.get(row["sample_id"]), reserved_sql)


def append_candidates(source, partition, candidates, current, reserved, protected_questions,
                      blocked, tokenizer, indexes, history, desired=None, extra_protected=()):
    reserved_ids, reserved_questions, reserved_sql = reserved
    used_ids, used_questions, used_sql = m2.fingerprints(current)
    exclusions = Counter()
    added = []
    # Round-robin across databases within the original SynSQL difficulty levels.
    if source == "synsql":
        strata = defaultdict(list)
        for row in candidates:
            strata[row["difficulty"]["label"]].append(row)
        queues = {label: m2.ordered(strata[label], f"{SEED}:m5-sft:{label}")
                  for label in synsql_subset.DIFFICULTIES}
        def rows_in_order():
            while any(queues.values()):
                for queue in queues.values():
                    if queue:
                        yield queue.popleft()
        ordered = rows_in_order()
    else:
        ordered = iter(m2.ordered(candidates, f"{SEED}:m5-sft:{source}"))
    for row in ordered:
        if desired is not None and len(added) >= desired:
            exclusions["outside_quota"] += 1
            continue
        sid = row["sample_id"]
        question = spider.question_key(row)
        key = sha256(question.encode()).hexdigest()
        if sid in used_ids:
            exclusions["already_in_original_sft"] += 1
            continue
        if row["database"]["db_id"] in blocked:
            exclusions["protected_database_overlap"] += 1
            continue
        if not question or question in protected_questions or question in extra_protected:
            exclusions["protected_or_empty_question"] += 1
            continue
        if sid in reserved_ids or key in reserved_questions:
            exclusions["grpo_id_or_question_overlap"] += 1
            continue
        if key in used_questions:
            exclusions["duplicate_question"] += 1
            continue
        try:
            if source == "synsql" and "reference_result" not in row:
                difficulty(row["reference_sql"])
                if synsql_subset.needs_runtime_state(parse_one(row["reference_sql"], read="sqlite")):
                    raise sft_data.Excluded("runtime_dependent_sql")
                if m2.sql_digest(row["database"], row["reference_sql"]) in used_sql:
                    raise sft_data.Excluded("duplicate_synthetic_sql")
            record = prepare_candidate(row, partition, tokenizer, indexes, history, reserved_sql)
            if source == "synsql" and used_sql.intersection(record["normalized_sql_sha256"]):
                raise sft_data.Excluded("duplicate_synthetic_sql")
        except (sft_data.Excluded, SqlglotError) as exc:
            exclusions[str(exc) if isinstance(exc, sft_data.Excluded) else "sql_parse_error"] += 1
            continue
        used_ids.add(sid)
        used_questions.add(key)
        used_sql.update(record["normalized_sql_sha256"])
        added.append(record)
        current.append(record)
        if len(added) % 500 == 0:
            print(f"{source}: {len(added)} additions", flush=True)
    if len(candidates) != len(added) + exclusions.total():
        raise ValueError(f"{source} accounting mismatch")
    report = {"candidates": len(candidates), "added": len(added), "excluded": dict(exclusions),
              "added_difficulty": dict(Counter(row["difficulty"] for row in added))}
    print(source, report, flush=True)
    return report


def summarize_sources(rows):
    counts = {}
    for source in m2.QUOTAS["sft"]:
        subset = [row for row in rows if row["source"]["dataset"] == source]
        counts[source] = {"rows": len(subset), "databases": len({r["database"]["db_id"] for r in subset}),
                          "difficulty": dict(Counter(row["difficulty"] for row in subset))}
        if source == "synsql":
            counts[source]["original_difficulty"] = dict(Counter(row["source_difficulty"]["label"] for row in subset))
    return counts


def build(original, prefix_files, out, frozen=None):
    original_manifest, original_rows = load_original(original)
    pools, protected, history, inputs, omitted = m2.load_inputs()
    if inputs != original_manifest["inputs_sha256"]:
        raise ValueError("M2-1 source inputs differ")
    # The earlier 300 MiB cap was for transferring snapshots. All BIRD snapshots
    # are local for this CPU build, and SFT training only needs the tokenized pack.
    bird_lock = read_json(bird_train.LOCK)
    bird_rows = m2.verified(bird_train.OUTPUT / "train.jsonl", bird_lock["splits"]["train"]["sha256"])
    for row in bird_rows:
        db = row["database"]
        snapshot = bird_lock["snapshots"][db["db_id"].split("/", 1)[1]]
        if (db["path"], db["sha256"]) != (snapshot["path"], snapshot["sha256"]):
            raise ValueError(f"Wrong BIRD snapshot: {db['db_id']}")
    pools["sft"]["bird"] = ("bird_train/train", bird_rows)
    snapshots, blocked = m2.verify_training_snapshots(pools, protected)
    if any(snapshots.get(path) != db for path, db in original_manifest["source_snapshots"].items()):
        raise ValueError("Original M2-1 snapshot identities differ")
    tokenizer = m2.load_tokenizer()
    old = original_rows["sft"]
    current = old.copy()
    reserved = m2.fingerprints(original_rows["grpo"])
    protected_questions = {spider.question_key(row) for row in protected}
    indexes = {}
    originals = pools["sft"]["synsql"][1]
    candidates, other_questions = synsql_candidates(prefix_files, originals)
    if frozen:
        locked = read_json(frozen / "manifest.json")
        members = m2.verified(frozen / "members.jsonl", locked["members_sha256"])
        old_by_id = {row["sample_id"]: row for row in old}
        lookup = {row["sample_id"]: (partition, row)
                  for partition, rows in pools["sft"].values() for row in rows}
        lookup.update({row["sample_id"]: ("synsql/sft", row) for row in candidates})
        replayed = dict(old_by_id)
        selected = []
        for member in members:
            sid = member["sample_id"]
            if member["original"] != (sid in old_by_id):
                raise ValueError("Incorrect original SFT membership")
            if sid not in old_by_id:
                partition, row = lookup[sid]
                selected.append((partition, row))
        # Group the frozen replays by SQLite snapshot to avoid cache thrashing
        # on the multi-GiB BIRD databases. Output order still follows members.
        selected.sort(key=lambda item: (item[1]["database"]["path"], item[1]["sample_id"]))
        for additions, (partition, row) in enumerate(selected, 1):
            sid = row["sample_id"]
            if (row["database"]["db_id"] in blocked or spider.question_key(row) in protected_questions
                    or (partition == "synsql/sft" and spider.question_key(row) in other_questions)):
                raise ValueError(f"Frozen addition crosses a protected boundary: {sid}")
            for attempt in range(3):
                try:
                    replayed[sid] = prepare_candidate(row, partition, tokenizer, indexes, history, reserved[2])
                except sft_data.Excluded as exc:
                    if not str(exc).endswith("_timeout") or attempt == 2:
                        raise ValueError(f"Frozen replay failed for {sid}: {exc}") from exc
                    print(f"Retrying frozen reference for {sid}: {exc}", flush=True)
                else:
                    break
            if additions % 500 == 0:
                print(f"Replayed {additions} additions", flush=True)
        current = [replayed[member["sample_id"]] for member in members]
        reports = locked["additions"]
    else:
        reports = {}
        for source in ("spider", "bird"):
            partition, source_rows = pools["sft"][source]
            reports[source] = append_candidates(source, partition, source_rows, current, reserved,
                                                 protected_questions, blocked, tokenizer, indexes, history)
        # The previous 800 candidates already underwent SynSQL's initial checks.
        reports["synsql"] = append_candidates(
            "synsql", "synsql/sft", originals + candidates, current, reserved, protected_questions,
            blocked, tokenizer, indexes, history,
            desired=SYNSQL_TARGET - sum(row["source"]["dataset"] == "synsql" for row in old),
            extra_protected=other_questions)
        Random(f"{SEED}:m5-sft:final").shuffle(current)
    sft_keys = m2.fingerprints(current)
    overlap = dict(zip(("sample_id", "question", "same_snapshot_sql"),
                       (len(a & b) for a, b in zip(sft_keys, reserved, strict=True)), strict=True))
    if any(overlap.values()) or len(sft_keys[0]) != len(current) or len(sft_keys[1]) != len(current):
        raise ValueError("Expanded SFT/GRPO isolation or internal uniqueness failed")
    new_by_id = {row["sample_id"]: row for row in current}
    if any(new_by_id[row["sample_id"]] != row for row in old):
        raise ValueError("An original SFT record changed")
    grpo_synsql = {r["database"]["sha256"] for r in original_rows["grpo"] if r["source"]["dataset"] == "synsql"}
    if any(row["source"]["dataset"] == "synsql" and row["database"]["sha256"] in grpo_synsql for row in current):
        raise ValueError("SynSQL SFT crosses into GRPO databases")
    for row in current:
        ids, start = row["input_ids"], row["prompt_tokens"]
        if decode_completion(ids[start:], tokenizer) != (row["sql"], "stop"):
            raise ValueError(f"Target decode differs for {row['sample_id']}")
        digest = sha256(json.dumps(ids[:start], separators=(",", ":")).encode()).hexdigest()
        if digest != row["prompt_sha256"]:
            raise ValueError(f"Prompt digest differs for {row['sample_id']}")

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent) as scratch:
        stage = Path(scratch) / "pack"
        stage.mkdir()
        spec = m2.summarize(current, "sft", stage / "sft.jsonl")
        old_ids = {row["sample_id"] for row in old}
        members = [{"pool": "sft", "sample_id": row["sample_id"],
                    "original": row["sample_id"] in old_ids} for row in current]
        manifest = {
            "version": 1, "experiment": "M5-2", "seed": SEED,
            "model_repository": m2.MODEL_REPO, "model_revision": m2.REVISION,
            "execution": m2.EXECUTION, "inputs_sha256": inputs,
            "source_snapshots": snapshots, "blocked_training_databases": sorted(blocked),
            "bird_now_available_large_database_rows": omitted,
            "original_manifest_sha256": sha256_file(BASELINE / "manifest.json"),
            "original_sft_sha256": original_manifest["outputs"]["sft"]["sha256"],
            "original_sft_rows": len(old), "grpo_sha256": original_manifest["outputs"]["grpo"]["sha256"],
            "grpo_rows": len(original_rows["grpo"]), "overlap": overlap,
            "synsql_source_prefix_sha256": synsql_subset.PREFIX_SHA256,
            "synsql_target_rows": SYNSQL_TARGET, "additions": reports,
            "original_sources": summarize_sources(old), "sources": summarize_sources(current),
            "max_prompt_tokens": m2.MAX_INPUT, "max_target_tokens": sft_data.MAX_TARGET,
            "ignore_index": sft_data.IGNORE, "eos_token_id": tokenizer.eos_token_id,
            "outputs": {"sft": spec}, "members_sha256": save_rows(stage / "members.jsonl", members),
        }
        if frozen and manifest != locked:
            raise ValueError("Rebuilt M5-2 data differs from the frozen manifest")
        save_json(stage / "manifest.json", manifest)
        stage.rename(out)
    print(f"Expanded SFT: {len(old)} -> {len(current)} rows, {spec['sha256']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, help="Replay the already selected expansion in frozen member order")
    args = parser.parse_args()
    build(args.original, args.prefix, args.out, args.frozen)

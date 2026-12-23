"""Build the expanded GRPO schedule from frozen M2-1 and formal E2 artifacts."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
from tarfile import open as open_tar
from tempfile import TemporaryDirectory

from data.bird_train import normalize_db
from data.convert_datasets import ROOT, sha256_file
from posttrain import m3_grpo
from posttrain.m1_baseline import read_json, read_rows, save_json, save_rows
from posttrain.m2_data import LEVELS, fingerprints
from posttrain.m3_e2 import AUDIT
from posttrain.spider import question_key


BASELINES = ROOT / "evaluation/baselines"
E2 = BASELINES / "m4/e2"
SEED = 43
CHECKPOINT_QUESTIONS = (256, 512, 768, 1024, 1280)
TRAIN_LIMIT_SECONDS = 10 * 3600
EVAL_BUDGET_SECONDS = 2 * 3600


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_inputs(data, adapter):
    manifest_path = m3_grpo.POOL_LOCK
    manifest = read_json(manifest_path)
    e1 = read_json(m3_grpo.E1_LOCK)
    e2 = read_json(E2 / "train/report.json")
    freeze = read_json(m3_grpo.FREEZE)
    manifest_digest = sha256_file(manifest_path)
    require(sha256_file(data / "manifest.json") == manifest_digest ==
            e1["sft_manifest_sha256"] == e2["pool_sha256"], "M2-1 manifest identity differs")
    require(sha256_file(m3_grpo.E1_LOCK) == e2["e1_report_sha256"], "E1 report identity differs")
    require(e1["base"] == e2["base"] == freeze["model"], "Base model identity differs")
    require(e1["adapter_sha256"] == e2["e1_adapter_sha256"], "E2 used a different E1 adapter")
    for name, key in (("adapter_model.safetensors", "adapter_sha256"),
                      ("adapter_config.json", "adapter_config_sha256")):
        require(sha256_file(adapter / name) == e1[key], f"Wrong E1 {name}")
    require(sha256_file(data / "members.jsonl") == manifest["members_sha256"] ==
            sha256_file(BASELINES / "m2-1/members.jsonl"), "M2-1 membership differs")
    pools = {}
    for pool in ("grpo", "sft"):
        path = data / f"{pool}.jsonl"
        spec = manifest["outputs"][pool]
        require(sha256_file(path) == spec["sha256"], f"Wrong M2-1 {pool} data")
        pools[pool] = read_rows(path)
        require(len(pools[pool]) == spec["rows"], f"Wrong {pool} count")
    require(e1["sft_sha256"] == manifest["outputs"]["sft"]["sha256"], "E1 used different SFT data")
    require(read_rows(data / "members.jsonl") == [
        {"pool": pool, "sample_id": row["sample_id"]}
        for pool, rows in pools.items() for row in rows
    ], "M2-1 records differ from the member order")

    left, right = map(fingerprints, (pools["grpo"], pools["sft"]))
    overlap = dict(zip(("sample_id", "question", "same_snapshot_sql"),
                       (len(a & b) for a, b in zip(left, right, strict=True)), strict=True))
    require(not any(overlap.values()), "SFT and GRPO overlap")
    for pool, keys in zip(pools, (left, right), strict=True):
        require(len(keys[0]) == len(keys[1]) == len(pools[pool]), f"Duplicate IDs or questions in {pool}")

    partitions = {"spider": "feedback", "bird": "bird_train/train", "synsql": "synsql/grpo"}
    for row in pools["grpo"]:
        db = row["database"]
        require(row["source"]["split"] == "train" and
                row["source_partition"] == partitions[row["source"]["dataset"]] and
                db == manifest["source_snapshots"][db["path"]] and
                db["db_id"] not in manifest["blocked_training_databases"], f"Invalid training source: {row['sample_id']}")
        require(sha256(question_key(row).encode()).hexdigest() == row["question_sha256"] and
                row["reference_result"]["status"] == "ok", f"Invalid frozen reference: {row['sample_id']}")

    # Check development database isolation using frozen metadata, without consulting predictions.
    names = {normalize_db(row["database"]["db_id"]) for row in pools["grpo"]}
    hashes = {row["database"]["sha256"] for row in pools["grpo"]}
    development = []
    with open_tar(BASELINES / "m4/m1-inputs.tar.gz") as archive:
        for split, spec in freeze["splits"].items():
            raw = archive.extractfile(f"{split}_references.jsonl").read()
            require(sha256(raw).hexdigest() == spec["references_sha256"], "M1 references differ")
            development.extend(json.loads(line) for line in raw.splitlines())
    require(not any(normalize_db(row["database"]["db_id"]) in names or
                    row["database"]["sha256"] in hashes for row in development),
            "GRPO overlaps a frozen development database")
    return pools, manifest, e1, e2, freeze, overlap


def stratified_suffix(rows):
    """Distribute each source/difficulty stratum proportionally across the suffix."""
    strata = defaultdict(list)
    for row in rows:
        strata[row["source"]["dataset"], row["difficulty"]].append(row)
    rng = Random(SEED)
    ranked = []
    for key, group in sorted(strata.items()):
        group.sort(key=lambda row: row["sample_id"])
        rng.shuffle(group)
        for index, row in enumerate(group):
            position = Fraction(2 * index + 1, 2 * len(group))
            ranked.append((position, key, row))
    ranked.sort(key=lambda entry: (entry[0], entry[1]))
    return [row for _, _, row in ranked]


def distribution(rows):
    counts = Counter((row["source"]["dataset"], row["difficulty"]) for row in rows)
    return {source: [counts[source, level] for level in LEVELS] for source in m3_grpo.QUOTAS}


def build(data, adapter, out):
    pools, manifest, e1, e2, freeze, overlap = verify_inputs(data, adapter)
    original = e2["plan"]
    require(e2["rollout_batches_by_backend"] == {"transformers": original["batches"]} and
            original["questions"] == 256 and original["seed"] == SEED, "Expected formal Transformers E2")
    require(sha256_file(AUDIT) == original["m3_1_audit_sha256"], "M3-1 audit differs")
    audit = read_json(AUDIT)
    bad = {row["sample_id"]: row["reason"] for row in audit["known_bad_references"]}
    require(set(bad) == set(original["excluded_reference_ids"]) and len(bad) == 1 and
            next(iter(bad)).endswith("/train/json_index:8903"), "Unexpected excluded reference IDs")
    quotas = {source: original["quotas"][source] for source in m3_grpo.QUOTAS}
    prefix = m3_grpo.select_questions(data, SEED, quotas=quotas, excluded=bad)
    prefix_ids = {row["sample_id"] for row in prefix}
    suffix = stratified_suffix([row for row in pools["grpo"]
                                if row["sample_id"] not in prefix_ids and row["sample_id"] not in bad])
    rows = prefix + suffix
    require({row["sample_id"] for row in rows} == fingerprints(pools["grpo"])[0] - bad.keys() and
            len(rows) == len(pools["grpo"]) - len(bad) == 1507, "Incomplete expanded membership")
    members = m3_grpo.membership(rows)
    # Reuse the training loader's exact prompt, membership and on-disk snapshot verification.
    require(m3_grpo.select_questions(data, SEED, members=members, excluded=bad) == rows,
            "Full training membership could not be recovered")

    questions_per_update = original["questions_per_update"]
    batches = math.ceil(len(rows) / questions_per_update)
    candidate_ceiling = len(rows) * original["candidates"]
    token_ceiling = candidate_ceiling * original["max_completion_length"]
    ratio = len(rows) / len(prefix)
    eval_run = read_json(E2 / "generation/run.json")
    eval_score = read_json(E2 / "score/report.json")
    require(eval_run["freeze_sha256"] == sha256_file(m3_grpo.FREEZE) and
            eval_run["device"] == e2["device"] and eval_run["adapter_sha256"] == e2["adapter_sha256"],
            "E2 evaluation timing source differs")
    eval_generation = eval_run["load_seconds"] + sum(split["seconds"] for split in eval_run["splits"].values())
    eval_cpu = sum(split["score_seconds"] for split in eval_score["splits"].values())
    checkpoints = CHECKPOINT_QUESTIONS + (len(rows),)

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent) as scratch:
        stage = Path(scratch) / "plan"
        stage.mkdir()
        prefix_digest = save_rows(stage / "e2-prefix.jsonl", m3_grpo.membership(prefix))
        require(prefix_digest == original["members_sha256"] == e2["members_sha256"], "E2 prefix order differs")
        members_digest = save_rows(stage / "members.jsonl", members)
        plan = {
            **{key: original[key] for key in (
                "seed", "temperature", "candidates", "questions_per_update", "completion_microbatch",
                "lr", "beta", "epsilon", "max_completion_length", "checkpoint_interval",
                "m3_1_audit_sha256", "excluded_reference_ids")},
            "experiment": "M5-2",
            "questions": len(rows), "batches": batches,
            "last_batch_questions": len(rows) % questions_per_update or questions_per_update,
            "max_generated_tokens": token_ceiling,
            "training_loop_limit_seconds": TRAIN_LIMIT_SECONDS,
            "quotas": distribution(rows),
            "difficulty_order": list(LEVELS),
            "members_sha256": members_digest,
            "e2_prefix_sha256": prefix_digest,
            "suffix_order": "seeded within-stratum shuffle; merge by fractional midpoint, ties by source and difficulty",
            "excluded_references": bad,
            "checkpoints": [
                {"questions": n, "batch": math.ceil(n / questions_per_update), "quotas": distribution(rows[:n])}
                for n in checkpoints
            ],
            "sources": {
                "m2_manifest_sha256": sha256_file(m3_grpo.POOL_LOCK),
                "m2_grpo_sha256": manifest["outputs"]["grpo"]["sha256"],
                "m2_sft_sha256": manifest["outputs"]["sft"]["sha256"],
                "m2_members_sha256": manifest["members_sha256"],
                "e1_report_sha256": sha256_file(m3_grpo.E1_LOCK),
                "e1_adapter_sha256": e1["adapter_sha256"],
                "e1_adapter_config_sha256": e1["adapter_config_sha256"],
                "e2_report_sha256": sha256_file(E2 / "train/report.json"),
                "e2_plan_sha256": e2["plan_sha256"],
                "m1_freeze_sha256": sha256_file(m3_grpo.FREEZE),
                "e2_generation_run_sha256": sha256_file(E2 / "generation/run.json"),
                "e2_score_report_sha256": sha256_file(E2 / "score/report.json"),
            },
            "verification": {
                "m2_sft_rows": len(pools["sft"]), "m2_grpo_rows": len(pools["grpo"]),
                "overlap_with_sft": overlap, "development_database_overlap": 0,
                "verified_training_snapshots": len({row["database"]["path"] for row in rows}),
                "e2_prefix_questions": len(prefix), "suffix_questions": len(suffix),
                "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
                "max_prompt_tokens": max(row["prompt_tokens"] for row in rows),
            },
            "budget": {
                "device": e2["device"], "rollout_backend": "transformers",
                "candidate_ceiling": candidate_ceiling,
                "estimated_generated_candidates": round(e2["generated"] * ratio),
                "estimated_generated_tokens": round(e2["generated_tokens"] * ratio),
                "estimated_effective_groups": round(e2["groups"]["active"] * ratio),
                "estimated_effective_updates": round(e2["effective_updates"] * ratio),
                "estimated_training_loop_seconds": round(e2["train_seconds"] * ratio, 2),
                "pilot_scaled_training_loop_seconds": round(original["pilot_seconds_per_batch"] * batches, 2),
                "eval_passes": len(checkpoints), "optional_e1_eval_passes": 1,
                "questions_per_eval": sum(split["questions"] for split in freeze["splits"].values()),
                "estimated_seconds_per_eval_load_and_generation": round(eval_generation, 2),
                "estimated_cpu_seconds_per_score": round(eval_cpu, 2),
                "estimated_eval_load_and_generation_seconds": round(eval_generation * len(checkpoints), 2),
                "eval_and_control_budget_seconds": EVAL_BUDGET_SECONDS,
                "total_planned_gpu_reservation_seconds": TRAIN_LIMIT_SECONDS + EVAL_BUDGET_SECONDS,
                "e2_train_peak_reserved_bytes": max(e2["generation_peak_reserved"], e2["update_peak_reserved"]),
                "e2_eval_peak_reserved_bytes": max(split["peak_reserved_bytes"] for split in eval_run["splits"].values()),
            },
        }
        save_json(stage / "plan.json", plan)
        stage.rename(out)
    print(f"Froze {len(rows)} questions, {batches} batches, {candidate_ceiling} candidate slots")
    print(f"E2 prefix SHA-256: {prefix_digest}")
    print(f"M5 members SHA-256: {members_digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Frozen M2-1 data directory")
    parser.add_argument("--adapter", type=Path, required=True, help="E1 adapter directory")
    parser.add_argument("--out", type=Path, required=True, help="New schedule directory")
    args = parser.parse_args()
    build(args.data, args.adapter, args.out)

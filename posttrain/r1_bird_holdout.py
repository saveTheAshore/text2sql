"""Freeze, score and replay the single R1-6 BIRD holdout run."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from data.convert_datasets import ROOT, sha256_file
from evaluation.result_comparison import compare_results
from posttrain import pt3_replay
from posttrain.protocol import DECODE, MODEL, make_prompt
from posttrain.r1_bird_audit import audit_packet, read_jsonl, reviewed_advantages
from posttrain.r1_bird_holdout_sample import BATCH_OFFSET
from posttrain.r1_bird_sample import BATCH_SIZE, CANDIDATES, PROTOCOL_LOCK, SAMPLING, SEED, serialize, trim
from posttrain.r1_bird_score import advantage, question_summary, score_candidate
from runtime.schema_retrieval import SchemaIndex


ARCHIVE = ROOT / "evaluation/baselines/r1-6"
SPLIT = ROOT / "data/processed/r1_bird/holdout.jsonl"
PLAN = ROOT / "evaluation/baselines/r1-3/bird.json"
START = ROOT / "evaluation/baselines/r1-5/decision.json"
DIAGNOSTIC = ARCHIVE / "diagnostic/audit_summary.json"
PROTOCOL_DOC = ROOT / "docs/experiments/difficulty.md"
CODE = tuple(ROOT / name for name in (
    "posttrain/r1_bird_holdout.py", "posttrain/r1_bird_holdout_sample.py",
    "posttrain/r1_bird_sample.py", "posttrain/r1_bird_score.py", "posttrain/r1_bird_audit.py",
    "posttrain/r1_bird_correction.py", "posttrain/pt3_replay.py", "posttrain/r1_spider.py",
    "posttrain/protocol.py", "evaluation/result_comparison.py", "runtime/sql_execution.py",
    "runtime/sql_validation.py",
))


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def read_split(freeze=None):
    if freeze is None:
        plan = read_json(PLAN)
        batches = plan["batch_members"]["holdout"]
        expected = plan["files"]["holdout"]["sha256"]
    else:
        batches = freeze["holdout_batches"]
        expected = freeze["sha256"][str(SPLIT.relative_to(ROOT))]
    if (len(batches) != BATCH_OFFSET or any(len(batch) != BATCH_SIZE for batch in batches)
            or sha256_file(SPLIT) != expected):
        raise ValueError("BIRD holdout split or batch map changed")
    rows = read_jsonl(SPLIT)
    indexed = {item["sample"]["sample_id"]: item for item in rows}
    ids = [key for batch in batches for key in batch]
    if ids != list(indexed) or len(rows) != len(ids):
        raise ValueError("Holdout rows differ from the frozen order")
    return batches, indexed


def freeze_and_export(destination, freeze_path):
    from transformers import AutoTokenizer

    diagnostic = read_json(DIAGNOSTIC)
    if diagnostic["primary_reward"] != "original" or diagnostic["correction"]["passes_diagnostic_gate"]:
        raise ValueError("This holdout runner requires a diagnostic decision to keep the original reward")
    batches, rows = read_split()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    indexes, inputs = {}, []
    for key, row in rows.items():
        sample = row["sample"]
        db_id = sample["database"]["db_id"]
        if db_id not in indexes:
            indexes[db_id] = SchemaIndex(sample["schema"])
        prompt = make_prompt(sample["question"], indexes[db_id], tokenizer)
        if (prompt.sha256 != row["prompt_sha256"] or len(prompt.input_ids) != row["prompt_tokens"]
                or prompt.input_ids != row["input_ids"][:row["prompt_tokens"]]):
            raise ValueError(f"Holdout prompt drift for {key}")
        inputs.append({"sample_id": key, "prompt_sha256": prompt.sha256, "input_ids": prompt.input_ids})
    payload = serialize(inputs).encode()
    ordered = "".join(f"{row['sample_id']} {row['prompt_sha256']}\n" for row in inputs)
    sampling = {
        "seed": SEED, "batch_offset": BATCH_OFFSET, "batch_size": BATCH_SIZE, "generation": DECODE | SAMPLING,
        "protocol_sha256": sha256_file(PROTOCOL_LOCK), "inputs_sha256": sha256(payload).hexdigest(),
        "ordered_prompt_sha256": sha256(ordered.encode()).hexdigest(),
        "worker_sha256": sha256_file(CODE[1]), "shared_worker_sha256": sha256_file(CODE[2]),
    }
    start = read_json(START)["selected_start"]
    indexed_inputs = [PLAN, SPLIT, START, DIAGNOSTIC, PROTOCOL_DOC, PROTOCOL_LOCK, *CODE]
    freeze = {
        "task": "R1-6", "selected_start": start, "sampling": sampling,
        "primary_reward": "spider_original", "correction_entered_holdout": False,
        "secondary_comparator": "bird", "holdout_batches": batches,
        "replay": {"batch_offset": BATCH_OFFSET, "seeds": list(pt3_replay.REPLAY_SEEDS), "candidates_per_batch": 32},
        "gates": {"mixed_questions": 16, "mixed_databases": 4, "positive_sample": 50, "positive_flags_max": 2,
                  "reviewed_mixed": 16, "flagged_mixed_max": 1, "adaptive_ratio_min": 1.2,
                  "adaptive_must_beat_no_execution": True, "adaptive_controls_must_be_nonzero": True,
                  "adaptive_requires_selection_change": True},
        "sha256": {str(path.relative_to(ROOT)): sha256_file(path) for path in indexed_inputs},
    }
    destination.mkdir(parents=True, exist_ok=False)
    write_json(freeze_path, freeze)
    (destination / "inputs.jsonl").write_bytes(payload)
    write_json(destination / "sampling.json", {"selected_start": start, "sampling": sampling,
                                              "freeze_sha256": sha256_file(freeze_path)})


def validate_candidates(path, batches):
    generated = {}
    with path.open() as stream:
        for batch_index, batch in enumerate(batches, BATCH_OFFSET):
            for key in batch:
                group = []
                for index in range(CANDIDATES):
                    line = stream.readline()
                    if not line:
                        raise ValueError(f"Missing candidate {key}:{index}")
                    item = json.loads(line)
                    tokens = item["tokens"]
                    if ((item["sample_id"], item["candidate_index"], item["sampling_seed"])
                            != (key, index, SEED + batch_index)
                            or not 1 <= len(tokens) <= DECODE["max_new_tokens"]
                            or any(type(token) is not int or token < 0 for token in tokens)
                            or trim(tokens) != (tokens, item["finish_reason"])):
                        raise ValueError(f"Invalid candidate {key}:{index}")
                    group.append(item)
                generated[key] = group
        if stream.readline():
            raise ValueError("Unexpected candidates after end of holdout")
    return generated


def seal_allocations(batches, prefixes, references):
    seals, triggers = [], []
    for index, batch in enumerate(batches, BATCH_OFFSET):
        observed = [[pt3_replay.Observation(item["record"]["reward"], item["result"]) for item in prefixes[key]]
                    for key in batch]
        gold = [references[key] for key in batch]
        seals.append([pt3_replay.allocate(observed, gold, pt3_replay.tie_order(seed, index))
                      for seed in pt3_replay.REPLAY_SEEDS])
        for key, (a, b), sql in zip(batch, observed, gold, strict=True):
            if (a.reward == b.reward == 0 and a.result is not None and b.result is not None
                    and not a.result.truncated and not b.result.truncated
                    and compare_results("spider", a.result, b.result, reference_sql=sql) is False):
                triggers.append(key)
    return {"batch_offset": BATCH_OFFSET, "seeds": list(pt3_replay.REPLAY_SEEDS),
            "allocations": seals, "execution_trigger_ids": triggers}


def replay_summary(batches, by_question, seal):
    from posttrain.r1_spider import oracle

    strategies = ("fixed", "random", "variance", "execution", "without_execution")
    stats = {rule: {seed: Counter() for seed in seal["seeds"]} for rule in strategies}
    per_db = {rule: defaultdict(Counter) for rule in strategies}
    changes = Counter()
    for batch, allocations in zip(batches, seal["allocations"], strict=True):
        for seed, allocation in zip(seal["seeds"], allocations, strict=True):
            changes[seed] += allocation["execution"] != allocation["without_execution"]
            for rule in strategies:
                for key, size in zip(batch, allocation[rule], strict=True):
                    group = by_question[key][:size]
                    totals = {"mixed": int(len({row["reward"] for row in group}) == 2),
                              "tokens": sum(row["generated_tokens"] for row in group), "candidates": size}
                    stats[rule][seed].update(totals)
                    per_db[rule][group[0]["db_id"]].update(totals)
    replay = {}
    for rule in strategies:
        values = stats[rule].values()
        replay[rule] = {
            "by_seed": stats[rule], "mean_mixed_groups": mean(row["mixed"] for row in values),
            "mean_generated_tokens": mean(row["tokens"] for row in values),
            "mean_mixed_per_10000_tokens": mean(10_000 * row["mixed"] / row["tokens"] for row in values),
            "mean_by_database": {key: {field: value / len(values) for field, value in totals.items()}
                                 for key, totals in per_db[rule].items()},
        }
    rates = {key: value["mean_mixed_per_10000_tokens"] for key, value in replay.items()}
    fixed, random, ablated, execution = (rates[key] for key in ("fixed", "random", "without_execution", "execution"))
    ceiling = oracle(batches, by_question)
    return {
        "strategies": replay, "oracle": ceiling, "execution_triggers": len(seal["execution_trigger_ids"]),
        "allocation_changes_by_seed": dict(changes), "changed_batch_draws": changes.total(),
        "ceiling_below_gate": ceiling["per_10000_tokens"] < 1.2 * max(fixed, random)
                              or ceiling["per_10000_tokens"] <= ablated,
        "passes_adaptive_metrics": (min(fixed, random, ablated) > 0 and execution >= 1.2 * max(fixed, random)
                                    and execution > ablated and changes.total() > 0),
    }


def score(raw, sampling_manifest, freeze_path, output):
    from transformers import AutoTokenizer

    manifest, freeze = read_json(sampling_manifest), read_json(freeze_path)
    metadata = read_json(raw / "run.json")
    candidates = raw / "candidates.jsonl"
    if (manifest["freeze_sha256"] != sha256_file(freeze_path)
            or manifest["sampling"] != freeze["sampling"] or manifest["selected_start"] != freeze["selected_start"]
            or metadata["freeze_sha256"] != manifest["freeze_sha256"]
            or metadata["sampling_sha256"] != sha256_file(sampling_manifest)
            or metadata["candidate_sha256"] != sha256_file(candidates)
            or metadata["candidates_per_question"] != CANDIDATES
            or metadata["question_count"] != BATCH_OFFSET * BATCH_SIZE):
        raise ValueError("GPU output differs from the frozen holdout")
    for path in [SPLIT, PROTOCOL_LOCK, *CODE]:
        if sha256_file(path) != freeze["sha256"][str(path.relative_to(ROOT))]:
            raise ValueError(f"Frozen scoring input changed: {path.name}")
    batches, indexed = read_split(freeze)
    generated = validate_candidates(candidates, batches)
    samples = {key: row["sample"] for key, row in indexed.items()}
    databases = {s["database"]["path"]: s["database"]["sha256"] for s in samples.values()}
    for path, expected in databases.items():
        if sha256_file(ROOT / path) != expected:
            raise ValueError(f"Holdout database changed: {path}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    references = {key: row["reference_sql"] for key, row in samples.items()}
    prefixes = {key: [score_candidate(item, samples[key], tokenizer) for item in items[:2]]
                for key, items in generated.items()}
    seal = seal_allocations(batches, prefixes, references)
    output.mkdir(parents=True, exist_ok=False)
    seal_path = output / "allocations.json"
    write_json(seal_path, seal)
    seal_sha = sha256_file(seal_path)
    groups = {key: prefixes[key] + [score_candidate(item, samples[key], tokenizer) for item in items[2:]]
              for key, items in generated.items()}
    if sha256_file(seal_path) != seal_sha:
        raise ValueError("Allocation seal changed during tail scoring")
    predictions = {key: [item["record"] for item in group] for key, group in groups.items()}
    flat = [row for group in predictions.values() for row in group]
    packet, key, sampling = audit_packet(flat, samples)
    (output / "predictions.jsonl").write_text(serialize(flat))
    (output / "blind_review.jsonl").write_text(serialize(packet))
    (output / "blind_review_key.jsonl").write_text(serialize(key))
    write_json(output / "fixed_advantages.json", {
        key: advantage([row["reward"] for row in group[:4]]) for key, group in predictions.items()})
    write_json(output / "score_summary.json", {
        "allocation_seal_sha256": seal_sha, "predictions_sha256": sha256_file(output / "predictions.jsonl"),
        "sampling": sampling, "run": metadata, "fixed": question_summary([group[:4] for group in groups.values()]),
        "six": question_summary(groups.values()), "replay": replay_summary(batches, predictions, seal),
    })


def decide(output):
    summary = read_json(output / "score_summary.json")
    predictions = output / "predictions.jsonl"
    if sha256_file(predictions) != summary["predictions_sha256"]:
        raise ValueError("Holdout predictions changed after scoring")
    result = reviewed_advantages(read_jsonl(predictions), read_jsonl(output / "blind_review_key.jsonl"),
                                 read_jsonl(output / "blind_judgments.jsonl"))["original"]
    fixed = result["passes_fixed_gate"]
    write_json(output / "decision.json", {
        "fixed_grpo": fixed, "reward_correction": False,
        "adaptive_sampling": fixed and summary["replay"]["passes_adaptive_metrics"],
        "audit": result, "judgments_sha256": sha256_file(output / "blind_judgments.jsonl"),
        "score_summary_sha256": sha256_file(output / "score_summary.json"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    export_parser = sub.add_parser("freeze")
    export_parser.add_argument("destination", type=Path)
    export_parser.add_argument("--freeze", type=Path, default=ARCHIVE / "freeze.json")
    score_parser = sub.add_parser("score")
    score_parser.add_argument("raw", type=Path)
    score_parser.add_argument("sampling_manifest", type=Path)
    score_parser.add_argument("output", type=Path)
    score_parser.add_argument("--freeze", type=Path, default=ARCHIVE / "freeze.json")
    decide_parser = sub.add_parser("decide")
    decide_parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze_and_export(args.destination, args.freeze)
    elif args.mode == "score":
        score(args.raw, args.sampling_manifest, args.freeze, args.output)
    else:
        decide(args.output)

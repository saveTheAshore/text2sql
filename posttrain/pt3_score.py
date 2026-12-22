"""Score and seal PT3 stochastic candidates with the frozen SQLite protocol."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from data.convert_datasets import ROOT, json_cell, sha256_file
from evaluation.result_comparison import compare_results
from posttrain.pt3 import fingerprint
from posttrain import pt3_replay as replay, pt3_sample as sampling
from posttrain.base_inputs import serialize
from posttrain.check_protocol import LOCK as PROTOCOL_LOCK, check_settings
from posttrain.protocol import DECODE, EXECUTION, decode_completion, score
from posttrain.spider import load_split
from runtime.sql_execution import execute_sql


def read_candidates(path, expected_ids):
    keys = list(product(expected_ids, range(sampling.CANDIDATES)))
    records = defaultdict(list)
    with path.open() as stream:
        for position, (line, (key, index)) in enumerate(zip(stream, keys, strict=True)):
            item = json.loads(line)
            seed = sampling.SEED + position // (sampling.BATCH_SIZE * sampling.CANDIDATES)
            if (item["sample_id"], item["candidate_index"], item["sampling_seed"]) != (key, index, seed):
                raise ValueError(f"Unexpected candidate order or seed: {key}, {index}")
            tokens = item["tokens"]
            if (not isinstance(tokens, list) or not 0 < len(tokens) <= DECODE["max_new_tokens"]
                    or any(type(token) is not int or token < 0 for token in tokens)):
                raise ValueError(f"Invalid token sequence: {key}")
            if list(sampling.trim(tokens)) != [tokens, item["finish_reason"]]:
                raise ValueError(f"Finish reason or EOS mismatch: {key}")
            records[key].append(item)
    return records


def score_candidate(item, row, prompt, tokenizer):
    sql, reason = decode_completion(item["tokens"], tokenizer)
    scored = score(row, sql, finish_reason=reason, prompt_sha256=prompt)
    reward = int(scored["status"] == "correct")
    actual, summary = None, None
    if scored["sql_executable"]:
        actual = execute_sql(ROOT / row["database"]["path"], sql, **EXECUTION)
        if (actual.truncated != (scored["status"] == "truncated")
                or bool(compare_results("spider", actual, row["reference_result"],
                                        reference_sql=row["reference_sql"])) != bool(reward)):
            raise ValueError(f"Inconsistent result on repeat execution: {item['sample_id']}")
        cells = [[json_cell(cell) for cell in result_row] for result_row in actual.rows]
        summary = {"rows": len(cells), "columns": len(actual.columns), "truncated": actual.truncated,
                   "sha256": fingerprint([actual.columns, cells])}
    scored.update(candidate_index=item["candidate_index"], sampling_seed=item["sampling_seed"],
                  generated_tokens=len(item["tokens"]), reward=reward, result=summary)
    return scored, replay.Observation(reward, actual)


def blind_packet(fixed, rows, seed=42):
    positives = [item for item in fixed if item["reward"] == 1]
    negatives = [item for item in fixed if item["reward"] == 0 and item["sql_executable"]]
    rng = Random(seed)
    selected = rng.sample(positives, min(50, len(positives))) + rng.sample(negatives, min(50, len(negatives)))
    rng.shuffle(selected)
    packet, key = [], {}
    for index, item in enumerate(selected):
        row = rows[item["sample_id"]]
        review_id = f"blind-{index:03d}"
        packet.append({
            "review_id": review_id, "question": row["question"], "schema": row["schema"], "sql": item["sql"],
        })
        key[review_id] = {"sample_id": item["sample_id"], "candidate_index": item["candidate_index"],
                          "reward": item["reward"]}
    return packet, key


def advantages(rewards):
    center, scale = mean(rewards), stdev(rewards) + .0001
    return [(reward - center) / scale for reward in rewards]


def summarize(scored):
    by_db = defaultdict(list)
    for item in scored:
        by_db[item["db_id"]].append(item)
    groups = defaultdict(list)
    for item in scored:
        groups[item["sample_id"]].append(item)
    return {
        "questions": len(groups), "candidates": len(scored),
        "rewards": Counter(item["reward"] for item in scored),
        "statuses": Counter(item["status"] for item in scored),
        "executable": sum(item["sql_executable"] for item in scored),
        "generated_tokens": sum(item["generated_tokens"] for item in scored),
        "mixed_groups": sum({item["reward"] for item in group} == {0, 1} for group in groups.values()),
        "by_database": {
            db: {"questions": len({item["sample_id"] for item in items}),
                 "rewards": Counter(item["reward"] for item in items)}
            for db, items in sorted(by_db.items())
        },
    }


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def finish_review(source, judgments, destination):
    summary = json.loads((source / "summary.json").read_text())
    packet = source / "blind_review.jsonl"
    key_file = source / "blind_review_key.json"
    if (sha256_file(packet) != summary["review_packet_sha256"]
            or sha256_file(key_file) != summary["review_key_sha256"]):
        raise ValueError("Blind review input changed")
    key = json.loads(key_file.read_text())
    counts = {0: Counter(), 1: Counter()}
    seen = set()
    categories = {"equivalent", "model_error", "reference_error", "unresolved"}
    for line in judgments.read_text().splitlines():
        row = json.loads(line)
        review_id = row["review_id"]
        if (review_id not in key or review_id in seen or row["verdict"] not in categories
                or not row["reason"].strip()):
            raise ValueError(f"Invalid review judgment: {review_id}")
        seen.add(review_id)
        counts[key[review_id]["reward"]][row["verdict"]] += 1
    if seen != key.keys():
        raise ValueError("Blind review is incomplete")
    positives = counts[1]
    mixed = summary["fixed"]["mixed_groups"]
    # A reference error is conservatively charged against the positive audit.
    flagged = sum(positives[verdict] for verdict in categories - {"equivalent"})
    report = {"positive": positives, "executable_negative": counts[0], "positive_flagged": flagged,
              "fixed_mixed_groups": mixed, "passes_reward_gate": mixed >= 16 and positives.total() == 50 and flagged <= 2,
              "judgments_sha256": sha256_file(judgments), "review_packet_sha256": sha256_file(packet)}
    with destination.open("x") as stream:
        stream.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


def run(source, output):
    from transformers import AutoTokenizer
    from posttrain.protocol import MODEL

    check_settings()
    plan = json.loads(sampling.PLAN.read_text())
    ids = sampling.candidate_ids(plan)
    batches = [batch for group in sampling.GROUPS for batch in plan["plan"][group]["batches"]]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    prompt_records = sampling.load_prompts(plan, tokenizer)
    prompts = {item["sample_id"]: item["prompt_sha256"] for item in prompt_records}
    rows = {row["sample_id"]: row for row in load_split("feedback") if row["sample_id"] in prompts}
    candidate_path = source / "candidates.jsonl"
    run_meta = json.loads((source / "run.json").read_text())
    identity = json.loads((ROOT / "evaluation/baselines/pt2-3/sft-42/run.json").read_text())
    expected = {
        "plan_sha256": sha256_file(sampling.PLAN), "protocol_sha256": sha256_file(PROTOCOL_LOCK),
        "worker_sha256": sha256_file(Path(sampling.__file__)), "group": "sft-42", "dtype": "bfloat16",
        "candidate_sha256": sha256_file(candidate_path), "generation": DECODE | sampling.SAMPLING,
        "inputs_sha256": sha256(serialize(prompt_records).encode()).hexdigest(),
        "selection_seed": sampling.SEED, "batch_size": sampling.BATCH_SIZE,
        "questions": len(ids), "candidates_per_question": sampling.CANDIDATES,
        **{key: identity[key] for key in ("revision", "weights_sha256", "adapter_sha256")},
    }
    if any(run_meta.get(key) != value for key, value in expected.items()):
        raise ValueError("Sampling provenance does not match the frozen inputs and SFT-42")
    records = read_candidates(candidate_path, ids)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "scored"
        staged.mkdir()
        scored, decisions = {}, []
        for batch_index, batch in enumerate(batches):
            prefixes = []
            for key in batch:
                results = [score_candidate(item, rows[key], prompts[key], tokenizer)
                           for item in records[key][:replay.PREFIX_SIZE]]
                scored[key] = [record for record, _ in results]
                prefixes.append(tuple(observation for _, observation in results))
            sqls = [rows[key]["reference_sql"] for key in batch]
            decisions.append([replay.allocate(prefixes, sqls, replay.tie_order(seed, batch_index))
                              for seed in replay.REPLAY_SEEDS])
        seal = staged / "allocations.json"
        write_json(seal, {"candidate_sha256": expected["candidate_sha256"],
                          "seeds": list(replay.REPLAY_SEEDS), "batches": decisions})
        sealed_sha256 = sha256_file(seal)
        for key in ids:
            scored[key].extend(score_candidate(item, rows[key], prompts[key], tokenizer)[0]
                               for item in records[key][replay.PREFIX_SIZE:])
        if sha256_file(seal) != sealed_sha256:
            raise ValueError("Prefix allocations changed during tail scoring")
        fixed, advantage_rows = [], []
        for key in ids:
            group = scored[key][:replay.FIXED_SIZE]
            fixed.extend(group)
            rewards = [item["reward"] for item in group]
            advantage_rows.append({"sample_id": key, "rewards": rewards, "advantages": advantages(rewards)})
        all_scored = [item for key in ids for item in scored[key]]
        packet, key = blind_packet(fixed, rows)
        for name, content in (("predictions", all_scored), ("fixed_advantages", advantage_rows),
                              ("blind_review", packet)):
            (staged / f"{name}.jsonl").write_text(serialize(content))
        write_json(staged / "blind_review_key.json", key)
        summary = {"fixed": summarize(fixed), "all_candidates": summarize(all_scored),
                   "allocations_sha256": sealed_sha256, "review_packet_sha256": sha256_file(staged / "blind_review.jsonl"),
                   "review_key_sha256": sha256_file(staged / "blind_review_key.json"),
                   "review_status": "pending"}
        write_json(staged / "summary.json", summary)
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    print(json.dumps({"questions": len(ids), "candidates": len(all_scored),
                      "review_status": "pending"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Completed CUDA candidate archive")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judgments", type=Path,
                        help="Finalize a scored directory with a sealed blind review JSONL")
    args = parser.parse_args()
    if args.judgments:
        finish_review(args.source, args.judgments, args.out)
    else:
        run(args.source, args.out)


if __name__ == "__main__":
    main()

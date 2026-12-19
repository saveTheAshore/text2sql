"""Archive or verify the PT1-3 baseline from generated tokens and frozen Spider dev inputs."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory

import sqlglot
from sqlglot import exp

from data.convert_datasets import ROOT, sha256_file
from posttrain import base_mlx
from posttrain.base_inputs import LOCK, RUN, inputs, serialize
from posttrain.protocol import DECODE, INFERENCE_DTYPE, decode_completion, score

ARCHIVE = ROOT / "evaluation/baselines/pt1-3"


def read_generations(path, expected_ids):
    outputs = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["sample_id"]
            tokens = row["tokens"]
            if key in outputs or key not in expected_ids:
                raise ValueError(f"Unexpected or repeated sample: {key}")
            if not 0 < len(tokens) <= DECODE["max_new_tokens"] or any(type(t) is not int or t < 0 for t in tokens):
                raise ValueError(f"Invalid completion: {key}")
            if any(t in DECODE["eos_token_id"] for t in tokens[:-1]):
                raise ValueError(f"Found tokens after EOS: {key}")
            if tokens[-1] in DECODE["eos_token_id"]:
                reason = "stop"
            elif len(tokens) == DECODE["max_new_tokens"]:
                reason = "length"
            else:
                raise ValueError(f"Early end without EOS: {key}")
            if row["finish_reason"] != reason:
                raise ValueError(f"Finish reason mismatch: {key}")
            outputs[key] = row
    if outputs.keys() != expected_ids:
        raise ValueError("Incomplete dev run")
    return outputs


def tags(sql):
    tree = sqlglot.parse_one(sql, read="sqlite")
    types = {
        "join": exp.Join, "aggregate": exp.AggFunc, "group_by": exp.Group,
        "order_by": exp.Order, "subquery": exp.Subquery, "set_operation": exp.SetOperation,
    }
    return [name for name, kind in types.items() if tree.find(kind)]


def evaluate(members, prompts, outputs, tokenizer):
    predictions = []
    for row, prompt in zip(members, prompts, strict=True):
        key = row["sample_id"]
        output = outputs[key]
        if prompt["sample_id"] != key:
            raise ValueError("Input order mismatch")
        sql, reason = decode_completion(output["tokens"], tokenizer)
        if reason != output["finish_reason"]:
            raise ValueError(f"Decode mismatch: {key}")
        record = score(row, sql, finish_reason=reason, prompt_sha256=prompt["prompt_sha256"])
        # Reference-side features are used only after decoding for error analysis.
        record.update(
            input_tokens=len(prompt["input_ids"]), generated_tokens=len(output["tokens"]),
            tags=tags(row["reference_sql"]), empty_reference=not row["reference_result"]["rows"],
            markdown_fence="```" in sql,
        )
        predictions.append(record)
    return predictions


def summary(records):
    counts = Counter(r["status"] for r in records)
    executable = sum(r["sql_executable"] for r in records)
    return {
        "total": len(records), "correct": counts["correct"], "ex": counts["correct"] / len(records),
        "executable": executable, "valid_sql_rate": executable / len(records),
        "status": dict(sorted(counts.items())),
    }


def report(records, run):
    groups = defaultdict(list)
    dbs = defaultdict(list)
    for record in records:
        dbs[record["db_id"]].append(record)
        groups["empty_reference" if record["empty_reference"] else "nonempty_reference"].append(record)
        groups["markdown_fence" if record["markdown_fence"] else "no_fence"].append(record)
        for name in record["tags"]:
            groups[name].append(record)
    by_db = {db: summary(rows) for db, rows in sorted(dbs.items())}
    seconds = run["generation_seconds"]
    lengths = sorted(r["generated_tokens"] for r in records)
    return {
        "overall": summary(records), "macro_ex": fmean(v["ex"] for v in by_db.values()),
        "by_database": by_db, "by_feature": {key: summary(rows) for key, rows in sorted(groups.items())},
        "cost": {
            "generation_seconds": seconds, "samples_per_second": len(records) / seconds,
            "input_tokens": sum(r["input_tokens"] for r in records),
            "generated_tokens_including_eos": sum(lengths), "output_tokens_per_second": sum(lengths) / seconds,
            "generated_tokens_median": median(lengths), "generated_tokens_p95": lengths[ceil(.95 * len(lengths)) - 1],
            "generated_tokens_max": max(lengths), "peak_mlx_bytes": run["peak_mlx_bytes"],
        },
    }


def build(source):
    members, prompts, tokenizer = inputs()
    run = json.loads((source / "run.json").read_text())
    token_path = source / "tokens.jsonl"
    expected = {
        "smoke": False, "count": len(members), "model": json.loads(LOCK.read_text())["settings"]["model"],
        "revision": "488639f1ff808d1d3d0ba301aef8c11461451ec5",
        "dtype": INFERENCE_DTYPE, "weights_sha256": base_mlx.WEIGHTS,
        "protocol_sha256": sha256_file(LOCK), "worker_sha256": sha256_file(Path(base_mlx.__file__)),
        "inputs_sha256": sha256(serialize(prompts).encode()).hexdigest(),
        "input_tokens": sum(len(p["input_ids"]) for p in prompts), "tokens_sha256": sha256_file(token_path),
    }
    for key, value in expected.items():
        if run[key] != value:
            raise ValueError(f"Run metadata mismatch: {key}")
    outputs = read_generations(token_path, {row["sample_id"] for row in members})
    predictions = evaluate(members, prompts, outputs, tokenizer)
    text = serialize(predictions)
    results = report(predictions, run)
    results["run_sha256"] = sha256_file(source / "run.json")
    results["predictions_sha256"] = sha256(text.encode()).hexdigest()
    return text, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--archive", action="store_true", help="Create a new archive without replacing an existing run")
    mode.add_argument("--compare", action="store_true", help="Compare a fresh local run with the archived outputs")
    args = parser.parse_args()
    if args.archive:
        if ARCHIVE.exists():
            parser.error("Archive already exists. Run without --archive to verify it.")
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=ARCHIVE.parent) as temp:
            staging = Path(temp) / "base"
            staging.mkdir()
            for name in ("run.json", "tokens.jsonl"):
                (staging / name).write_bytes((RUN / "base" / name).read_bytes())
            predictions, results = build(staging)
            (staging / "predictions.jsonl").write_text(predictions)
            (staging / "report.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
            staging.rename(ARCHIVE)
    else:
        predictions, results = build(ARCHIVE)
        same_text = predictions == (ARCHIVE / "predictions.jsonl").read_text()
        if not same_text or results != json.loads((ARCHIVE / "report.json").read_text()):
            raise ValueError("Rescored predictions or report differ from the archive")
        if args.compare:
            rerun, results = build(RUN / "base")
            a = list(map(json.loads, predictions.splitlines()))
            b = list(map(json.loads, rerun.splitlines()))
            pairs = list(zip(a, b, strict=True))
            print("Changed SQL:", sum(x["sql"] != y["sql"] for x, y in pairs))
            print("Changed status:", sum(x["status"] != y["status"] for x, y in pairs))
    print(json.dumps({k: results[k] for k in ("overall", "macro_ex", "cost")}, indent=2))


if __name__ == "__main__":
    main()

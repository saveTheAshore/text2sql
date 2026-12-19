"""Rebuild the prompt fingerprints and replay all locked dev references without inference."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sqlite3
from statistics import median

from transformers import AutoTokenizer

from data.convert_datasets import ROOT, sha256_file
from evaluation.paired import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, paired_report
from posttrain import spider
from posttrain.protocol import (
    DECODE, EXECUTION, INFERENCE_DTYPE, MAX_INPUT, MODEL, SYSTEM, generation_config, make_prompt, score,
)
from runtime.schema_retrieval import SchemaIndex


LOCK = Path(__file__).with_name("protocol.lock.json")


def settings() -> dict:
    return {
        "model": MODEL.name, "revision": "488639f", "inference_dtype": INFERENCE_DTYPE,
        "tokenizer_sha256": {name: sha256_file(MODEL / name) for name in (
            "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt",
        )},
        "spider_lock_sha256": sha256_file(spider.LOCK),
        "system": SYSTEM, "max_input_tokens": MAX_INPUT, "decode": DECODE,
        "execution": EXECUTION, "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
        "versions": {name: version(name) for name in ("transformers", "tokenizers", "rank-bm25", "sqlglot")},
        "code_sha256": {path: sha256_file(ROOT / path) for path in (
            "posttrain/protocol.py", "runtime/schema_retrieval.py", "runtime/sql_validation.py",
            "runtime/sql_execution.py", "evaluation/result_comparison.py", "evaluation/paired.py",
        )},
    }


def check_settings() -> None:
    """Verify the evaluation contract before generating model predictions."""
    if settings() != json.loads(LOCK.read_text())["settings"]:
        raise ValueError("Protocol changed. Check the settings and locked source files.")


def audit() -> dict:
    parts, manifest = spider.build()
    spider.verify(manifest)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    cfg = generation_config()
    if tokenizer.eos_token_id != cfg.eos_token_id[0] or tokenizer.pad_token_id != cfg.pad_token_id:
        raise ValueError("Token IDs do not match the decoding protocol")

    report = {"settings": settings(), "prompts": {}}
    replay = []
    for name in ("sft", "feedback", "dev"):
        indexes = {}
        lengths = []
        modes = Counter()
        digest = sha256()
        omitted_rows = 0
        for row in parts[name]:
            db = row["database"]["db_id"]
            if db not in indexes:
                indexes[db] = SchemaIndex(row["schema"])
            index = indexes[db]
            omitted_rows += int(index.omitted_foreign_keys > 0)
            prompt = make_prompt(row["question"], index, tokenizer)
            lengths.append(len(prompt.input_ids))
            modes[prompt.schema_mode] += 1
            fingerprint = prompt.sha256
            digest.update(f"{row['sample_id']} {fingerprint}\n".encode())
            if name == "dev":
                record = score(row, row["reference_sql"], finish_reason="stop", prompt_sha256=fingerprint)
                if record["status"] != "correct":
                    raise ValueError(f"Reference replay failed: {row['sample_id']} {record['status']}")
                replay.append(record)
        report["prompts"][name] = {
            "modes": modes, "tokens_min": min(lengths), "tokens_median": median(lengths),
            "tokens_max": max(lengths), "ordered_sha256": digest.hexdigest(),
            "rows_with_omitted_fk": omitted_rows,
            "omitted_fk_declarations": sum(index.omitted_foreign_keys for index in indexes.values()),
        }

    paired = paired_report(parts["dev"], replay, replay[::-1])
    if paired["transitions"]["both_correct"] != len(replay) or paired["ci95_pp"] != [0, 0]:
        raise ValueError("Identical prediction sets did not produce an exact tie")
    sizes = [len(row["reference_result"]["rows"]) for row in parts["dev"]]
    report["dev_replay"] = {
        "correct": len(replay), "databases": len(paired["by_database"]),
        "empty": sizes.count(0), "over_1000": sum(size > 1000 for size in sizes),
        "max_rows": max(sizes), "self_comparison_ci95_pp": paired["ci95_pp"],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-lock", action="store_true", help="Print candidate JSON without updating the lock")
    args = parser.parse_args()
    if not args.print_lock:
        check_settings()
    report = audit()
    if args.print_lock:
        print(json.dumps(report, indent=2, sort_keys=True))
    elif report != json.loads(LOCK.read_text()):
        raise ValueError("Prompt or replay drift. Compare --print-lock with protocol.lock.json.")
    else:
        print(f"Verified prompt fingerprints and SQLite {sqlite3.sqlite_version} reference replay.")
        print(json.dumps(report["dev_replay"], sort_keys=True))


if __name__ == "__main__":
    main()

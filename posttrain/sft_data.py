"""Build assistant-only supervision from the locked Spider SFT split on CPU."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import sqlglot
from sqlglot import exp
from transformers import AutoTokenizer

from data.convert_datasets import ROOT, sha256_file
from posttrain.check_protocol import LOCK as PROTOCOL_LOCK, check_settings
from posttrain.protocol import DECODE, MAX_INPUT, MODEL, decode_completion, make_prompt, score
from posttrain.spider import load_split
from runtime.schema_retrieval import SchemaIndex
from runtime.sql_validation import _sqlite_comparison_literals


DATA = ROOT / "data/processed/sft.jsonl"
LOCK = Path(__file__).with_name("sft.lock.json")
IGNORE = -100
MAX_TARGET = DECODE["max_new_tokens"]
MAX_LENGTH = MAX_INPUT + MAX_TARGET


class Excluded(ValueError):
    """A known, auditable reason to omit an entire sample."""


def target_sql(sql: str, schema: dict) -> str:
    statements = sqlglot.parse(sql, read="sqlite")
    if len(statements) != 1 or not isinstance(statements[0], (exp.Select, exp.SetOperation)):
        raise Excluded("not_single_query")
    tree = statements[0]
    fields = {
        table["name"]: {c["name"]: c["data_type"] for c in table["columns"]}
        for table in schema["tables"]
    }
    # Use exactly the same SQLite string/identifier distinction as PT1-2.
    _sqlite_comparison_literals(tree, sql, fields)
    target = tree.sql(dialect="sqlite", comments=False)
    if any(ord(char) < 32 for char in target):
        raise Excluded("control_character")
    if tree != sqlglot.parse_one(target, read="sqlite"):
        raise Excluded("ast_roundtrip")
    return target


def encode(prompt, target: str, tokenizer) -> dict:
    """Use the evaluation prefix verbatim. Drop only the template newline after EOS."""
    if len(prompt.input_ids) > MAX_INPUT:
        raise Excluded("prompt_length")
    messages = [*prompt.messages, {"role": "assistant", "content": target}]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    start = len(prompt.input_ids)
    if not start or ids[:start] != prompt.input_ids:
        raise ValueError("Training prefix differs from evaluation prompt")
    eos = tokenizer.eos_token_id
    suffix = ids[start:]
    if eos not in suffix:
        raise ValueError("Missing assistant end marker")
    end = suffix.index(eos)
    if not end or set(tokenizer.all_special_ids).intersection(suffix[:end]):
        raise ValueError("Empty target or unexpected special token")
    if tokenizer.decode(suffix[end + 1:], clean_up_tokenization_spaces=False) != "\n":
        raise ValueError("Unexpected tokens after assistant end marker")
    completion = suffix[:end + 1]
    if len(completion) > MAX_TARGET:
        raise Excluded("target_length")
    if decode_completion(completion, tokenizer) != (target, "stop"):
        raise ValueError("Target did not round-trip exactly")
    return {
        "input_ids": prompt.input_ids + completion,
        "labels": [IGNORE] * start + completion,
    }


def lengths(values: list[int]) -> dict:
    values = sorted(values)
    return {
        "total": sum(values), "min": values[0], "max": values[-1],
        "p50": values[ceil(len(values) * .5) - 1], "p95": values[ceil(len(values) * .95) - 1],
    }


def build(path: Path) -> dict:
    check_settings()
    members = load_split("sft")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    indexes = {}
    kept = Counter()
    excluded = {}
    prompt_digest = sha256()
    sizes, targets, combined = [], [], []
    empty = 0
    converted = 0
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in members:
            db = row["database"]["db_id"]
            key = row["sample_id"]
            if db not in indexes:
                indexes[db] = SchemaIndex(row["schema"])
            prompt = make_prompt(row["question"], indexes[db], tokenizer)
            fingerprint = prompt.sha256
            prompt_digest.update(f"{key} {fingerprint}\n".encode())
            try:
                sql = target_sql(row["reference_sql"], row["schema"])
                encoded = encode(prompt, sql, tokenizer)
            except Excluded as exc:
                excluded[row["source"]["record_id"]] = str(exc)
                continue
            result = score(row, sql, finish_reason="stop", prompt_sha256=fingerprint)
            if result["status"] != "correct":
                raise ValueError(f"{key}: target replay failed: {result['status']}")
            record = {"sample_id": key, "db_id": db, "prompt_sha256": fingerprint, "sql": sql, **encoded}
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            kept[db] += 1
            sizes.append(len(prompt.input_ids))
            combined.append(len(encoded["input_ids"]))
            targets.append(combined[-1] - sizes[-1])
            empty += not row["reference_result"]["rows"]
            converted += '"' in row["reference_sql"] and '"' not in sql

    expected = json.loads(PROTOCOL_LOCK.read_text())["prompts"]["sft"]["ordered_sha256"]
    if prompt_digest.hexdigest() != expected:
        raise ValueError("SFT inputs differ from PT1-2")
    if kept.keys() != indexes.keys() or len(sizes) + len(excluded) != len(members):
        raise ValueError("Incomplete database coverage or row accounting mismatch")
    return {
        "split": "sft", "protocol_sha256": sha256_file(PROTOCOL_LOCK),
        "prompt_digest": expected, "output_sha256": sha256_file(path),
        "candidates": len(members), "included": len(sizes), "by_database": kept,
        "excluded": excluded, "excluded_counts": Counter(excluded.values()),
        "empty_results": empty, "double_to_single_quotes": converted,
        "max_input": MAX_INPUT, "max_target_with_eos": MAX_TARGET, "max_length": MAX_LENGTH,
        "ignore_index": IGNORE, "eos_token_id": tokenizer.eos_token_id,
        "prompt_tokens": lengths(sizes), "target_tokens": lengths(targets), "sequence_tokens": lengths(combined),
    }


def training_rows(path: Path = DATA):
    """Verify the archive before yielding only model inputs and unshifted labels."""
    manifest = json.loads(LOCK.read_text())
    if manifest["protocol_sha256"] != sha256_file(PROTOCOL_LOCK) or manifest["output_sha256"] != sha256_file(path):
        raise ValueError("SFT manifest mismatch")
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            yield {"input_ids": row["input_ids"], "labels": row["labels"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--print-lock", action="store_true", help="Print candidate metadata without publishing data")
    mode.add_argument("--check", action="store_true", help="Rebuild and compare with existing data and manifest")
    args = parser.parse_args()
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATA.parent) as temp:
        path = Path(temp) / DATA.name
        report = build(path)
        if args.print_lock:
            print(json.dumps(report, indent=2, sort_keys=True))
            return
        if report != json.loads(LOCK.read_text()):
            raise ValueError("SFT build differs from sft.lock.json")
        if args.check:
            if sha256_file(DATA) != report["output_sha256"]:
                raise ValueError("Local SFT data differs from the verified rebuild")
        else:
            path.replace(DATA)
        print(f"Verified {report['included']}/{report['candidates']} samples in {len(report['by_database'])} databases")
        print(report["output_sha256"])


if __name__ == "__main__":
    main()

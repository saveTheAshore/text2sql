"""Verify token boundaries and TRL right padding on CPU, without loading weights."""

from hashlib import sha256
from itertools import batched
import json

from transformers import AutoTokenizer

from posttrain.check_protocol import check_settings
from posttrain.protocol import MODEL
from posttrain.sft_data import DATA, IGNORE, LOCK, training_rows
from posttrain.spider import sql_key


def audit_records(records, limit=2048):
    """Count unique targets and simulate right truncation without changing training data."""
    prompts, texts, normalized = set(), set(), set()
    clipped = empty = lost = 0
    for record in records:
        fingerprint = record["prompt_sha256"]
        if fingerprint in prompts:
            raise ValueError(f"Repeated training prompt: {record['sample_id']}")
        prompts.add(fingerprint)
        db, sql = record["db_id"], record["sql"]
        texts.add((db, sql))
        normalized.add(sql_key({"database": {"db_id": db}, "reference_sql": sql}))
        labels = record["labels"]
        if not any(label != IGNORE for label in labels):
            raise ValueError(f"No supervised tokens: {record['sample_id']}")
        if len(labels) > limit:
            clipped += 1
            empty += all(label == IGNORE for label in labels[:limit])
            lost += sum(label != IGNORE for label in labels[limit:])
    return {"unique_prompts": len(prompts), "sql_texts": len(texts), "normalized_sql": len(normalized),
            "simulated_limit": limit, "clipped": clipped, "fully_masked": empty, "lost_targets": lost}


def check_batch(batch, records, tokenizer):
    """Independently reconstruct labels from the SQL text and the locked prompt digest."""
    for i, record in enumerate(records):
        key = record["sample_id"]
        ids = record["input_ids"]
        answer = tokenizer.encode(record["sql"], add_special_tokens=False) + [tokenizer.eos_token_id]
        prefix = ids[:-len(answer)]
        fingerprint = sha256(json.dumps(prefix, separators=(",", ":")).encode()).hexdigest()
        if not prefix or fingerprint != record["prompt_sha256"]:
            raise ValueError(f"Incorrect prompt boundary: {key}")
        padding = batch["input_ids"].shape[1] - len(ids)
        expected = {
            "input_ids": prefix + answer + [tokenizer.pad_token_id] * padding,
            "labels": [IGNORE] * len(prefix) + answer + [IGNORE] * padding,
            "attention_mask": [1] * len(ids) + [0] * padding,
        }
        for name, values in expected.items():
            if batch[name].device.type != "cpu" or batch[name][i].tolist() != values:
                raise ValueError(f"Incorrect collated {name} for {key}")


def main():
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    check_settings()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    collator = DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id)
    manifest = json.loads(LOCK.read_text())
    count = supervised = padding = 0
    with DATA.open(encoding="utf-8") as stream:
        for pairs in batched(zip(training_rows(), map(json.loads, stream), strict=True), 8):
            rows, records = zip(*pairs)
            batch = collator(list(rows))
            check_batch(batch, records, tokenizer)
            count += len(records)
            supervised += (batch["labels"] != IGNORE).sum().item()
            padding += (batch["attention_mask"] == 0).sum().item()
    if count != manifest["included"] or supervised != manifest["target_tokens"]["total"]:
        raise ValueError("Unexpected supervised token or sample count")
    with DATA.open(encoding="utf-8") as stream:
        audit = audit_records(map(json.loads, stream))
    print(f"Verified {count} rows, {supervised} supervised tokens, {padding} masked padding tokens")
    print(json.dumps(audit, sort_keys=True))


if __name__ == "__main__":
    main()

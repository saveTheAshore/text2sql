"""Build exactly the locked dev prompts, without exposing labels to the generation worker."""

from hashlib import sha256
import json

from transformers import AutoTokenizer

from data.convert_datasets import ROOT
from posttrain.check_protocol import LOCK, check_settings
from posttrain.protocol import MODEL, make_prompt
from posttrain.spider import load_split
from runtime.schema_retrieval import SchemaIndex

RUN = ROOT / "evaluation/results/pt1-3"


def inputs():
    check_settings()
    members = load_split("dev")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    indexes = {}
    digest = sha256()
    prompts = []
    for row in members:
        db = row["database"]["db_id"]
        if db not in indexes:
            indexes[db] = SchemaIndex(row["schema"])
        prompt = make_prompt(row["question"], indexes[db], tokenizer)
        digest.update(f"{row['sample_id']} {prompt.sha256}\n".encode())
        prompts.append({"sample_id": row["sample_id"], "prompt_sha256": prompt.sha256, "input_ids": prompt.input_ids})
    if digest.hexdigest() != json.loads(LOCK.read_text())["prompts"]["dev"]["ordered_sha256"]:
        raise ValueError("Dev prompt drift")
    return members, prompts, tokenizer


def serialize(rows):
    return "".join(json.dumps(p, separators=(",", ":")) + "\n" for p in rows)


if __name__ == "__main__":
    _, prompts, _ = inputs()
    RUN.mkdir(parents=True, exist_ok=True)
    target = RUN / "inputs.jsonl"
    text = serialize(prompts)
    if target.exists() and target.read_text() != text:
        raise ValueError("Existing input file does not match the locked split")
    target.write_text(text)
    print(f"Verified {len(prompts)} inputs, {sum(len(p['input_ids']) for p in prompts)} tokens")

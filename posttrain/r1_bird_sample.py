"""Export and sample the frozen 128-question BIRD diagnostic input."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from itertools import batched
from pathlib import Path
from time import monotonic

import torch

from data.convert_datasets import ROOT, sha256_file
from posttrain.base_inputs import serialize
from posttrain.base_mlx import read_inputs
from posttrain.check_protocol import LOCK as PROTOCOL_LOCK, check_settings
from posttrain.protocol import DECODE, MODEL, make_prompt
from runtime.schema_retrieval import SchemaIndex


OUTPUT = ROOT / "evaluation/baselines/r1-4/raw"
BATCH_SIZE = 8
CANDIDATES = 6
QUESTION_COUNT = 128
SEED = 42
BASE_REVISION = "488639f1ff808d1d3d0ba301aef8c11461451ec5"
WEIGHTS = {
    "config.json": "8f85440a3222d18772e964b1ef0b4b1574a1c5e6260c99aa23fcddd05c28b8ae",
    "model-00001-of-00002.safetensors": "5b684409377e037e5ed75d680a070126e841dab17e8cb9a818868deadf01ab39",
    "model-00002-of-00002.safetensors": "8bc5227aae6174eaf0b589fd4fbeb0de046a1fc951a67f2d2538acad811e1068",
}
ADAPTER_SHA256 = "53de91f8dfe546c8c2dd08152b9d3efddb9be86a2f0aa9b8276571fcd80969f5"
SAMPLING = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0,
            "num_return_sequences": CANDIDATES}


def candidate_ids(plan):
    lock = plan["batch_members"]["diagnostic"]
    ids = [key for batch in lock for key in batch]
    if (len(ids) != LIMITS["diagnostic"] or len(set(ids)) != len(ids)
            or any(len(batch) != BATCH_SIZE for batch in lock)):
        raise ValueError("Expected sixteen frozen BIRD diagnostic batches")
    return ids


def export(destination, tokenizer):
    check_settings()
    from posttrain.r1_bird import LIMITS, LOCK as PLAN, OUTPUT as FROZEN

    plan = json.loads(PLAN.read_text())
    inputs = []
    with (FROZEN / "diagnostic.jsonl").open(encoding="utf-8") as stream:
        rows = {row["sample"]["sample_id"]: row["sample"] for row in map(json.loads, stream)}
    indexes = {}
    for key in candidate_ids(plan):
        row = rows[key]
        db = row["database"]["db_id"]
        indexes.setdefault(db, SchemaIndex(row["schema"]))
        prompt = make_prompt(row["question"], indexes[db], tokenizer)
        inputs.append({"sample_id": key, "db_id": db, "prompt_sha256": prompt.sha256,
                       "input_ids": prompt.input_ids})
    ordered = sha256("".join(f"{row['sample_id']} {row['prompt_sha256']}\n" for row in inputs).encode()).hexdigest()
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "inputs.jsonl").write_text(serialize(inputs))
    manifest = {"version": 1, "plan_sha256": sha256(PLAN.read_bytes()).hexdigest(),
                "diagnostic_sha256": sha256((FROZEN / "diagnostic.jsonl").read_bytes()).hexdigest(),
                "protocol_sha256": sha256(PROTOCOL_LOCK.read_bytes()).hexdigest(),
                "ordered_sha256": ordered, "inputs_sha256": sha256((destination / "inputs.jsonl").read_bytes()).hexdigest()}
    (destination / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def sampling_config():
    from transformers import GenerationConfig
    return GenerationConfig(**(DECODE | SAMPLING))


def record_candidates(batch, outputs, width, seed):
    expected = len(batch) * CANDIDATES
    if len(outputs) != expected:
        raise ValueError(f"Expected {expected} candidate sequences, got {len(outputs)}")
    records = []
    for row_index, row in enumerate(batch):
        for index in range(CANDIDATES):
            generated = outputs[row_index * CANDIDATES + index][width:].tolist()
            tokens, finish_reason = trim(generated)
            records.append({"sample_id": row["sample_id"], "candidate_index": index,
                            "sampling_seed": seed, "tokens": tokens, "finish_reason": finish_reason})
    return records


@torch.inference_mode()
def sample(model, prompts, stream):
    config, done = sampling_config(), 0
    for batch_index, batch in enumerate(batched(prompts, BATCH_SIZE)):
        seed = SEED + batch_index
        torch.manual_seed(seed)
        ids, mask = prepare(batch, config.pad_token_id)
        answers = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(),
                                 generation_config=config, use_cache=True)
        stream.write(serialize(record_candidates(batch, answers, ids.shape[1], seed)))
        stream.flush()
        done += len(batch)
        print(f"sampled {done}/{QUESTION_COUNT}", flush=True)


def run(source, output):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    check_settings()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("R1-4 requires CUDA with native BF16")
    input_path = source / "inputs.jsonl"
    input_sha = sha256_file(input_path)
    with input_path.open(encoding="utf-8") as stream:
        prompt_rows = [json.loads(line) for line in stream]
    if len(prompt_rows) != QUESTION_COUNT or len({row["sample_id"] for row in prompt_rows}) != QUESTION_COUNT:
        raise ValueError("Expected 128 distinct prompt-only inputs")
    ordered = sha256("".join(f"{row['sample_id']} {row['prompt_sha256']}\n"
                             for row in prompt_rows).encode()).hexdigest()
    prompts = read_inputs(input_path, ordered)
    if list(prompts) != [row["sample_id"] for row in prompt_rows]:
        raise ValueError("Prompt archive order changed")
    items = [{"sample_id": key, "input_ids": tokens} for key, tokens in prompts.items()]

    for name, expected in WEIGHTS.items():
        if sha256_file(MODEL / name) != expected:
            raise ValueError(f"Base model changed: {name}")
    adapter = ROOT / "training/runs/sft-42/adapter"
    adapter_sha = sha256_file(adapter / "adapter_model.safetensors")
    if adapter_sha != ADAPTER_SHA256:
        raise ValueError("SFT-42 adapter changed")
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL), local_files_only=True, device_map={"": 0},
        torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False).merge_and_unload(safe_merge=True)
    model.eval()
    if any(parameter.dtype != torch.bfloat16 or not parameter.is_cuda for parameter in model.parameters()):
        raise ValueError("Expected CUDA BF16 model")
    output.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    with (output / "candidates.jsonl").open("x") as stream:
        sample(model, items, stream)
    torch.cuda.synchronize()
    metadata = {
        "version": 1, "model": MODEL.name, "group": "sft-42", "adapter_sha256": adapter_sha,
        "protocol_sha256": sha256_file(PROTOCOL_LOCK),
        "inputs_sha256": input_sha, "ordered_inputs_sha256": ordered, "selection_seed": SEED,
        "questions": len(items), "candidates_per_question": CANDIDATES, "batch_size": BATCH_SIZE,
        "generation": DECODE | SAMPLING, "dtype": "bfloat16", "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda, "revision": BASE_REVISION, "weights_sha256": WEIGHTS,
        "packages": {name: version(name) for name in ("torch", "transformers", "peft")},
        "worker_sha256": sha256_file(Path(__file__)), "candidate_sha256": sha256_file(output / "candidates.jsonl"),
        "seconds": monotonic() - start, "peak_allocated": torch.cuda.max_memory_allocated(),
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


def prepare(batch, padding_token):
    width = max(len(row["input_ids"]) for row in batch)
    offsets = [width - len(row["input_ids"]) for row in batch]
    ids = torch.tensor([[padding_token] * offset + row["input_ids"]
                        for offset, row in zip(offsets, batch, strict=True)])
    mask = (torch.arange(width)[None, :] >= torch.tensor(offsets)[:, None]).long()
    return ids, mask


def trim(tokens):
    for index, token in enumerate(tokens):
        if token in DECODE["eos_token_id"]:
            return tokens[:index + 1], "stop"
    if len(tokens) != DECODE["max_new_tokens"]:
        raise ValueError("Incomplete sampled generation")
    return tokens, "length"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--export", type=Path)
    modes.add_argument("--run", type=Path, metavar="INPUT_DIR")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.export:
        from transformers import AutoTokenizer
        model_tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        export(args.export, model_tokenizer)
        print(json.dumps({"questions": QUESTION_COUNT, "inputs": str(args.export / "inputs.jsonl")}))
    elif args.run:
        run(args.run, args.out)
    else:
        print(json.dumps({"questions": QUESTION_COUNT, "candidates": QUESTION_COUNT * CANDIDATES,
                          "max_new_tokens": QUESTION_COUNT * CANDIDATES * DECODE["max_new_tokens"],
                          "generation": DECODE | SAMPLING}, indent=2))


if __name__ == "__main__":
    main()

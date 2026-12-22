"""Sample six stochastic SQL candidates per frozen PT3 precheck question."""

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
from posttrain.pt3_replay import BATCH_SIZE, EXPANDED_SIZE as CANDIDATES
from posttrain.sft_generate import prepare, trim
from posttrain.spider import load_split
from runtime.schema_retrieval import SchemaIndex


PLAN = Path(__file__).with_name("pt3.lock.json")
OUTPUT = ROOT / "evaluation/baselines/pt3-2"
GROUPS = ("diagnostic", "holdout")
SEED = 42
SAMPLING = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0,
            "num_return_sequences": CANDIDATES}


def sampling_config():
    from transformers import GenerationConfig

    return GenerationConfig(**(DECODE | SAMPLING))


def candidate_ids(plan):
    ids = [sample_id for group in GROUPS for batch in plan["plan"][group]["batches"] for sample_id in batch]
    if len(ids) != 128 or len(set(ids)) != len(ids):
        raise ValueError("PT3 plan must contain 128 distinct precheck questions")
    return ids


def load_prompts(plan, tokenizer):
    rows = {row["sample_id"]: row for row in load_split("feedback")}
    indexes = {}
    prompts = []
    for sample_id in candidate_ids(plan):
        if sample_id not in rows:
            raise ValueError(f"PT3 plan references an unknown sample: {sample_id}")
        row = rows[sample_id]
        db = row["database"]["db_id"]
        if db not in indexes:
            indexes[db] = SchemaIndex(row["schema"])
        prompt = make_prompt(row["question"], indexes[db], tokenizer)
        prompts.append({"sample_id": sample_id, "prompt_sha256": prompt.sha256, "input_ids": prompt.input_ids})
    return prompts


def record_candidates(batch, outputs, width, seed):
    records = []
    expected = len(batch) * CANDIDATES
    if len(outputs) != expected:
        raise ValueError(f"Expected {expected} sampled sequences, got {len(outputs)}")
    for row_index, item in enumerate(batch):
        for candidate_index in range(CANDIDATES):
            output = outputs[row_index * CANDIDATES + candidate_index][width:].tolist()
            tokens, finish_reason = trim(output)
            records.append({
                "sample_id": item["sample_id"],
                "candidate_index": candidate_index, "sampling_seed": seed,
                "tokens": tokens, "finish_reason": finish_reason,
            })
    return records


@torch.inference_mode()
def sample(model, prompts, stream):
    config = sampling_config()
    done = 0
    for batch_index, batch in enumerate(batched(prompts, BATCH_SIZE)):
        seed = SEED + batch_index
        torch.manual_seed(seed)
        ids, mask = prepare(batch, config.pad_token_id)
        output = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(),
                                generation_config=config, use_cache=True)
        stream.write(serialize(record_candidates(batch, output, ids.shape[1], seed)))
        stream.flush()
        done += len(batch)
        print(f"sampled {done}/128", flush=True)


def export_inputs(destination):
    from transformers import AutoTokenizer

    check_settings()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    prompts = load_prompts(json.loads(PLAN.read_text()), tokenizer)
    fingerprint = sha256("".join(f"{row['sample_id']} {row['prompt_sha256']}\n"
                                 for row in prompts).encode()).hexdigest()
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "inputs.jsonl").write_text(serialize(prompts))
    (destination / "inputs.json").write_text(json.dumps({
        "ordered_sha256": fingerprint, "plan_sha256": sha256_file(PLAN),
        "inputs_sha256": sha256_file(destination / "inputs.jsonl"),
    }, indent=2) + "\n")


def run(source, output):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    check_settings()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("PT3-2 sampling requires a CUDA device with native BF16")
    plan = json.loads(PLAN.read_text())
    if plan["selection_seed"] != SEED:
        raise ValueError("Unexpected PT3 selection seed")
    inputs = source / "inputs.jsonl"
    manifest = json.loads((source / "inputs.json").read_text())
    if manifest["plan_sha256"] != sha256_file(PLAN) or manifest["inputs_sha256"] != sha256_file(inputs):
        raise ValueError("Input archive differs from its manifest")
    ids = read_inputs(inputs, manifest["ordered_sha256"])
    if list(ids) != candidate_ids(plan):
        raise ValueError("Prompt order differs from frozen PT3 batches")
    prompts = [{"sample_id": key, "input_ids": tokens} for key, tokens in ids.items()]
    identity = json.loads((ROOT / "evaluation/baselines/pt1-3/run.json").read_text())
    for name, expected in identity["weights_sha256"].items():
        if sha256_file(MODEL / name) != expected:
            raise ValueError(f"Unexpected base model file: {name}")
    adapter = ROOT / "training/runs/sft-42/adapter"
    adapter_sha256 = sha256_file(adapter / "adapter_model.safetensors")
    expected_adapter = json.loads((ROOT / "evaluation/baselines/pt2-3/sft-42/run.json").read_text())["adapter_sha256"]
    if adapter_sha256 != expected_adapter:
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
        sample(model, prompts, stream)
    torch.cuda.synchronize()
    metadata = {
        "version": 1, "model": MODEL.name, "group": "sft-42", "adapter_sha256": adapter_sha256,
        "plan_sha256": sha256_file(PLAN), "protocol_sha256": sha256_file(PROTOCOL_LOCK),
        "selection_seed": SEED, "questions": len(prompts), "candidates_per_question": CANDIDATES,
        "batch_size": BATCH_SIZE, "generation": DECODE | SAMPLING,
        "dtype": "bfloat16", "device": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
        "inputs_sha256": manifest["inputs_sha256"], "revision": identity["revision"],
        "weights_sha256": identity["weights_sha256"], "worker_sha256": sha256_file(Path(__file__)),
        "packages": {name: version(name) for name in ("torch", "transformers", "peft")},
        "candidate_sha256": sha256_file(output / "candidates.jsonl"),
        "seconds": monotonic() - start, "peak_allocated": torch.cuda.max_memory_allocated(),
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", type=Path, help="Export CPU prompt inputs")
    mode.add_argument("--run", type=Path, metavar="INPUT_DIR", help="Run CUDA sampling")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.run:
        run(args.run, args.out)
    elif args.export:
        export_inputs(args.export)
    else:
        plan = json.loads(PLAN.read_text())
        print(json.dumps({"questions": len(candidate_ids(plan)), "sampling": sampling_config().to_diff_dict()}, indent=2))


if __name__ == "__main__":
    main()

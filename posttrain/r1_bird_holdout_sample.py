"""Run the frozen R1-6 prompt-only holdout once on CUDA."""

import argparse
from importlib.metadata import version
from itertools import batched
import json
from pathlib import Path
from time import monotonic

import torch

from data.convert_datasets import sha256_file
from posttrain.r1_bird_sample import (
    BASE_REVISION, BATCH_SIZE, CANDIDATES, DECODE, MODEL, PROTOCOL_LOCK, QUESTION_COUNT,
    ROOT, SAMPLING, SEED, WEIGHTS, check_settings, prepare, read_inputs, record_candidates,
    sampling_config, serialize,
)


BATCH_OFFSET = QUESTION_COUNT // BATCH_SIZE


@torch.inference_mode()
def run(source, destination):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    check_settings()
    manifest_path = source / "sampling.json"
    manifest = json.loads(manifest_path.read_text())
    plan = manifest["sampling"]
    start = manifest["selected_start"]
    adapter = ROOT / start["adapter"]
    input_path = source / "inputs.jsonl"
    inputs = read_inputs(input_path, plan["ordered_prompt_sha256"])
    if (plan["worker_sha256"] != sha256_file(Path(__file__))
            or plan["shared_worker_sha256"] != sha256_file(Path(__file__).with_name("r1_bird_sample.py"))
            or plan["inputs_sha256"] != sha256_file(input_path)
            or plan["protocol_sha256"] != sha256_file(PROTOCOL_LOCK)
            or plan["generation"] != DECODE | SAMPLING
            or plan["batch_size"] != BATCH_SIZE or plan["batch_offset"] != BATCH_OFFSET
            or plan["seed"] != SEED or len(inputs) != QUESTION_COUNT
            or start["revision"] != BASE_REVISION or start["weights_sha256"] != WEIGHTS):
        raise ValueError("Sampling freeze differs from worker, inputs or checkpoints")
    for name, expected in WEIGHTS.items():
        if sha256_file(MODEL / name) != expected:
            raise ValueError(f"Base model changed: {name}")
    for name, field in (("adapter_model.safetensors", "adapter_sha256"),
                        ("adapter_config.json", "adapter_config_sha256")):
        if sha256_file(adapter / name) != start[field]:
            raise ValueError(f"SFT-42 adapter changed: {name}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native CUDA BF16 is required")

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL), local_files_only=True, device_map={"": 0},
        torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False).merge_and_unload(safe_merge=True)
    model.eval()
    if any(parameter.dtype != torch.bfloat16 or not parameter.is_cuda for parameter in model.parameters()):
        raise ValueError("Expected CUDA BF16 model")

    prompts = ({"sample_id": key, "input_ids": tokens} for key, tokens in inputs.items())
    config = sampling_config()
    destination.mkdir(parents=True, exist_ok=False)
    path = destination / "candidates.jsonl"
    started = monotonic()
    with path.open("x") as stream:
        for batch_index, batch in enumerate(batched(prompts, BATCH_SIZE)):
            seed = SEED + BATCH_OFFSET + batch_index
            torch.manual_seed(seed)
            ids, mask = prepare(batch, config.pad_token_id)
            answers = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(),
                                     generation_config=config, use_cache=True)
            stream.write(serialize(record_candidates(batch, answers, ids.shape[1], seed)))
            stream.flush()
            print(f"sampled {(batch_index + 1) * BATCH_SIZE}/{QUESTION_COUNT}", flush=True)
    torch.cuda.synchronize()
    metadata = {
        "sampling_sha256": sha256_file(manifest_path), "freeze_sha256": manifest["freeze_sha256"],
        "candidate_sha256": sha256_file(path), "question_count": QUESTION_COUNT,
        "candidates_per_question": CANDIDATES, "device": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda, "packages": {name: version(name) for name in ("torch", "transformers", "peft")},
        "seconds": monotonic() - started, "peak_allocated": torch.cuda.max_memory_allocated(),
    }
    (destination / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("raw_output", type=Path)
    args = parser.parse_args()
    run(args.inputs, args.raw_output)

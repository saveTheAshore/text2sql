"""Run matched CUDA/BF16 greedy inference on pre-tokenized dev prompts only."""

import argparse
from importlib.metadata import version
from itertools import batched
import json
from pathlib import Path
from time import monotonic

import torch

from data.convert_datasets import ROOT, sha256_file
from posttrain.base_inputs import RUN, serialize
from posttrain.check_protocol import LOCK, check_settings
from posttrain.protocol import DECODE, MODEL, generation_config
from posttrain.sft_data import LOCK as SFT_LOCK

GROUPS = ("base", "sft-42", "sft-43")
OUTPUT = ROOT / "evaluation/results/pt2-3"
BATCH_SIZE = 32


def train_report(group, directory):
    report = json.loads((directory / "report.json").read_text())
    expected = {"smoke": False, "epochs": 1, "seed": int(group.split("-")[1]), "samples": 5352,
                "steps": 1338, "max_length": 3055, "supervised": 159458, "reload_match": True,
                "script_sha256": sha256_file(Path(__file__).with_name("train_sft.py")),
                "sft_lock_sha256": sha256_file(SFT_LOCK),
                "sft_sha256": json.loads(SFT_LOCK.read_text())["output_sha256"]}
    if any(report[k] != value for k, value in expected.items()):
        raise ValueError("Inconsistent training metadata")
    if report["adapter_sha256"] != sha256_file(directory / "adapter/adapter_model.safetensors"):
        raise ValueError("Adapter weights changed")
    return report


def prepare(batch, pad):
    width = max(len(r["input_ids"]) for r in batch)
    offsets = [width - len(r["input_ids"]) for r in batch]
    ids = torch.tensor([[pad] * n + r["input_ids"] for n, r in zip(offsets, batch)])
    mask = (torch.arange(width)[None, :] >= torch.tensor(offsets)[:, None]).long()
    return ids, mask


def trim(tokens):
    for i, token in enumerate(tokens):
        if token in DECODE["eos_token_id"]:
            return tokens[:i+1], "stop"
    if len(tokens) != DECODE["max_new_tokens"]:
        raise ValueError("Incomplete generation")
    return tokens, "length"


@torch.inference_mode()
def generate(model, prompts, stream):
    config = generation_config()
    ordered = sorted(prompts, key=lambda p: len(p["input_ids"]), reverse=True)
    done = 0
    for batch in batched(ordered, BATCH_SIZE):
        ids, mask = prepare(batch, config.pad_token_id)
        answer = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(),
                                generation_config=config, use_cache=True)
        for row, output in zip(batch, answer[:, ids.shape[1]:].tolist(), strict=True):
            tokens, reason = trim(output)
            stream.write(serialize([{"sample_id": row["sample_id"], "tokens": tokens, "finish_reason": reason}]))
        stream.flush()
        done += len(batch)
        print("generated", done, flush=True)


def main(group):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    check_settings()
    identity = json.loads((ROOT / "evaluation/baselines/pt1-3/run.json").read_text())
    inputs = RUN / "inputs.jsonl"
    if sha256_file(inputs) != identity["inputs_sha256"]:
        raise ValueError("Dev prompt archive changed")
    for name, expected in identity["weights_sha256"].items():
        if sha256_file(MODEL / name) != expected:
            raise ValueError("Unexpected base model")
    prompts = [json.loads(line) for line in inputs.read_text().splitlines()]
    out = OUTPUT / group
    out.mkdir(exist_ok=False, parents=True)
    start = monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL), local_files_only=True, device_map={"": 0}, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa")
    adapter_sha = None
    if group != "base":
        directory = ROOT / "training/runs" / group
        adapter_sha = train_report(group, directory)["adapter_sha256"]
        peft = PeftModel.from_pretrained(model, str(directory / "adapter"), is_trainable=False)
        model = peft.merge_and_unload(safe_merge=True)
    model.eval()
    if any(p.dtype != torch.bfloat16 or not p.is_cuda for p in model.parameters()):
        raise ValueError("Expected CUDA BF16 model")
    torch.cuda.synchronize()
    loaded = monotonic()
    with (out / "tokens.jsonl").open("x") as stream:
        generate(model, prompts, stream)
    torch.cuda.synchronize()
    meta = {"group": group, "adapter_sha256": adapter_sha, "inputs_sha256": sha256_file(inputs),
            "revision": identity["revision"], "weights_sha256": identity["weights_sha256"],
            "tokens_sha256": sha256_file(out / "tokens.jsonl"), "batch_size": BATCH_SIZE,
            "decode": DECODE, "dtype": "bfloat16", "device": torch.cuda.get_device_name(),
            "packages": {k: version(k) for k in ("torch", "transformers", "peft")},
            "protocol_sha256": sha256_file(LOCK), "worker_sha256": sha256_file(Path(__file__)),
            "load_seconds": loaded - start, "generation_seconds": monotonic() - loaded,
            "peak_allocated": torch.cuda.max_memory_allocated()}
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    main(parser.parse_args().group)

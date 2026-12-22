"""Train a 7B LoRA adapter for one pass through a frozen mixed SFT set."""

import argparse
from importlib.metadata import version
from itertools import batched
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from data.convert_datasets import ROOT, sha256_file
from posttrain.m1_baseline import read_json, save_json, save_rows
from posttrain.m2_data import DESTINATION
from posttrain.m2_sft import ALPHA, RANK, checked_rows, load_nf4, optimizer_for, parameter_changes, update
from posttrain.protocol import DECODE
from posttrain.swanlab_history import metrics
from posttrain.train_sft import BATCH, LR, TARGETS


M2_2 = ROOT / "evaluation/baselines/m2-2/report.json"
M2_1 = ROOT / "evaluation/baselines/m2-1/manifest.json"
M5_2 = ROOT / "evaluation/baselines/m5-2/manifest.json"
CHECKPOINT_EVERY = 300


def order(rows, seed):
    sorted_rows = sorted(rows, key=lambda row: (len(row["input_ids"]), row["sample_id"]))
    groups = list(batched(sorted_rows, BATCH))
    tail = groups.pop() if len(groups[-1]) < BATCH else None
    random.Random(seed).shuffle(groups)
    if tail:
        groups.append(tail)
    return groups


def write_adapter(model, path):
    with TemporaryDirectory(dir=path.parent) as temp:
        stage = Path(temp) / "adapter"
        model.save_pretrained(stage, save_embedding_layers=False)
        if path.exists():
            raise FileExistsError(path)
        stage.rename(path)


def fit(out, groups, config, tracker):
    from peft import LoraConfig, get_peft_model
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    start = perf_counter()
    model = get_peft_model(load_nf4(), LoraConfig(
        r=RANK, lora_alpha=ALPHA, lora_dropout=0.0, bias="none", target_modules=TARGETS, task_type="CAUSAL_LM",
    ))
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not trainable or any("lora_" not in name or p.dtype != torch.float32 for name, p in trainable.items()):
        raise ValueError("Expected only FP32 LoRA weights to be trainable")
    initial = {name: p.detach().cpu().clone() for name, p in trainable.items()}
    params = list(trainable.values())
    optimizer = optimizer_for(params)
    collate = DataCollatorForLanguageModeling(pad_token_id=DECODE["pad_token_id"])
    torch.cuda.synchronize()
    load_seconds = perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    token_loss = 0.0
    targets = samples = input_tokens = padded_tokens = 0
    norms = []
    model.train()
    with (out / "steps.jsonl").open("x") as log:
        for step, group in enumerate(groups, 1):
            entry = update(model, params, optimizer, group, config["microbatch"], collate)
            entry.update(step=step, elapsed=perf_counter() - started)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            tracker.log(metrics(entry, LR) |
                        {"memory/peak_reserved_gib": entry["peak_reserved"] / 2**30}, step=step)
            if step == 1 or step % 20 == 0 or step == len(groups):
                print(json.dumps(entry), flush=True)
            targets += entry["targets"]
            samples += entry["samples"]
            input_tokens += entry["input_tokens"]
            padded_tokens += entry["padded"]
            token_loss += entry["targets"] * entry["loss"]
            norms.append(entry["grad_norm"])
            if step % CHECKPOINT_EVERY == 0 and step < len(groups):
                write_adapter(model, out / f"step-{step}")
    train_seconds = perf_counter() - started
    if (targets, samples, input_tokens) != (config["supervised_tokens"], config["samples"], config["input_tokens"]):
        raise ValueError("Training row or token accounting changed")
    changes = parameter_changes(trainable, initial)
    adapter = out / "adapter"
    write_adapter(model, adapter)
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    report = config | {
        "load_seconds": load_seconds, "train_seconds": train_seconds, "steps": len(groups),
        "mean_loss": token_loss / targets, "padded_tokens": padded_tokens,
        "grad_norm_min": min(norms), "grad_norm_max": max(norms),
        "trainable_parameters": sum(p.numel() for p in params), "parameter_changes": changes,
        "peak_allocated": peak_allocated, "peak_reserved": peak_reserved,
        "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
        "adapter_config_sha256": sha256_file(adapter / "adapter_config.json"),
        "steps_sha256": sha256_file(out / "steps.jsonl"),
    }
    tracker.log({"final/train_seconds": train_seconds, "final/mean_loss": report["mean_loss"],
                 "final/peak_allocated_gib": peak_allocated / 2**30,
                 "final/peak_reserved_gib": peak_reserved / 2**30}, step=len(groups) + 1)
    save_json(out / "report.json", report)
    print(config["experiment"], "adapter", report["adapter_sha256"], flush=True)


def train(args):
    import swanlab
    from transformers import set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("A CUDA GPU with native BF16 is required")
    experiment = getattr(args, "experiment", "E1")
    manifest_lock = M2_1 if experiment == "E1" else M5_2
    manifest_sha256 = sha256_file(manifest_lock)
    report = read_json(args.preflight)
    if (report["base"]["revision"], report["effective_batch"], report["rank"], report["alpha"],
            report["lr"], report["targets"], report["reload_match"]) != (
            read_json(manifest_lock)["model_revision"], BATCH, RANK, ALPHA, LR, TARGETS, True):
        raise ValueError("Unexpected M2-2 training configuration")
    if sha256_file(args.data / "manifest.json") != manifest_sha256:
        raise ValueError(f"Unexpected frozen {experiment} data manifest")
    rows, base, spec = checked_rows(args.data)
    if (report["sft_sha256"] != spec["sha256"] or report["base"] != base
            or report["sft_manifest_sha256"] != manifest_sha256):
        raise ValueError("Training assets differ from M2-2")
    ids = {row["sample_id"] for row in rows}
    if len(ids) != len(rows) or max(len(row["input_ids"]) for row in rows) != spec["sequence_tokens"]["max"]:
        raise ValueError("Duplicate SFT IDs or unexpected maximum length")
    groups = order(rows, args.seed)
    set_seed(args.seed)
    microbatch = report["selected_microbatch"]
    args.out.mkdir(parents=True, exist_ok=False)
    order_sha256 = save_rows(args.out / "order.jsonl", [
        {"step": step, "sample_ids": [row["sample_id"] for row in group]}
        for step, group in enumerate(groups, 1)
    ])
    device = torch.cuda.get_device_properties(0)
    config = {
        "experiment": experiment, "seed": args.seed, "epochs": 1, "samples": len(rows),
        "planned_steps": len(groups), "input_tokens": spec["sequence_tokens"]["total"],
        "supervised_tokens": spec["sql_target_with_eos_tokens"]["total"], "max_length": spec["sequence_tokens"]["max"],
        "base": base, "quantization": "nf4-double", "compute": "bf16", "attention": "sdpa",
        "gradient_checkpointing": "non-reentrant", "microbatch": microbatch, "effective_batch": BATCH,
        "gradient_accumulation": BATCH // microbatch, "optimizer": "AdamW", "lr": LR,
        "weight_decay": 0.0, "max_grad_norm": 1.0, "rank": RANK, "alpha": ALPHA, "dropout": 0.0,
        "targets": TARGETS, "order_sha256": order_sha256, "sft_sha256": spec["sha256"],
        "sft_manifest_sha256": manifest_sha256, "preflight_sha256": sha256_file(args.preflight),
        "script_sha256": sha256_file(Path(__file__)),
        "training_helpers_sha256": {name: sha256_file(Path(__file__).with_name(name))
                                    for name in ("m2_sft.py", "train_sft.py")},
        "device": device.name, "device_memory_bytes": device.total_memory, "cuda": torch.version.cuda,
        "packages": {name: version(name) for name in ("torch", "transformers", "accelerate", "bitsandbytes",
                                                     "peft", "trl", "swanlab", "safetensors")},
    }
    save_json(args.out / "config.json", config)
    settings = swanlab.Settings(interactive=False, probe=dict(runtime=False, requirements=False, git=False))
    tracker = swanlab.init(project="text2sql", name=f"{experiment}-mixed-sft", job_type="SFT", mode="offline",
                           log_dir=str(args.out / "swanlab"), config=config, settings=settings)
    try:
        fit(args.out, groups, config, tracker)
    except BaseException:
        tracker.finish(state="crashed")
        raise
    tracker.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DESTINATION)
    parser.add_argument("--preflight", type=Path, default=M2_2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--experiment", choices=("E1", "M5-2"), default="E1")
    train(parser.parse_args())

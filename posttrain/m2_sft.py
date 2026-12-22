"""Measure single-GPU 7B QLoRA and verify a saved smoke adapter."""

import argparse
import gc
from hashlib import sha256
from importlib.metadata import version
from itertools import batched
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import MODEL_PATH, MODEL_REPO, REVISION, read_json, read_rows, save_json
from posttrain.m2_data import DESTINATION, FREEZE
from posttrain.protocol import DECODE
from posttrain.sft_data import IGNORE
from posttrain.swanlab_history import metrics
from posttrain.train_sft import BATCH, LR, TARGETS, evaluate, forward, greedy, smoke_ids


MICROBATCHES = (1, 2, 4)
SMOKE_EPOCHS = 12
RANK, ALPHA = 8, 16


def checked_rows(folder):
    freeze = read_json(FREEZE)
    model = freeze["model"]
    if (model["repository"], model["revision"], model["dtype"]) != (MODEL_REPO, REVISION, "bfloat16"):
        raise ValueError("Unexpected base model in M1 freeze")
    for name, digest in model["files_sha256"].items():
        if sha256_file(MODEL_PATH / name) != digest:
            raise ValueError(f"Unexpected base model file: {name}")

    manifest = read_json(folder / "manifest.json")
    path = folder / "sft.jsonl"
    spec = manifest["outputs"]["sft"]
    if (manifest["model_revision"] != REVISION or manifest["eos_token_id"] != DECODE["eos_token_id"][0]
            or manifest["ignore_index"] != IGNORE or sha256_file(path) != spec["sha256"]
            or sha256_file(FREEZE) != manifest["inputs_sha256"]["evaluation/baselines/m1-1/freeze.json"]):
        raise ValueError("7B SFT data differs from the M2 freeze")
    rows = read_rows(path)
    if len(rows) != spec["rows"]:
        raise ValueError("Unexpected SFT size")
    for row in rows:
        start = row["prompt_tokens"]
        ids, labels = row["input_ids"], row["labels"]
        if (not 0 < start < len(ids) or labels != [IGNORE] * start + ids[start:]
                or ids[-1] != manifest["eos_token_id"]
                or len(ids) - start != row["target_tokens"]):
            raise ValueError(f"Invalid SFT labels: {row['sample_id']}")
    return rows, model, spec


def load_nf4(model_path=MODEL_PATH):
    from bitsandbytes.nn import Linear4bit
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), local_files_only=True, device_map={"": 0}, torch_dtype=torch.bfloat16,
        quantization_config=quantization, attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    model.get_input_embeddings().to(torch.bfloat16)
    model.get_output_embeddings().to(torch.bfloat16)
    quantized = [module for module in model.modules() if isinstance(module, Linear4bit)]
    if (not model.is_loaded_in_4bit or not model.is_gradient_checkpointing
            or not quantized or any(module.weight.quant_type != "nf4"
                                    or module.compute_dtype != torch.bfloat16 for module in quantized)
            or any(parameter.requires_grad or not parameter.is_cuda for parameter in model.parameters())):
        raise ValueError("Expected a frozen CUDA NF4 base with BF16 computation and gradient checkpointing")
    return model


def optimizer_for(params):
    return torch.optim.AdamW(params, lr=LR, weight_decay=0.0, fused=True)


def update(model, params, optimizer, group, microbatch, collate):
    """Normalize across all supervised tokens in the effective batch."""
    optimizer.zero_grad(set_to_none=True)
    expected = sum(row["target_tokens"] for row in group)
    tokens = padded = 0
    total_loss = torch.zeros((), device="cuda", dtype=torch.float32)
    begun = perf_counter()
    for chunk in batched(group, microbatch):
        batch = collate(list(chunk))
        logits, labels = forward(model, batch)
        loss_sum = F.cross_entropy(logits, labels, reduction="sum")
        (loss_sum / expected).backward()
        total_loss.add_(loss_sum.detach())
        tokens += labels.numel()
        padded += batch["input_ids"].numel()
        del logits, loss_sum
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    loss = total_loss.item() / expected
    if tokens != expected or not math.isfinite(loss) or not math.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid supervised count, loss, or gradient norm")
    optimizer.step()
    torch.cuda.synchronize()
    return {"loss": loss, "grad_norm": norm, "targets": tokens, "padded": padded,
            "input_tokens": sum(len(row["input_ids"]) for row in group), "samples": len(group),
            "max_length": max(len(row["input_ids"]) for row in group), "seconds": perf_counter() - begun,
            "peak_bytes": torch.cuda.max_memory_allocated(), "peak_reserved": torch.cuda.max_memory_reserved()}


def evaluate_groups(model, groups, microbatch, collate):
    chunks = [list(chunk) for group in groups for chunk in batched(group, microbatch)]
    return evaluate(model, chunks, collate)


def record_step(log, tracker, entry, stage, step, started):
    entry.update(stage=stage, step=step, elapsed=perf_counter() - started)
    print(json.dumps(entry), file=log, flush=True)
    print(json.dumps(entry), flush=True)
    tracker.log({f"{stage}/{name}": value for name, value in metrics(entry, LR).items()} |
                {f"{stage}/memory/peak_reserved_gib": entry["peak_reserved"] / 2**30}, step=step)


@torch.no_grad()
def reset_adapter(trainable, initial):
    for name, parameter in trainable.items():
        parameter.grad = None
        parameter.copy_(initial[name])
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def timed_sweep(model, trainable, initial, collate, training_order, log, tracker):
    groups = list(batched(training_order, BATCH))
    complete = [group for group in groups if len(group) == BATCH]
    # One group near the center of each length quantile, and a separate longest batch.
    representative = [complete[(2 * i + 1) * len(complete) // 16] for i in range(8)]
    long_group = tuple(training_order[-BATCH:])
    params = list(trainable.values())
    results = {}
    for microbatch in MICROBATCHES:
        stage = f"microbatch_{microbatch}"
        reset_adapter(trainable, initial)
        model.train()
        optimizer = optimizer_for(params)
        started = perf_counter()
        entries = []
        try:
            for step, group in enumerate([representative[3], *representative, long_group], 1):
                entry = update(model, params, optimizer, group, microbatch, collate)
                entry["kind"] = "warmup" if step == 1 else "longest" if step == 10 else "representative"
                record_step(log, tracker, entry, stage, step, started)
                entries.append(entry)
        except torch.cuda.OutOfMemoryError:
            results[str(microbatch)] = {"status": "cuda_oom", "completed_steps": len(entries)}
            print(f"Microbatch {microbatch} exhausted CUDA memory", flush=True)
        else:
            measured = entries[1:-1]
            seconds = sum(entry["seconds"] for entry in measured)
            results[str(microbatch)] = {
                "status": "ok", "microbatch": microbatch, "gradient_accumulation": BATCH // microbatch,
                "measured_steps": len(measured), "seconds": seconds,
                "samples_per_second": sum(entry["samples"] for entry in measured) / seconds,
                "input_tokens_per_second": sum(entry["input_tokens"] for entry in measured) / seconds,
                "supervised_tokens_per_second": sum(entry["targets"] for entry in measured) / seconds,
                "padded_tokens": sum(entry["padded"] for entry in measured),
                "peak_allocated_bytes": max(entry["peak_bytes"] for entry in entries),
                "peak_reserved_bytes": max(entry["peak_reserved"] for entry in entries),
                "long_batch": entries[-1],
                "projected_epoch_seconds": seconds / len(measured) * len(groups),
            }
        del optimizer
    return results, representative, long_group, len(groups)


def parameter_changes(trainable, initial):
    before, after = sha256(), sha256()
    changed = 0
    for name, parameter in trainable.items():
        original, current = initial[name], parameter.detach().cpu()
        if not torch.isfinite(current).all():
            raise ValueError(f"Nonfinite LoRA weights: {name}")
        changed += not torch.equal(current, original)
        before.update(original.contiguous().numpy().tobytes())
        after.update(current.contiguous().numpy().tobytes())
    if not changed:
        raise ValueError("No LoRA parameter changed")
    return {"changed_tensors": changed, "trainable_tensors": len(trainable),
            "initial_sha256": before.hexdigest(), "trained_sha256": after.hexdigest()}


def run(args, rows, config, tracker):
    from peft import LoraConfig, PeftModel, get_peft_model
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    collate = DataCollatorForLanguageModeling(pad_token_id=DECODE["pad_token_id"])
    start = perf_counter()
    base = load_nf4()
    model = get_peft_model(base, LoraConfig(
        r=RANK, lora_alpha=ALPHA, lora_dropout=0.0, bias="none", target_modules=TARGETS, task_type="CAUSAL_LM",
    ))
    del base
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if not trainable or any("lora_" not in name or parameter.dtype != torch.float32
                            for name, parameter in trainable.items()):
        raise ValueError("Expected only FP32 LoRA weights to be trainable")
    initial = {name: parameter.detach().cpu().clone() for name, parameter in trainable.items()}
    torch.cuda.synchronize()
    load_seconds = perf_counter() - start
    training_order = sorted(rows, key=lambda row: (len(row["input_ids"]), row["sample_id"]))
    smoke = [rows[index] for index in smoke_ids(rows, args.seed)]
    smoke.sort(key=lambda row: -len(row["input_ids"]))
    groups = list(batched(smoke, BATCH))

    with (args.out / "steps.jsonl").open("x") as log:
        trials, representative, long_group, epoch_steps = timed_sweep(
            model, trainable, initial, collate, training_order, log, tracker)
        successful = [trial for trial in trials.values() if trial["status"] == "ok"]
        if not successful:
            raise RuntimeError("Every microbatch exhausted CUDA memory")
        chosen = max(successful, key=lambda trial: trial["samples_per_second"])
        microbatch = chosen["microbatch"]
        print(f"Selected microbatch {microbatch} with accumulation {BATCH // microbatch}", flush=True)
        reset_adapter(trainable, initial)
        params = list(trainable.values())
        optimizer = optimizer_for(params)
        before = evaluate_groups(model, groups, microbatch, collate)
        tracker.log({"smoke_eval/loss": before["loss"], "smoke_eval/token_accuracy": before["token_accuracy"]}, step=0)
        model.train()
        started = perf_counter()
        step = 0
        norms = []
        for _ in range(SMOKE_EPOCHS):
            for group in groups:
                step += 1
                entry = update(model, params, optimizer, group, microbatch, collate)
                norms.append(entry["grad_norm"])
                record_step(log, tracker, entry, "smoke", step, started)
        smoke_seconds = perf_counter() - started
        after = evaluate_groups(model, groups, microbatch, collate)
        if after["loss"] >= before["loss"]:
            raise ValueError("Smoke loss failed to decrease")
        tracker.log({"smoke_eval/loss": after["loss"], "smoke_eval/token_accuracy": after["token_accuracy"]},
                    step=step)
        changes = parameter_changes(trainable, initial)
        trainable_count = sum(param.numel() for param in params)
        probes = list({row["sample_id"]: row for row in (smoke[-1], smoke[0])}.values())
        generated = {row["sample_id"]: greedy(model, row) for row in probes}
        adapter = args.out / "adapter"
        model.save_pretrained(adapter, save_embedding_layers=False)
        del optimizer, params, trainable, initial, model
        gc.collect()
        torch.cuda.empty_cache()
        reloaded = PeftModel.from_pretrained(load_nf4(), str(adapter), is_trainable=False)
        if any(greedy(reloaded, row) != generated[row["sample_id"]] for row in probes):
            raise ValueError("Greedy generation changed after adapter reload")
        repeated = evaluate_groups(reloaded, groups, microbatch, collate)
        if repeated != after:
            raise ValueError("Teacher-forced results changed after adapter reload")

    report = config | {
        "load_seconds": load_seconds, "benchmarks": trials, "selected_microbatch": microbatch,
        "selected_gradient_accumulation": BATCH // microbatch, "projected_epoch_steps": epoch_steps,
        "benchmark_records": [[row["sample_id"] for row in group] for group in representative],
        "longest_batch_records": [row["sample_id"] for row in long_group],
        "smoke_records": [row["sample_id"] for row in smoke],
        "smoke_steps": step, "smoke_seconds": smoke_seconds, "smoke_before": before, "smoke_after": after,
        "grad_norm_min": min(norms), "grad_norm_max": max(norms), "trainable_parameters": trainable_count,
        "parameter_changes": changes, "reload_match": True, "probe_generated": generated,
        "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
        "steps_sha256": sha256_file(args.out / "steps.jsonl"),
    }
    save_json(args.out / "report.json", report)
    print("Verified single-GPU NF4 training and adapter reload", flush=True)


def main():
    import swanlab
    from transformers import set_seed

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DESTINATION)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("A CUDA GPU with native BF16 is required")
    rows, base, spec = checked_rows(args.data)
    set_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.cuda.get_device_properties(0)
    config = {
        "seed": args.seed, "effective_batch": BATCH, "microbatches": list(MICROBATCHES),
        "rank": RANK, "alpha": ALPHA, "dropout": 0.0, "lr": LR, "targets": TARGETS,
        "optimizer": "AdamW", "weight_decay": 0.0, "max_grad_norm": 1.0,
        "quantization": "nf4-double", "compute": "bf16", "attention": "sdpa", "gradient_checkpointing": "non-reentrant",
        "device": device.name, "device_memory_bytes": device.total_memory, "cuda": torch.version.cuda, "base": base,
        "sft_manifest_sha256": sha256_file(args.data / "manifest.json"), "sft_sha256": spec["sha256"],
        "sft_rows": len(rows), "max_length": spec["sequence_tokens"]["max"], "smoke_epochs": SMOKE_EPOCHS,
        "script_sha256": sha256_file(Path(__file__)),
        "packages": {name: version(name) for name in ("torch", "transformers", "accelerate", "bitsandbytes",
                                                     "peft", "trl", "swanlab", "safetensors")},
    }
    save_json(args.out / "config.json", config)
    settings = swanlab.Settings(interactive=False, probe=dict(runtime=False, requirements=False, git=False))
    tracker = swanlab.init(project="text2sql", name=args.out.name, job_type="SFT", mode="offline",
                           log_dir=str(args.out / "swanlab"), config=config, settings=settings)
    try:
        run(args, rows, config, tracker)
    except BaseException:
        tracker.finish(state="crashed")
        raise
    tracker.finish()


if __name__ == "__main__":
    main()

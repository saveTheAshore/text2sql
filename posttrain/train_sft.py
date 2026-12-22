"""Single-GPU QLoRA with token-weighted loss on the frozen assistant labels."""

import argparse
import gc
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
from time import monotonic

import torch
from torch.nn import functional as F

from data.convert_datasets import ROOT, sha256_file
from posttrain.check_protocol import check_settings
from posttrain.protocol import MODEL, generation_config
from posttrain.sft_data import DATA, IGNORE, LOCK, training_rows


BATCH = 4
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LR = 3e-5


def smoke_ids(rows, seed):
    """Cover length extremes and draw the rest without replacement."""
    longest = max(range(len(rows)), key=lambda i: len(rows[i]["input_ids"]))
    answer = max(range(len(rows)), key=lambda i: len(rows[i]["labels"]) - rows[i]["labels"].count(IGNORE))
    chosen = list(dict.fromkeys([longest, answer]))
    remaining = [i for i in range(len(rows)) if i not in chosen]
    return chosen + random.Random(seed).sample(remaining, 16 - len(chosen))


def batches(rows, ids, seed):
    # Randomize within buckets and randomize the update order after length grouping.
    if len(ids) % BATCH:
        raise ValueError("Incomplete effective batch")
    rng = random.Random(seed)
    ordered = sorted(ids, key=lambda i: len(rows[i]["input_ids"]))
    groups = []
    for start in range(0, len(ids), 32):
        bucket = ordered[start:start+32]
        rng.shuffle(bucket)
        groups.extend(bucket[j:j+BATCH] for j in range(0, len(bucket), BATCH))
    rng.shuffle(groups)
    return groups


def causal_targets(labels):
    """At position t predict the labeled token at t+1, including EOS."""
    row, pos = torch.where(labels[:, 1:] != IGNORE)
    return row, pos, labels[row, pos + 1]


def forward(model, batch):
    # Use the frozen tied vocabulary projection only at supervised positions.
    # All LoRA modules are in the decoder. No logits are needed for masked tokens.
    rows, positions, labels = causal_targets(batch["labels"])
    base = model.get_base_model()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = base.model(input_ids=batch["input_ids"].cuda(),
                            attention_mask=batch["attention_mask"].cuda(),
                            use_cache=False).last_hidden_state
        logits = base.lm_head(hidden[rows.cuda(), positions.cuda()])
    return logits.float(), labels.cuda()


@torch.no_grad()
def evaluate(model, groups, collate):
    model.eval()
    loss = hits = count = 0
    predictions = sha256()
    for group in groups:
        logits, labels = forward(model, collate(group))
        loss += F.cross_entropy(logits, labels, reduction="sum").item()
        pred = logits.argmax(-1)
        predictions.update(pred.cpu().numpy().tobytes())
        hits += (pred == labels).sum().item()
        count += len(labels)
    return {"loss": loss / count, "token_accuracy": hits / count, "tokens": count,
            "prediction_sha256": predictions.hexdigest()}


@torch.no_grad()
def greedy(model, row):
    model.eval()
    n = row["labels"].count(IGNORE)
    ids = torch.tensor([row["input_ids"][:n]], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                generation_config=generation_config(), use_cache=True)
    return result[0, n:].tolist()


def load_model():
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL), local_files_only=True, device_map={"": 0}, torch_dtype=torch.bfloat16,
        quantization_config=quant, attn_implementation="sdpa")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    model.get_input_embeddings().to(torch.bfloat16)
    if not model.is_loaded_in_4bit or not model.is_gradient_checkpointing:
        raise ValueError("Expected 4-bit model with checkpointing")
    return model


def train(args):
    import swanlab
    from transformers import set_seed
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    check_settings()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Requires a CUDA device with native BF16")
    set_seed(args.seed)
    identity = json.loads((ROOT / "evaluation/baselines/pt1-3/run.json").read_text())
    for name, expected in identity["weights_sha256"].items():
        if sha256_file(MODEL / name) != expected:
            raise ValueError(f"Unexpected base weight or config: {name}")
    rows = list(training_rows())
    with DATA.open() as f:
        names = [json.loads(line)["sample_id"].rsplit("/", 1)[-1] for line in f]
    ids = smoke_ids(rows, args.seed) if args.smoke else list(range(len(rows)))
    epochs = 12 if args.smoke else 1
    groups = batches(rows, ids, args.seed)
    if args.smoke:
        groups = [sorted(ids, key=lambda i: -len(rows[i]["input_ids"]))[j:j+BATCH]
                  for j in range(0, len(ids), BATCH)]
    pad = DataCollatorForLanguageModeling(pad_token_id=generation_config().pad_token_id)

    def collate(group):
        return pad([rows[i] for i in group])

    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    info = {"seed": args.seed, "smoke": args.smoke, "epochs": epochs, "batch": BATCH,
            "rank": 8, "alpha": 16, "lr": LR, "targets": TARGETS, "quantization": "nf4-double",
            "compute": "bf16", "device": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
            "revision": identity["revision"], "sft_sha256": sha256_file(DATA),
            "sft_lock_sha256": sha256_file(LOCK), "script_sha256": sha256_file(Path(__file__)),
            "packages": {k: version(k) for k in ("torch", "transformers", "trl", "peft", "bitsandbytes", "accelerate")},
            "samples": len(ids), "max_length": max(len(rows[i]["input_ids"]) for i in ids),
            "tokens": sum(len(rows[i]["input_ids"]) for i in ids),
            "supervised": sum(len(rows[i]["labels"]) - rows[i]["labels"].count(IGNORE) for i in ids)}
    if args.smoke:
        info["records"] = [names[i] for i in ids]
    info["order_sha256"] = sha256(json.dumps(groups).encode()).hexdigest()
    (out / "config.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)
    tracker = swanlab.init(project="text2sql", name=out.name, job_type="SFT", mode=args.swanlab_mode,
                           log_dir=str(out / "swanlab"), config=info)
    try:
        fit(args, rows, names, ids, groups, collate, info, tracker)
    except BaseException:
        tracker.finish(state="crashed")
        raise
    tracker.finish()


def fit(args, rows, names, ids, groups, collate, info, tracker, *, initial_adapter=None):
    from peft import LoraConfig, PeftModel, get_peft_model
    from posttrain.swanlab_history import metrics

    out, epochs = args.out, info["epochs"]
    if initial_adapter is None:
        model = get_peft_model(load_model(), LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.0, bias="none", target_modules=TARGETS, task_type="CAUSAL_LM"))
    else:
        model = PeftModel.from_pretrained(load_model(), str(initial_adapter), is_trainable=True)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or any("lora_" not in name for name, p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("Unexpected trainable parameters")
    info["trainable"] = sum(p.numel() for p in params)
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0, fused=True)
    if args.smoke:
        info["before"] = evaluate(model, groups, collate)
        print("initial", info["before"], flush=True)
    torch.cuda.synchronize()
    start = monotonic()
    step = total = tokens = 0
    with (out / "steps.jsonl").open("x") as log:
        for epoch in range(epochs):
            model.train()
            for group in groups:
                step += 1
                opt_start = monotonic()
                optimizer.zero_grad(set_to_none=True)
                batch = collate(group)
                logits, labels = forward(model, batch)
                loss = F.cross_entropy(logits, labels)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
                if not math.isfinite(loss.item()) or norm <= 0:
                    raise RuntimeError("Invalid loss or zero gradient")
                optimizer.step()
                torch.cuda.synchronize()
                n = labels.numel()
                total += loss.item() * n
                tokens += n
                entry = {"step": step, "loss": loss.item(), "grad_norm": norm, "targets": n,
                         "padded": batch["input_ids"].numel(), "seconds": monotonic() - opt_start,
                         "elapsed": monotonic() - start, "peak_bytes": torch.cuda.max_memory_allocated()}
                print(json.dumps(entry), file=log, flush=True)
                tracker.log(metrics(entry, LR), step=step)
                if args.smoke or step == 1 or step % 20 == 0 or step == len(groups):
                    print(json.dumps(entry), flush=True)
                del logits, loss
                if not args.smoke and step % 300 == 0:
                    model.save_pretrained(out / f"step-{step}", save_embedding_layers=False)
    if tokens != info["supervised"] * epochs:
        raise ValueError("Lost supervised tokens")
    info.update(train_seconds=monotonic() - start, steps=step, mean_loss=total / tokens,
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
    probe = min(ids, key=lambda i: (len(rows[i]["input_ids"]), i))
    info["probe"] = names[probe]
    if args.smoke:
        info["after"] = evaluate(model, groups, collate)
        if info["after"]["loss"] >= info["before"]["loss"]:
            raise ValueError("Failed to fit the smoke batch")
    generated = greedy(model, rows[probe])
    adapter = out / "adapter"
    model.save_pretrained(adapter, save_embedding_layers=False)
    info["adapter_sha256"] = sha256_file(adapter / "adapter_model.safetensors")
    del optimizer, params, model
    gc.collect()
    torch.cuda.empty_cache()
    reloaded = PeftModel.from_pretrained(load_model(), str(adapter), is_trainable=False)
    if greedy(reloaded, rows[probe]) != generated:
        raise ValueError("Generation mismatch after reload")
    if args.smoke and evaluate(reloaded, groups, collate)["prediction_sha256"] != info["after"]["prediction_sha256"]:
        raise ValueError("Teacher-forced predictions changed after reload")
    info.update(reload_match=True, probe_generated=generated)
    tracker.log({"final/train_seconds": info["train_seconds"],
                 "final/mean_loss": info["mean_loss"],
                 "final/peak_allocated_gib": info["peak_allocated"] / 2**30,
                 "final/peak_reserved_gib": info["peak_reserved"] / 2**30}, step=step + 1)
    (out / "report.json").write_text(json.dumps(info, indent=2) + "\n")
    print("done", json.dumps(info), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--swanlab-mode", choices=("offline", "local", "online"), default="offline")
    train(parser.parse_args())

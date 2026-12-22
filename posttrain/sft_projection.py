"""Measure two vocabulary projection paths on matched SFT batches without stepping the optimizer."""

from collections import defaultdict
import gc
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import monotonic

import torch
from torch.nn import functional as F

from data.convert_datasets import ROOT, sha256_file
from posttrain.protocol import generation_config
from posttrain.sft_generate import train_report
from posttrain.train_sft import IGNORE, batches, forward, load_model, training_rows


def dense_loss(model, batch):
    base = model.get_base_model()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = base.model(input_ids=batch["input_ids"].cuda(),
                            attention_mask=batch["attention_mask"].cuda(),
                            use_cache=False).last_hidden_state
        logits = base.lm_head(hidden)
    labels = F.pad(batch["labels"], (0, 1), value=IGNORE)[:, 1:].cuda()
    return F.cross_entropy(logits.float().flatten(0, 1), labels.reshape(-1))


def measure(model, batch, mode):
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    loss = dense_loss(model, batch) if mode == "dense" else F.cross_entropy(*forward(model, batch))
    loss.backward()
    torch.cuda.synchronize()
    stats = {"seconds": monotonic() - start, "peak_bytes": torch.cuda.max_memory_allocated(),
             "loss": loss.item()}
    gradient = torch.cat([p.grad.detach().flatten() for p in model.parameters() if p.requires_grad])
    if not torch.isfinite(gradient).all() or not gradient.norm() > 0:
        raise ValueError("Invalid LoRA gradient")
    return stats, gradient.cpu().double()


def benchmark(model, batch):
    stats = defaultdict(list)
    reference = {}
    for mode in ("dense", "selected"):
        _, reference[mode] = measure(model, batch, mode)
    for trial in range(4):
        for mode in (("dense", "selected") if trial % 2 == 0 else ("selected", "dense")):
            sample, _ = measure(model, batch, mode)
            stats[mode].append(sample)
    a, b = reference["dense"], reference["selected"]
    med = {mode: {key: median(s[key] for s in samples) for key in samples[0]}
           for mode, samples in stats.items()}
    return {"padded": batch["input_ids"].numel(), "targets": int((batch["labels"] != IGNORE).sum()),
            "gradient_relative_l2": float((a - b).norm() / a.norm()),
            "gradient_cosine": float(F.cosine_similarity(a, b, dim=0)), "median": med, "trials": stats}


def main():
    from peft import PeftModel
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    path = ROOT / "training/runs/sft-42"
    report = train_report("sft-42", path)
    rows = list(training_rows())
    groups = batches(rows, list(range(len(rows))), 42)
    order = sorted(range(len(groups)), key=lambda j: max(len(rows[i]["input_ids"]) for i in groups[j]))
    collate = DataCollatorForLanguageModeling(pad_token_id=generation_config().pad_token_id)
    out = ROOT / "training/runs/projection.json"
    if out.exists():
        raise FileExistsError(out)
    model = PeftModel.from_pretrained(load_model(), str(path / "adapter"), is_trainable=True)
    model.train()
    result = {"device": torch.cuda.get_device_name(), "script_sha256": sha256_file(Path(__file__)),
              "adapter_sha256": report["adapter_sha256"], "seed": 42, "quantization": "nf4-double"}
    for pct in [50, 95]:
        j = order[ceil(len(order) * pct / 100) - 1]
        group = groups[j]
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        result[str(pct)] = {"step": j + 1, "indices": group, **benchmark(model, collate([rows[i] for i in group]))}
        print(json.dumps(result[str(pct)]), flush=True)
    with out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()

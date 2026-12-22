"""Run the frozen BIRD Gold continuation and same-device development comparison."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

from data.convert_datasets import ROOT, sha256_file
from evaluation.paired import paired_report
from posttrain import sft_data, sft_generate, train_sft
from posttrain.base_inputs import inputs as spider_inputs, serialize
from posttrain.base_report import evaluate, read_generations, summary
from posttrain.check_protocol import LOCK, check_settings
from posttrain.protocol import DECODE, MODEL, make_prompt
from posttrain.r1_bird_score import score_candidate
from runtime.schema_retrieval import SchemaIndex


ARCHIVE = ROOT / "evaluation/baselines/r2-1"
BIRD = ROOT / "evaluation/baselines/r1-3/bird.json"
SPLITS = ("bird", "spider")
GROUPS = ("start", "bird-gold")
SEED = 42
CODE = (
    "data/convert_datasets.py", "evaluation/paired.py", "evaluation/result_comparison.py",
    "posttrain/base_inputs.py", "posttrain/base_mlx.py", "posttrain/base_report.py",
    "posttrain/check_protocol.py", "posttrain/protocol.py", "posttrain/r1_bird_sample.py",
    "posttrain/r1_bird_score.py", "posttrain/r2_gold.py", "posttrain/sft_data.py",
    "posttrain/sft_generate.py", "posttrain/spider.py", "posttrain/swanlab_history.py",
    "posttrain/train_sft.py", "runtime/schema_retrieval.py", "runtime/sql_execution.py",
    "runtime/sql_validation.py",
)


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    with path.open() as stream:
        return list(map(json.loads, stream))


def save_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")


def save_rows(path, rows):
    with path.open("x") as stream:
        stream.write(serialize(rows))
    return sha256_file(path)


def bird_split(lock, split):
    path = ROOT / f"data/processed/r1_bird/{split}.jsonl"
    expected = lock["files"][split]
    if sha256_file(path) != expected["sha256"]:
        raise ValueError(f"BIRD {split} file changed")
    rows = read_jsonl(path)
    ids = [row["sample"]["sample_id"] for row in rows]
    if (len(ids) != expected["rows"] or len(set(ids)) != len(ids)
            or ids != [key for batch in lock["batch_members"][split] for key in batch]):
        raise ValueError(f"BIRD {split} membership or order changed")
    return rows


def prompt_digest(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def validate_masks(row):
    ids, labels = row["input_ids"], row["labels"]
    prefix = row["prompt_tokens"]
    target = ids[prefix:]
    if (not 0 < prefix <= sft_data.MAX_INPUT or not 1 < len(target) <= sft_data.MAX_TARGET
            or labels != [sft_data.IGNORE] * prefix + target
            or target[-1] != DECODE["eos_token_id"][0]
            or any(token in DECODE["eos_token_id"] for token in target[:-1])
            or prompt_digest(ids[:prefix]) != row["prompt_sha256"]):
        raise ValueError(f"Invalid target mask, EOS or prefix for {row['sample_id']}")
    return len(target)


def export(out):
    spider_rows, spider_prompts, tokenizer = spider_inputs()
    lock = read_json(BIRD)
    gate_path = ROOT / "evaluation/baselines/r1-6/holdout/decision.json"
    gate = read_json(gate_path)
    if any(gate[key] for key in ("fixed_grpo", "reward_correction", "adaptive_sampling")):
        raise ValueError("Expected the R1-6 Gold-only decision")
    train, dev = (bird_split(lock, name) for name in ("train", "dev"))
    if not all(lock["meets_minimum"][name] for name in ("train", "dev")) or len(train) != 512:
        raise ValueError("BIRD frozen train/dev split is below the R1-3 minimum")
    train_dbs = {row["sample"]["database"]["db_id"] for row in train}
    if train_dbs & {row["sample"]["database"]["db_id"] for row in dev}:
        raise ValueError("BIRD training and development databases overlap")

    indexes, train_rows, bird_prompts = {}, [], []
    for rows, training in ((train, True), (dev, False)):
        for row in rows:
            sample = row["sample"]
            db = sample["database"]["db_id"]
            if db not in indexes:
                indexes[db] = SchemaIndex(sample["schema"])
            prompt = make_prompt(sample["question"], indexes[db], tokenizer)
            if (prompt.sha256 != row["prompt_sha256"] or len(prompt.input_ids) != row["prompt_tokens"]
                    or prompt.input_ids != row["input_ids"][:row["prompt_tokens"]]):
                raise ValueError(f"Prompt changed for {sample['sample_id']}")
            item = {"sample_id": sample["sample_id"], "prompt_sha256": prompt.sha256,
                    "input_ids": prompt.input_ids}
            if training:
                encoded = sft_data.encode(prompt, row["target_sql"], tokenizer)
                if encoded != {key: row[key] for key in ("input_ids", "labels")}:
                    raise ValueError(f"Training tokens changed for {sample['sample_id']}")
                item.update(encoded, prompt_tokens=row["prompt_tokens"])
                train_rows.append(item)
            else:
                bird_prompts.append(item)

    references = {"bird": [entry["sample"] | {"difficulty": entry["difficulty"]} for entry in dev],
                  "spider": spider_rows}
    keys = ("sample_id", "database", "source", "reference_sql", "reference_result", "difficulty")
    start = read_json(ROOT / "evaluation/baselines/r1-5/decision.json")["selected_start"]
    out.mkdir(parents=True, exist_ok=False)
    target_total = sum(validate_masks(row) for row in train_rows)
    train_sha = save_rows(out / "train.jsonl", train_rows)
    order = [{"sample_id": row["sample_id"], "db_id": entry["sample"]["database"]["db_id"],
              "prompt_sha256": row["prompt_sha256"],
              "target_sha256": prompt_digest(row["labels"][row["prompt_tokens"]:])}
             for row, entry in zip(train_rows, train, strict=True)]
    order_sha = save_rows(out / "train_order.jsonl", order)
    eval_manifest = {}
    for split, prompts in zip(SPLITS, (bird_prompts, spider_prompts), strict=True):
        rows = [{name: row[name] for name in keys if name in row} for row in references[split]]
        eval_manifest[split] = {"questions": len(rows), "databases": len({r["database"]["db_id"] for r in rows}),
                                "prompts_sha256": save_rows(out / f"{split}_prompts.jsonl", prompts),
                                "references_sha256": save_rows(out / f"{split}_references.jsonl", rows)}
    plan = {
        "task": "R2-1", "seed": SEED, "start": start, "protocol_sha256": sha256_file(LOCK),
        "r1_3_sha256": sha256_file(BIRD), "r1_6_decision_sha256": sha256_file(gate_path),
        "code_sha256": {p: sha256_file(ROOT / p) for p in CODE}, "development": eval_manifest,
        "training": {"rows": len(train_rows), "steps": len(train_rows) // train_sft.BATCH,
                     "batch": train_sft.BATCH, "lr": train_sft.LR, "epochs": 1,
                     "databases": len(train_dbs), "supervised": target_total,
                     "tokens": sum(len(row["input_ids"]) for row in train_rows),
                     "max_length": max(len(row["input_ids"]) for row in train_rows),
                     "rows_sha256": train_sha, "order_sha256": order_sha},
    }
    save_json(out / "freeze.json", plan)
    print(json.dumps({"training": plan["training"], "development": eval_manifest}), flush=True)


def bundle(folder):
    plan = read_json(folder / "freeze.json")
    if (plan["protocol_sha256"] != sha256_file(LOCK)
            or any(sha256_file(ROOT / name) != digest for name, digest in plan["code_sha256"].items())):
        raise ValueError("Protocol or code changed after the freeze")
    return plan


def check_checkpoints(plan, adapter):
    for name, expected in plan["start"]["weights_sha256"].items():
        if sha256_file(MODEL / name) != expected:
            raise ValueError(f"Base file changed: {name}")
    for name, field in (("adapter_model.safetensors", "adapter_sha256"),
                        ("adapter_config.json", "adapter_config_sha256")):
        if sha256_file(adapter / name) != plan["start"][field]:
            raise ValueError(f"Starting adapter changed: {name}")


def train(folder, start, out):
    import swanlab
    import torch
    from transformers import set_seed
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    check_settings()
    plan = bundle(folder)
    check_checkpoints(plan, start)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("BIRD Gold requires CUDA with native BF16")
    set_seed(SEED)
    training = plan["training"]
    path = folder / "train.jsonl"
    order = folder / "train_order.jsonl"
    if sha256_file(path) != training["rows_sha256"] or sha256_file(order) != training["order_sha256"]:
        raise ValueError("Training file or ordered IDs differ from the freeze")
    rows = read_jsonl(path)
    ids = list(range(len(rows)))
    if (len(ids) != training["rows"] or len(ids) % train_sft.BATCH
            or sum(validate_masks(row) for row in rows) != training["supervised"]):
        raise ValueError("Training count or supervised tokens differ from the freeze")
    names = [row["sample_id"] for row in rows]
    if names != [row["sample_id"] for row in read_jsonl(order)]:
        raise ValueError("Training row order changed")
    groups = [ids[i:i + train_sft.BATCH] for i in range(0, len(ids), train_sft.BATCH)]
    pad = DataCollatorForLanguageModeling(pad_token_id=DECODE["pad_token_id"])
    info = training | {
        "seed": SEED, "smoke": False, "rank": 8, "alpha": 16, "targets": train_sft.TARGETS,
        "quantization": "nf4-double", "compute": "bf16", "optimizer": "fresh AdamW",
        "device": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
        "initial_adapter_sha256": plan["start"]["adapter_sha256"], "freeze_sha256": sha256_file(folder / "freeze.json"),
        "packages": {pkg: version(pkg) for pkg in ("torch", "transformers", "peft", "bitsandbytes", "trl", "swanlab")},
    }
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "config.json", info)
    tracker = swanlab.init(project="text2sql", name=out.name, job_type="SFT", mode="offline",
                           log_dir=str(out / "swanlab"), config=info)
    try:
        train_sft.fit(SimpleNamespace(out=out, smoke=False), rows, names, ids, groups,
                      lambda group: pad([rows[index] for index in group]), info, tracker, initial_adapter=start)
    except BaseException:
        tracker.finish(state="crashed")
        raise
    tracker.finish()


def infer(folder, group, adapter, out, training):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    check_settings()
    plan = bundle(folder)
    if group == "start":
        check_checkpoints(plan, adapter)
        adapter_sha = plan["start"]["adapter_sha256"]
    else:
        report = read_json(training / "report.json")
        adapter_sha = report["adapter_sha256"]
        if (report["freeze_sha256"] != sha256_file(folder / "freeze.json") or report["steps"] != 128
                or not report["reload_match"] or sha256_file(adapter / "adapter_model.safetensors") != adapter_sha):
            raise ValueError("Gold adapter provenance or reload verification failed")
        for name, expected in plan["start"]["weights_sha256"].items():
            if sha256_file(MODEL / name) != expected:
                raise ValueError(f"Base file changed: {name}")
    started = monotonic()
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL), local_files_only=True, device_map={"": 0}, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa")
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False).merge_and_unload(safe_merge=True)
    model.eval()
    if any(p.dtype != torch.bfloat16 or not p.is_cuda for p in model.parameters()):
        raise ValueError("Expected CUDA BF16 model")
    out.mkdir(parents=True, exist_ok=False)
    torch.cuda.synchronize()
    metadata = {"group": group, "adapter_sha256": adapter_sha, "device": torch.cuda.get_device_name(),
                "cuda": torch.version.cuda, "dtype": "bfloat16", "decode": DECODE,
                "packages": {pkg: version(pkg) for pkg in ("torch", "transformers", "peft")},
                "batch_size": sft_generate.BATCH_SIZE, "load_seconds": monotonic() - started,
                "freeze_sha256": sha256_file(folder / "freeze.json"), "splits": {}}
    for split in SPLITS:
        path = folder / f"{split}_prompts.jsonl"
        spec = plan["development"][split]
        if sha256_file(path) != spec["prompts_sha256"]:
            raise ValueError(f"{split} prompts changed")
        prompts = read_jsonl(path)
        if (len({row["sample_id"] for row in prompts}) != spec["questions"]
                or any(prompt_digest(row["input_ids"]) != row["prompt_sha256"] for row in prompts)):
            raise ValueError(f"Invalid {split} prompts")
        result = out / f"{split}_tokens.jsonl"
        torch.cuda.reset_peak_memory_stats()
        start = monotonic()
        print(group, split, flush=True)
        with result.open("x") as stream:
            sft_generate.generate(model, prompts, stream)
        torch.cuda.synchronize()
        metadata["splits"][split] = {"seconds": monotonic() - start, "tokens_sha256": sha256_file(result),
                                     "peak_allocated": torch.cuda.max_memory_allocated()}
    save_json(out / "run.json", metadata)


def bird_score(members, prompts, outputs, tokenizer):
    records = []
    for row, prompt in zip(members, prompts, strict=True):
        key = row["sample_id"]
        item = outputs[key] | {"candidate_index": 0, "sampling_seed": None}
        record = score_candidate(item, row, tokenizer)["record"]
        record.update(prompt_sha256=prompt["prompt_sha256"], difficulty=row["difficulty"])
        records.append(record)
    return records


def comparison(folder, generation, training, out):
    from transformers import AutoTokenizer

    plan = bundle(folder)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    runs = {group: read_json(generation / group / "run.json") for group in GROUPS}
    for key in ("device", "cuda", "dtype", "decode", "packages", "batch_size", "freeze_sha256"):
        if runs["start"][key] != runs["bird-gold"][key]:
            raise ValueError(f"Unmatched GPU generation setting: {key}")
    report = read_json(training / "report.json")
    if (runs["start"]["adapter_sha256"] != plan["start"]["adapter_sha256"]
            or runs["bird-gold"]["adapter_sha256"] != report["adapter_sha256"]
            or runs["start"]["freeze_sha256"] != sha256_file(folder / "freeze.json")):
        raise ValueError("Generation adapters or freeze differ")
    results = {}
    out.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        spec = plan["development"][split]
        members_file = folder / f"{split}_references.jsonl"
        prompts_file = folder / f"{split}_prompts.jsonl"
        if (sha256_file(members_file) != spec["references_sha256"]
                or sha256_file(prompts_file) != spec["prompts_sha256"]):
            raise ValueError(f"{split} score inputs changed")
        members, prompts = read_jsonl(members_file), read_jsonl(prompts_file)
        if [r["sample_id"] for r in members] != [r["sample_id"] for r in prompts]:
            raise ValueError(f"{split} IDs do not match")
        databases = {r["database"]["path"]: r["database"]["sha256"] for r in members}
        for name, digest in databases.items():
            if sha256_file(ROOT / name) != digest:
                raise ValueError(f"Development database changed: {name}")
        records = {}
        for group in GROUPS:
            path = generation / group / f"{split}_tokens.jsonl"
            if sha256_file(path) != runs[group]["splits"][split]["tokens_sha256"]:
                raise ValueError(f"Generation tokens changed: {group} {split}")
            outputs = read_generations(path, {r["sample_id"] for r in members})
            scorer = bird_score if split == "bird" else evaluate
            records[group] = scorer(members, prompts, outputs, tokenizer)
            save_rows(out / f"{group}_{split}_predictions.jsonl", records[group])
        data = dict(zip(GROUPS, (summary(records[g]) for g in GROUPS), strict=True))
        data["paired"] = paired_report(members, records["start"], records["bird-gold"])
        if split == "bird":
            sensitivity = [[r | {"status": "correct" if r["bird_reward"] else "different_result"}
                            for r in records[g]] for g in GROUPS]
            data["bird_comparator_paired"] = paired_report(members, *sensitivity)
            cohorts = defaultdict(list)
            for index, row in enumerate(members):
                cohorts[row["difficulty"]].append(index)
            data["by_difficulty"] = {
                name: paired_report([members[i] for i in indices],
                                    *([records[g][i] for i in indices] for g in GROUPS))
                for name, indices in sorted(cohorts.items())}
        data["status_transitions"] = dict(Counter(f"{a['status']} -> {b['status']}"
                                                 for a, b in zip(*records.values(), strict=True)))
        results[split] = data
        print(split, data["paired"]["delta_pp"], data["paired"]["transitions"], flush=True)
    save_json(out / "comparison.json", results | {"runs": runs, "freeze_sha256": sha256_file(folder / "freeze.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("export", "train", "infer", "score"):
        action = sub.add_parser(mode)
        action.add_argument("folder", type=Path)
        if mode in ("train", "infer"):
            action.add_argument("adapter", type=Path)
        if mode == "infer":
            action.add_argument("group", choices=GROUPS)
        if mode == "score":
            action.add_argument("generation", type=Path)
        if mode in ("infer", "score"):
            action.add_argument("training", type=Path)
        if mode != "export":
            action.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.mode == "export":
        export(args.folder)
    elif args.mode == "train":
        train(args.folder, args.adapter, args.out)
    elif args.mode == "infer":
        infer(args.folder, args.group, args.adapter, args.out, args.training)
    else:
        comparison(args.folder, args.generation, args.training, args.out)

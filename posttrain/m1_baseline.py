"""Prepare and run the official 7B CUDA/BF16 baseline on the frozen dev sets."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from itertools import batched
import json
from pathlib import Path
from time import perf_counter

from data.convert_datasets import ROOT, sha256_file
from posttrain.protocol import DECODE, EXECUTION, make_prompt
from runtime.schema_retrieval import SchemaIndex


MODEL_REPO = "Qwen/Qwen2.5-Coder-7B-Instruct"
REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
MODEL_PATH = ROOT / "models/Qwen2.5-Coder-7B-Instruct"
WEIGHTS = {
    "model-00001-of-00004.safetensors": "0b6f069918b07c064cbba8ae4f00f529aa9bbf84b7cdfcb7fc2694a40f6aa8ef",
    "model-00002-of-00004.safetensors": "c3d46733e7aa054ea7b063fbccd0a5a08446e7bd1814bef26936c5aa1331da62",
    "model-00003-of-00004.safetensors": "9fe45dacee087385b3d2d6dd27a7413a8a56d95f145772facc148fa86fc73446",
    "model-00004-of-00004.safetensors": "5aa6e5cbe642377fd441fb4e60e83cca96b2bcd9820e245b9ea06d94653f17f2",
}
GOLD_FREEZE = ROOT / "evaluation/baselines/r2-1/freeze.json"
PROTOCOL_LOCK = Path(__file__).with_name("protocol.lock.json")
SPLITS = ("spider", "bird")
REF_KEYS = ("sample_id", "database", "source", "reference_sql", "reference_result", "difficulty")
MODEL_FILES = (
    "config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "generation_config.json",
)
BATCH_SIZE = 8
E0_WORKER_SHA256 = "dc366207ba69e627170c3f5a74732c9af434a16519c25f93dc197acb5a5eff01"


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def save_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def save_rows(path, rows):
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    return sha256_file(path)


def digest_tokens(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def model_metadata():
    # Hugging Face local_dir download records the pinned commit for every file.
    for name in MODEL_FILES:
        metadata = MODEL_PATH / ".cache/huggingface/download" / f"{name}.metadata"
        if metadata.read_text().splitlines()[0] != REVISION:
            raise ValueError(f"Model revision mismatch: {name}")
    config = read_json(MODEL_PATH / "config.json")
    if config.get("quantization_config") or config["torch_dtype"] != "bfloat16":
        raise ValueError("Expected the unquantized BF16 checkpoint")
    return {
        "repository": MODEL_REPO, "revision": REVISION, "dtype": "bfloat16",
        "files_sha256": {name: sha256_file(MODEL_PATH / name) for name in MODEL_FILES} | WEIGHTS,
    }


def frozen_data():
    from posttrain.base_inputs import inputs
    from posttrain.r2_gold import BIRD, bird_split, serialize

    freeze = read_json(GOLD_FREEZE)
    if sha256_file(PROTOCOL_LOCK) != freeze["protocol_sha256"] or sha256_file(BIRD) != freeze["r1_3_sha256"]:
        raise ValueError("Development protocol or BIRD membership changed")
    spider, prompts, _ = inputs()
    bird = bird_split(read_json(BIRD), "dev")
    members = {"spider": spider, "bird": [entry["sample"] | {"difficulty": entry["difficulty"]} for entry in bird]}
    old_prompts = {"spider": prompts, "bird": [
        {"sample_id": entry["sample"]["sample_id"], "prompt_sha256": entry["prompt_sha256"],
         "input_ids": entry["input_ids"][:entry["prompt_tokens"]]} for entry in bird
    ]}
    for split, rows in members.items():
        expected = freeze["development"][split]
        references = [{key: row[key] for key in REF_KEYS if key in row} for row in rows]
        if (sha256(serialize(references).encode()).hexdigest() != expected["references_sha256"]
                or sha256(serialize(old_prompts[split]).encode()).hexdigest() != expected["prompts_sha256"]):
            raise ValueError(f"{split} differs from R2-1 development inputs")
        if len(rows) != expected["questions"]:
            raise ValueError(f"{split} member count changed")
    return members, old_prompts


def check_databases(rows):
    databases = {row["database"]["path"]: row["database"]["sha256"] for row in rows}
    for path, digest in databases.items():
        if sha256_file(ROOT / path) != digest:
            raise ValueError(f"Database changed: {path}")
    return len(databases)


def replay_references(rows):
    from evaluation.result_comparison import compare_results
    from runtime.sql_execution import SQLExecutionTimeout, execute_sql

    replayed, retried, issues = 0, [], []
    for row in rows:
        reference = row["reference_result"]
        if reference["status"] != "ok":
            raise ValueError(f"Unavailable stored reference: {row['sample_id']}")
        try:
            result = execute_sql(ROOT / row["database"]["path"], row["reference_sql"], **EXECUTION)
        except SQLExecutionTimeout:
            retried.append(row["sample_id"])
            try:
                result = execute_sql(ROOT / row["database"]["path"], row["reference_sql"], **EXECUTION)
            except SQLExecutionTimeout:
                issues.append(row["sample_id"])
                continue
        if compare_results("spider", result, reference, reference_sql=row["reference_sql"]) is not True:
            raise ValueError(f"Reference result changed: {row['sample_id']}")
        if row["source"]["dataset"] == "bird" and compare_results(
                "bird", result, reference, reference_sql=row["reference_sql"]) is not True:
            raise ValueError(f"BIRD reference result changed: {row['sample_id']}")
        replayed += 1
    return {"matched": replayed, "timeout_retried": retried, "persistent_timeout": issues}


def smoke_ids(prompts):
    # Cover long inputs and a range of positions in the length distribution.
    ordered = sorted(prompts, key=lambda row: (len(row["input_ids"]), row["sample_id"]))
    count = len(ordered)
    positions = [0, count // 4, count // 2, 3 * count // 4] + list(range(count - 4, count))
    return [ordered[index]["sample_id"] for index in positions]


def prepare(out):
    from transformers import AutoTokenizer

    model = model_metadata()
    members, original_prompts = frozen_data()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    if tokenizer.pad_token_id != DECODE["pad_token_id"] or tokenizer.eos_token_id not in DECODE["eos_token_id"]:
        raise ValueError("7B tokenizer special tokens do not match the decode protocol")
    out.mkdir(parents=True, exist_ok=False)
    freeze = {"model": model, "protocol_sha256": sha256_file(PROTOCOL_LOCK),
              "gold_freeze_sha256": sha256_file(GOLD_FREEZE), "decode": DECODE,
              "execution": EXECUTION, "batch_size": BATCH_SIZE, "splits": {}}
    for split, rows in members.items():
        indexes, prompts, modes = {}, [], Counter()
        for row in rows:
            db_id = row["database"]["db_id"]
            if db_id not in indexes:
                indexes[db_id] = SchemaIndex(row["schema"])
            prompt = make_prompt(row["question"], indexes[db_id], tokenizer)
            prompts.append({"sample_id": row["sample_id"], "prompt_sha256": prompt.sha256,
                            "input_ids": prompt.input_ids})
            modes[prompt.schema_mode] += 1
        count = check_databases(rows)
        started = perf_counter()
        replay = replay_references(rows)
        references = [{key: row[key] for key in REF_KEYS if key in row} for row in rows]
        spec = {
            "questions": len(rows), "databases": count, "schema_modes": dict(modes),
            "changed_prompt_ids": sum(a != b for a, b in zip(prompts, original_prompts[split], strict=True)),
            "input_tokens": sum(len(row["input_ids"]) for row in prompts),
            "longest_prompt": max(len(row["input_ids"]) for row in prompts),
            "prompts_sha256": save_rows(out / f"{split}_prompts.jsonl", prompts),
            "references_sha256": save_rows(out / f"{split}_references.jsonl", references),
            "reference_replay": replay, "reference_replay_seconds": perf_counter() - started,
            "smoke_ids": smoke_ids(prompts),
        }
        freeze["splits"][split] = spec
        print(split, spec, flush=True)
    save_json(out / "freeze.json", freeze)


def checked_inputs(folder, split, smoke):
    spec = read_json(folder / "freeze.json")["splits"][split]
    path = folder / f"{split}_prompts.jsonl"
    if sha256_file(path) != spec["prompts_sha256"]:
        raise ValueError(f"{split} prompt file changed")
    rows = read_rows(path)
    if len(rows) != spec["questions"] or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError(f"{split} prompt count or IDs changed")
    if any(digest_tokens(row["input_ids"]) != row["prompt_sha256"] for row in rows):
        raise ValueError(f"{split} prompt digest changed")
    if smoke:
        selected = set(spec["smoke_ids"])
        rows = [row for row in rows if row["sample_id"] in selected]
        if len(rows) != len(selected):
            raise ValueError("Missing smoke inputs")
    return rows


def infer(folder, out, smoke, model_path, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM
    from posttrain.protocol import generation_config
    from posttrain.sft_generate import prepare as pad_batch, trim

    freeze = read_json(folder / "freeze.json")
    if (freeze["decode"] != DECODE or freeze["batch_size"] != BATCH_SIZE
            or freeze["protocol_sha256"] != sha256_file(PROTOCOL_LOCK)):
        raise ValueError("Decode protocol changed")
    identity = freeze["model"]
    if (identity["repository"], identity["revision"], identity["dtype"]) != (MODEL_REPO, REVISION, "bfloat16"):
        raise ValueError("Unexpected frozen model identity")
    if {p.name for p in model_path.glob("*.safetensors")} != set(WEIGHTS):
        raise ValueError("Unexpected weight shards")
    if any(identity["files_sha256"].get(name) != digest for name, digest in WEIGHTS.items()):
        raise ValueError("Frozen weight hashes do not match the pinned LFS objects")
    for name, digest in identity["files_sha256"].items():
        if sha256_file(model_path / name) != digest:
            raise ValueError(f"Checkpoint checksum mismatch: {name}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU supporting BF16 is required")

    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), local_files_only=True, device_map={"": 0}, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval()
    adapter_metadata = {}
    if adapter is not None:
        from peft import PeftModel

        adapter_metadata = {
            "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
            "adapter_config_sha256": sha256_file(adapter / "adapter_config.json"),
            "peft": version("peft"),
            "adapter_application": "safe_merge_bf16",
        }
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
        model = model.merge_and_unload(safe_merge=True).eval()
    if any(parameter.dtype != torch.bfloat16 or not parameter.is_cuda for parameter in model.parameters()):
        raise ValueError("Expected all parameters on CUDA in BF16")
    torch.cuda.synchronize()
    config = generation_config()
    run = {
        "freeze_sha256": sha256_file(folder / "freeze.json"), "smoke": smoke,
        "backend": "cuda", "dtype": "bfloat16", "device": torch.cuda.get_device_name(),
        "memory_bytes": torch.cuda.get_device_properties(0).total_memory, "cuda": torch.version.cuda,
        "packages": {name: version(name) for name in ("torch", "transformers", "accelerate")},
        "load_seconds": perf_counter() - start, "worker_sha256": sha256_file(Path(__file__)),
        "splits": {},
    } | adapter_metadata
    print("Loaded 7B model", run["load_seconds"], flush=True)
    for split in SPLITS:
        rows = checked_inputs(folder, split, smoke)
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        total = 0
        done = 0
        target = out / f"{split}_tokens.jsonl"
        ordered = sorted(rows, key=lambda row: len(row["input_ids"]), reverse=True)
        with target.open("x") as stream, torch.inference_mode():
            for batch in batched(ordered, BATCH_SIZE):
                ids, mask = pad_batch(batch, config.pad_token_id)
                answer = model.generate(input_ids=ids.cuda(), attention_mask=mask.cuda(),
                                        generation_config=config, use_cache=True)
                for row, output in zip(batch, answer[:, ids.shape[1]:].tolist(), strict=True):
                    tokens, reason = trim(output)
                    total += len(tokens)
                    stream.write(json.dumps({"sample_id": row["sample_id"], "tokens": tokens,
                                             "finish_reason": reason}) + "\n")
                stream.flush()
                done += len(batch)
                print(split, done, "/", len(rows), flush=True)
        torch.cuda.synchronize()
        run["splits"][split] = {
            "questions": len(rows), "input_tokens": sum(len(row["input_ids"]) for row in rows),
            "generated_tokens": total, "seconds": perf_counter() - start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "tokens_sha256": sha256_file(target),
        }
    save_json(out / "run.json", run)


def score(folder, generation, out):
    from transformers import AutoTokenizer
    from posttrain.base_report import evaluate, read_generations, summary
    from posttrain.r2_gold import bird_score

    freeze = read_json(folder / "freeze.json")
    run = read_json(generation / "run.json")
    if (run["freeze_sha256"] != sha256_file(folder / "freeze.json") or model_metadata() != freeze["model"]
            or run["backend"] != "cuda" or run["dtype"] != "bfloat16"
            or run["worker_sha256"] not in {E0_WORKER_SHA256, sha256_file(Path(__file__))}
            or freeze["protocol_sha256"] != sha256_file(PROTOCOL_LOCK)):
        raise ValueError("Generation belongs to a different freeze")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    out.mkdir(parents=True, exist_ok=False)
    reports = {}
    for split in SPLITS:
        spec = freeze["splits"][split]
        reference_path = folder / f"{split}_references.jsonl"
        if sha256_file(reference_path) != spec["references_sha256"]:
            raise ValueError(f"{split} reference file changed")
        refs = {row["sample_id"]: row for row in read_rows(reference_path)}
        prompts = checked_inputs(folder, split, run["smoke"])
        rows = [refs[prompt["sample_id"]] for prompt in prompts]
        check_databases(rows)
        path = generation / f"{split}_tokens.jsonl"
        if sha256_file(path) != run["splits"][split]["tokens_sha256"]:
            raise ValueError(f"{split} generation changed")
        outputs = read_generations(path, {row["sample_id"] for row in rows})
        if (run["splits"][split]["questions"] != len(rows)
                or run["splits"][split]["generated_tokens"] != sum(len(row["tokens"]) for row in outputs.values())
                or run["splits"][split]["input_tokens"] != sum(len(row["input_ids"]) for row in prompts)):
            raise ValueError(f"{split} generation counts differ")
        started = perf_counter()
        records = (bird_score if split == "bird" else evaluate)(rows, prompts, outputs, tokenizer)
        data = summary(records)
        if split == "bird":
            data["bird_correct"] = sum(row["bird_reward"] for row in records)
        data["score_seconds"] = perf_counter() - started
        data["predictions_sha256"] = save_rows(out / f"{split}_predictions.jsonl", records)
        data["generation"] = run["splits"][split]
        if run["smoke"]:
            data["projected_full_generation_seconds"] = (
                run["splits"][split]["seconds"] * spec["questions"] / len(rows))
        reports[split] = data
        print(split, data, flush=True)
    save_json(out / "report.json", {"smoke": run["smoke"], "splits": reports})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("out", type=Path)
    generation = commands.add_parser("infer")
    generation.add_argument("folder", type=Path)
    generation.add_argument("out", type=Path)
    generation.add_argument("--model-path", type=Path, default=MODEL_PATH)
    generation.add_argument("--adapter", type=Path)
    generation.add_argument("--smoke", action="store_true")
    scoring = commands.add_parser("score")
    scoring.add_argument("folder", type=Path)
    scoring.add_argument("generation", type=Path)
    scoring.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.out)
    elif args.command == "infer":
        infer(args.folder, args.out, args.smoke, args.model_path, args.adapter)
    else:
        score(args.folder, args.generation, args.out)

"""Generate dev completions with the original BF16 weights on Apple Silicon."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from data.convert_datasets import ROOT, sha256_file

RUN = ROOT / "evaluation/results/pt1-3"
LOCK = Path(__file__).with_name("protocol.lock.json")
WEIGHTS = {
    "config.json": "8f85440a3222d18772e964b1ef0b4b1574a1c5e6260c99aa23fcddd05c28b8ae",
    "model-00001-of-00002.safetensors": "5b684409377e037e5ed75d680a070126e841dab17e8cb9a818868deadf01ab39",
    "model-00002-of-00002.safetensors": "8bc5227aae6174eaf0b589fd4fbeb0de046a1fc951a67f2d2538acad811e1068",
}


def read_inputs(path, expected):
    digest = sha256()
    prompts = {}
    with path.open() as stream:
        for line in stream:
            item = json.loads(line)
            key, ids = item["sample_id"], item["input_ids"]
            fingerprint = sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
            if key in prompts or item["prompt_sha256"] != fingerprint:
                raise ValueError(f"Invalid prompt: {key}")
            digest.update(f"{key} {fingerprint}\n".encode())
            prompts[key] = ids
    if digest.hexdigest() != expected:
        raise ValueError("Ordered prompt digest does not match frozen dev inputs")
    return prompts


def run(smoke):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.utils import load_model

    class GreedyBatch(BatchGenerator):
        def _step(self, input_tokens, prompt_cache):
            # Argmax on the original logits. No sampler, penalties or log-probability rounding.
            logits = self.model(input_tokens, cache=prompt_cache)[:, -1, :]
            return mx.argmax(logits, axis=-1), logits

    started = perf_counter()
    protocol = json.loads(LOCK.read_text())
    settings = protocol["settings"]
    cfg = settings["decode"]
    if cfg["do_sample"] or cfg["num_beams"] != 1 or cfg["num_return_sequences"] != 1 or cfg["repetition_penalty"] != 1:
        raise ValueError("This worker only supports greedy decoding")
    path = RUN / "inputs.jsonl"
    prompts = read_inputs(path, protocol["prompts"]["dev"]["ordered_sha256"])
    if smoke:
        prompts = dict(sorted(prompts.items(), key=lambda pair: -len(pair[1]))[:16])
    target = RUN / ("smoke" if smoke else "base")
    target.mkdir(exist_ok=False)
    model_path = ROOT / "models" / settings["model"]
    if {p.name for p in model_path.glob("model*.safetensors")} != {k for k in WEIGHTS if k.endswith(".safetensors")}:
        raise ValueError("Unexpected weight shards")
    for filename, digest in WEIGHTS.items():
        if sha256_file(model_path / filename) != digest:
            raise ValueError(f"Checkpoint mismatch: {filename}")
    mx.set_cache_limit(512 * 1024 ** 2)
    before_load = perf_counter()
    model, _ = load_model(model_path)
    if settings["inference_dtype"] != "bfloat16" or any(x.dtype != mx.bfloat16 for _, x in tree_flatten(model.parameters())):
        raise ValueError("Expected only BF16 parameters")
    load_seconds = perf_counter() - before_load
    batch = {"completion_batch_size": 48, "prefill_batch_size": 8, "prefill_step_size": 1024}
    generator = GreedyBatch(model, max_tokens=cfg["max_new_tokens"], stop_tokens=set(cfg["eos_token_id"]), **batch)
    uids = generator.insert(list(prompts.values()))
    keys = dict(zip(uids, prompts, strict=True))
    pending = {uid: [] for uid in uids}
    output = target / "tokens.jsonl"
    print(f"Loaded original BF16 weights in {load_seconds:.2f}s. Generating {len(keys)} answers.", flush=True)
    start = perf_counter()
    with output.open("x") as stream:
        while responses := generator.next():
            for resp in responses:
                pending[resp.uid].append(resp.token)
                if resp.finish_reason:
                    tokens = pending.pop(resp.uid)
                    record = {"sample_id": keys[resp.uid], "tokens": tokens, "finish_reason": resp.finish_reason}
                    stream.write(json.dumps(record) + "\n")
                    done = len(keys) - len(pending)
                    if done % 64 == 0 or not pending:
                        stream.flush()
                        print(f"{done}/{len(keys)} in {perf_counter()-start:.1f}s, peak {mx.get_peak_memory()/2**30:.2f} GiB", flush=True)
    mx.synchronize()
    elapsed = perf_counter() - start
    if pending:
        raise ValueError("Generation ended with incomplete samples")
    device = mx.device_info()
    meta = {
        "model": settings["model"], "revision": "488639f1ff808d1d3d0ba301aef8c11461451ec5",
        "weights_sha256": WEIGHTS, "dtype": settings["inference_dtype"], "batch": batch,
        "protocol_sha256": sha256_file(LOCK), "inputs_sha256": sha256_file(path),
        "tokens_sha256": sha256_file(output), "worker_sha256": sha256_file(Path(__file__)),
        "device": device["device_name"], "memory_bytes": device["memory_size"],
        "packages": {k: version(k) for k in ("mlx", "mlx-lm", "transformers")},
        "smoke": smoke, "count": len(keys), "input_tokens": sum(map(len, prompts.values())),
        "load_seconds": load_seconds, "generation_seconds": elapsed,
        "worker_seconds": perf_counter() - started, "peak_mlx_bytes": mx.get_peak_memory(),
    }
    (target / "run.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run only the 16 longest dev inputs")
    run(parser.parse_args().smoke)

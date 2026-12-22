"""Check NF4/LoRA inference compatibility before enabling vLLM rollouts."""

import argparse
import gc
from pathlib import Path
from statistics import fmean
from time import perf_counter

import torch

from posttrain.m1_baseline import MODEL_PATH, read_rows, save_json
from posttrain.m2_sft import load_nf4
from posttrain.m3_grpo import CANDIDATES, TEMPERATURE, sample
from posttrain.protocol import DECODE
from posttrain.sft_data import IGNORE
from posttrain.train_sft import greedy


def probe(data, plan, e1, updated, out, engine_only=False):
    from peft import PeftModel
    from transformers import set_seed
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    identifiers = [row["sample_id"] for row in read_rows(plan / "members.jsonl")]
    lookup = {row["sample_id"]: row for row in read_rows(data / "grpo.jsonl")}
    rows = [lookup[key] for key in identifiers[:4]]
    checks = rows + [max((lookup[key] for key in identifiers), key=lambda row: row["prompt_tokens"])]
    prompts = [{"prompt_token_ids": row["input_ids"]} for row in rows]
    set_seed(43)
    tf_tokens = {}
    if not engine_only:
        base = load_nf4()
        model = PeftModel.from_pretrained(base, str(e1), adapter_name="e1").eval()
        model.load_adapter(str(updated), adapter_name="updated")
        for name in ("e1", "updated"):
            model.set_adapter(name)
            tf_tokens[name] = [greedy(model, row | {"labels": [IGNORE] * len(row["input_ids"])})
                               for row in checks]
        model.set_adapter("e1")
        torch.cuda.synchronize()
        start = perf_counter()
        completions = [tokens for row in rows for tokens in sample(model, row, TEMPERATURE)]
        hf_seconds = perf_counter() - start
        hf_count = sum(map(len, completions))
    gc.collect()
    torch.cuda.empty_cache()

    start = perf_counter()
    engine = LLM(model=str(MODEL_PATH), quantization="bitsandbytes", load_format="bitsandbytes",
                 dtype="bfloat16", enable_lora=True, max_lora_rank=8, max_loras=1,
                 gpu_memory_utilization=0.37, max_model_len=4096, max_num_seqs=16,
                 enforce_eager=True, enable_prefix_caching=False, disable_log_stats=True)
    load_seconds = perf_counter() - start
    names = {"e1": LoRARequest("e1", 1, str(e1)), "updated": LoRARequest("updated", 2, str(updated))}
    greed = SamplingParams(temperature=0, max_tokens=DECODE["max_new_tokens"],
                           stop_token_ids=DECODE["eos_token_id"], detokenize=False)
    check_prompts = [{"prompt_token_ids": row["input_ids"]} for row in checks]
    fast_tokens = {}
    for name, adapter in names.items():
        outputs = engine.generate(check_prompts, greed, lora_request=adapter, use_tqdm=False)
        fast_tokens[name] = [list(item.outputs[0].token_ids) for item in outputs]
    settings = SamplingParams(n=CANDIDATES, temperature=TEMPERATURE, top_p=1, top_k=-1, seed=43, logprobs=1,
                              max_tokens=DECODE["max_new_tokens"], stop_token_ids=DECODE["eos_token_id"],
                              detokenize=False)
    start = perf_counter()
    outputs = engine.generate(prompts, settings, lora_request=names["e1"], use_tqdm=False)
    fast_seconds = perf_counter() - start
    fast_count = sum(len(item.token_ids) for group in outputs for item in group.outputs)
    traces = [[{"tokens": list(item.token_ids),
                "logprobs": [options[token].logprob
                             for token, options in zip(item.token_ids, item.logprobs, strict=True)]}
               for item in group.outputs] for group in outputs]
    updated_outputs = engine.generate(prompts, settings, lora_request=names["updated"], use_tqdm=False)
    refreshed_outputs = engine.generate(prompts, settings, lora_request=names["e1"], use_tqdm=False)

    def fingerprints(samples):
        return [[(list(item.token_ids), [options[token].logprob
                 for token, options in zip(item.token_ids, item.logprobs, strict=True)])
                 for item in group.outputs] for group in samples]

    result = {
        "vllm_seconds": fast_seconds, "vllm_load_seconds": load_seconds, "vllm_tokens": fast_count,
        "greedy_prompts": len(checks), "vllm_adapter_changes_greedy_probe": fast_tokens["e1"] != fast_tokens["updated"],
        "vllm_greedy_tokens": fast_tokens,
        "vllm_adapter_changes_sampled_distribution": fingerprints(outputs) != fingerprints(updated_outputs),
        "vllm_switch_back_reproduces_distribution": fingerprints(outputs) == fingerprints(refreshed_outputs),
        "sampled_traces": traces,
    }
    if engine_only:
        save_json(out, result)
        return
    differences = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for row, group in zip(rows, outputs, strict=True):
            for item in group.outputs:
                ids = torch.tensor([row["input_ids"] + list(item.token_ids)], dtype=torch.long, device="cuda")
                width = len(item.token_ids)
                logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                               logits_to_keep=width + 1, use_cache=False).logits[0, :-1].float()
                selected = logits.gather(1, ids[0, -width:, None]).squeeze(1) - logits.logsumexp(dim=1)
                differences.extend(abs(hf - alternatives[token].logprob)
                                   for hf, token, alternatives in zip(selected.tolist(), item.token_ids,
                                                                      item.logprobs, strict=True))
    save_json(out, result | {
        "transformers_seconds": hf_seconds, "transformers_tokens": hf_count,
        "greedy_matches": {name: sum(a == b for a, b in zip(tf_tokens[name], fast_tokens[name], strict=True))
                           for name in names},
        "transformers_adapter_changes_greedy_probe": tf_tokens["e1"] != tf_tokens["updated"],
        "policy_logprob_mean_absolute_difference": fmean(differences),
        "policy_logprob_max_absolute_difference": max(differences),
    })


def check_policy(data, plan, e1, probe_path, out):
    from peft import PeftModel

    lookup = {row["sample_id"]: row for row in read_rows(data / "grpo.jsonl")}
    rows = [lookup[item["sample_id"]] for item in read_rows(plan / "members.jsonl")[:4]]
    from posttrain.m1_baseline import read_json
    evidence = read_json(probe_path)
    model = PeftModel.from_pretrained(load_nf4(), str(e1)).eval()
    differences = []
    signed = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for row, traces in zip(rows, evidence["sampled_traces"], strict=True):
            for trace in traces:
                tokens = trace["tokens"]
                ids = torch.tensor([row["input_ids"] + tokens], dtype=torch.long, device="cuda")
                logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                               logits_to_keep=len(tokens) + 1, use_cache=False).logits[0, :-1].float()
                logprobs = logits.gather(1, ids[0, -len(tokens):, None]).squeeze(1) - logits.logsumexp(dim=1)
                for expected, actual in zip(logprobs.tolist(), trace["logprobs"], strict=True):
                    signed.append(expected - actual)
                    differences.append(abs(expected - actual))
    ordered = sorted(differences)
    save_json(out, {"tokens": len(differences), "mean_absolute_difference": fmean(differences),
                    "p95_absolute_difference": ordered[int(.95 * (len(ordered) - 1))],
                    "max_absolute_difference": max(differences), "mean_signed_difference": fmean(signed)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "plan", "e1", "updated", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--engine-only", action="store_true")
    parser.add_argument("--check-policy", type=Path)
    args = parser.parse_args()
    if args.check_policy:
        check_policy(args.data, args.plan, args.e1, args.check_policy, args.out)
    else:
        probe(args.data, args.plan, args.e1, args.updated, args.out, args.engine_only)

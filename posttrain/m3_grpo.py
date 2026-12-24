"""Run single-GPU GRPO on fixed groups from the reserved 7B training pool."""

import argparse
from collections import Counter, defaultdict
import gc
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from inspect import signature
from itertools import batched
import json
import math
from pathlib import Path
from random import Random
from time import perf_counter

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope
import torch

from data.convert_datasets import ROOT, sha256_file
from data.synsql_subset import needs_runtime_state
from evaluation.result_comparison import compare_results
from posttrain.m1_baseline import MODEL_PATH, digest_tokens, read_json, read_rows, save_json, save_rows
from posttrain.m2_data import DESTINATION, FREEZE, LEVELS
from posttrain.m2_e1 import write_adapter
from posttrain.m2_sft import load_nf4, parameter_changes
from posttrain.protocol import DECODE, EXECUTION, MAX_INPUT, decode_completion, generation_config
from posttrain.r1_bird import replay
from posttrain.r1_bird_score import advantage
from posttrain.r2_reward_audit import replay as replay_fixtures, score_case, summarize
from posttrain.sft_data import Excluded, IGNORE
from posttrain.sft_generate import trim
from posttrain.train_sft import greedy


POOL_LOCK = ROOT / "evaluation/baselines/m2-1/manifest.json"
E1_LOCK = ROOT / "evaluation/baselines/m2-3/train/report.json"
QUOTAS = {"spider": (8, 12, 8), "bird": (6, 12, 6), "synsql": (3, 4, 5)}
CANDIDATES = 4
QUESTIONS_PER_UPDATE = 4
COMPLETION_MICROBATCH = 2
TEMPERATURE = 1.0
LR = 5e-6
MIN_UPDATES = 10
ABLATIONS = {
    "standard": (False, False),
    "tiered": (True, False),
    "adaptive": (False, True),
    "combined": (True, True),
}


def select_questions(folder, seed, *, quotas=QUOTAS, excluded=(), members=None):
    if sha256_file(folder / "manifest.json") != sha256_file(POOL_LOCK):
        raise ValueError("Unexpected M2-1 manifest")
    spec = read_json(POOL_LOCK)["outputs"]["grpo"]
    path = folder / "grpo.jsonl"
    if sha256_file(path) != spec["sha256"]:
        raise ValueError("Unexpected GRPO pool")
    rows = read_rows(path)
    if len(rows) != spec["rows"] or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Invalid GRPO membership")
    if members is None:
        strata = defaultdict(list)
        for row in rows:
            if row["sample_id"] not in excluded:
                strata[row["source"]["dataset"], row["difficulty"]].append(row)
        rng = Random(seed)
        chosen = [row for source, counts in quotas.items() for level, count in zip(LEVELS, counts, strict=True)
                  for row in rng.sample(sorted(strata[source, level], key=lambda r: r["sample_id"]), count)]
        rng.shuffle(chosen)
    else:
        by_id = {row["sample_id"]: row for row in rows}
        chosen = [by_id[member["sample_id"]] for member in members]
        ids = {row["sample_id"] for row in chosen}
        if len(ids) != len(chosen) or ids.intersection(excluded) or membership(chosen) != members:
            raise ValueError("Frozen E2 membership contains an invalid sample")
    paths = {}
    for row in chosen:
        db = row["database"]
        if (row["source"]["split"] != "train" or not 0 < len(row["input_ids"]) <= MAX_INPUT
                or digest_tokens(row["input_ids"]) != row["prompt_sha256"]
                or paths.setdefault(db["path"], db["sha256"]) != db["sha256"]):
            raise ValueError(f"Invalid training prompt or snapshot: {row['sample_id']}")
    for path, digest in paths.items():
        if sha256_file(ROOT / path) != digest:
            raise ValueError(f"Training snapshot changed: {path}")
    return chosen


def membership(rows):
    return [{"sample_id": row["sample_id"], "source": row["source"]["dataset"], "difficulty": row["difficulty"],
             "db_id": row["database"]["db_id"], "prompt_sha256": row["prompt_sha256"]} for row in rows]


def reference_check(row):
    sql = row["reference_sql"]
    snapshot = ROOT / row["database"]["path"]
    frozen = row["reference_result"]
    try:
        result = replay(snapshot, sql, "reference")
    except Excluded as exc:
        return None, str(exc)
    if compare_results("spider", result, frozen, reference_sql=sql) is not True:
        return None, "reference_mismatch"
    return result, None


def physical_tables(tree):
    return {source.name.casefold() for scope in traverse_scope(tree) for source in scope.sources.values()
            if isinstance(source, exp.Table)}


def positive_risk(sql, reference_sql, *, result_rows=None):
    candidate = sqlglot.parse_one(sql, read="sqlite")
    reference = sqlglot.parse_one(reference_sql, read="sqlite")
    actual, expected = physical_tables(candidate), physical_tables(reference)
    if needs_runtime_state(candidate):
        return "runtime_dependent_positive"
    if expected and not actual:
        return "reference_uses_data_candidate_has_no_table"
    if expected and actual and expected.isdisjoint(actual):
        return "disjoint_reference_tables"
    if result_rows == 0 and expected.difference(actual):
        return "empty_match_missing_reference_table"
    if result_rows == 0:
        return "empty_result_match_unverified"
    return None


def score_completion(row, reference, tokens, tokenizer):
    sql, finish = decode_completion(tokens, tokenizer)
    scored = score_case(ROOT / row["database"]["path"], sql, finish, row["reference_sql"], reference)
    result = scored.pop("result")
    if result is not None:
        scored["result_rows"] = result["row_count"]
        scored["result_columns"] = result["column_count"]
        scored["result_sha256"] = sha256(json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    risk = positive_risk(sql, row["reference_sql"], result_rows=scored["result_rows"]) if scored["reward"] else None
    return scored | {"sql": sql, "finish_reason": finish, "tokens": tokens, "risk": risk}


def group_advantages(candidates, reference_issue=None):
    rewards = [row["reward"] for row in candidates]
    if len(rewards) != CANDIDATES or any(reward not in (0, 1) for reward in rewards):
        raise ValueError("GRPO requires four binary rewards per sampled question")
    if reference_issue:
        reason = "reference_unavailable"
    elif any(row["risk"] for row in candidates):
        reason = "disputed_candidate"
    elif len(set(rewards)) == 1:
        reason = "all_correct" if rewards[0] else "all_wrong"
    else:
        return None, advantage(rewards)
    return reason, [0.0] * CANDIDATES


@torch.no_grad()
def sample(model, row, temperature):
    config = generation_config()
    config.do_sample = True
    config.num_return_sequences = CANDIDATES
    config.temperature = temperature
    config.top_p = 1.0
    config.top_k = 0
    ids = torch.tensor([row["input_ids"]], dtype=torch.long, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                generation_config=config, use_cache=True)
    return [trim(tokens)[0] for tokens in result[:, ids.size(1):].tolist()]


def loss_input(prompt, candidates, advantages):
    size = len(candidates)
    ids = torch.tensor([prompt], dtype=torch.long, device="cuda").expand(size, -1)
    lengths = torch.tensor([len(candidate["tokens"]) for candidate in candidates], device="cuda")
    width = max(len(candidate["tokens"]) for candidate in candidates)
    completion = torch.tensor([candidate["tokens"] + [DECODE["pad_token_id"]] * (width - len(candidate["tokens"]))
                               for candidate in candidates], dtype=torch.long, device="cuda")
    inputs = {"prompt_ids": ids, "prompt_mask": torch.ones_like(ids), "completion_ids": completion,
            "completion_mask": (torch.arange(width, device="cuda") < lengths[:, None]).long(),
            "advantages": torch.tensor(advantages, dtype=torch.float32, device="cuda")}
    if "sampling_logprobs" in candidates[0]:
        inputs["old_per_token_logps"] = torch.tensor([
            candidate["sampling_logprobs"] + [0.0] * (width - len(candidate["tokens"]))
            for candidate in candidates
        ], dtype=torch.float32, device="cuda")
    return inputs


def optimizer_step(trainer, model, params, optimizer, groups):
    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad(set_to_none=True)
    started = perf_counter()
    losses = []
    for row, group in groups:
        pairs = zip(group["candidates"], group["advantages"], strict=True)
        for chunk in batched(pairs, COMPLETION_MICROBATCH):
            candidates, advantages = zip(*chunk)
            inputs = loss_input(row["input_ids"], candidates, advantages)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = trainer.compute_loss(model, inputs) * (len(chunk) / (CANDIDATES * len(groups)))
            if not math.isfinite(loss.item()):
                raise ValueError("Nonfinite GRPO loss")
            loss.backward()
            losses.append(loss.detach().item())
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("Nonfinite or zero GRPO gradient")
    optimizer.step()
    torch.cuda.synchronize()
    return {"loss": sum(losses), "grad_norm": norm, "update_seconds": perf_counter() - started,
            "update_peak_allocated": torch.cuda.max_memory_allocated(),
            "update_peak_reserved": torch.cuda.max_memory_reserved()}


def append(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def update_if_active(active, update):
    return update(active) if active else {}


def fixed_checkpoint_prefix(rows, records, steps, previous_batches):
    expected = min(len(rows), previous_batches * QUESTIONS_PER_UPDATE)
    if (len(steps) != previous_batches or len(records) != expected
            or [group["sample_id"] for group in records] != [row["sample_id"] for row in rows[:expected]]
            or any(step["batch"] != index or sum(step["groups"].values()) !=
                   min(QUESTIONS_PER_UPDATE, len(rows) - (index - 1) * QUESTIONS_PER_UPDATE)
                   for index, step in enumerate(steps, 1))):
        raise ValueError("Fixed-batch checkpoint journal differs from frozen prefix")
    return expected


def fit(args, rows, config, tracker, tokenizer):
    from datasets import Dataset
    from peft import PeftModel
    from trl import GRPOConfig, GRPOTrainer

    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import load_file
    from posttrain.m3_e2 import load_checkpoint, restore_journal, save_checkpoint

    plan = config.get("plan")
    adaptive = config.get("adaptive_sampling")
    ablation = config.get("ablation")
    tiered = ablation["tiered_rewards"] if ablation else bool(adaptive)
    formal_adaptive = adaptive and (config.get("experiment") == "E3" or ablation)
    if adaptive:
        from posttrain.m3_e3 import sampling_rounds
    if tiered:
        from posttrain.m3_e3 import tiered_advantages
    checkpoint = args.resume
    state = load_checkpoint(args.out, checkpoint) if checkpoint else None
    adapter_source = checkpoint if checkpoint else args.e1
    model = PeftModel.from_pretrained(load_nf4(), str(adapter_source / "adapter"), is_trainable=True)
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not params or any("lora_" not in name for name in params):
        raise ValueError("Unexpected trainable parameters")
    if checkpoint:
        original = load_file(args.e1 / "adapter/adapter_model.safetensors")
        initial = {name: original[name.replace(".default.weight", ".weight")] for name in params}
    else:
        initial = {name: p.detach().cpu().clone() for name, p in params.items()}
    optimizer = torch.optim.AdamW(list(params.values()), lr=LR, weight_decay=0.0, fused=True)
    trl_args = GRPOConfig(output_dir=str(args.out / "trl"), report_to=[], per_device_train_batch_size=CANDIDATES,
                          gradient_accumulation_steps=1, num_generations=CANDIDATES, num_iterations=1,
                          temperature=args.temperature, top_p=1.0, top_k=0, max_prompt_length=MAX_INPUT,
                          max_completion_length=DECODE["max_new_tokens"], loss_type="grpo",
                          beta=0.0, epsilon=0.2, importance_sampling_level="token", bf16=True,
                          disable_dropout=True, gradient_checkpointing=False, seed=args.seed)

    def require_scored_groups(*unused, **kwargs):
        raise RuntimeError("Use the fixed-group execution loop before calling TRL compute_loss")

    dataset = Dataset.from_dict({"prompt": [tokenizer.decode(row["input_ids"]) for row in rows]})
    trainer = GRPOTrainer(model=model, args=trl_args, reward_funcs=require_scored_groups,
                          train_dataset=dataset, processing_class=tokenizer)
    # load_nf4 enables non-reentrant checkpointing. TRL 0.20's PEFT branch
    # would re-enable it without forwarding gradient_checkpointing_kwargs.
    if not model.is_gradient_checkpointing:
        raise ValueError("Non-reentrant checkpointing must remain enabled on the QLoRA base")
    # PEFT wraps forward with **kwargs. The checked Qwen2 base supports this partial projection.
    trainer.model_kwarg_keys = set(signature(model.get_base_model().forward).parameters)
    if "logits_to_keep" not in trainer.model_kwarg_keys:
        raise ValueError("Expected Qwen2 completion-only vocabulary projection")
    rollouts = None
    if args.vllm:
        from posttrain.m3_vllm import Rollouts

        rollouts = Rollouts()

    updates, generated_tokens, generated = 0, 0, 0
    counts, statuses, repeats = Counter(), Counter(), Counter()
    batch_metrics = []
    previous_batches = 0
    if state is not None:
        previous_batches = state["batch"]
        records = restore_journal(args.out, "groups.jsonl", state["group_offset"])
        batch_metrics = restore_journal(args.out, "steps.jsonl", state["step_offset"])
        if adaptive:
            expected_records = sum(sum(step["groups"].values()) for step in batch_metrics)
            if len(batch_metrics) != previous_batches or len(records) != expected_records:
                raise ValueError("Checkpoint journal counts disagree")
            if [group["sample_id"] for group in records] != [row["sample_id"] for row in rows[:expected_records]]:
                raise ValueError("Adaptive checkpoint journal differs from frozen prefix")
        else:
            fixed_checkpoint_prefix(rows, records, batch_metrics, previous_batches)
        updates = batch_metrics[-1]["effective_updates"]
        generated_tokens = sum(entry["generated_tokens"] for entry in batch_metrics)
        for group in records:
            counts[group["skip"] or "active"] += 1
            for candidate in group["candidates"]:
                generated += 1
                statuses[candidate["status"]] += 1
                if candidate["reward"]:
                    repeats[(group["database"], candidate["sql"].strip())] += 1
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
    consumed = len(records) if state is not None else 0
    started = perf_counter() - (state["elapsed"] if state is not None else 0)
    apply_update = partial(optimizer_step, trainer, model, list(params.values()), optimizer)
    mode = "a" if checkpoint else "x"
    with (args.out / "groups.jsonl").open(mode) as groups_log, (args.out / "steps.jsonl").open(mode) as steps_log:
        remaining = iter(rows[consumed:])
        def within_adaptive_budget():
            return perf_counter() - started < adaptive["training_loop_limit_seconds"]

        for batch, questions in enumerate(batched(remaining, QUESTIONS_PER_UPDATE), previous_batches + 1):
            if plan and perf_counter() - started >= plan["training_loop_limit_seconds"]:
                raise RuntimeError("Frozen GRPO training-loop time budget reached; resume from the last committed checkpoint")
            if adaptive and not within_adaptive_budget():
                break
            model.eval()
            active = []
            group_metrics = Counter()
            generation_seconds = reward_seconds = 0.0
            generation_peak_allocated = generation_peak_reserved = 0
            batch_tokens = 0
            batch_rewards = []
            batch_positive_sql = []
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            rollout_sha256 = None
            round_metrics = []
            tiered_rewards = []
            rounds = ((0, questions),)
            if adaptive:
                rounds = sampling_rounds(questions, remaining, active, adaptive["target_groups"],
                                         adaptive["max_refill_rounds"], within_adaptive_budget)
            for round_index, questions in rounds:
                active_before, tokens_before = len(active), batch_tokens
                references = []
                for row in questions:
                    reward_start = perf_counter()
                    references.append(reference_check(row))
                    reward_seconds += perf_counter() - reward_start
                fast = iter(())
                if rollouts is not None:
                    gen_start = perf_counter()
                    sequences, rollout_sha256 = rollouts(model, [row for row, (_, issue) in zip(questions, references, strict=True)
                                                                  if issue is None],
                                                          args.seed, batch, updates, args.temperature)
                    generation_seconds += perf_counter() - gen_start
                    fast = iter(sequences)
                for row, (reference, issue) in zip(questions, references, strict=True):
                    group = {"batch": batch, "sample_id": row["sample_id"], "reference_issue": issue,
                             "reference_sql": row["reference_sql"], "question": row["question"],
                             "source": row["source"]["dataset"], "difficulty": row["difficulty"],
                             "database": row["database"]["db_id"], "schema": row["schema"]}
                    if adaptive:
                        group.update(sampling_round=round_index, policy_updates=updates)
                    if issue:
                        reason = "reference_unavailable"
                        group.update(skip=reason, candidates=[], advantages=[])
                    else:
                        if rollouts is None:
                            gen_start = perf_counter()
                            outputs = sample(model, row, args.temperature)
                            generation_seconds += perf_counter() - gen_start
                        else:
                            outputs, logprobs = zip(*next(fast), strict=True)
                        generation_peak_allocated = max(generation_peak_allocated, torch.cuda.max_memory_allocated())
                        generation_peak_reserved = max(generation_peak_reserved, torch.cuda.max_memory_reserved())
                        reward_start = perf_counter()
                        candidates = [score_completion(row, reference, tokens, tokenizer) for tokens in outputs]
                        if rollouts is not None:
                            for candidate, values in zip(candidates, logprobs, strict=True):
                                candidate["sampling_logprobs"] = values
                        if tiered:
                            reason, rewards, advantages = tiered_advantages(candidates)
                            tiered_rewards.extend(rewards)
                            for candidate, reward in zip(candidates, rewards, strict=True):
                                candidate["tiered_reward"] = reward
                        else:
                            reason, advantages = group_advantages(candidates)
                        group.update(skip=reason, candidates=candidates, advantages=advantages)
                        batch_tokens += sum(map(len, outputs))
                        generated += len(outputs)
                        for candidate in candidates:
                            statuses[candidate["status"]] += 1
                            batch_rewards.append(candidate["reward"])
                            if candidate["reward"]:
                                key = group["database"], candidate["sql"].strip()
                                repeats[key] += 1
                                batch_positive_sql.append(key)
                        reward_seconds += perf_counter() - reward_start
                    group_metrics[reason or "active"] += 1
                    append(groups_log, group)
                    if reason is None:
                        active.append((row, group))
                if adaptive:
                    round_metrics.append({"round": round_index, "questions": len(questions),
                                          "active": len(active) - active_before,
                                          "generated_tokens": batch_tokens - tokens_before})
            counts.update(group_metrics)
            consumed += sum(group_metrics.values())
            generated_tokens += batch_tokens
            if plan and generated_tokens > plan["max_generated_tokens"]:
                raise RuntimeError("Frozen GRPO token budget exceeded")
            entry = {"batch": batch, "groups": dict(group_metrics), "generated_tokens": batch_tokens,
                     "rollout_backend": "vllm" if rollouts is not None else "transformers",
                     "rollout_adapter_sha256": rollout_sha256,
                     "generated_candidates": len(batch_rewards), "positive_candidates": sum(batch_rewards),
                     "positive_sql_repeated_slots": len(batch_positive_sql) - len(set(batch_positive_sql)),
                     "generation_seconds": generation_seconds, "reward_seconds": reward_seconds,
                     "generation_peak_allocated": generation_peak_allocated,
                     "generation_peak_reserved": generation_peak_reserved}
            if adaptive:
                if generated_tokens > adaptive["max_generated_tokens"]:
                    raise ValueError("E3 token budget exceeded")
                entry.update(sampling_rounds=round_metrics, target_met=len(active) >= adaptive["target_groups"],
                             refill_tokens=sum(row["generated_tokens"] for row in round_metrics[1:]))
            if tiered:
                entry["tiered_reward_mean"] = sum(tiered_rewards) / max(1, len(tiered_rewards))
            entry.update(update_if_active(active, apply_update))
            if active:
                updates += 1
            entry.update(effective_updates=updates, updated=bool(active), elapsed=perf_counter() - started)
            append(steps_log, entry)
            print(json.dumps(entry), flush=True)
            tracker.log({"train/effective_updates": updates, "groups/active": len(active),
                         "groups/all_correct": group_metrics["all_correct"], "groups/all_wrong": group_metrics["all_wrong"],
                         "groups/disputed": group_metrics["disputed_candidate"], "tokens/generated": batch_tokens,
                         "tokens/mean_completion_length": batch_tokens / max(1, len(batch_rewards)),
                         "reward/mean": sum(batch_rewards) / max(1, len(batch_rewards)),
                         "reward/positive_sql_repeat_rate": entry["positive_sql_repeated_slots"] / max(1, sum(batch_rewards)),
                         "time/generation_seconds": generation_seconds, "time/reward_seconds": reward_seconds,
                         "memory/generation_peak_gib": generation_peak_reserved / 2**30} |
                        ({"reward/tiered_mean": entry["tiered_reward_mean"]} if tiered else {}) |
                        ({"tokens/refill_generated": entry["refill_tokens"]} if adaptive else {}) |
                        ({"train/loss": entry["loss"], "train/grad_norm": entry["grad_norm"],
                          "time/update_seconds": entry["update_seconds"],
                          "memory/update_peak_gib": entry["update_peak_reserved"] / 2**30} if active else {}), step=batch)
            batch_metrics.append(entry)
            pause_request = getattr(args, "pause_request", None)
            pause = pause_request is not None and pause_request.exists() and consumed < len(rows)
            if pause:
                from posttrain.grpo_ablation_resume import seal_checkpoint

                save_checkpoint(args.out, model, optimizer, batch, perf_counter() - started, groups_log, steps_log)
                seal_checkpoint(args.out, args.out / f"checkpoint-{batch:04d}")
                print(f"M5-5 paused at committed checkpoint {batch}", flush=True)
                return
            if plan and not adaptive and (batch % plan["checkpoint_interval"] == 0 or batch == plan["batches"]
                         or (plan["experiment"] in ("M5-3", "M5-3-pilot")
                             and perf_counter() - started >= plan["training_loop_limit_seconds"])):
                save_checkpoint(args.out, model, optimizer, batch, perf_counter() - started, groups_log, steps_log)
            if formal_adaptive and (batch % adaptive["checkpoint_interval"] == 0 or consumed == len(rows)
                                    or not within_adaptive_budget()):
                save_checkpoint(args.out, model, optimizer, batch, perf_counter() - started, groups_log, steps_log)
            if getattr(args, "pause_at_batch", None) == batch:
                print(f"M5-3 pilot paused at committed checkpoint {batch}", flush=True)
                return

    train_seconds = perf_counter() - started
    if plan and consumed != len(rows):
        raise ValueError("Training did not consume the entire frozen question pool")
    if not updates:
        raise ValueError("Training produced no effective optimizer updates")
    changes = parameter_changes(params, initial)
    probes = [min(rows, key=lambda row: len(row["input_ids"])), max(rows, key=lambda row: len(row["input_ids"]))]
    def probe_tokens(model, row):
        return greedy(model, row | {"labels": [IGNORE] * len(row["input_ids"])})

    probe_outputs = {row["sample_id"]: probe_tokens(model, row) for row in probes}
    adapter = args.out / "adapter"
    if not adapter.exists():
        write_adapter(model, adapter)
    else:
        saved = load_file(adapter / "adapter_model.safetensors")
        current = get_peft_model_state_dict(model)
        if saved.keys() != current.keys() or any(not torch.equal(saved[key], current[key].cpu()) for key in saved):
            raise ValueError("Existing final adapter differs from resumed final checkpoint")
    del apply_update, optimizer, params, trainer, model, initial, rollouts
    gc.collect()
    torch.cuda.empty_cache()
    reloaded = PeftModel.from_pretrained(load_nf4(), str(adapter), is_trainable=False)
    if any(probe_tokens(reloaded, row) != probe_outputs[row["sample_id"]] for row in probes):
        raise ValueError("GRPO greedy generation changed after adapter reload")
    report = config | {
        "groups": dict(counts), "candidate_status": dict(statuses), "effective_updates": updates,
        "generated": generated, "generated_tokens": generated_tokens, "train_seconds": train_seconds,
        "generation_seconds": sum(row["generation_seconds"] for row in batch_metrics),
        "reward_seconds": sum(row["reward_seconds"] for row in batch_metrics),
        "update_seconds": sum(row.get("update_seconds", 0) for row in batch_metrics),
        "generation_peak_reserved": max(row["generation_peak_reserved"] for row in batch_metrics),
        "generation_peak_allocated": max(row["generation_peak_allocated"] for row in batch_metrics),
        "update_peak_reserved": max(row.get("update_peak_reserved", 0) for row in batch_metrics),
        "update_peak_allocated": max(row.get("update_peak_allocated", 0) for row in batch_metrics),
        "parameter_changes": changes, "probe_generated": probe_outputs, "reload_match": True,
        "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
        "adapter_config_sha256": sha256_file(adapter / "adapter_config.json"),
        "groups_sha256": sha256_file(args.out / "groups.jsonl"),
        "steps_sha256": sha256_file(args.out / "steps.jsonl"),
        "most_common_positive_sql": [{"database": db, "sql": sql, "slots": n}
                                     for (db, sql), n in repeats.most_common(10)],
        "positive_sql_distinct_per_database": len(repeats),
        "positive_sql_repeated_slots": sum(count - 1 for count in repeats.values()),
        "rollout_batches_by_backend": dict(Counter(row.get("rollout_backend", "transformers") for row in batch_metrics)),
    }
    save_json(args.out / "report.json", report)
    print("GRPO verified and reloaded", updates, report["adapter_sha256"], flush=True)


def fixture_check(out):
    result = replay_fixtures()
    if result["violations"]:
        raise ValueError("R2-2 fixtures failed")
    for question in result["questions"]:
        for row in question["candidates"]:
            risk = positive_risk(row["sql"], question["reference_sql"]) if row["strict_reward"] else None
            if risk:
                raise ValueError("A known R2-2 control was disputed")
    for group in result["groups"]:
        candidates = [{"reward": value, "risk": None} for value in group["strict_reward"]["rewards"]]
        if len(candidates) == CANDIDATES:
            _, values = group_advantages(candidates)
            if values != group["strict_reward"]["advantages"]:
                raise ValueError("Fixture group advantage differs")
    example = [{"reward": value, "risk": None} for value in (1, 0, 0, 0)]
    example[0]["risk"] = "verified_fixture_mismatch"
    if group_advantages(example) != ("disputed_candidate", [0.0] * CANDIDATES):
        raise ValueError("Disputed group failed to zero advantages")
    reference = ("SELECT posts.id FROM posts JOIN likes ON posts.id = likes.post_id "
                 "GROUP BY posts.id HAVING COUNT(*) > 10")
    candidate = "SELECT posts.id FROM posts WHERE posts.id > 10"
    equivalent = ("SELECT posts.id FROM posts WHERE posts.id IN "
                  "(SELECT post_id FROM likes GROUP BY post_id HAVING COUNT(*) > 10)")
    if (positive_risk(candidate, reference, result_rows=0) != "empty_match_missing_reference_table"
            or positive_risk(equivalent, reference, result_rows=0) != "empty_result_match_unverified"
            or positive_risk("SELECT 1", "SELECT 2 - 1", result_rows=1)):
        raise ValueError("Empty-result risk regression failed")
    from posttrain.r2_reward_audit import FIXTURES
    save_json(out, summarize(result, FIXTURES))


def main():
    from transformers import AutoTokenizer, set_seed

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DESTINATION)
    parser.add_argument("--e1", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, choices=(1.0, 1.1), default=TEMPERATURE)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--plan", type=Path, help="Frozen E2 or M5-3 plan directory")
    parser.add_argument("--resume", type=Path, help="Resume in the same output from a committed GRPO checkpoint")
    parser.add_argument("--vllm", action="store_true", help="Use vLLM rollouts with recorded behavior log probabilities")
    parser.add_argument("--pause-at-batch", type=int, help="Pause the M5-3 pilot at a committed checkpoint")
    parser.add_argument("--allow-device-migration", action="store_true",
                        help="Resume a verified checkpoint on a different CUDA device")
    parser.add_argument("--pause-request", type=Path, help="For M5-5, commit the next batch and pause when this file exists")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--e3-short", action="store_true", help="Verify adaptive sampling on a frozen prefix")
    mode.add_argument("--e3", action="store_true", help="Train formal E3 on the full frozen question pool")
    mode.add_argument("--ablation", choices=ABLATIONS, help="Run an M5-5 arm on the frozen E2 prefix")
    args = parser.parse_args()
    if (args.e3 or args.e3_short) and (args.plan is None or args.vllm or args.preflight_only):
        parser.error("E3 requires the frozen plan and Transformers rollouts")
    if args.e3_short and args.resume:
        parser.error("E3 short runs do not save checkpoints")
    if args.resume and (args.plan is None or args.resume.resolve().parent != args.out.resolve()
                        or (args.out / "report.json").exists()):
        raise ValueError("Resume requires the incomplete output, its plan, and a checkpoint inside that output")
    plan = read_json(args.plan / "plan.json") if args.plan else None
    if args.ablation and (plan is None or plan["experiment"] != "E2" or args.vllm):
        parser.error("M5-5 requires a frozen E2 prefix plan and Transformers rollouts")
    if args.pause_request is not None and (args.ablation is None or args.preflight_only):
        parser.error("Pause requests are only supported for M5-5 training")
    if plan:
        from posttrain.m3_e2 import AUDIT

        members_path = args.plan / "members.jsonl"
        expanded = plan["experiment"] in ("M5-3", "M5-3-pilot")
        if expanded:
            from posttrain.m5_grpo_plan import verify_plan

            if args.e3 or args.e3_short or args.vllm:
                parser.error("M5-3 uses fixed groups with Transformers rollouts")
            plan, members = verify_plan(args.plan)
        else:
            members = read_rows(members_path)
            if plan["experiment"] != "E2" or plan["batches"] * QUESTIONS_PER_UPDATE != len(members):
                raise ValueError("E2 plan does not match the run")
        if (plan["members_sha256"] != sha256_file(members_path)
                or sha256_file(AUDIT) != plan["m3_1_audit_sha256"]
                or (args.seed, args.temperature, len(members), CANDIDATES, QUESTIONS_PER_UPDATE,
                    COMPLETION_MICROBATCH, LR) != (plan["seed"], plan["temperature"], plan["questions"],
                    plan["candidates"], plan["questions_per_update"], plan["completion_microbatch"], plan["lr"])):
            raise ValueError("Frozen GRPO plan does not match the run")
        rows = select_questions(args.data, args.seed, members=members, excluded=set(plan["excluded_reference_ids"]))
    else:
        rows = select_questions(args.data, args.seed)
        members = membership(rows)
    if args.pause_at_batch is not None and (
        not plan or plan["experiment"] != "M5-3-pilot" or args.resume or args.preflight_only
        or not 0 < args.pause_at_batch < plan["batches"]
        or args.pause_at_batch % plan["checkpoint_interval"]
    ):
        parser.error("Pause is available only at an intermediate M5-3 pilot checkpoint")
    if args.allow_device_migration and (not args.resume or (not args.ablation and plan["experiment"] != "M5-3")):
        parser.error("Device migration requires a paused formal M5-3 or M5-5 run")
    ablation = None
    if args.ablation:
        tiered_reward, adaptive_sampling = ABLATIONS[args.ablation]
        ablation = {"arm": args.ablation, "tiered_rewards": tiered_reward, "adaptive_sampling": adaptive_sampling}
    adaptive = None
    if args.e3_short or args.e3 or (ablation and ablation["adaptive_sampling"]):
        from posttrain.m3_e3 import LOOP_LIMIT_SECONDS, MAX_REFILL_ROUNDS, REWARDS, SHORT_QUESTIONS

        if args.e3_short:
            rows, members = rows[:SHORT_QUESTIONS], members[:SHORT_QUESTIONS]
        adaptive = {"target_groups": QUESTIONS_PER_UPDATE, "max_refill_rounds": MAX_REFILL_ROUNDS,
                    "training_loop_limit_seconds": LOOP_LIMIT_SECONDS,
                    "max_generated_tokens": len(rows) * CANDIDATES * DECODE["max_new_tokens"]}
        if not ablation or ablation["tiered_rewards"]:
            adaptive["rewards"] = REWARDS
        if args.e3 or ablation:
            for key in ("training_loop_limit_seconds", "max_generated_tokens", "checkpoint_interval"):
                adaptive[key] = plan[key]
    if args.resume:
        if read_rows(args.out / "members.jsonl") != members:
            raise ValueError("Resume membership differs")
        members_sha256 = sha256_file(args.out / "members.jsonl")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        fixture_check(args.out / "r2-2.json")
        members_sha256 = save_rows(args.out / "members.jsonl", members)
    if args.preflight_only:
        issues = {row["sample_id"]: reason for row in rows if (reason := reference_check(row)[1])}
        preflight = {"members": len(members), "reference_issues": issues}
        if ablation:
            preflight.update(ablation=ablation, adaptive_sampling=adaptive)
        save_json(args.out / "preflight.json", preflight)
        print("CPU fixture and reference checks complete", len(members), issues, flush=True)
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("GRPO requires a CUDA GPU with native BF16")
    import swanlab

    report_path = args.e1 / "report.json"
    if sha256_file(report_path) != sha256_file(E1_LOCK):
        raise ValueError("Unexpected E1 run")
    e1 = read_json(E1_LOCK)
    for name, key in (("adapter_model.safetensors", "adapter_sha256"), ("adapter_config.json", "adapter_config_sha256")):
        if sha256_file(args.e1 / "adapter" / name) != e1[key]:
            raise ValueError(f"Unexpected E1 adapter file: {name}")
    freeze = read_json(FREEZE)
    if e1["base"] != freeze["model"]:
        raise ValueError("E1 and M1 model identity differs")
    for name, digest in freeze["model"]["files_sha256"].items():
        if sha256_file(MODEL_PATH / name) != digest:
            raise ValueError(f"Unexpected base model file: {name}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True, padding_side="left")
    set_seed(args.seed)
    gpu = torch.cuda.get_device_properties(0)
    config = {
        "seed": args.seed, "base": freeze["model"], "e1_adapter_sha256": e1["adapter_sha256"],
        "e1_report_sha256": sha256_file(E1_LOCK), "pool_sha256": sha256_file(POOL_LOCK),
        "members_sha256": members_sha256, "worker_sha256": sha256_file(Path(__file__)),
        "questions": len(members), "candidates": CANDIDATES,
        "questions_per_update": QUESTIONS_PER_UPDATE, "completion_microbatch": COMPLETION_MICROBATCH,
        "max_new_tokens": DECODE["max_new_tokens"], "temperature": args.temperature, "top_p": 1.0, "top_k": 0,
        "execution": EXECUTION, "loss_type": "grpo", "beta": 0.0, "epsilon": 0.2, "learning_rate": LR,
        "gradient_checkpointing": "non-reentrant",
        "min_effective_updates": 1 if adaptive or (plan and plan["experiment"] == "M5-3-pilot") else MIN_UPDATES,
        "device": gpu.name, "device_memory_bytes": gpu.total_memory, "cuda": torch.version.cuda,
        "packages": {name: version(name) for name in ("torch", "transformers", "accelerate", "peft",
                                                     "bitsandbytes", "trl", "swanlab")},
    }
    if ablation:
        from posttrain.m3_e3 import REWARDS

        config.update(experiment="M5-5", ablation=ablation, adaptive_sampling=adaptive, plan=plan,
                      plan_sha256=sha256_file(args.plan / "plan.json"),
                      e3_worker_sha256=sha256_file(Path(__file__).with_name("m3_e3.py")))
        if ablation["tiered_rewards"]:
            config["tiered_rewards"] = REWARDS
    elif adaptive:
        config.update(experiment="E3" if args.e3 else "E3-short", adaptive_sampling=adaptive,
                      e2_plan_sha256=sha256_file(args.plan / "plan.json"),
                      e3_worker_sha256=sha256_file(Path(__file__).with_name("m3_e3.py")))
    elif plan:
        config.update(experiment=plan["experiment"], quotas=plan["quotas"], plan=plan,
                      plan_sha256=sha256_file(args.plan / "plan.json"))
    else:
        config["quotas"] = QUOTAS
    if args.resume:
        if ablation:
            from posttrain.grpo_ablation_resume import resume_configuration

            config = resume_configuration(args.out, args.resume, config, args.allow_device_migration)
        elif plan and plan["experiment"] == "M5-3":
            from posttrain.m5_grpo_migration import resume_configuration

            config = resume_configuration(args.out, args.resume, config, args.allow_device_migration)
        else:
            previous = read_json(args.out / "config.json")
            if config | {"worker_sha256": previous["worker_sha256"]} != previous:
                raise ValueError("Resume config differs from the original")
            config["initial_worker_sha256"] = previous["worker_sha256"]
    else:
        save_json(args.out / "config.json", config)
    if args.vllm:
        config["vllm_version"] = version("vllm")
    settings = swanlab.Settings(interactive=False, probe=dict(runtime=False, requirements=False, git=False))
    run_name = f"M3-1-grpo-t{args.temperature:.1f}"
    if ablation:
        run_name = f"M5-5-{args.ablation}"
    elif adaptive:
        run_name = "E3-adaptive" if args.e3 else "E3-adaptive-short"
    elif plan:
        run_name = f"{plan['experiment']}-standard-grpo"
    tracker = swanlab.init(project="text2sql", name=run_name, job_type="GRPO", mode="offline",
                           log_dir=str(args.out / "swanlab"), config=config, settings=settings)
    try:
        fit(args, rows, config, tracker, tokenizer)
    except BaseException:
        tracker.finish(state="crashed")
        raise
    tracker.finish()


if __name__ == "__main__":
    main()

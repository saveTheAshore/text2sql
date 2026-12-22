"""Freeze the E2 schedule and persist resumable single-GPU GRPO checkpoints."""

import argparse
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from data.convert_datasets import ROOT, sha256_file
from posttrain.m1_baseline import read_json, read_rows, save_json, save_rows
from posttrain.m2_e1 import write_adapter


AUDIT = ROOT / "evaluation/baselines/m3-1/comparison/audit.json"
FORMAL_SEED = 43
CHECKPOINT_INTERVAL = 8


def plan_rows(data, pilot, out):
    from posttrain import m3_grpo as grpo

    measured = read_json(pilot / "report.json")
    if (measured["questions"] != 16 or measured["effective_updates"] < 1 or not measured["reload_match"]
            or measured["temperature"] != 1.0 or len(read_rows(pilot / "steps.jsonl")) != 4):
        raise ValueError("A completed 16-question hardware pilot is required")
    peak = max(measured["generation_peak_reserved"], measured["update_peak_reserved"])
    if peak > measured["device_memory_bytes"] * 0.85:
        raise ValueError("Insufficient GPU memory headroom in the pilot")
    audit = read_json(AUDIT)
    bad = {entry["sample_id"] for entry in audit["known_bad_references"]}
    quotas = {source: tuple(value * 4 for value in counts) for source, counts in grpo.QUOTAS.items()}
    rows = grpo.select_questions(data, FORMAL_SEED, quotas=quotas, excluded=bad)
    batch_count = len(rows) // grpo.QUESTIONS_PER_UPDATE
    seconds = math.ceil(measured["train_seconds"] / 4 * batch_count * 1.6 / 300) * 300
    out.mkdir(parents=True, exist_ok=False)
    digest = save_rows(out / "members.jsonl", grpo.membership(rows))
    save_json(out / "plan.json", {
        "experiment": "E2", "seed": FORMAL_SEED, "temperature": audit["selected_temperature"],
        "quotas": quotas, "questions": len(rows), "batches": batch_count,
        "candidates": grpo.CANDIDATES, "questions_per_update": grpo.QUESTIONS_PER_UPDATE,
        "completion_microbatch": grpo.COMPLETION_MICROBATCH, "lr": grpo.LR,
        "beta": 0.0, "epsilon": 0.2, "max_completion_length": grpo.DECODE["max_new_tokens"],
        "max_generated_tokens": len(rows) * grpo.CANDIDATES * grpo.DECODE["max_new_tokens"],
        "training_loop_limit_seconds": seconds, "checkpoint_interval": CHECKPOINT_INTERVAL,
        "pilot_report_sha256": sha256_file(pilot / "report.json"), "pilot_peak_reserved": peak,
        "pilot_seconds_per_batch": measured["train_seconds"] / 4,
        "members_sha256": digest, "m3_1_audit_sha256": sha256_file(AUDIT),
        "excluded_reference_ids": sorted(bad),
    })
    print(f"Froze {len(rows)} E2 questions, {batch_count} batches, {seconds/3600:.2f} training-loop GPU hours",
          flush=True)


def save_checkpoint(out, model, optimizer, batch, elapsed, groups_log, steps_log):
    for stream in (groups_log, steps_log):
        stream.flush()
        os.fsync(stream.fileno())
    out_path = out / f"checkpoint-{batch:04d}"
    with TemporaryDirectory(dir=out) as scratch:
        staged = Path(scratch) / "checkpoint"
        staged.mkdir()
        write_adapter(model, staged / "adapter")
        torch.save({
            "batch": batch, "elapsed": elapsed, "optimizer": optimizer.state_dict(),
            "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
            "group_offset": groups_log.tell(), "step_offset": steps_log.tell(),
            "config_sha256": sha256_file(out / "config.json"),
            "adapter_sha256": sha256_file(staged / "adapter/adapter_model.safetensors"),
        }, staged / "state.pt")
        staged.rename(out_path)


def load_checkpoint(out, checkpoint):
    state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=True)
    if (state["config_sha256"] != sha256_file(out / "config.json")
            or state["adapter_sha256"] != sha256_file(checkpoint / "adapter/adapter_model.safetensors")):
        raise ValueError("Checkpoint does not match configuration or adapter")
    return state


def restore_journal(out, name, offset):
    path = out / name
    if path.stat().st_size < offset:
        raise ValueError(f"Missing committed records in {name}")
    with path.open("r+b") as stream:
        committed = stream.read(offset)
        tail = stream.read()
        if tail:
            with TemporaryDirectory(dir=out) as scratch:
                staged = Path(scratch) / name
                staged.write_bytes(tail)
                index = len(list(out.glob(f"{name}.uncommitted.*")))
                staged.rename(out / f"{name}.uncommitted.{index:03d}")
            stream.truncate(offset)
    if not committed.endswith(b"\n"):
        raise ValueError(f"Checkpoint splits a journal record in {name}")
    return read_rows(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "pilot", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    plan_rows(args.data, args.pilot, args.out)

"""Seal M5-5 pauses and verify cross-device continuation of committed training."""

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import read_json, read_rows, save_json
from posttrain.m5_grpo_migration import environment
from posttrain.m3_e2 import load_checkpoint


def pause_manifest(out, checkpoint):
    state = load_checkpoint(out, checkpoint)
    if any((out / f"{name}.jsonl").stat().st_size != state[offset]
           for name, offset in (("groups", "group_offset"), ("steps", "step_offset"))):
        raise ValueError("Pause journals extend beyond the committed checkpoint")
    groups = read_rows(out / "groups.jsonl")
    steps = read_rows(out / "steps.jsonl")
    if len(steps) != state["batch"] or len(groups) != sum(sum(row["groups"].values()) for row in steps):
        raise ValueError("Pause journal counts differ from the checkpoint")
    files = [out / "config.json", *(out / f"{name}.jsonl" for name in ("members", "groups", "steps")),
             checkpoint / "state.pt", checkpoint / "adapter/adapter_model.safetensors",
             checkpoint / "adapter/adapter_config.json"]
    return {
        "checkpoint": checkpoint.name,
        "batch": state["batch"],
        "questions": len(groups),
        "effective_updates": steps[-1]["effective_updates"],
        "generated_tokens": sum(row["generated_tokens"] for row in steps),
        "training_loop_seconds": steps[-1]["elapsed"],
        "files": {str(path.relative_to(out)): sha256_file(path) for path in files},
    }


def seal_checkpoint(out, checkpoint):
    manifest = pause_manifest(out, checkpoint)
    save_json(out / f"pause-{manifest['batch']:04d}.json", manifest)


def resume_configuration(out, checkpoint, current, allow_migration):
    original = read_json(out / "config.json")
    env = environment(current)
    initial_env = environment(original)
    if current | initial_env != original:
        raise ValueError("M5-5 resume changes the frozen configuration or worker code")
    records = []
    active = initial_env
    batch = int(checkpoint.name.rsplit("-", 1)[1])
    for path in sorted(out.glob("migration-[0-9][0-9][0-9][0-9].json")):
        record = read_json(path)
        if (record["from"] != active or record["after_batch"] > batch
                or (records and record["after_batch"] <= records[-1]["after_batch"])):
            raise ValueError("M5-5 migration history is incompatible with the resume checkpoint")
        active = record["to"]
        records.append(record)
    if active != env:
        if not allow_migration:
            raise ValueError("M5-5 GPU or CUDA environment changed; explicitly allow migration")
        if records and batch <= records[-1]["after_batch"]:
            raise ValueError("M5-5 requires a new completed batch before moving again")
        for package in ("trl", "transformers", "peft", "accelerate"):
            if active["packages"][package] != env["packages"][package]:
                raise ValueError(f"M5-5 migration changes the frozen training package: {package}")
        pause_path = out / f"pause-{batch:04d}.json"
        manifest = pause_manifest(out, checkpoint)
        if not pause_path.is_file() or manifest != read_json(pause_path):
            raise ValueError("M5-5 migration requires an intact, sealed pause")
        record = {
            "after_batch": batch, "after_questions": manifest["questions"],
            "after_effective_updates": manifest["effective_updates"],
            "after_generated_tokens": manifest["generated_tokens"],
            "after_elapsed_seconds": manifest["training_loop_seconds"],
            "pause_sha256": sha256_file(pause_path), "checkpoint": checkpoint.name,
            "from": active, "to": env,
        }
        save_json(out / f"migration-{batch:04d}.json", record)
        records.append(record)
    return current | {"device_migrations": records} if records else current


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    manifest = pause_manifest(args.train, args.checkpoint)
    if manifest != read_json(args.train / f"pause-{manifest['batch']:04d}.json"):
        raise SystemExit("Stored pause manifest differs from the checkpoint")
    print(f"Verified {manifest['checkpoint']}: {manifest['questions']} questions, "
          f"{manifest['effective_updates']} updates, {manifest['generated_tokens']} tokens")

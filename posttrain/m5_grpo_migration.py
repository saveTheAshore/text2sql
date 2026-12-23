"""Authorize explicit M5-3 hardware migrations while keeping the committed config immutable."""

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import read_json, save_json

ENVIRONMENT = ("device", "device_memory_bytes", "cuda", "packages")


def environment(config):
    return {key: config[key] for key in ENVIRONMENT}


def same_training_settings(previous, current):
    allowed = set(ENVIRONMENT) | {"worker_sha256"}
    return ({key: value for key, value in previous.items() if key not in allowed} ==
            {key: value for key, value in current.items() if key not in allowed})


def resume_configuration(out, checkpoint, current, allow_migration=False):
    """Validate resume identity, preserving config.json for every checkpoint digest."""
    config_path = out / "config.json"
    previous = read_json(config_path)
    if not same_training_settings(previous, current):
        raise ValueError("Resume changes frozen training settings")
    record_path = out / "device-migration.json"
    current_env, original_env = environment(current), environment(previous)
    records = []
    batch = int(checkpoint.name.rsplit("-", 1)[-1])
    config_digest = sha256_file(config_path)
    active_env = original_env
    for path in ([record_path] if record_path.exists() else []) + sorted(out.glob("device-migration-[0-9][0-9][0-9][0-9].json")):
        record = read_json(path)
        if (record["config_sha256"] != config_digest or record["from"] != active_env
                or record["after_batch"] > batch
                or (records and record["after_batch"] <= records[-1]["after_batch"])):
            raise ValueError("Resume differs from the approved device migration history")
        records.append(record)
        active_env = record["to"]
    if current_env == active_env:
        if bool(records) != bool(allow_migration):
            raise ValueError("Device migration flag differs from the recorded environment")
    else:
        if (not allow_migration or previous.get("experiment") != "M5-3"
                or not any(card in active_env["device"] for card in ("RTX 4090", "RTX 3090", "RTX 5090"))
                or not any(card in current_env["device"] for card in ("RTX 4090", "RTX 3090", "RTX 5090"))):
            raise ValueError("Resume environment differs; an explicit validated M5-3 migration is required")
        for package in ("trl", "transformers", "peft", "accelerate"):
            if active_env["packages"].get(package) != current_env["packages"].get(package):
                raise ValueError(f"Device migration changes the frozen training package: {package}")
        pause_path = out.parent / (f"pause-{batch:04d}.json" if records else "pause.json")
        paused = read_json(pause_path)
        spec = paused["checkpoints"][checkpoint.name]
        if (not (paused.get("intentional_pause") or paused.get("intentional_stop"))
                or paused["resume_checkpoint"] != checkpoint.name
                or paused["config_sha256"] != config_digest
                or (records and (batch <= records[-1]["after_batch"] or
                                 paused.get("device_migration_sha256") != sha256_file(record_path)))
                or spec["state_sha256"] != sha256_file(checkpoint / "state.pt")
                or spec["adapter_sha256"] != sha256_file(checkpoint / "adapter/adapter_model.safetensors")
                or spec["adapter_config_sha256"] != sha256_file(checkpoint / "adapter/adapter_config.json")
                or any(paused[f"{name}_sha256"] != sha256_file(out / f"{name}.jsonl")
                       for name in ("members", "groups", "steps"))):
            raise ValueError("Requested migration does not match the verified pause checkpoint")
        record = {"after_batch": spec["batch"], "after_questions": spec["questions"],
                  "after_effective_updates": spec["effective_updates"],
                  "after_generated_tokens": spec["generated_tokens"],
                  "after_elapsed_seconds": spec["elapsed_seconds"],
                  "checkpoint": checkpoint.name, "checkpoint_state_sha256": spec["state_sha256"],
                  "checkpoint_adapter_sha256": spec["adapter_sha256"],
                  "config_sha256": config_digest,
                  "from": active_env, "to": current_env}
        save_json(out / f"device-migration-{batch:04d}.json" if records else record_path, record)
        records.append(record)
    result = current | {"initial_worker_sha256": previous["worker_sha256"]}
    if len(records) == 1:
        result["device_migration"] = records[0]
    elif records:
        result["device_migrations"] = records
    return result

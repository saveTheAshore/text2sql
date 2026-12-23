"""Check cross-device resume against a committed, intentionally paused M5-3 checkpoint."""

import tempfile
import unittest
from pathlib import Path

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import read_json, save_json
from posttrain.m5_grpo_migration import resume_configuration


class GRPOMigrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.job = Path(self.temp.name)
        self.train = self.job / "train"
        self.ck = self.train / "checkpoint-0080"
        (self.ck / "adapter").mkdir(parents=True)
        for name in ("state.pt", "adapter/adapter_model.safetensors", "adapter/adapter_config.json"):
            (self.ck / name).write_text(name)
        for name in ("members", "groups", "steps"):
            (self.train / f"{name}.jsonl").write_text("{}\n")
        self.original = {"experiment": "M5-3", "device": "NVIDIA GeForce RTX 4090",
                         "device_memory_bytes": 24, "cuda": "12.6",
                         "packages": {"torch": "2.7.1+cu126", "trl": "0.20.0"},
                         "seed": 43, "worker_sha256": "original"}
        self.current = self.original | {"device": "NVIDIA GeForce RTX 5090",
                                        "device_memory_bytes": 32, "cuda": "12.8",
                                        "packages": {"torch": "2.7.1+cu128", "trl": "0.20.0"},
                                        "worker_sha256": "migration"}
        save_json(self.train / "config.json", self.original)
        self.config_digest = sha256_file(self.train / "config.json")
        save_json(self.job / "pause.json", {
            "intentional_pause": True, "resume_checkpoint": self.ck.name,
            "config_sha256": self.config_digest,
            **{f"{name}_sha256": sha256_file(self.train / f"{name}.jsonl")
               for name in ("members", "groups", "steps")},
            "checkpoints": {self.ck.name: {
                "batch": 80, "questions": 320, "effective_updates": 58,
                "generated_tokens": 56000, "elapsed_seconds": 2593.0, "state_sha256": sha256_file(self.ck / "state.pt"),
                "adapter_sha256": sha256_file(self.ck / "adapter/adapter_model.safetensors"),
                "adapter_config_sha256": sha256_file(self.ck / "adapter/adapter_config.json"),
            }},
        })

    def test_migration_preserves_checkpoint_config_and_records_environment(self):
        result = resume_configuration(self.train, self.ck, self.current, True)
        self.assertEqual(sha256_file(self.train / "config.json"), self.config_digest)
        self.assertEqual(result["device_migration"]["after_questions"], 320)
        self.assertEqual(result["device_migration"]["to"]["device"], self.current["device"])
        self.assertEqual(resume_configuration(self.train, self.ck, self.current, True), result)
        self.assertEqual(read_json(self.train / "device-migration.json"), result["device_migration"])

    def test_migration_accepts_3090_with_same_cuda_stack(self):
        current = self.original | {"device": "NVIDIA GeForce RTX 3090", "worker_sha256": "migration"}
        result = resume_configuration(self.train, self.ck, current, True)
        self.assertEqual(result["device_migration"]["to"]["device"], "NVIDIA GeForce RTX 3090")
        self.assertEqual(result["device_migration"]["after_batch"], 80)
        self.assertEqual(sha256_file(self.train / "config.json"), self.config_digest)

    def test_second_migration_preserves_first_record(self):
        first = resume_configuration(self.train, self.ck, self.current, True)
        second_ck = self.train / "checkpoint-0160"
        (second_ck / "adapter").mkdir(parents=True)
        for name in ("state.pt", "adapter/adapter_model.safetensors", "adapter/adapter_config.json"):
            (second_ck / name).write_text("second " + name)
        save_json(self.job / "pause-0160.json", {
            "intentional_stop": True, "resume_checkpoint": second_ck.name,
            "config_sha256": self.config_digest,
            "device_migration_sha256": sha256_file(self.train / "device-migration.json"),
            **{f"{name}_sha256": sha256_file(self.train / f"{name}.jsonl")
               for name in ("members", "groups", "steps")},
            "checkpoints": {second_ck.name: {
                "batch": 160, "questions": 640, "effective_updates": 120,
                "generated_tokens": 120000, "elapsed_seconds": 6400,
                "state_sha256": sha256_file(second_ck / "state.pt"),
                "adapter_sha256": sha256_file(second_ck / "adapter/adapter_model.safetensors"),
                "adapter_config_sha256": sha256_file(second_ck / "adapter/adapter_config.json"),
            }},
        })
        second = self.original | {"device_memory_bytes": 23, "worker_sha256": "return"}
        result = resume_configuration(self.train, second_ck, second, True)
        self.assertEqual(result["device_migrations"][0], first["device_migration"])
        self.assertEqual(result["device_migrations"][1]["after_batch"], 160)
        self.assertEqual(result["device_migrations"][1]["to"]["device"], self.original["device"])
        self.assertEqual(resume_configuration(self.train, second_ck, second, True), result)
        self.assertEqual(sha256_file(self.train / "config.json"), self.config_digest)

    def test_migration_requires_explicit_flag(self):
        with self.assertRaises(ValueError):
            resume_configuration(self.train, self.ck, self.current)

    def test_migration_rejects_changed_plan_or_checkpoint(self):
        with self.assertRaises(ValueError):
            resume_configuration(self.train, self.ck, self.current | {"seed": 99}, True)
        (self.ck / "state.pt").write_text("corrupt")
        with self.assertRaises(ValueError):
            resume_configuration(self.train, self.ck, self.current, True)


if __name__ == "__main__":
    unittest.main()

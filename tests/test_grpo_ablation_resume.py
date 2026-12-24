"""Check that M5-5 accepts only an intact pause for cross-device continuation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from data.convert_datasets import sha256_file
from posttrain.grpo_ablation_resume import resume_configuration, seal_checkpoint
from posttrain.m1_baseline import save_json, save_rows


class AblationResumeTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.out = Path(work.name)
        self.original = {
            "experiment": "M5-5", "worker_sha256": "worker", "seed": 43,
            "device": "NVIDIA A30", "device_memory_bytes": 24 * 2**30, "cuda": "12.6",
            "packages": dict.fromkeys(("trl", "transformers", "peft", "accelerate"), "1"),
        }
        self.current = self.original | {"device": "NVIDIA GeForce RTX 4090"}
        save_json(self.out / "config.json", self.original)
        self.checkpoint = self.out / "checkpoint-0001"
        adapter = self.checkpoint / "adapter"
        adapter.mkdir(parents=True)
        weights = adapter / "adapter_model.safetensors"
        weights.write_bytes(b"example")
        save_json(adapter / "adapter_config.json", {})
        save_rows(self.out / "members.jsonl", [{"sample_id": "train-1"}])
        save_rows(self.out / "groups.jsonl", [{"sample_id": "train-1"}])
        save_rows(self.out / "steps.jsonl", [
            {"groups": {"active": 1}, "generated_tokens": 20, "effective_updates": 1, "elapsed": 9},
        ])
        torch.save({
            "batch": 1, "group_offset": (self.out / "groups.jsonl").stat().st_size,
            "step_offset": (self.out / "steps.jsonl").stat().st_size,
            "config_sha256": sha256_file(self.out / "config.json"),
            "adapter_sha256": sha256_file(weights),
        }, self.checkpoint / "state.pt")

    def test_move_from_intact_pause_and_retry_on_destination(self):
        seal_checkpoint(self.out, self.checkpoint)
        result = resume_configuration(self.out, self.checkpoint, self.current, True)
        record, = result["device_migrations"]
        self.assertEqual(record["after_batch"], 1)
        self.assertEqual(record["after_questions"], 1)
        self.assertEqual(record["after_generated_tokens"], 20)
        self.assertEqual(resume_configuration(self.out, self.checkpoint, self.current, False), result)

    def test_move_requires_intact_journal_and_unchanged_settings(self):
        seal_checkpoint(self.out, self.checkpoint)
        with self.assertRaisesRegex(ValueError, "explicitly allow"):
            resume_configuration(self.out, self.checkpoint, self.current, False)
        with self.assertRaisesRegex(ValueError, "frozen configuration"):
            resume_configuration(self.out, self.checkpoint, self.current | {"seed": 42}, True)
        with (self.out / "groups.jsonl").open("a") as stream:
            stream.write("{}\n")
        with self.assertRaisesRegex(ValueError, "extend beyond"):
            resume_configuration(self.out, self.checkpoint, self.current, True)

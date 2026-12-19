from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from posttrain.base_inputs import serialize
from posttrain.base_mlx import read_inputs
from posttrain.base_report import read_generations, report, tags
from posttrain.protocol import DECODE


class BaseRunTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "test.jsonl"

    def test_input_digest_checks_token_content_and_order(self):
        digest = sha256()
        items = []
        for key, token in (("a", 1), ("b", 2)):
            fingerprint = sha256(f"[{token}]".encode()).hexdigest()
            digest.update(f"{key} {fingerprint}\n".encode())
            items.append({"sample_id": key, "input_ids": [token], "prompt_sha256": fingerprint})
        self.path.write_text(serialize(items))
        self.assertEqual(read_inputs(self.path, digest.hexdigest()), {"a": [1], "b": [2]})
        for bad in (items[::-1], items[:1], items * 2, [dict(items[0], input_ids=[7]), items[1]]):
            self.path.write_text(serialize(bad))
            with self.assertRaises(ValueError):
                read_inputs(self.path, digest.hexdigest())

    def test_generation_alignment_uses_ids_and_requires_complete_records(self):
        eos = DECODE["eos_token_id"][0]
        a = {"sample_id": "a", "tokens": [1, eos], "finish_reason": "stop"}
        b = {"sample_id": "b", "tokens": [1] * DECODE["max_new_tokens"], "finish_reason": "length"}
        self.path.write_text(serialize([b, a]))
        self.assertEqual(read_generations(self.path, {"a", "b"}), {"a": a, "b": b})
        for bad in ([], [a], [a, a], [a, b, dict(a, sample_id="c")],
                    [dict(a, tokens=[eos, 1]), b], [dict(a, tokens=[1]), b],
                    [dict(a, finish_reason="length"), b], [a, dict(b, tokens=b["tokens"] + [1])]):
            self.path.write_text(serialize(bad))
            with self.assertRaises(ValueError):
                read_generations(self.path, {"a", "b"})

    def test_features_overlap_and_do_not_inflate_ex(self):
        features = tags("SELECT count(*) FROM x JOIN y ON x.id=y.id WHERE y.id IN (SELECT id FROM z)")
        self.assertEqual(set(features), {"join", "aggregate", "subquery"})
        records = []
        for db, status in (("a", "correct"), ("a", "different_result"), ("b", "validation_error")):
            records.append({
                "db_id": db, "status": status, "sql_executable": db == "a", "input_tokens": 30,
                "generated_tokens": 10, "tags": features, "markdown_fence": db == "b", "empty_reference": False,
            })
        result = report(records, {"generation_seconds": 2, "peak_mlx_bytes": 1024})
        self.assertEqual(result["overall"]["ex"], 1 / 3)
        self.assertEqual(result["overall"]["valid_sql_rate"], 2 / 3)
        self.assertEqual(result["macro_ex"], 1 / 4)
        self.assertEqual(result["by_feature"]["markdown_fence"]["total"], 1)
        self.assertEqual(result["by_feature"]["join"]["total"], 3)
        self.assertEqual(result["cost"]["output_tokens_per_second"], 15)

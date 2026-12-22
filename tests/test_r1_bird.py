import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from posttrain.r1_bird_score import advantage, read_candidates, tie_order


class BIRDSamplingTests(unittest.TestCase):
    def test_advantage_uses_sample_standard_deviation_and_zeroes_equal_groups(self):
        self.assertEqual(advantage([0, 0, 0, 0]), [0.0] * 4)
        values = advantage([0, 1, 1, 0])
        self.assertAlmostEqual(values[0], -0.8658754297607016)
        self.assertAlmostEqual(values[1], 0.8658754297607016)

    def test_tie_order_is_reproducible_and_each_rule_uses_same_permutation(self):
        first = tie_order(42, 7)
        self.assertEqual(first, tie_order(42, 7))
        self.assertEqual(sorted(first), list(range(8)))
        self.assertNotEqual(first, tie_order(43, 7))

    def test_candidate_reader_checks_order_seed_eos_and_budget(self):
        rows = []
        for index in range(6):
            rows.append(json.dumps({
                "sample_id": "sample-a", "candidate_index": index, "sampling_seed": 42,
                "tokens": [151643], "finish_reason": "stop",
            }))
        with TemporaryDirectory() as temp:
            path = Path(temp) / "candidates.jsonl"
            path.write_text("\n".join(rows) + "\n")
            result = read_candidates(path, ["sample-a"])
        self.assertEqual([row["candidate_index"] for row in result["sample-a"]], list(range(6)))

        rows[2] = json.dumps({
            "sample_id": "sample-a", "candidate_index": 2, "sampling_seed": 43,
            "tokens": [151643], "finish_reason": "stop",
        })
        with TemporaryDirectory() as temp:
            path = Path(temp) / "candidates.jsonl"
            path.write_text("\n".join(rows) + "\n")
            with self.assertRaisesRegex(ValueError, "order or seed"):
                read_candidates(path, ["sample-a"])


if __name__ == "__main__":
    unittest.main()

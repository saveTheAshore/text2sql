"""Regression tests for fixed-group checkpoint recovery of the 1,507-question schedule."""

from itertools import batched
import unittest

from posttrain.m3_grpo import fixed_checkpoint_prefix


class FixedGRPOCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"sample_id": str(i)} for i in range(1507)]
        self.groups = list(self.rows)
        self.steps = [
            {"batch": index, "groups": {"active": len(batch)}}
            for index, batch in enumerate(batched(self.rows, 4), 1)
        ]

    def test_full_and_partial_final_batch(self):
        self.assertEqual(fixed_checkpoint_prefix(self.rows, self.groups[:1504], self.steps[:376], 376), 1504)
        self.assertEqual(fixed_checkpoint_prefix(self.rows, self.groups, self.steps, 377), 1507)

    def test_rejects_incorrect_final_batch_count(self):
        steps = self.steps[:-1] + [{"batch": 377, "groups": {"active": 4}}]
        with self.assertRaises(ValueError):
            fixed_checkpoint_prefix(self.rows, self.groups, steps, 377)

    def test_rejects_reordered_checkpoint_members(self):
        groups = self.groups[:-2] + list(reversed(self.groups[-2:]))
        with self.assertRaises(ValueError):
            fixed_checkpoint_prefix(self.rows, groups, self.steps, 377)

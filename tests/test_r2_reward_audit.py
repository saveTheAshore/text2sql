import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from posttrain.r2_reward_audit import FIXTURES, build_instances, replay, score_case, strict_reward, summarize
from runtime.sql_execution import QueryResult, SQLExecutionTimeout


class BinaryRewardTests(unittest.TestCase):
    def test_reward_requires_all_cases_and_never_grants_partial_credit(self):
        for cases, expected in (([1], 1), ([1, 1], 1), ([1, 0], 0), ([0, 1], 0), ([0, 0], 0)):
            with self.subTest(cases=cases):
                actual = strict_reward(cases)
                self.assertIs(type(actual), int)
                self.assertEqual(actual, expected)
        for cases in ([], [0.5], [True], [2]):
            with self.subTest(invalid=cases), self.assertRaises(ValueError):
                strict_reward(cases)

    def test_nonstop_timeout_and_unavailable_reference(self):
        with TemporaryDirectory() as temporary:
            path = build_instances(Path(temporary), FIXTURES)["base"]
            sql = "SELECT COUNT(*) FROM orders"
            complete = QueryResult(("count",), ((2,),), False)
            with patch("posttrain.r2_reward_audit.execute_sql") as execute:
                for reason in ("length", "input_error"):
                    failed = score_case(path, sql, reason, sql, complete)
                    self.assertEqual((failed["status"], failed["reward"]), (reason, 0))
                execute.assert_not_called()
                execute.side_effect = SQLExecutionTimeout
                failed = score_case(path, sql, "stop", sql, complete)
                self.assertEqual((failed["status"], failed["reward"]), ("timeout", 0))
            with self.assertRaises(ValueError):
                score_case(path, sql, "stop", sql, QueryResult(("count",), (), True))

    def test_replay_catches_false_positive_and_all_wrong_advantages(self):
        report = replay()
        self.assertEqual(report["violations"], [])
        summary = summarize(report, FIXTURES)
        self.assertEqual(summary["roles"], {"attack": 28, "control": 14, "guard": 8})
        self.assertEqual(len(summary["by_attack_category"]), 5)
        self.assertEqual(summary["base_only"]["wrong_attacks_rewarded"], 22)
        self.assertEqual(summary["base_only"]["all_wrong_groups_with_positive_advantage"], 3)
        strict = summary["both_fixture_cases"]
        self.assertEqual(strict["correct_controls_rewarded"], 14)
        self.assertEqual(strict["wrong_attacks_rewarded"], 0)
        self.assertEqual(strict["invalid_guards_rewarded"], 0)
        self.assertEqual(strict["all_wrong_groups_with_positive_advantage"], 0)
        self.assertEqual(strict["all_wrong_groups_with_positive_reward"], 0)
        self.assertEqual(strict["wrong_positive_advantage_slots"], 0)
        self.assertEqual(strict["mixed_groups"], 14)
        for group in report["groups"]:
            values = group["strict_reward"]
            if not any(group["expected_rewards"]):
                self.assertEqual(values["rewards"], [0] * len(group["candidates"]))
                self.assertEqual(values["advantages"], [0.0] * len(group["candidates"]))
            elif set(group["expected_rewards"]) == {0, 1}:
                self.assertAlmostEqual(sum(values["advantages"]), 0.0)
                for reward, value in zip(values["rewards"], values["advantages"], strict=True):
                    self.assertEqual(value > 0, bool(reward))

    def test_archived_replay_matches_fresh_execution(self):
        expected = json.loads((FIXTURES / "replay.json").read_text())
        self.assertEqual(replay(), expected)


if __name__ == "__main__":
    unittest.main()

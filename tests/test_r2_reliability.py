from collections import Counter
import json
import unittest

from posttrain.r1_bird_audit import read_jsonl
from posttrain.r1_bird_score import advantage
from posttrain.r2_reliability import R1, R2, fixture_replay, screen_group, sql_tokens


REFERENCE = "SELECT COUNT(*) FROM orders WHERE status = 'paid'"


def candidate(sql, reward, status=None, bird_reward=None, *, executable=True, finish="stop"):
    return {"sql": sql, "reward": reward, "bird_reward": reward if bird_reward is None else bird_reward,
            "status": status or ("correct" if reward else "different_result"),
            "sql_executable": executable, "finish_reason": finish}


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.positive = candidate(REFERENCE, 1)
        self.unproven = candidate("SELECT 30", 1)
        self.negative = candidate("SELECT COUNT(*) FROM orders", 0)
        self.timeout = candidate(REFERENCE, 0, "timeout", executable=False)

    def test_token_identity_preserves_literals_and_identifiers(self):
        self.assertEqual(sql_tokens(REFERENCE), sql_tokens(REFERENCE + "; -- comment"))
        self.assertEqual(sql_tokens(REFERENCE), sql_tokens(REFERENCE.replace("SELECT ", "SELECT  ")))
        self.assertNotEqual(sql_tokens(REFERENCE), sql_tokens(REFERENCE.replace("'paid'", "'PAID'")))
        self.assertNotEqual(sql_tokens(REFERENCE), sql_tokens(REFERENCE.replace("'paid'", '"paid"')))
        self.assertIsNone(sql_tokens(REFERENCE + "; SELECT 1"))

    def test_mask_before_advantage(self):
        rows = [self.positive, self.unproven, self.negative, self.timeout]
        output = screen_group(rows, REFERENCE, "verified", reference_complete=True)
        self.assertEqual(output["rewards"], [1, None, 0, None])
        self.assertEqual(output["mask"], [True, False, True, False])
        plus, minus = advantage([1, 0])
        self.assertEqual(output["advantages"], [plus, 0.0, minus, 0.0])

    def test_unverified_reference_and_no_contrast_skip_group(self):
        rows = [self.positive, self.negative]
        for review, complete in (("reference_error", True), ("unresolved", True),
                                 ("unreviewed", True), ("verified", False)):
            with self.subTest(review=review, complete=complete):
                result = screen_group(rows, REFERENCE, review, reference_complete=complete)
                self.assertEqual(result["rewards"], [None, None])
                self.assertEqual(result["mask"], [False, False])
                self.assertEqual(result["advantages"], [0.0, 0.0])
        result = screen_group(rows, REFERENCE, "verified", reference_complete=True, disputed_indices=[0])
        self.assertEqual(result["rewards"], [None, 0])
        self.assertEqual(result["skip"], "no_valid_contrast")
        self.assertEqual(result["mask"], [False, False])
        self.assertEqual(result["advantages"], [0.0, 0.0])

    def test_comparator_conflict_and_invalid_execution(self):
        rows = [self.positive, candidate("SELECT 30", 1, bird_reward=0),
                candidate(REFERENCE, 0, "truncated"), candidate("", 0, "length", executable=False, finish="length")]
        result = screen_group(rows, REFERENCE, "verified", reference_complete=True)
        self.assertEqual(result["rewards"], [1, None, None, 0])
        self.assertEqual(result["mask"], [True, False, False, True])

    def test_r2_2_replay_and_archive(self):
        result = fixture_replay()
        self.assertEqual(result, json.loads((R2 / "fixture_replay.json").read_text()))
        self.assertEqual(result["failures"], [])
        self.assertEqual(result["eligibility_by_role"]["attack"], {"0": 6, "masked": 22})
        self.assertEqual(result["eligibility_by_role"]["control"], {"1": 7, "masked": 7})
        self.assertEqual(result["all_wrong_groups_with_positive_advantage"], 0)
        for group in result["groups"]:
            for reward, active, value in zip(group["expected_rewards"], group["mask"], group["advantages"], strict=True):
                if not active:
                    self.assertEqual(value, 0.0)
                if reward == 0:
                    self.assertLessEqual(value, 0)

    def test_independent_stop_and_old_review_overlap(self):
        freeze = json.loads((R2 / "freeze.json").read_text())
        decision = json.loads((R2 / "decision.json").read_text())
        history = json.loads((R2 / "historical_replay.json").read_text())
        assigned = freeze["inventory"]["already_allocated_databases"]
        self.assertEqual(sum(map(len, assigned.values())), 69)
        self.assertEqual(len(set().union(*map(set, assigned.values()))), 69)
        self.assertEqual(freeze["inventory"]["independent_database_count"], 0)
        self.assertEqual(decision["independent_blind_audit"], "not_run")
        self.assertFalse(decision["fixed_grpo"])
        self.assertFalse(any(history["necessary_count_checks"].values()))
        self.assertEqual((history["mixed_questions"], history["mixed_databases"]), (3, 2))
        self.assertEqual(history["screened_rewards"], {"positive": 13, "negative": 416, "masked": 83})

        # Post-screen diagnostic overlap only. This is the exposed R1-6 audit,
        # and has no authority to satisfy the independent audit requirement.
        keys = read_jsonl(R1 / "holdout/blind_review_key.jsonl")
        judgments = {row["review_id"]: row["verdict"] for row in read_jsonl(R1 / "holdout/blind_judgments.jsonl")}
        lookup = {(row["sample_id"], row["candidate_index"]): judgments[row["review_id"]] for row in keys}
        positive = Counter()
        for sample_id, group in history["screened_groups"].items():
            for index, value in enumerate(group["rewards"]):
                if value == 1:
                    positive[lookup.get((sample_id, index), "unreviewed")] += 1
        self.assertEqual(positive, {"equivalent": 13})


if __name__ == "__main__":
    unittest.main()

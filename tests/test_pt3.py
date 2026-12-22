import unittest

from posttrain import pt3
from posttrain import pt3_replay as replay
from runtime.sql_execution import QueryResult


def result(*rows, truncated=False):
    columns = tuple(str(i) for i in range(len(rows[0])))
    return QueryResult(columns, rows, truncated)


class PT3PlanTests(unittest.TestCase):
    def test_plan_uses_disjoint_database_halves_and_round_robins_remainder(self):
        eligible = {
            f"{db:02}:{i:03}": (f"{db:02}", str(i))
            for db in range(28) for i in range(24)
        }
        plan = pt3.make_plan(eligible)
        self.assertEqual(plan, pt3.make_plan(dict(reversed(list(eligible.items())))))
        diag, held, train = (plan[group]["batches"] for group in ("diagnostic", "holdout", "train"))
        self.assertEqual((len(diag), len(held), len(train)), (8, 8, 64))
        for batches in (diag, held, train):
            self.assertTrue(all(len(batch) == 8 for batch in batches))
        self.assertTrue(plan["diagnostic"]["by_database"].keys().isdisjoint(plan["holdout"]["by_database"]))
        used = [key for batch in diag + held + train for key in batch]
        self.assertEqual(len(used), len(set(eligible[key] for key in used)))
        self.assertEqual(set(eligible) - set(used), set(plan["unused_eligible"]))
        training = [key for batch in train for key in batch]
        self.assertEqual([eligible[key][0] for key in training[:28]], plan["shuffled_databases"])

    def test_shortfall_duplicate_and_round_down(self):
        with self.assertRaisesRegex(ValueError, "repeated same-database SQL"):
            pt3.make_plan({"a": ("db", "select 1"), "b": ("db", "select 1")})
        eligible = {f"{db}:{i}": (db, str(i)) for db in ("a", "b") for i in range(64)}
        with self.assertRaisesRegex(ValueError, "diagnostic needs 64"):
            pt3.make_plan({"a": ("db", "select 1")})
        with self.assertRaisesRegex(ValueError, "fewer than 8 training"):
            pt3.make_plan(eligible)
        eligible.update({f"a:{i}": ("a", str(i)) for i in range(64, 75)})
        plan = pt3.make_plan(eligible)
        self.assertEqual(len(plan["train"]["batches"]), 1)
        self.assertEqual(len(plan["unused_eligible"]), 3)

    def test_order_and_time_screen_applies_inside_subqueries(self):
        for sql in (
            "SELECT * FROM t ORDER BY x", "SELECT * FROM t LIMIT 1",
            "SELECT * FROM (SELECT * FROM t LIMIT 1)",
            "SELECT ROW_NUMBER() OVER () FROM t", "SELECT x FROM t LIMIT 2 OFFSET 1",
        ):
            with self.subTest(sql=sql):
                self.assertEqual(pt3.order_exclusion(sql), "ordering_limit_or_window")
        for sql in ("SELECT CURRENT_DATE", "SELECT random()", "SELECT group_concat(x) FROM t"):
            with self.subTest(sql=sql):
                self.assertEqual(pt3.order_exclusion(sql), "time_or_unstable_function")
        self.assertIsNone(pt3.order_exclusion("SELECT t.Time FROM t"))
        self.assertIsNone(pt3.order_exclusion("SELECT a FROM t UNION SELECT b FROM t"))


class PT3ReplayTests(unittest.TestCase):
    def setUp(self):
        self.failure = replay.Observation(0)
        self.one = replay.Observation(0, result((1,)))
        self.two = replay.Observation(0, result((2,)))
        self.correct = replay.Observation(1, result((3,)))
        self.gold = ("SELECT a FROM t",) * 8

    def test_shared_ties_and_each_seed_preserve_quota_with_all_equal_rewards(self):
        repeated = replay.Candidate(self.correct, 7)
        candidates = [(repeated,) * 6] * 8
        for seed in replay.REPLAY_SEEDS:
            permutation = replay.tie_order(seed, 0)
            self.assertEqual(permutation, replay.tie_order(seed, 0))
            expected = tuple(6 if i in permutation[:4] else 2 for i in range(8))
            outcomes = replay.replay_batch(candidates, self.gold, permutation)
            for rule, outcome in outcomes.items():
                self.assertEqual(outcome["group_sizes"], (4,) * 8 if rule == "fixed" else expected)
                self.assertEqual(outcome["completions"], 32)
                self.assertEqual(outcome["generated_tokens"], 224)
                self.assertEqual(outcome["mixed_groups"], 0)

    def test_execution_boosts_complete_distinct_results_above_other_same_scores(self):
        truncated = replay.Observation(0, result((2,), truncated=True))
        prefixes = [
            (self.failure, self.failure), (self.one, truncated), (self.correct, self.failure),
            (self.one, self.one), (self.two, self.two), (self.one, self.two),
            (self.correct, self.one), (self.two, self.failure),
        ]
        allocation = replay.allocate(prefixes, self.gold, tuple(range(8)))
        self.assertEqual(allocation["random"], (6, 6, 6, 6, 2, 2, 2, 2))
        self.assertEqual(allocation["variance"], (6, 6, 6, 2, 2, 2, 6, 2))
        self.assertEqual(allocation["without_execution"], (6, 6, 2, 6, 6, 2, 2, 2))
        self.assertEqual(allocation["execution"], (6, 6, 2, 6, 2, 6, 2, 2))

    def test_execution_agreement_uses_row_order_column_permutation_and_duplicates(self):
        first = replay.Observation(0, result((1, "a"), (2, "b"), (2, "b")))
        permuted = replay.Observation(0, result(("b", 2), ("b", 2), ("a", 1)))
        fewer = replay.Observation(0, result((1, "a"), (2, "b")))
        prefixes = [(self.failure, self.failure)] * 6 + [(first, permuted), (first, fewer)]
        tie_order = tuple(range(8))
        allocation = replay.allocate(prefixes, self.gold, tie_order)
        self.assertEqual(allocation["execution"], (6, 6, 6, 2, 2, 2, 2, 6))
        ordered_sql = (*self.gold[:6], "SELECT a FROM t ORDER BY a", self.gold[7])
        allocation = replay.allocate(prefixes, ordered_sql, tie_order)
        self.assertEqual(allocation["execution"], (6, 6, 2, 2, 2, 2, 6, 6))

    def test_replacing_last_four_rewards_results_and_lengths_cannot_change_allocation(self):
        prefix = (replay.Candidate(self.one, 1), replay.Candidate(self.two, 1))
        before = [prefix + (replay.Candidate(self.failure, 2),) * 4] * 8
        after = [prefix + (replay.Candidate(self.correct, 11),) * 4] * 8
        order = replay.tie_order(42, 0)
        original = replay.replay_batch(before, self.gold, order)
        changed = replay.replay_batch(after, self.gold, order)
        for rule in original:
            self.assertEqual(original[rule]["group_sizes"], changed[rule]["group_sizes"])
            self.assertEqual(original[rule]["mixed_groups"], 0)
            self.assertEqual(changed[rule]["mixed_groups"], 8 if rule == "fixed" else 4)
            self.assertEqual(changed[rule]["completions"], 32)
            self.assertEqual(original[rule]["generated_tokens"], 48)
            self.assertEqual(changed[rule]["generated_tokens"], 192)
        with self.assertRaisesRegex(ValueError, "two-candidate prefixes"):
            replay.allocate([tuple(c.observation for c in group) for group in after], self.gold, order)


if __name__ == "__main__":
    unittest.main()

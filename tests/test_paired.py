import unittest

from evaluation.paired import paired_report


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.members = [{"sample_id": str(i), "database": {"db_id": db}} for i, db in enumerate("aaab")]

    def records(self, statuses):
        return [
            {"sample_id": m["sample_id"], "db_id": m["database"]["db_id"],
             "status": "correct" if ok else "different_result", "prompt_sha256": "prompt" + m["sample_id"]}
            for m, ok in zip(self.members, statuses, strict=True)
        ]

    def test_cluster_bootstrap_keeps_all_rows_and_the_draw_denominator(self):
        left, right = self.records([0, 0, 0, 1]), self.records([1, 1, 1, 0])
        result = paired_report(self.members, left, right[::-1])
        self.assertEqual(result, paired_report(self.members[::-1], left, right))
        self.assertEqual(result["baseline"], {"correct": 1, "ex": .25, "macro_ex": .5})
        self.assertEqual(result["candidate"], {"correct": 3, "ex": .75, "macro_ex": .5})
        self.assertEqual(result["delta_pp"], 50)
        self.assertEqual(result["ci95_pp"], [-100, 100])
        self.assertEqual(result["transitions"], {"both_wrong": 0, "improved": 3, "regressed": 1, "both_correct": 0})

    def test_ties_and_one_database(self):
        rows = self.records([0, 0, 1, 1])
        result = paired_report(self.members, rows, rows)
        self.assertEqual(result["ci95_pp"], [0, 0])
        self.assertEqual(result["transitions"]["both_wrong"], 2)
        self.assertIsNone(paired_report(self.members[:3], rows[:3], rows[:3])["ci95_pp"])

    def test_rejects_shared_omissions_duplicates_and_unpaired_runs(self):
        rows = self.records([0, 0, 1, 1])
        with self.assertRaises(ValueError):
            paired_report(self.members, rows[:3], rows[:3])
        with self.assertRaises(ValueError):
            paired_report(self.members, rows, rows + rows[:1])
        for key in ("sample_id", "db_id", "prompt_sha256", "status"):
            other = [{**rows[0], key: "changed"}, *rows[1:]]
            with self.subTest(key=key), self.assertRaises(ValueError):
                paired_report(self.members, rows, other)

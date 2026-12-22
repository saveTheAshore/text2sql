import unittest
from posttrain.sft_generate import prepare, trim
from posttrain.sft_report import cohort, paraphrases, strip_fence


class SftEvalTests(unittest.TestCase):
    def test_only_left_padding_is_masked(self):
        ids, mask = prepare([{"input_ids": [4, 3]}, {"input_ids": [3]}], 3)
        self.assertEqual(ids.tolist(), [[4, 3], [3, 3]])
        self.assertEqual(mask.tolist(), [[1, 1], [0, 1]])

    def test_trim_at_first_eos_and_preserve_length(self):
        self.assertEqual(trim([1, 151645, 151643, 151643]), ([1, 151645], "stop"))
        self.assertEqual(trim([2, 151643]), ([2, 151643], "stop"))
        self.assertEqual(trim([1] * 256), ([1] * 256, "length"))
        with self.assertRaises(ValueError):
            trim([1, 1])

    def test_strict_diagnostic(self):
        sql = "```sql\nSELECT 1\n```"
        self.assertEqual(strip_fence(sql), "SELECT 1")
        for raw in [sql + "\n", sql + "\n" + sql, "Note " + sql, sql.replace("sql", "SQL")]:
            self.assertEqual(strip_fence(raw), raw)

    def test_paraphrases_and_cohorts_are_fixed(self):
        members = [{"question": q, "reference_sql": "SELECT 1"} for q in ("a", "b", "c")]
        base = [{"db_id": db, "markdown_fence": flag, "status": status, "sql_executable": True}
                for db, flag, status in (("db", True, "validation_error"), ("db", False, "correct"),
                                         ("other", False, "different_result"))]
        candidates = [dict(row, status="correct", markdown_fence=False) for row in base]
        self.assertEqual(paraphrases(members, base)["one"], 1)
        self.assertEqual(paraphrases(members, candidates)["both"], 1)
        self.assertEqual(cohort(base, candidates)["base_fence"]["correct"], 1)

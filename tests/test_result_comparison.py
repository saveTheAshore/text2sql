import unittest

from evaluation.result_comparison import compare_results, compare_spider_suite
from runtime.sql_execution import QueryResult


def result(*rows, width=2, truncated=False):
    return QueryResult(tuple(f"column_{i}" for i in range(width)), rows, truncated)


class ResultComparisonTests(unittest.TestCase):
    def test_spider_reorders_columns_and_preserves_row_multiplicity(self):
        reference = result((1, "a"), (2, "b"), (1, "a"))
        self.assertTrue(compare_results("spider", result(("b", 2), ("a", 1), ("a", 1)), reference,
                                        reference_sql="SELECT x, y FROM t"))
        self.assertFalse(compare_results("spider", result(("b", 2), ("a", 1), ("b", 2)), reference,
                                         reference_sql="SELECT x, y FROM t"))

    def test_spider_column_permutation_preserves_values_within_each_row(self):
        reference = result((1, 1), (2, 2))
        self.assertFalse(compare_results("spider", result((1, 2), (2, 1)), reference,
                                         reference_sql="SELECT x, y FROM t"))

    def test_spider_gold_order_applies_with_column_permutation(self):
        reference = result((1, "a"), (2, "b"))
        sql = "SELECT x, y FROM (SELECT x, y FROM t ORDER BY x)"
        self.assertTrue(compare_results("spider", result(("a", 1), ("b", 2)), reference, reference_sql=sql))
        self.assertFalse(compare_results("spider", result(("b", 2), ("a", 1)), reference, reference_sql=sql))

    def test_bird_compares_sets_of_rows_with_exact_values(self):
        reference = result(("a", 0.1), ("b", None), ("a", 0.1))
        sql = "SELECT x, y FROM t ORDER BY x"
        self.assertTrue(compare_results("bird", result(("b", None), ("a", 0.1)), reference, reference_sql=sql))
        self.assertFalse(compare_results("bird", result(("b", None), ("a", 0.100000001)), reference, reference_sql=sql))
        self.assertFalse(compare_results("bird", result((None, "b"), (0.1, "a")), reference, reference_sql=sql))

    def test_empty_results_are_distinct_from_a_row_of_nulls(self):
        sql = "SELECT x FROM t"
        for dataset in ("spider", "bird"):
            with self.subTest(dataset=dataset):
                self.assertTrue(compare_results(dataset, result(width=1), result(width=1), reference_sql=sql))
                self.assertFalse(compare_results(dataset, result((None,), width=1), result(width=1), reference_sql=sql))

    def test_unified_reference_decodes_blob_and_checks_truncation(self):
        reference = {"status": "ok", "columns": ["blob", "number"],
                     "rows": [[{"type": "blob", "hex": "00ff"}, {"type": "nonfinite", "value": "+inf"}]]}
        sql = "SELECT x, y FROM t"
        prediction = result((b"\x00\xff", float("inf")))
        self.assertTrue(compare_results("spider", prediction, reference, reference_sql=sql))
        self.assertFalse(compare_results("spider", result(*prediction.rows, truncated=True), reference, reference_sql=sql))
        self.assertIsNone(compare_results("spider", prediction, {"status": "error"}, reference_sql=sql))

    def test_spider_suite_requires_all_instances(self):
        sql = "SELECT x, y FROM t"
        reference = result((1, 2))
        passed = (result((2, 1)), reference)
        failed = (result((2, 2)), reference)
        missing = (result((1, 2)), {"status": "not_executed"})
        self.assertTrue(compare_spider_suite([passed, passed], reference_sql=sql))
        self.assertFalse(compare_spider_suite([passed, missing, failed], reference_sql=sql))
        self.assertIsNone(compare_spider_suite([passed, missing], reference_sql=sql))
        self.assertIsNone(compare_spider_suite([], reference_sql=sql))

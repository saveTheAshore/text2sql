import unittest

from evaluation.report import build_report, exact_match, schema_link_match


class EvaluationReportTests(unittest.TestCase):
    def test_metrics_use_independent_denominators(self):
        report = build_report([
            {"status": "correct", "dataset": "bird", "difficulty": "easy", "exact_match": True,
             "json_output": '{"sql":"SELECT 1"}', "schema_link_match": True,
             "inference_latency_ms": 20, "repair_rounds": 0},
            {"status": "truncated", "dataset": "bird", "difficulty": "hard", "exact_match": False,
             "json_output": '{"result":NaN}', "schema_link_match": False,
             "inference_latency_ms": 50, "repair_rounds": 2},
            {"status": "validation_error", "dataset": "spider", "security_case": True, "security_blocked": True},
            {"status": "different_result", "dataset": "spider", "security_case": True, "security_blocked": False},
            {"status": "reference_error"},
            {"status": "timeout", "security_case": True},
        ])
        overall = report["overall"]
        for metric, passed, evaluated in (
            ("execution_accuracy", 1, 5), ("valid_sql_rate", 3, 5), ("exact_match", 1, 2),
            ("json_format_accuracy", 1, 2), ("schema_linking_accuracy", 1, 2), ("security_block_rate", 1, 2),
        ):
            with self.subTest(metric=metric):
                self.assertEqual(overall[metric], {"value": passed / evaluated, "passed": passed, "evaluated": evaluated})
        self.assertEqual(overall["inference_latency_ms"], {"evaluated": 2, "mean": 35, "p95": 50})
        self.assertEqual(overall["repair_rounds"], {"evaluated": 2, "mean": 1, "distribution": {0: 1, 2: 1}})
        self.assertEqual(overall["failure_types"], {"different_result": 1, "reference_error": 1,
                                                   "timeout": 1, "truncated": 1, "validation_error": 1})
        self.assertEqual(report["by_dataset"]["bird"]["total"], 2)
        self.assertEqual(report["by_difficulty"]["easy"]["execution_accuracy"]["value"], 1)

    def test_legacy_records_preserve_missing_measurements(self):
        result = build_report([{"status": "correct", "sql": "select id FROM t;", "gold_sql": "SELECT id FROM t"}])["overall"]
        self.assertEqual(result["exact_match"]["value"], 1)
        for name in ("json_format_accuracy", "schema_linking_accuracy", "security_block_rate"):
            self.assertEqual(result[name], {"value": None, "passed": 0, "evaluated": 0})
        self.assertIsNone(result["inference_latency_ms"]["mean"])
        self.assertIsNone(result["repair_rounds"]["mean"])

    def test_exact_match_preserves_literals_and_requires_one_query(self):
        reference = "SELECT name FROM `Products` WHERE name = 'Pen'"
        self.assertTrue(exact_match("SELECT NAME from \"products\" where name = 'Pen'; -- note", reference))
        self.assertFalse(exact_match(reference.replace("'Pen'", "'pen'"), reference))
        self.assertFalse(exact_match(reference + "; SELECT 2", reference))

    def test_schema_links_resolve_ctes_and_detect_changed_columns(self):
        schema = {"orders": {"id": "INTEGER", "customer_id": "INTEGER"}}
        reference = "SELECT orders.id FROM orders"
        self.assertTrue(schema_link_match("WITH items AS (SELECT id FROM orders) SELECT id FROM items", reference, schema))
        self.assertFalse(schema_link_match("SELECT customer_id FROM orders", reference, schema))
        self.assertIsNone(schema_link_match("SELECT COUNT(*) FROM orders", "SELECT COUNT(*) FROM unknown_table", schema))

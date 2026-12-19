import json
import unittest

from posttrain.spider import LOCK, check_isolation, load_split, partition, verify


def sample(record, db, question, sql="SELECT 1", status="ok"):
    origin = record.split(":")[0]
    split = "train" if origin.startswith("train") else origin
    return {
        "source": {"dataset": "spider", "revision": "v1", "split": split, "record_id": record},
        "sample_id": f"spider/v1/{split}/{record}",
        "database": {"db_id": db, "sha256": f"hash-{db}"},
        "language": "en",
        "question": question,
        "reference_sql": sql,
        "reference_result": {"status": status},
    }


class SpiderPartitionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            sample("train_spider:0", "a", "Count voters?"),
            sample("train_spider:1", "b", "List customers"),
            sample("dev:0", "c", "List players"),
            sample("test:0", "d", "List singers"),
            sample("test:1", "d", "Count singers", "SELECT 2"),
        ]

    def split(self):
        return partition(self.rows, {"test:0"}, feedback_count=1)

    def test_database_split_is_deterministic_and_only_uses_native_train(self):
        self.rows += [
            sample("train_others:1", "z", "How many?"),
            sample("train_spider:2", "a", "Names of voters", "SELECT 3"),
        ]
        parts, excluded = self.split()
        self.assertEqual(excluded["train_others"], 1)
        self.assertEqual(len(parts["sft"]) + len(parts["feedback"]), 3)
        self.rows.reverse()
        self.assertEqual(self.split()[0], parts)

    def test_excludes_question_leaks_and_keeps_evaluation_paraphrases(self):
        self.rows += [
            sample("train_spider:2", "b", "ＬＩＳＴ  players!"),
            sample("train_spider:3", "a", "count VOTERS"),
            sample("train_spider:4", "a", "broken reference", status="error"),
            sample("test:2", "d", "All singer names", "select  1;"),
            sample("test:3", "d", "List Singers?", "SELECT 3"),
            sample("test:4", "d", "Number of singers", "SELECT 2"),
            sample("test:5", "d", "bad gold", status="error"),
            sample("train_spider:5", "b", "Bad gold!"),
        ]
        parts, excluded = self.split()
        self.assertEqual(excluded["train_eval_question"], 2)
        self.assertEqual(excluded["train_reference"], 1)
        self.assertEqual(excluded["train_repeat_question"], 1)
        self.assertEqual(excluded["test_overlap"], 2)
        self.assertEqual(excluded["test_seen"], 1)
        self.assertEqual(excluded["test_reference"], 1)
        self.assertEqual([r["source"]["record_id"] for r in parts["reserve"]], ["test:1", "test:4"])

    def test_rejects_renamed_database_copy_or_database_id_reuse(self):
        for key in ("db_id", "sha256"):
            with self.subTest(key=key):
                parts, _ = self.split()
                db = parts["dev"][0]["database"]
                original = db[key]
                db[key] = parts["sft"][0]["database"][key]
                with self.assertRaises(ValueError):
                    check_isolation(parts)
                db[key] = original

    def test_rejects_foreign_source_or_wrong_origin(self):
        for field, value in (("dataset", "bird"), ("split", "test")):
            with self.subTest(field=field):
                row = sample("train_spider:2", "a", "New question")
                row["source"][field] = value
                self.rows.append(row)
                with self.assertRaisesRegex(ValueError, "Unexpected source"):
                    self.split()
                self.rows.pop()

    def test_missing_historical_id_fails(self):
        with self.assertRaisesRegex(ValueError, "Legacy test"):
            partition(self.rows, {"test:7"}, feedback_count=1)

    def test_unknown_partition_and_changed_manifest_fail(self):
        with self.assertRaises(ValueError):
            load_split("train")
        for field in ("members_sha256", "rows"):
            report = json.loads(LOCK.read_text())
            report["splits"]["feedback"][field] = None
            with self.assertRaisesRegex(ValueError, "changed"):
                verify(report)

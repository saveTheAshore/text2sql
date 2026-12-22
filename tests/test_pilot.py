import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from data.convert_datasets import sha256_file
from posttrain import pilot, pilot_queries as q
from posttrain.pilot_instances import build_instances


class MutationTests(unittest.TestCase):
    def test_families_independent(self):
        tree = q.parse("SELECT count(*) FROM a JOIN b ON a.id=b.id WHERE a.x>1")
        before = q.render(tree)
        edits = dict(q.known(tree))
        self.assertEqual(set(edits), {"remove", "distinct", "boundary"})
        self.assertIn("a.x >= 1", edits["boundary"])
        self.assertIn("a.x > 1", edits["distinct"])
        held = q.held(tree, {"b": ["id", "other_id"]}, {"a": ["x"]})
        self.assertEqual([f for f, _ in held], ["aggregate"] * 2 + ["join"] * 2)
        self.assertIn("other_id", held[2][1])
        self.assertEqual(before, q.render(tree))
        self.assertNotIn("TRUE", q.control(tree))

    def test_skip_unstable(self):
        for sql in ["select random()", "select x from t order by x", "select x from t limit 1",
                    "select x from t union select x from u", "select current_timestamp"]:
            self.assertIsNotNone(q.skip_reason(q.parse(sql)), sql)

    def test_weighted_coverage_and_exact_random_baseline(self):
        coverage = [("a", ["z"]), ("a", ["z"]), ("a", ["b"]), ("b", ["c", "d"])]
        self.assertEqual(q.choose(["d", "z", "b", "c"], coverage), ["c", "z"])
        self.assertEqual(q.choose(["z", "b", "c"], []), ["b", "c"])
        with self.assertRaises(ValueError):
            q.choose(["c", "c"], [])
        self.assertAlmostEqual(q.random_expectation(list("abcd"), ["a"]), .5)
        self.assertAlmostEqual(q.random_expectation(list("abcd"), ["a", "b"]), 5 / 6)

    def test_gate(self):
        cases = [dict(family=("join", "aggregate")[i % 2], db=i % 4, greedy=i < 12, random=.30)
                 for i in range(30)]
        self.assertEqual(pilot.gate(cases, 50, 0), "greedy")
        for sample, controls, rejected in [(cases[:29], 50, 0), (cases, 49, 0), (cases, 50, 1),
                                           ([dict(c, db=0) for c in cases], 50, 0),
                                           ([dict(c, family="join") for c in cases], 50, 0)]:
            self.assertTrue(pilot.gate(sample, controls, rejected).startswith("stop"))
        self.assertEqual(pilot.gate([dict(c, random=.35) for c in cases], 50, 0), "random")
        self.assertEqual(pilot.gate([dict(c, greedy=0, random=.1) for c in cases], 50, 0),
                         "stop_low_recall")


class InstanceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name, "original.sqlite")
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
            CREATE TABLE a (id INTEGER PRIMARY KEY, x TEXT UNIQUE, y TEXT, z INT NOT NULL);
            CREATE TABLE b (id INTEGER PRIMARY KEY, a_id INT REFERENCES a(id));
            INSERT INTO a VALUES (1,'a','A',1),(2,'b','B',2),(3,'c','C',3),(4,'d','D',4);
            INSERT INTO b VALUES (1,1),(2,2),(3,3),(4,4),(5,99);
            """)
        self.original = sha256_file(self.path)

    def test_integrity_and_replay(self):
        with TemporaryDirectory() as first, TemporaryDirectory() as second:
            paths, log = build_instances(self.path, Path(first))
            replay, log2 = build_instances(self.path, Path(second))
            self.assertEqual(log, log2)
            self.assertEqual(paths.keys(), replay.keys())
            self.assertGreaterEqual(len(paths), 2)
            self.assertEqual(log[0]["source_orphans"], 1)
            for path in paths.values():
                with closing(sqlite3.connect(path)) as db:
                    self.assertFalse(db.execute("pragma foreign_key_check").fetchall())
                    self.assertFalse(db.execute("select * from a where z is null").fetchall())
                    for i, x in db.execute("select id,x from a"):
                        self.assertEqual(x, "abcd"[i - 1])
        self.assertEqual(self.original, sha256_file(self.path))

    def test_separation_and_witness(self):
        rows = [{"database": {"path": str(self.path), "sha256": self.original},
                 "source": {"record_id": "demo"}, "reference_sql": "SELECT COUNT(*) FROM a",
                 "reference_result": {"status": "ok", "columns": ["COUNT(*)"], "rows": [[4]]}}]
        with patch.object(q, "held", side_effect=AssertionError("early access")):
            frozen, _ = pilot.run_db(rows)
        with patch.object(q, "choose", side_effect=AssertionError("reselection")):
            scores, _ = pilot.run_db(rows, frozen)
        item = scores["rows"]["demo"]
        self.assertEqual(item["control"], {"hits": [], "errors": {}})
        self.assertEqual(item["cases"][0]["status"], "confirmed")
        self.assertTrue(item["cases"][0]["witness"]["hits"])
        self.assertEqual(self.original, sha256_file(self.path))
        frozen["pool"].pop()
        with self.assertRaises(ValueError):
            pilot.run_db(rows, frozen)

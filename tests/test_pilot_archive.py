"""Verify the frozen pilot without rerunning selection or opening a Spider database."""

from collections import Counter
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import unittest

from posttrain.pilot import digest, summarize
from posttrain.pilot_queries import choose
from posttrain.spider import LOCK

ARCHIVE = Path(__file__).resolve().parents[1] / "evaluation/baselines/r0-2"


class ArchiveTests(unittest.TestCase):
    def test_frozen_pilot(self):
        def read(name):
            return json.loads((ARCHIVE / (name + ".json")).read_text())

        plan, selection, scores = map(read, ("manifest", "select", "score"))
        self.assertEqual(digest([plan, selection]), (ARCHIVE / "seal.txt").read_text().strip())
        self.assertEqual(sha256(LOCK.read_bytes()).hexdigest(), plan["spider"])
        databases = json.loads(LOCK.read_text())["splits"]["sft"]["databases"]
        ordered = sorted(databases, key=lambda d: sha256(("pilot:42:" + d).encode()).digest())
        self.assertEqual([r["db"] for r in plan["members"]], ordered[:16])
        self.assertEqual(set(selection), set(ordered[:16]))
        self.assertEqual(set(scores), set(ordered[8:16]))
        self.assertEqual(sum(len(r["ids"]) for r in plan["members"]), 255)
        signal = Counter()
        for member in plan["members"]:
            db = member["db"]
            frozen = selection[db]
            self.assertEqual(set(frozen["rows"]), {i.split("/")[-1] for i in member["ids"]})
            pool = {i["hash"] for i in frozen["pool"] if "hash" in i}
            self.assertLessEqual(len(pool), 8)
            eligible = {k: v for k, v in frozen["rows"].items() if "skip" not in v}
            for item in eligible.values():
                self.assertTrue(set(item["pool"]) <= pool)
                self.assertTrue(all(m["family"] in {"boundary", "distinct", "remove"} for m in item["known"]))
                coverage = [(m["family"], m["hits"]) for m in item["known"]
                            if "hits" in m and not m["errors"]]
                self.assertEqual(choose(item["pool"], coverage), item["selected"])
            if db not in scores:
                continue
            audit = {i["hash"] for i in scores[db]["audit"] if "hash" in i}
            self.assertTrue(pool.isdisjoint(audit))
            self.assertEqual(set(eligible), set(scores[db]["rows"]))
            for key, entry in scores[db]["rows"].items():
                item = eligible[key]
                n = len(item["pool"])
                informative = any(0 < len(m.get("hits", [])) < n for m in item["known"])
                signal["questions"] += informative
                for case in entry["cases"]:
                    self.assertIn(case["family"], {"aggregate", "join"})
                    if case["status"] != "confirmed":
                        continue
                    signal["cases"] += informative
                    self.assertTrue(set(case["witness"]["hits"]) <= audit)
                    self.assertTrue(case["witness"]["hits"])
                    hits = set(case["hits"])
                    self.assertTrue(hits <= set(item["pool"]))
                    self.assertEqual(case["greedy"], int(bool(set(item["selected"]) & hits)))
                    self.assertAlmostEqual(case["random"], 1 - comb(n - len(hits), 2) / comb(n, 2))
        self.assertEqual(signal, {"questions": 27, "cases": 1})
        report = summarize(scores)
        self.assertEqual(report, read("report"))
        self.assertEqual(report["statuses"], {"confirmed": 23, "already_detected": 93, "unresolved": 28})
        self.assertEqual(report["decision"], "stop_insufficient_or_unsafe")

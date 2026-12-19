"""Compare predictions on the same examples, resampling entire databases together."""

from collections import Counter, defaultdict
from random import Random
from statistics import fmean, quantiles

from posttrain.protocol import STATUSES


BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 42


def _index(records: list[dict], expected: dict[str, str]) -> dict[str, dict]:
    indexed = {}
    for row in records:
        key = row["sample_id"]
        if key in indexed or key not in expected or row["db_id"] != expected[key]:
            raise ValueError(f"Duplicate, unexpected or mismatched sample: {key}")
        if row["status"] not in STATUSES or not row["prompt_sha256"]:
            raise ValueError(f"Invalid prediction for {key}")
        indexed[key] = row
    if indexed.keys() != expected.keys():
        raise ValueError("Missing predictions")
    return indexed


def paired_report(members: list[dict], baseline: list[dict], candidate: list[dict]) -> dict:
    """Report micro EX and its paired difference in percentage points."""
    expected = {r["sample_id"]: r["database"]["db_id"] for r in members}
    if not expected or len(expected) != len(members):
        raise ValueError("Expected nonempty, unique split membership")
    left, right = _index(baseline, expected), _index(candidate, expected)
    groups = defaultdict(Counter)
    changes = Counter()
    transitions = {
        (False, False): "both_wrong", (False, True): "improved",
        (True, False): "regressed", (True, True): "both_correct",
    }
    for key, db in expected.items():
        a, b = left[key], right[key]
        if a["prompt_sha256"] != b["prompt_sha256"]:
            raise ValueError(f"Prompt mismatch: {key}")
        before, after = a["status"] == "correct", b["status"] == "correct"
        groups[db].update(total=1, baseline=int(before), candidate=int(after))
        changes[transitions[before, after]] += 1

    per_db = dict(sorted(groups.items()))
    totals = sum(groups.values(), Counter())
    n = len(members)
    result = {
        "total": n,
        "by_database": per_db,
        "transitions": {name: changes[name] for name in transitions.values()},
        "delta_pp": 100 * (totals["candidate"] - totals["baseline"]) / n,
        "ci95_pp": None,
    }
    for side in ("baseline", "candidate"):
        result[side] = {
            "correct": totals[side], "ex": totals[side] / n,
            "macro_ex": fmean(g[side] / g["total"] for g in per_db.values()),
        }

    # Each draw has the same number of clusters, but its question count can vary.
    if len(per_db) > 1:
        rng = Random(BOOTSTRAP_SEED)
        pairs = [(g["candidate"] - g["baseline"], g["total"]) for g in per_db.values()]
        deltas = []
        for _ in range(BOOTSTRAP_DRAWS):
            diff, count = zip(*rng.choices(pairs, k=len(pairs)))
            deltas.append(100 * sum(diff) / sum(count))
        bounds = quantiles(deltas, n=40, method="inclusive")
        result["ci95_pp"] = [bounds[0], bounds[-1]]
    return result

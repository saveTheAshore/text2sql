"""Build blinded BIRD reward review packets and evaluate the frozen R1-6 gates."""

from collections import Counter, defaultdict
import json
from random import Random

from posttrain.r1_bird_score import advantage


VERDICTS = {"equivalent", "model_error", "reference_error", "unresolved"}


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return list(map(json.loads, stream))


def candidate_key(row):
    return row["sample_id"], row["candidate_index"]


def fixed_groups(predictions):
    groups = defaultdict(list)
    for row in predictions:
        if row["candidate_index"] < 4:
            groups[row["sample_id"]].append(row)
    if any([row["candidate_index"] for row in group] != list(range(4)) for group in groups.values()):
        raise ValueError("Fixed groups must contain exactly the first four candidates in order")
    return groups


def audit_packet(predictions, samples, corrections=()):
    selected = defaultdict(set)
    original = fixed_groups(predictions)
    corrected = fixed_groups(predictions)
    corrections = set(corrections)
    for sample_id, group in corrected.items():
        corrected[sample_id] = [dict(row, reward=0) if candidate_key(row) in corrections else row for row in group]
    sampling = {}
    original_mixed = {key for key, group in original.items() if len({row["reward"] for row in group}) == 2}

    def draw(label, pool, limit, random=None):
        chosen = (random or Random(42)).sample(pool, min(limit, len(pool)))
        sampling[label] = {"pool": len(pool), "drawn": len(chosen),
                           "probability": len(chosen) / len(pool) if pool else 0.0}
        return chosen

    for version, groups in (("original", original), ("corrected", corrected)):
        if version == "corrected" and not corrections:
            continue
        fixed = [row for group in groups.values() for row in group]
        positives = [row for row in fixed if row["reward"] == 1]
        negatives = [row for row in fixed if row["reward"] == 0 and row["sql_executable"]]
        random = Random(42)
        for stratum, pool in (("positive", positives), ("executable_negative", negatives)):
            label = f"{version}_{stratum}"
            for row in draw(label, pool, 50, random):
                selected[candidate_key(row)].add(label)
        mixed_ids = [key for key, group in groups.items() if len({row["reward"] for row in group}) == 2]
        label = f"{version}_mixed"
        if version == "corrected":
            for key in draw("corrected_new_mixed", [key for key in mixed_ids if key not in original_mixed], 32):
                for row in groups[key]:
                    selected[candidate_key(row)].add("corrected_new_mixed")
        for key in draw(label, mixed_ids, 32):
            for row in groups[key]:
                selected[candidate_key(row)].add(label)
    for key in corrections:
        selected[key].add("correction_check")

    indexed = {candidate_key(row): row for row in predictions}
    keys = sorted(selected)
    Random(42).shuffle(keys)
    # The reviewer sees only the question, schema and SQL. Labels live in a separate key.
    packet, mapping = [], []
    for index, key in enumerate(keys):
        sample = samples[key[0]]
        review_id = f"blind-{index:03d}"
        packet.append({"review_id": review_id, "question": sample["question"],
                       "schema": sample["schema"], "sql": indexed[key]["sql"]})
        mapping.append({"review_id": review_id, "sample_id": key[0], "candidate_index": key[1],
                        "strata": sorted(selected[key])})
    return packet, mapping, sampling


def reviewed_advantages(predictions, mapping, judgments, corrections=()):
    groups = fixed_groups(predictions)
    corrections = set(corrections)
    judgments = {row["review_id"]: row["verdict"] for row in judgments}
    if set(judgments) != {row["review_id"] for row in mapping} or set(judgments.values()) - VERDICTS:
        raise ValueError("Missing or invalid blind judgments")
    result = {}
    all_advantages = {}
    all_mixed = {}
    for version in ("original", "corrected"):
        if version == "corrected" and not corrections:
            continue
        scores = {key: [0 if version == "corrected" and candidate_key(row) in corrections else row["reward"]
                        for row in group] for key, group in groups.items()}
        advantages = {key: advantage(rewards) for key, rewards in scores.items()}
        positives, negatives, mixed_verdicts = Counter(), Counter(), Counter()
        mixed, flagged = set(), set()
        positive_error_mass, negative_error_mass = 0.0, 0.0
        positive_mass, negative_mass = 0.0, 0.0
        for row in mapping:
            key, index = candidate_key(row)
            verdict = judgments[row["review_id"]]
            if f"{version}_positive" in row["strata"]:
                positives[verdict] += 1
            if f"{version}_executable_negative" in row["strata"]:
                negatives[verdict] += 1
            if f"{version}_mixed" not in row["strata"]:
                continue
            mixed.add(key)
            value = advantages[key][index]
            mixed_verdicts[f"{verdict}_{'positive' if value > 0 else 'negative' if value < 0 else 'zero'}"] += 1
            if value > 0:
                positive_mass += value
                if verdict != "equivalent":
                    flagged.add(key)
                if verdict == "model_error":
                    positive_error_mass += value
            elif value < 0:
                negative_mass -= value
                if verdict == "equivalent":
                    negative_error_mass -= value
        mixed_ids = [key for key, reward in scores.items() if len(set(reward)) == 2]
        all_advantages[version] = advantages
        all_mixed[version] = set(mixed_ids)
        database_count = len({groups[key][0]["db_id"] for key in mixed_ids})
        positive_flags = positives.total() - positives["equivalent"]
        result[version] = {
            "mixed_questions": len(mixed_ids), "mixed_databases": database_count,
            "reviewed_positives": positives, "reviewed_executable_negatives": negatives,
            "flagged_positives": positive_flags, "reviewed_mixed_questions": len(mixed),
            "mixed_questions_with_flagged_positive_advantage": len(flagged),
            "mixed_verdicts_by_advantage": mixed_verdicts,
            "confirmed_wrong_positive_advantage_mass": positive_error_mass,
            "confirmed_equivalent_negative_advantage_mass": negative_error_mass,
            "reviewed_positive_advantage_mass": positive_mass, "reviewed_negative_advantage_mass": negative_mass,
            "passes_fixed_gate": (len(mixed_ids) >= 16 and database_count >= 4 and positives.total() == 50
                                  and positive_flags <= 2 and len(mixed) >= 16 and len(flagged) <= 1),
        }
    if corrections:
        result["correction"] = correction_comparison(mapping, judgments, all_advantages, all_mixed)
    return result


def correction_comparison(mapping, judgments, advantages, mixed):
    before, after = advantages["original"], advantages["corrected"]
    scopes = {"all_reviewed_fixed": [row for row in mapping if row["candidate_index"] < 4]}
    for row in scopes["all_reviewed_fixed"]:
        for label in row["strata"]:
            scopes.setdefault(label, []).append(row)
    comparisons = {}
    for label, rows in scopes.items():
        reasons = {"wrong_positive": ("model_error", 1), "equivalent_negative": ("equivalent", -1)}
        for metric, (verdict, direction) in reasons.items():
            old, new = [], []
            total_old = total_new = 0
            for row in rows:
                key, index = candidate_key(row)
                left, right = before[key][index] * direction, after[key][index] * direction
                total_old += max(left, 0)
                total_new += max(right, 0)
                if judgments[row["review_id"]] == verdict:
                    old.append(left)
                    new.append(right)
            mass_old = sum(value for value in old if value > 0)
            mass_new = sum(value for value in new if value > 0)
            comparisons.setdefault(label, {})[metric] = {
                "before_count": sum(value > 0 for value in old), "after_count": sum(value > 0 for value in new),
                "before_mass": mass_old, "after_mass": mass_new,
                "before_share": mass_old / total_old if total_old else None,
                "after_share": mass_new / total_new if total_new else None,
                "to_zero": sum(a > 0 and b == 0 for a, b in zip(old, new, strict=True)),
            }
    demotions = Counter(judgments[row["review_id"]] for row in mapping if "correction_check" in row["strata"])
    retained = len(mixed["original"] & mixed["corrected"])
    fraction = retained / len(mixed["original"]) if mixed["original"] else 0.0
    error = comparisons["all_reviewed_fixed"]["wrong_positive"]
    return {"same_candidates": comparisons, "demoted_verdicts": demotions,
            "retained_original_mixed": retained, "retained_fraction": fraction,
            "new_mixed": len(mixed["corrected"] - mixed["original"]),
            "passes_diagnostic_gate": (error["after_mass"] < error["before_mass"]
                                       and fraction >= .8 and demotions["equivalent"] == 0)}

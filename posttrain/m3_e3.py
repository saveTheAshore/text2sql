"""Replay E3 penalties and add bounded, ordered sampling rounds to GRPO."""

import argparse
from collections import Counter
from itertools import islice, product
from pathlib import Path

from data.convert_datasets import sha256_file
from posttrain.m1_baseline import read_json, read_rows, save_json, save_rows
from posttrain.m3_grpo import CANDIDATES, group_advantages, update_if_active
from posttrain.r1_bird_score import advantage


SHORT_QUESTIONS = 24
MAX_REFILL_ROUNDS = 2
LOOP_LIMIT_SECONDS = 420
REWARDS = {"correct": 1.0, "different_result": 0.0, "validation_error": -0.1,
           "execution_error": -0.1, "timeout": -0.1, "truncated": -0.1,
           "length": -0.1, "input_error": -0.1}


def tiered_advantages(candidates):
    reason, binary = group_advantages(candidates)
    rewards = [REWARDS[row["status"]] for row in candidates]
    if any((reward == 1) != bool(row["reward"]) for reward, row in zip(rewards, candidates, strict=True)):
        raise ValueError("Tiered reward changed execution correctness")
    if reason is not None:
        return reason, rewards, binary
    values = advantage(rewards)
    if any((value > 0) != (reward == 1) for reward, value in zip(rewards, values, strict=True)):
        raise ValueError("Incorrect candidate advantage sign")
    return reason, rewards, values


def sampling_rounds(first, pool, active, target, max_refills, time_remaining):
    """Consume fresh questions in order, using the active count after each round."""
    questions = first
    for index in range(max_refills + 1):
        if not questions:
            return "pool_exhausted"
        yield index, questions
        if len(active) >= target:
            return "target_reached"
        if not time_remaining():
            return "time_budget"
        if index == max_refills:
            return "refill_limit"
        questions = tuple(islice(pool, target - len(active)))


def replay(e2, out):
    report = read_json(e2 / "report.json")
    source = e2 / "groups.jsonl"
    if (sha256_file(source) != report["groups_sha256"]
            or report["rollout_batches_by_backend"] != {"transformers": report["plan"]["batches"]}):
        raise ValueError("Replay requires the formal Transformers E2 groups")
    groups = read_rows(source)
    members = read_rows(e2 / "members.jsonl")
    if (sha256_file(e2 / "members.jsonl") != report["members_sha256"]
            or [row["sample_id"] for row in groups] != [row["sample_id"] for row in members]):
        raise ValueError("E2 replay groups do not match the frozen question order")
    counts, slots = Counter(), Counter()
    replayed = []
    changed = wrong_positive = 0
    for group in groups:
        candidates = group["candidates"]
        if group["reference_issue"]:
            reason, rewards, values = "reference_unavailable", [], []
        else:
            reason, rewards, values = tiered_advantages(candidates)
            if group_advantages(candidates) != (group["skip"], group["advantages"]):
                raise ValueError("E2 binary advantage replay differs")
        if reason != group["skip"]:
            raise ValueError("E3 changed the E2 group filter")
        counts[reason or "active"] += 1
        slots.update(str(reward) for reward in rewards)
        wrong_positive += sum(reward != 1 and value > 0 for reward, value in zip(rewards, values, strict=True))
        changed += values != group["advantages"]
        replayed.append({"sample_id": group["sample_id"], "batch": group["batch"], "skip": reason,
                         "statuses": [row["status"] for row in candidates],
                         "binary_advantages": group["advantages"], "tiered_rewards": rewards, "advantages": values})

    for statuses in product(("correct", "different_result", "timeout"), repeat=CANDIDATES):
        candidates = [{"status": status, "reward": int(status == "correct"), "risk": None} for status in statuses]
        tiered_advantages(candidates)
    # Exercise the real scheduler and update gate on discarded E2 groups.
    discarded = iter([row for row in replayed if row["skip"] is not None])
    active, rounds = [], []
    for index, rows in sampling_rounds(tuple(islice(discarded, 4)), discarded, active, 4, 2, lambda: True):
        rounds.append([row["sample_id"] for row in rows])
        active.extend(row for row in rows if row["skip"] is None)
    attempted_updates = []
    metrics = update_if_active(active, lambda rows: attempted_updates.append(rows))
    if metrics or attempted_updates or list(map(len, rounds)) != [4, 4, 4] or len(set(sum(rounds, []))) != 12:
        raise ValueError("Empty adaptive batch did not stop without an optimizer update")

    out.mkdir(parents=True, exist_ok=False)
    save_rows(out / "groups.jsonl", replayed)
    save_json(out / "report.json", {"e2_groups_sha256": report["groups_sha256"], "groups": dict(counts),
              "tiered_reward_slots": dict(slots), "groups_with_changed_advantages": changed,
              "incorrect_positive_advantages": wrong_positive, "exhaustive_reward_patterns": 3 ** CANDIDATES,
              "empty_batch": {"round_sample_ids": rounds, "optimizer_updates": len(attempted_updates)}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("e2", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replay(args.e2, args.out)

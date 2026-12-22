"""Frozen per-batch allocation and candidate accounting for PT3."""

from dataclasses import dataclass
from random import Random

from evaluation.result_comparison import compare_results
from posttrain.protocol import DECODE
from runtime.sql_execution import QueryResult


BATCH_SIZE = 8
PREFIX_SIZE = 2
FIXED_SIZE = 4
EXPANDED_SIZE = 6
EXPANDED_QUESTIONS = 4
BATCH_COMPLETIONS = BATCH_SIZE * FIXED_SIZE
MAX_NEW_TOKENS = DECODE["max_new_tokens"]
REPLAY_SEEDS = range(100)


@dataclass(frozen=True)
class Observation:
    reward: int
    result: QueryResult | None = None

    def __post_init__(self):
        if self.reward not in (0, 1):
            raise ValueError("Expected binary execution reward")
        if self.reward and (self.result is None or self.result.truncated):
            raise ValueError("A positive reward requires a complete execution result")


@dataclass(frozen=True)
class Candidate:
    observation: Observation
    generated_tokens: int  # Includes EOS when emitted, excludes padding.

    def __post_init__(self):
        if type(self.generated_tokens) is not int or not 1 <= self.generated_tokens <= MAX_NEW_TOKENS:
            raise ValueError("Invalid generated token count")


def tie_order(seed: int, batch_index: int) -> tuple[int, ...]:
    """Share one independently seeded permutation across all rules in a batch."""
    indices = list(range(BATCH_SIZE))
    Random(f"pt3-replay:{seed}:{batch_index}").shuffle(indices)
    return tuple(indices)


def allocate(prefixes, reference_sqls, permutation) -> dict[str, tuple[int, ...]]:
    """Return prefix lengths in batch order. The allocator accepts only two observations per question."""
    if (len(prefixes) != BATCH_SIZE or len(reference_sqls) != BATCH_SIZE
            or any(len(prefix) != PREFIX_SIZE for prefix in prefixes)
            or sorted(permutation) != list(range(BATCH_SIZE))):
        raise ValueError("Expected eight two-candidate prefixes, gold SQLs and one tie permutation")

    mixed = []
    execution_priority = []
    for (first, second), sql in zip(prefixes, reference_sqls, strict=True):
        is_mixed = first.reward != second.reward
        mixed.append(is_mixed)
        if is_mixed:
            execution_priority.append(2)
        elif (first.result is not None and second.result is not None
              and not first.result.truncated and not second.result.truncated
              and compare_results("spider", first.result, second.result, reference_sql=sql) is False):
            execution_priority.append(0)
        else:
            execution_priority.append(1)

    def sizes(ranked):
        selected = set(ranked[:EXPANDED_QUESTIONS])
        return tuple(EXPANDED_SIZE if index in selected else PREFIX_SIZE for index in range(BATCH_SIZE))

    return {
        "fixed": (FIXED_SIZE,) * BATCH_SIZE,
        "random": sizes(permutation),
        "variance": sizes(sorted(permutation, key=lambda index: not mixed[index])),
        "execution": sizes(sorted(permutation, key=execution_priority.__getitem__)),
        "without_execution": sizes(sorted(permutation, key=mixed.__getitem__)),
    }


def replay_batch(candidates, reference_sqls, permutation) -> dict[str, dict]:
    """Account for each selected completion, including repeats, using synthetic or archived candidates."""
    if len(candidates) != BATCH_SIZE or any(len(group) != EXPANDED_SIZE for group in candidates):
        raise ValueError("Replay requires all six candidates for each of eight questions")
    prefixes = [tuple(c.observation for c in group[:PREFIX_SIZE]) for group in candidates]
    summaries = {}
    for rule, sizes in allocate(prefixes, reference_sqls, permutation).items():
        groups = [group[:size] for group, size in zip(candidates, sizes, strict=True)]
        tokens = sum(c.generated_tokens for group in groups for c in group)
        mixed = sum(len({c.observation.reward for c in group}) == 2 for group in groups)
        summaries[rule] = {
            "group_sizes": sizes,
            "completions": sum(map(len, groups)),
            "generated_tokens": tokens,
            "mixed_groups": mixed,
        }
    return summaries

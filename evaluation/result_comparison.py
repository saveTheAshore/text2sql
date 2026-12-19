"""Compare complete SQLite results under the evaluation rules of each dataset."""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from math import isnan

from runtime.sql_execution import QueryResult


_DATASETS = {"spider", "bird"}
_NONFINITE = {"+inf": float("inf"), "-inf": float("-inf"), "nan": float("nan")}
_NAN = object()


def _decode_cell(value: object) -> object:
    if isinstance(value, dict):
        if value["type"] == "blob":
            return bytes.fromhex(value["hex"])
        if value["type"] == "nonfinite":
            return _NONFINITE[value["value"]]
        raise ValueError(f"Unknown serialized SQLite value: {value['type']}")
    return value


def _rows(rows: Iterable[Iterable[object]]) -> tuple[tuple[object, ...], ...]:
    return tuple(tuple(_NAN if isinstance(value, float) and isnan(value) else value for value in row) for row in rows)


def _unordered_with_column_permutation(prediction: tuple, reference: tuple) -> bool:
    if Counter(prediction) == Counter(reference):
        return True

    predicted_columns = tuple(zip(*prediction))
    expected_columns = tuple(zip(*reference))
    predicted_profiles = {i: Counter(column) for i, column in enumerate(predicted_columns)}
    candidates = []
    for column in expected_columns:
        profile = Counter(column)
        matches = tuple(i for i, values in predicted_profiles.items() if values == profile)
        if not matches:
            return False
        candidates.append(matches)

    def projection(rows: Sequence[tuple], indices: tuple[int, ...]) -> Counter:
        return Counter(tuple(row[i] for i in indices) for row in rows)

    # Check the joint distribution of every assigned prefix. Matching the
    # individual column distributions alone loses the correlation within rows.
    order = tuple(sorted(range(len(candidates)), key=lambda i: len(candidates[i])))
    expected_prefixes = [projection(reference, order[:size]) for size in range(1, len(order) + 1)]

    def matches_prefix(assigned: tuple[int, ...], used: set[int]) -> bool:
        depth = len(assigned)
        if depth == len(order):
            return True
        tried_columns = set()
        for index in candidates[order[depth]]:
            column = predicted_columns[index]
            if index in used or column in tried_columns:
                continue
            tried_columns.add(column)
            prefix = (*assigned, index)
            if projection(prediction, prefix) == expected_prefixes[depth] and matches_prefix(prefix, used | {index}):
                return True
        return False

    return matches_prefix((), set())


def compare_results(
    dataset: str,
    prediction: QueryResult,
    reference: QueryResult | Mapping,
    *,
    reference_sql: str,
) -> bool | None:
    """Return execution agreement, or None when the reference is unavailable.

    Accept an in-memory result or the unified sample's serialized reference result.
    A truncated prediction is always incorrect for an available reference.
    """
    if dataset not in _DATASETS:
        raise ValueError(f"Unknown execution comparison dataset: {dataset}")
    if isinstance(reference, Mapping):
        if reference["status"] != "ok":
            return None
        reference = QueryResult(
            tuple(reference["columns"]),
            tuple(tuple(_decode_cell(cell) for cell in row) for row in reference["rows"]),
            truncated=False,
        )
    if reference.truncated:
        return None
    width = len(reference.columns)
    if prediction.truncated:
        return False

    actual = _rows(prediction.rows)
    expected = _rows(reference.rows)
    if dataset == "bird":
        return set(actual) == set(expected)
    if not actual and not expected:
        return True
    if len(actual) != len(expected) or len(prediction.columns) != width:
        return False
    # The Spider test-suite evaluator determines ordering from the gold SQL text.
    if "order by" in reference_sql.lower():
        # Each column is a vector over the same ordered row positions.
        return Counter(zip(*actual)) == Counter(zip(*expected))
    return _unordered_with_column_permutation(actual, expected)


def compare_spider_suite(
    cases: Iterable[tuple[QueryResult, QueryResult | Mapping]],
    *,
    reference_sql: str,
) -> bool | None:
    """Require agreement for every supplied database instance of one Spider query."""
    available = False
    incomplete = False
    for prediction, reference in cases:
        decision = compare_results("spider", prediction, reference, reference_sql=reference_sql)
        if decision is False:
            return False
        available |= decision is True
        incomplete |= decision is None
    return True if available and not incomplete else None

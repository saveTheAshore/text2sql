"""Disjoint SQL mutation families and equal-budget selection for the CPU pilot."""

from collections import Counter
from fractions import Fraction
from itertools import combinations
import re

import sqlglot
from sqlglot import exp


def parse(sql):
    return sqlglot.parse_one(sql, read="sqlite")


def render(tree):
    return tree.sql(dialect="sqlite", comments=False)


def skip_reason(tree):
    if tree.find(exp.Order, exp.Limit, exp.Offset, exp.Window):
        return "ordering_or_limit"
    if re.search(r"\b(random(blob)?|current_(date|time|timestamp)|date|time|datetime|"
                 r"julianday|strftime|unixepoch|group_concat)\s*(\(|$|\s)", render(tree), re.I):
        return "time_or_unstable"
    if not isinstance(tree, exp.Select):
        return "compound"
    return None


def replace(tree, node, replacement):
    """Copy so that different mutations never accumulate in the gold AST."""
    clone = tree.copy()
    target = next(c for original, c in zip(tree.walk(), clone.walk()) if original is node)
    target.replace(replacement.copy())
    return render(clone)


def control(tree):
    # Preserve all rows even with NULL predicates.
    return render(tree.where("1 = 1", copy=True))


def known(tree):
    edits = []
    flip = {exp.GT: exp.GTE, exp.GTE: exp.GT, exp.LT: exp.LTE, exp.LTE: exp.LT}
    for node in tree.walk():
        if type(node) in flip:
            alt = flip[type(node)](this=node.this.copy(), expression=node.expression.copy())
            edits.append(("boundary", replace(tree, node, alt)))
        if isinstance(node, (exp.Where, exp.Having)):
            edits.append(("remove", replace(tree, node.this, exp.true())))
    other = tree.copy()
    other.set("distinct", None if tree.args.get("distinct") else exp.Distinct())
    edits.append(("distinct", render(other)))
    return capped(edits)


def capped(edits):
    counts = Counter()
    output = []
    for family, sql in dict.fromkeys(edits):
        if counts[family] < 2:
            output.append((family, sql))
            counts[family] += 1
    return output


def held(tree, columns, payload):
    """Generate only after the known-family selections have been sealed."""
    edits = []
    swaps = {exp.Sum: (exp.Avg, exp.Max), exp.Avg: (exp.Sum, exp.Min),
             exp.Min: (exp.Max, exp.Avg), exp.Max: (exp.Min, exp.Avg)}
    for agg in tree.find_all(exp.AggFunc):
        arg = agg.this
        if type(agg) in swaps:
            for kind in swaps[type(agg)]:
                edits.append(("aggregate", replace(tree, agg, kind(this=arg.copy()))))
        elif isinstance(agg, exp.Count):
            if isinstance(arg, exp.Star):
                # Compare row count to non-NULL and distinct counts of a payload column.
                scope = agg.find_ancestor(exp.Select)
                for table in scope.find_all(exp.Table):
                    if table.find_ancestor(exp.Select) is not scope:
                        continue
                    fields = payload.get(table.name.lower(), [])
                    if fields:
                        col = exp.column(fields[0], table=table.alias_or_name, quoted=True)
                        for expr in (col, exp.Distinct(expressions=[col.copy()])):
                            edits.append(("aggregate", replace(tree, agg, exp.Count(this=expr))))
                        break
            else:
                edits.append(("aggregate", replace(tree, agg, exp.Count(this=exp.Star()))))
    for join in tree.find_all(exp.Join):
        on = join.args.get("on")
        if not isinstance(on, exp.EQ) or not all(isinstance(n, exp.Column) for n in (on.this, on.expression)):
            continue
        # Mistakenly bind an endpoint to another ID in the same table.
        scope = join.find_ancestor(exp.Select)
        aliases = {t.alias_or_name.lower(): t.name.lower() for t in scope.find_all(exp.Table)
                   if t.find_ancestor(exp.Select) is scope}
        for side in (on.expression, on.this):
            table = aliases.get(side.table.lower())
            for col in columns.get(table, []):
                if col.lower() != side.name.lower() and col.lower().endswith("id"):
                    edits.append(("join", replace(tree, side, exp.column(col, table=side.table, quoted=True))))
        # A lost join predicate resulting in a Cartesian product.
        edits.append(("join", replace(tree, on, exp.true())))
    return capped(edits)


def choose(hashes, coverage):
    """Greedy weighted coverage. Each represented mutation family weighs one."""
    if len(set(hashes)) < 2:
        raise ValueError("need two distinct instances")
    counts = Counter(family for family, _ in coverage)
    todo = list(coverage)
    selected = []
    for _ in range(2):
        def rank(h):
            weight = sum(Fraction(1, counts[f]) for f, hits in todo if h in hits)
            return -weight, h

        best = min(set(hashes) - set(selected), key=rank)
        selected.append(best)
        todo = [(f, hits) for f, hits in todo if best not in hits]
    return selected


def random_expectation(hashes, hits):
    outcomes = [bool(set(pair) & set(hits)) for pair in combinations(hashes, 2)]
    return sum(outcomes) / len(outcomes)

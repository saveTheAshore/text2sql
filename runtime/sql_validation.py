"""Validate model-generated SQLite queries against a trusted schema."""

from contextlib import closing
from functools import cache
import sqlite3

from sqlglot import exp, parse
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope
from sqlglot.schema import MappingSchema


class SQLValidationError(ValueError):
    """The query does not satisfy the read-only SQL policy."""


@cache
def _sqlite_builtin_functions() -> frozenset[str]:
    # Use a fresh connection so user-defined functions cannot expand the policy.
    with closing(sqlite3.connect(":memory:")) as connection:
        return frozenset(
            name for name, builtin, *_ in connection.execute("PRAGMA function_list")
            if builtin and name != "load_extension"
        )


def _validate_compound_clauses(query: exp.Query) -> None:
    for compound in query.find_all(exp.SetOperation):
        for key in ("limit", "offset"):
            clause = compound.args.get(key)
            if clause and any(clause.find_all(exp.Column)):
                raise SQLValidationError(f"Compound {key.upper()} cannot reference columns")

        order = compound.args.get("order")
        if not order:
            continue

        # SQLite resolves compound ORDER BY terms against result columns
        # from any SELECT arm, including aliases in later arms.
        arms = [compound]
        projections = []
        while arms:
            arm = arms.pop().unnest()
            if isinstance(arm, exp.SetOperation):
                arms.extend((arm.expression, arm.this))
            elif isinstance(arm, exp.Select):
                projections.extend(arm.selects)
        aliases = {projection.alias.lower() for projection in projections if projection.alias}
        expressions = [projection.unalias() for projection in projections]
        for term in order.expressions:
            value = term.this
            if isinstance(value, exp.Collate):
                value = value.this
            if isinstance(value, exp.Column):
                if not value.table and value.name.lower() in aliases:
                    continue
                if any(
                    isinstance(output, exp.Column)
                    and value.name == output.name
                    and (not value.table or value.table == output.table)
                    for output in expressions
                ):
                    continue
            elif value in expressions:
                continue
            raise SQLValidationError(f"Unknown compound ORDER BY output: {value.sql()}")


def _sqlite_comparison_literals(query: exp.Query, sql: str, schema: dict[str, dict[str, str]]) -> None:
    """Account for SQLite double-quoted strings in the validation AST only."""
    names = {field.casefold() for table in schema.values() for field in table}
    names.update(alias.alias.casefold() for alias in query.find_all(exp.Alias))
    for column in list(query.find_all(exp.Column)):
        identifier = column.this
        if (column.table or not isinstance(identifier, exp.Identifier) or not identifier.quoted
                or column.arg_key != "expression"
                or not isinstance(column.parent, (exp.EQ, exp.NEQ, exp.Like, exp.LT, exp.LTE, exp.GT, exp.GTE))
                or column.name.casefold() in names):
            continue
        # SQLGlot marks backticks and brackets as quoted identifiers too.
        start = identifier.meta.get("start")
        if start is not None and sql[start] == '"':
            column.replace(exp.Literal.string(column.name))


def validate_sql(
    sql: str, schema: dict[str, dict[str, str]], *, sqlite_quoted_values: bool = False,
) -> str:
    """Return the original query if its AST and references pass validation.

    Schema maps trusted main-database table names to their columns and types.
    The SQLite executor must enforce read-only access independently.
    """
    try:
        statements = [
            node for node in parse(sql, read="sqlite")
            if node is not None and not isinstance(node, exp.Semicolon)
        ]
        if len(statements) != 1 or not isinstance(statements[0], (exp.Select, exp.SetOperation)):
            raise SQLValidationError("Expected one read-only SELECT query")

        query = statements[0]
        if query.find(exp.DDL, exp.DML, exp.Command, exp.Into, exp.Lock):
            raise SQLValidationError("Only read-only SELECT queries are allowed")
        if any(not select.expressions for select in query.find_all(exp.Select)):
            raise SQLValidationError("SELECT requires a result expression")

        for function in query.find_all(exp.Anonymous):
            if function.name.lower() not in _sqlite_builtin_functions():
                raise SQLValidationError(f"Function is not allowed: {function.name}")

        if sqlite_quoted_values and '"' in sql:
            _sqlite_comparison_literals(query, sql, schema)
        trusted_schema = MappingSchema(schema, dialect="sqlite")
        normalize_identifiers(query, dialect="sqlite")
        for scope in traverse_scope(query):
            for _, source in scope.selected_sources.values():
                if isinstance(source, exp.Table) and (
                    not isinstance(source.this, exp.Identifier)
                    or source.catalog
                    or source.db not in ("", "main")
                    or source.name not in trusted_schema.mapping
                ):
                    raise SQLValidationError(f"Table is not in the allowed schema: {source.sql()}")

        qualify(query, dialect="sqlite", schema=trusted_schema, infer_schema=False)
        _validate_compound_clauses(query)
    except (SqlglotError, RecursionError) as exc:
        raise SQLValidationError(str(exc)) from exc

    return sql.strip()

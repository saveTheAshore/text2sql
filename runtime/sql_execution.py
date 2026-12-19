"""Execute validated SQL with SQLite read-only access and resource limits."""

from contextlib import closing
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import sqlite3
from time import monotonic

from .sql_validation import validate_sql


class SQLExecutionError(RuntimeError):
    """SQLite could not execute the query or return its results."""


class SQLExecutionTimeout(SQLExecutionError):
    """The query exceeded its execution deadline."""


@dataclass(frozen=True)
class QueryResult:
    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]
    truncated: bool


def _read_schema(connection: sqlite3.Connection) -> dict[str, dict[str, str]]:
    tables = [
        name for _, name, kind, *_ in connection.execute("PRAGMA main.table_list")
        if kind == "table" and not name.startswith("sqlite_")
    ]
    return {
        table: dict(connection.execute(
            "SELECT name, type FROM pragma_table_xinfo(?, 'main') WHERE hidden != 1",
            (table,),
        ))
        for table in tables
    }


def execute_sql(
    database: str | Path,
    sql: str,
    *,
    timeout_seconds: float = 2.0,
    max_rows: int = 1000,
    sqlite_quoted_values: bool = False,
) -> QueryResult:
    """Run one query on regular tables in the main database.

    Return up to max_rows rows and indicate whether more rows were available.
    The database path is chosen by the caller. SQL validation errors propagate
    separately from SQLite execution errors.
    """
    if not isfinite(timeout_seconds) or not 0 < timeout_seconds <= 2_147_483:
        raise ValueError("timeout_seconds must be positive and fit SQLite's busy timeout")
    if type(max_rows) is not int or not 0 < max_rows < 2_147_483_647:
        raise ValueError("max_rows must be a positive integer below 2,147,483,647")

    uri = Path(database).resolve().as_uri() + "?mode=ro"
    deadline = monotonic() + timeout_seconds

    def remaining() -> float:
        seconds = deadline - monotonic()
        if seconds <= 0:
            raise SQLExecutionTimeout(f"SQL execution exceeded {timeout_seconds:g} seconds")
        return seconds

    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=timeout_seconds)) as connection:
            connection.set_progress_handler(lambda: monotonic() >= deadline, 1000)
            connection.execute("PRAGMA query_only = ON")
            connection.execute("PRAGMA trusted_schema = OFF")
            connection.execute("BEGIN")
            schema = _read_schema(connection)
            query = validate_sql(sql, schema, sqlite_quoted_values=sqlite_quoted_values)
            table_names = {name.lower() for name in schema}

            def authorize(action, name, detail, database_name, _source):
                if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
                    return sqlite3.SQLITE_OK
                if action == sqlite3.SQLITE_READ and database_name in ("main", None) and name.lower() in table_names:
                    return sqlite3.SQLITE_OK
                if action == sqlite3.SQLITE_FUNCTION and detail != "load_extension":
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY

            connection.execute(f"PRAGMA busy_timeout = {int(remaining() * 1000)}")
            connection.set_authorizer(authorize)
            with closing(connection.execute(query)) as cursor:
                columns = tuple(column[0] for column in cursor.description)
                rows = cursor.fetchmany(max_rows + 1)
            remaining()
    except sqlite3.Error as exc:
        remaining()
        raise SQLExecutionError(str(exc)) from exc

    return QueryResult(columns, tuple(rows[:max_rows]), truncated=len(rows) > max_rows)

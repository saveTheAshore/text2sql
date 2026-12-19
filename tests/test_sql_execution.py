import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from runtime.sql_execution import QueryResult, SQLExecutionTimeout, execute_sql
from runtime.sql_validation import SQLValidationError


class SQLExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = self.enterContext(TemporaryDirectory())
        self.database = Path(directory) / "test.sqlite"
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute("CREATE TABLE orders (order_id INTEGER PRIMARY KEY)")
            connection.executemany("INSERT INTO orders VALUES (?)", [(1,), (2,), (3,)])

    def test_non_read_only_statements_are_rejected(self) -> None:
        for sql in (
            "UPDATE orders SET order_id = 4 WHERE order_id = 1",
            "CREATE TABLE notes (note TEXT)",
            "PRAGMA user_version = 1",
        ):
            with self.subTest(sql=sql), self.assertRaises(SQLValidationError):
                execute_sql(self.database, sql)

        with closing(sqlite3.connect(self.database)) as connection:
            self.assertEqual(
                connection.execute("SELECT order_id FROM orders ORDER BY order_id").fetchall(),
                [(1,), (2,), (3,)],
            )
            self.assertEqual(
                connection.execute("SELECT name FROM sqlite_schema WHERE type = 'table'").fetchall(),
                [("orders",)],
            )
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone(), (0,))

    def test_multiple_statements_are_rejected_even_when_each_is_read_only(self) -> None:
        with self.assertRaises(SQLValidationError):
            execute_sql(self.database, "SELECT order_id FROM orders; SELECT COUNT(*) FROM orders;")

    def test_semicolon_inside_string_does_not_start_another_statement(self) -> None:
        result = execute_sql(self.database, "SELECT 'a;b' AS label;")
        self.assertEqual(result, QueryResult(("label",), (("a;b",),), truncated=False))

    def test_sqlite_interrupts_query_at_deadline_and_next_query_succeeds(self) -> None:
        sql = """
            WITH RECURSIVE series(n) AS (
                SELECT 1 UNION ALL SELECT n + 1 FROM series WHERE n < 10000000
            )
            SELECT SUM(n) FROM series
        """
        with self.assertRaises(SQLExecutionTimeout) as raised:
            execute_sql(self.database, sql, timeout_seconds=0.2)

        sqlite_error = raised.exception.__context__
        self.assertIsInstance(sqlite_error, sqlite3.OperationalError)
        self.assertEqual(sqlite_error.sqlite_errorcode, sqlite3.SQLITE_INTERRUPT)
        self.assertEqual(execute_sql(self.database, "SELECT COUNT(*) FROM orders").rows, ((3,),))

    def test_results_above_limit_are_truncated(self) -> None:
        result = execute_sql(self.database, "SELECT order_id FROM orders ORDER BY order_id", max_rows=2)
        self.assertEqual(result, QueryResult(("order_id",), ((1,), (2,)), truncated=True))

    def test_results_at_limit_are_not_truncated(self) -> None:
        result = execute_sql(self.database, "SELECT order_id FROM orders ORDER BY order_id", max_rows=3)
        self.assertEqual(result, QueryResult(("order_id",), ((1,), (2,), (3,)), truncated=False))

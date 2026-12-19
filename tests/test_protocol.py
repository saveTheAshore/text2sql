from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from posttrain.protocol import (
    DECODE, EXECUTION, MAX_INPUT, PromptTooLong, decode_completion, generation_config, make_prompt, score,
)
from runtime.schema_retrieval import SchemaIndex
from runtime.sql_execution import SQLExecutionTimeout, execute_sql
from runtime.sql_validation import SQLValidationError


class CharTokenizer:
    def encode(self, text, *, add_special_tokens):
        return list(map(ord, text))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        return list(map(ord, "\n".join(m["content"] for m in messages) + "\nAssistant:"))

    def decode(self, tokens, *, clean_up_tokenization_spaces):
        assert not clean_up_tokenization_spaces
        return "".join(map(chr, tokens))


def schema(extra=()):
    return SchemaIndex({"tables": [{
        "name": "t", "description": "", "primary_key": ["id"],
        "columns": [{"name": c, "data_type": "TEXT", "description": "", "nullable": True}
                    for c in ["id", "parent", *extra]],
        "foreign_keys": [
            {"columns": ["parent"], "referenced_table": "T", "referenced_columns": [field]}
            for field in ("ID", "missing")
        ],
    }]})


class PromptTests(unittest.TestCase):
    def test_only_valid_keys_and_complete_question(self):
        index = schema()
        self.assertEqual(index.omitted_foreign_keys, 1)
        prompt = make_prompt("Which parent?", index, CharTokenizer())
        self.assertEqual(prompt.schema_mode, "full")
        self.assertEqual([m["role"] for m in prompt.messages], ["system", "user"])
        text = prompt.messages[1]["content"]
        self.assertIn('PK ("id")', text)
        self.assertIn('FK ("parent") -> "t" ("id")', text)
        self.assertNotIn("missing", text)
        self.assertTrue(text.endswith("Question: Which parent?\nSQL:"))
        self.assertNotEqual(prompt.sha256, make_prompt("Which id?", index, CharTokenizer()).sha256)

    def test_bounded_fallback_never_truncates_question(self):
        index = schema(["x" * MAX_INPUT])
        prompt = make_prompt("Which parent?", index, CharTokenizer())
        self.assertEqual(prompt.schema_mode, "bm25")
        self.assertLessEqual(len(prompt.input_ids), MAX_INPUT)
        self.assertIn("Which parent?", prompt.messages[1]["content"])
        with self.assertRaises(PromptTooLong):
            make_prompt("q" * MAX_INPUT, index, CharTokenizer())

    def test_greedy_config_and_stop_boundaries(self):
        cfg = generation_config()
        self.assertFalse(cfg.do_sample)
        self.assertEqual((cfg.num_beams, cfg.num_return_sequences, cfg.repetition_penalty), (1, 1, 1.0))
        for eos in DECODE["eos_token_id"]:
            self.assertEqual(decode_completion([65, eos, 66], CharTokenizer()), ("A", "stop"))
            self.assertEqual(decode_completion([65] * 255 + [eos], CharTokenizer())[1], "stop")
        self.assertEqual(decode_completion([65] * 256, CharTokenizer())[1], "length")
        with self.assertRaises(ValueError):
            decode_completion([65], CharTokenizer())


class ScoreTests(unittest.TestCase):
    def setUp(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "tmp.sqlite"
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE t (name TEXT, city TEXT)")
            db.execute("INSERT INTO t VALUES ('Alice', 'Paris')")
        db.close()
        self.row = {
            "source": {"dataset": "spider"}, "sample_id": "dev:1",
            "database": {"path": str(path), "db_id": "t"},
            "reference_result": {"status": "ok", "columns": ["name"], "rows": [["Alice"]]},
            "reference_sql": "SELECT name FROM t WHERE city = 'Paris'",
        }

    def status(self, sql, reason="stop"):
        return score(self.row, sql, finish_reason=reason, prompt_sha256="test")["status"]

    def test_quoted_values_only_in_compatible_comparisons(self):
        sql = 'SELECT "name" FROM t WHERE "city" = "Paris"'
        with self.assertRaises(SQLValidationError):
            execute_sql(self.row["database"]["path"], sql)
        self.assertEqual(self.status(sql), "correct")
        self.assertEqual(self.status('SELECT name FROM t WHERE city LIKE "Pa%"'), "correct")
        self.assertEqual(self.status('SELECT name FROM t WHERE city = "name"'), "different_result")
        for invalid in ('"missing"', 't."missing"', '[missing]', '`missing`', 'missing'):
            with self.subTest(invalid=invalid):
                self.assertEqual(self.status(f"SELECT {invalid} FROM t"), "validation_error")
        for invalid in ('t."missing"', '[Paris]', '`Paris`', 'Paris'):
            self.assertEqual(self.status(f"SELECT name FROM t WHERE city = {invalid}"), "validation_error")

    def test_invalid_or_incomplete_outputs_never_score(self):
        sql = self.row["reference_sql"]
        for invalid in ("", f"```sql\n{sql}\n```", "DELETE FROM t", sql + "; SELECT 1"):
            self.assertEqual(self.status(invalid), "validation_error")
        self.assertEqual(self.status(sql, "length"), "length")
        self.assertEqual(self.status("", "input_error"), "input_error")
        self.assertEqual(self.status("SELECT abs(-9223372036854775808)"), "execution_error")
        with patch("posttrain.protocol.execute_sql", side_effect=SQLExecutionTimeout):
            self.assertEqual(self.status(sql), "timeout")
        with self.assertRaises(ValueError):
            self.status(sql, "unknown")
        self.row["reference_result"] = {"status": "error"}
        with self.assertRaises(ValueError):
            self.status(sql)

    def test_scoring_limit_includes_exactly_ten_thousand_rows(self):
        self.assertEqual(EXECUTION["max_rows"], 10_000)
        self.row["reference_result"]["rows"] = [[i] for i in range(1, 10_001)]
        sql = "WITH RECURSIVE s(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM s WHERE i < {}) SELECT i FROM s"
        self.assertEqual(self.status(sql.format(10000)), "correct")
        self.assertEqual(self.status(sql.format(10001)), "truncated")

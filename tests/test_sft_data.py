from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from posttrain.check_sft import audit_records
from posttrain.protocol import MAX_INPUT, Prompt
from posttrain.sft_data import Excluded, MAX_LENGTH, MAX_TARGET, encode, target_sql, training_rows


class Tokenizer:
    eos_token_id = 151645
    all_special_ids = [151643, 151644, 151645]

    def __init__(self, prefix, suffix=None):
        self.prefix = prefix
        self.suffix = suffix

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize and not add_generation_prompt and messages[-1]["role"] == "assistant"
        sql = list(map(ord, messages[-1]["content"]))
        return self.prefix + (sql + [self.eos_token_id, 10] if self.suffix is None else self.suffix)

    def decode(self, ids, *, clean_up_tokenization_spaces):
        return "".join(map(chr, ids))


class SftTests(unittest.TestCase):
    def setUp(self):
        self.schema = {"tables": [{"name": "t", "columns": [
            {"name": "city", "data_type": "TEXT"}, {"name": "home", "data_type": "TEXT"},
        ]}]}
        self.prompt = Prompt([], [151644, 1, 151645, 2], "full")

    def test_normalization_preserves_identifiers_escapes_and_literal_case(self):
        sql = """select "city" from t where city = "O'Neill" and "home" = "city";"""
        self.assertEqual(target_sql(sql, self.schema),
                         "SELECT \"city\" FROM t WHERE city = 'O''Neill' AND \"home\" = \"city\"")

    def test_ambiguous_joins_controls_and_non_queries_are_excluded(self):
        for sql, reason in [
            ("SELECT * FROM t JOIN u", "ast_roundtrip"),
            ("SELECT * FROM t WHERE city = 'a\tb'", "control_character"),
            ("SELECT 1; SELECT 2", "not_single_query"),
            ("DELETE FROM t", "not_single_query"),
        ]:
            with self.subTest(sql=sql), self.assertRaisesRegex(Excluded, reason):
                target_sql(sql, self.schema)

    def test_ignore_prompt_including_role_tokens_and_strip_only_template_newline(self):
        tokenizer = Tokenizer(self.prompt.input_ids)
        sql = "SELECT 1"
        data = encode(self.prompt, sql, tokenizer)
        answer = list(map(ord, sql)) + [tokenizer.eos_token_id]
        self.assertEqual(data["input_ids"], self.prompt.input_ids + answer)
        self.assertEqual(data["labels"], [-100] * 4 + answer)

    def test_limits_count_end_marker_and_do_not_truncate(self):
        prompt = Prompt([], [1] * MAX_INPUT, "full")
        tokenizer = Tokenizer(prompt.input_ids)
        self.assertEqual(len(encode(prompt, "a" * (MAX_TARGET - 1), tokenizer)["labels"]), MAX_LENGTH)
        with self.assertRaisesRegex(Excluded, "target_length"):
            encode(prompt, "a" * MAX_TARGET, tokenizer)
        with self.assertRaisesRegex(Excluded, "prompt_length"):
            encode(Prompt([], [1] * (MAX_INPUT + 1), "full"), "x", tokenizer)

    def test_rejects_prefix_drift_missing_eos_embedded_special_and_trailing_content(self):
        with self.assertRaisesRegex(ValueError, "prefix"):
            encode(self.prompt, "x", Tokenizer([0]))
        for suffix in ([120], [151645, 10], [120, 151643, 151645, 10], [120, 151645, 121], [121, 151645, 10]):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                encode(self.prompt, "x", Tokenizer(self.prompt.input_ids, suffix))

    def test_refuse_unverified_training_data(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "sft.jsonl"
        path.write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "manifest"):
            list(training_rows(path))

    def test_audit_distinguishes_sql_texts_and_counts_partial_and_full_label_loss(self):
        row = {"sample_id": "a", "prompt_sha256": "p1", "db_id": "db",
               "sql": "SELECT Price FROM products", "labels": [-100, -100, 2, 3]}
        other = dict(row, prompt_sha256="p2", sql="SELECT price FROM products", labels=[-100, 2, 3])
        short = dict(row, prompt_sha256="p3", db_id="db2", labels=[-100, 3])
        self.assertEqual(audit_records([row, other, short], limit=2), {
            "unique_prompts": 3, "sql_texts": 3, "normalized_sql": 2, "simulated_limit": 2,
            "clipped": 2, "fully_masked": 1, "lost_targets": 3,
        })
        with self.assertRaisesRegex(ValueError, "Repeated training prompt"):
            audit_records([row, dict(other, prompt_sha256="p1")])
        with self.assertRaisesRegex(ValueError, "No supervised tokens"):
            audit_records([dict(row, labels=[-100])])

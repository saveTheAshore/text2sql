"""Shared inputs, decoding and single-instance SQLite scoring for Spider."""

from dataclasses import dataclass
from hashlib import sha256
import json

from data.convert_datasets import ROOT
from evaluation.result_comparison import compare_results
from runtime.schema_retrieval import SchemaIndex
from runtime.sql_execution import SQLExecutionError, SQLExecutionTimeout, execute_sql
from runtime.sql_validation import SQLValidationError


MODEL = ROOT / "models/Qwen2.5-Coder-3B-Instruct"
SYSTEM = (
    "Write one read-only SQLite SELECT query that answers the question using only the given schema. "
    "Return only SQL, without Markdown or explanation. Use single quotes for string literals."
)
INFERENCE_DTYPE = "bfloat16"
MAX_INPUT = 3840
DECODE = {
    "do_sample": False, "num_beams": 1, "num_return_sequences": 1,
    "max_new_tokens": 256, "repetition_penalty": 1.0,
    "eos_token_id": [151645, 151643], "pad_token_id": 151643,
}
EXECUTION = {"timeout_seconds": 2.0, "max_rows": 10_000, "sqlite_quoted_values": True}
STATUSES = {
    "correct", "different_result", "input_error", "length", "validation_error",
    "execution_error", "timeout", "truncated",
}


def generation_config():
    """Use a fresh config so the checkpoint's sampling defaults cannot affect EX."""
    from transformers import GenerationConfig
    return GenerationConfig(**DECODE)


@dataclass(frozen=True)
class Prompt:
    messages: list[dict[str, str]]
    input_ids: list[int]
    schema_mode: str

    @property
    def sha256(self) -> str:
        return sha256(json.dumps(self.input_ids, separators=(",", ":")).encode()).hexdigest()


class PromptTooLong(ValueError):
    """The question and a non-empty schema cannot fit the input budget."""


def make_prompt(question: str, index: SchemaIndex, tokenizer) -> Prompt:
    """Only question and database metadata may influence the chat input."""
    def render(schema: str, mode: str) -> Prompt:
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"SQLite schema:\n{schema}\n\nQuestion: {question.strip()}\nSQL:"},
        ]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        return Prompt(messages, ids, mode)

    full = render(index.render_full(), "full")
    if len(full.input_ids) <= MAX_INPUT:
        return full

    # Leave a small margin for tokenizer merges at the two schema boundaries.
    budget = MAX_INPUT - len(render("", "empty").input_ids) - 8
    if budget > 0:
        schema = index.retrieve(
            question, count_tokens=lambda s: len(tokenizer.encode(s, add_special_tokens=False)),
            max_tokens=budget, max_tables=5,
        )
        reduced = render(schema.text, "bm25")
        if schema.text and len(reduced.input_ids) <= MAX_INPUT:
            return reduced
    raise PromptTooLong("Cannot fit schema and complete question")


def decode_completion(tokens: list[int], tokenizer) -> tuple[str, str]:
    """Decode generated tokens only. An EOS at the budget limit still counts as a stop."""
    limit = DECODE["max_new_tokens"]
    for i, token in enumerate(tokens[:limit]):
        if token in DECODE["eos_token_id"]:
            return tokenizer.decode(tokens[:i], clean_up_tokenization_spaces=False), "stop"
    if len(tokens) < limit:
        raise ValueError("Incomplete generation without an EOS or length stop")
    return tokenizer.decode(tokens[:limit], clean_up_tokenization_spaces=False), "length"


def score(row: dict, sql: str, *, finish_reason: str, prompt_sha256: str) -> dict:
    """Score one unedited completion. Callers must supply the actual stop reason."""
    if row["source"]["dataset"] != "spider" or row["reference_result"]["status"] != "ok":
        raise ValueError("Expected a locked Spider sample with a complete reference")
    if finish_reason not in {"stop", "length", "input_error"}:
        raise ValueError(f"Unknown finish reason: {finish_reason}")
    record = {
        "dataset": "spider", "sample_id": row["sample_id"], "db_id": row["database"]["db_id"],
        "prompt_sha256": prompt_sha256, "finish_reason": finish_reason, "sql": sql,
        "sql_executable": False, "status": finish_reason,
    }
    if finish_reason != "stop":
        return record
    try:
        actual = execute_sql(ROOT / row["database"]["path"], sql, **EXECUTION)
    except SQLValidationError:
        record["status"] = "validation_error"
    except SQLExecutionTimeout:
        record["status"] = "timeout"
    except SQLExecutionError:
        record["status"] = "execution_error"
    else:
        record["sql_executable"] = True
        if actual.truncated:
            record["status"] = "truncated"
        else:
            match = compare_results("spider", actual, row["reference_result"], reference_sql=row["reference_sql"])
            record["status"] = "correct" if match else "different_result"
    return record

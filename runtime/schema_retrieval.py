"""Rank structured SQLite Schema with BM25 and fit it to a token budget."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import re
import unicodedata

from rank_bm25 import BM25Plus


_HAN = r"\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af"
_TERMS = re.compile(rf"(?P<han>[{_HAN}]+)|(?:(?![{_HAN}])[^\W_])+")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SQLITE_CASE = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def _tokens(text: str) -> list[str]:
    text = _CAMEL_BOUNDARY.sub(" ", unicodedata.normalize("NFKC", text)).casefold()
    tokens = []
    for match in _TERMS.finditer(text):
        word = match.group()
        if match.group("han"):
            tokens.extend(word)
            tokens.extend(a + b for a, b in zip(word, word[1:]))
        else:
            tokens.append(word)
            if word.isascii() and word.isalpha() and word.endswith("s") and len(word) > 3:
                tokens.append(word[:-1])
    return tokens


def _identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _identifiers(names: tuple[str, ...]) -> str:
    return ", ".join(map(_identifier, names))


@dataclass(frozen=True)
class RetrievedSchema:
    text: str
    token_count: int
    columns_by_table: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class _ForeignKey:
    table: str
    columns: tuple[str, ...]
    target: str
    target_columns: tuple[str, ...]


class SchemaIndex:
    """Build once per database Schema and retrieve for individual questions."""

    def __init__(self, schema: dict):
        self._tables = {table["name"]: table for table in schema["tables"]}
        self._columns = {
            (name, column["name"]): column
            for name, table in self._tables.items()
            for column in table["columns"]
        }
        table_names = {name.translate(_SQLITE_CASE): name for name in self._tables}
        column_names = {name: {} for name in self._tables}
        for table, column in self._columns:
            column_names[table][column.translate(_SQLITE_CASE)] = column

        self._primary_keys = {}
        self._foreign_keys = []
        self._neighbors = {name: {} for name in self._tables}
        table_docs = []
        column_docs = []
        self._descriptions = {}
        for name, table in self._tables.items():
            primary_key = tuple(column_names[name].get(key.translate(_SQLITE_CASE)) for key in table["primary_key"])
            self._primary_keys[name] = primary_key if all(primary_key) else ()
            description = " ".join(table["description"].split())
            if description:
                self._descriptions[name, None] = description
            terms = _tokens(name) * 2 + _tokens(description)
            for column in table["columns"]:
                field = column["name"]
                description = " ".join(column["description"].split())
                if description:
                    self._descriptions[name, field] = description
                field_terms = _tokens(field) * 2 + _tokens(description)
                column_docs.append(field_terms)
                terms.extend(field_terms)
            table_docs.append(terms)

            for key in table["foreign_keys"]:
                target = table_names.get(key["referenced_table"].translate(_SQLITE_CASE))
                if target is None:
                    continue
                source_fields = tuple(column_names[name].get(field.translate(_SQLITE_CASE)) for field in key["columns"])
                target_fields = tuple(
                    column_names[target].get(field.translate(_SQLITE_CASE)) for field in key["referenced_columns"]
                )
                if not source_fields or len(source_fields) != len(target_fields) or not all(source_fields + target_fields):
                    continue
                self._foreign_keys.append(_ForeignKey(name, source_fields, target, target_fields))
                self._neighbors[name][target] = None
                self._neighbors[target][name] = None

        # Zero delta gives nonmatching documents zero scores, including single-table schemas.
        self._table_index = BM25Plus(table_docs, delta=0) if any(table_docs) else None
        self._column_index = BM25Plus(column_docs, delta=0) if any(column_docs) else None

    def _render(self, selection: dict[str, tuple[str, ...]], descriptions: set[tuple[str, str | None]]) -> str:
        lines = []
        for table, fields in selection.items():
            description = self._descriptions[table, None] if (table, None) in descriptions else ""
            lines.append(f"TABLE {_identifier(table)}" + (f" — {description}" if description else ""))
            for field in fields:
                column = self._columns[table, field]
                line = f"  {_identifier(field)} {column['data_type']}".rstrip()
                if column["nullable"] is False:
                    line += " NOT NULL"
                if (table, field) in descriptions:
                    line += f" — {self._descriptions[table, field]}"
                lines.append(line)
            primary_key = self._primary_keys[table]
            field_set = set(fields)
            if primary_key and field_set.issuperset(primary_key):
                lines.append(f"  PK ({_identifiers(primary_key)})")
            for key in self._foreign_keys:
                if (key.table == table and field_set.issuperset(key.columns)
                        and set(selection.get(key.target, ())).issuperset(key.target_columns)):
                    lines.append(f"  FK ({_identifiers(key.columns)}) -> {_identifier(key.target)} ({_identifiers(key.target_columns)})")
        return "\n".join(lines)

    @property
    def omitted_foreign_keys(self) -> int:
        """Count unresolved declarations, independently of any retrieval budget."""
        return sum(len(t["foreign_keys"]) for t in self._tables.values()) - len(self._foreign_keys)

    def render_full(self) -> str:
        """Render the full Schema with the same layout used by retrieval."""
        selection = {
            name: tuple(column["name"] for column in table["columns"])
            for name, table in self._tables.items()
        }
        return self._render(selection, set(self._descriptions))

    def _path_to(self, table: str, selected: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
        """Return a shortest foreign-key path to the selected tables, excluding its endpoint."""
        queue = deque([(table,)])
        seen = {table}
        while queue:
            path = queue.popleft()
            for neighbor in self._neighbors[path[-1]]:
                if neighbor in selected:
                    return path
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append((*path, neighbor))
        return (table,)

    def retrieve(
        self,
        question: str,
        *,
        count_tokens: Callable[[str], int],
        max_tokens: int = 512,
        max_tables: int = 5,
    ) -> RetrievedSchema:
        """Fit Schema text to the caller's tokenizer budget, excluding the rest of the prompt."""
        if type(max_tokens) is not int or max_tokens < 0 or type(max_tables) is not int or max_tables < 0:
            raise ValueError("Schema limits must be nonnegative integers")
        if not self._tables or not max_tokens or not max_tables:
            return RetrievedSchema("", 0, {})

        terms = list(dict.fromkeys(_tokens(question)))
        table_values = self._table_index.get_scores(terms) if self._table_index else [0] * len(self._tables)
        column_scores = self._column_index.get_scores(terms) if self._column_index else [0] * len(self._columns)
        scores = dict(zip(self._columns, column_scores, strict=True))
        best_fields = {}
        for table, data in self._tables.items():
            best_fields[table] = max((column["name"] for column in data["columns"]), key=lambda field: scores[table, field])
        table_scores = dict(zip(self._tables, table_values, strict=True))
        ranked_tables = sorted(self._tables, key=lambda name: -table_scores[name])
        selected = {}
        text = ""
        length = 0
        for table in ranked_tables:
            if len(selected) == max_tables:
                break
            if table in selected:
                continue
            path = self._path_to(table, selected) if selected else (table,)
            for additions in dict.fromkeys((path, (table,))):
                if len(selected) + len(additions) > max_tables:
                    continue
                trial = selected | {name: (best_fields[name],) for name in additions}
                for key in self._foreign_keys:
                    if key.table in trial and key.target in trial:
                        trial[key.table] = tuple(dict.fromkeys(trial[key.table] + key.columns))
                        trial[key.target] = tuple(dict.fromkeys(trial[key.target] + key.target_columns))
                candidate = self._render(trial, set())
                candidate_length = count_tokens(candidate)
                if candidate_length <= max_tokens:
                    selected, text, length = trial, candidate, candidate_length
                    break

        descriptions = set()
        fields = sorted(self._columns, key=lambda key: (-scores[key], -table_scores[key[0]]))
        for table, field in fields:
            if table not in selected:
                continue
            if field not in selected[table]:
                trial = selected | {table: (*selected[table], field)}
                candidate = self._render(trial, descriptions)
                candidate_length = count_tokens(candidate)
                if candidate_length > max_tokens:
                    continue
                selected, text, length = trial, candidate, candidate_length
            if (table, field) in self._descriptions:
                trial_descriptions = descriptions | {(table, field)}
                candidate = self._render(selected, trial_descriptions)
                candidate_length = count_tokens(candidate)
                if candidate_length <= max_tokens:
                    descriptions, text, length = trial_descriptions, candidate, candidate_length

        for table in selected:
            if (table, None) in self._descriptions:
                trial_descriptions = descriptions | {(table, None)}
                candidate = self._render(selected, trial_descriptions)
                candidate_length = count_tokens(candidate)
                if candidate_length <= max_tokens:
                    descriptions, text, length = trial_descriptions, candidate, candidate_length

        return RetrievedSchema(text, length, selected)

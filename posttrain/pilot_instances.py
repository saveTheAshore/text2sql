"""Build bounded SQLite variants for the R0-2 pilot. Only temporary copies are writable."""

from collections import defaultdict
from contextlib import closing
from pathlib import Path
import random
import re
import sqlite3

from data.convert_datasets import sha256_file

# The two pools use disjoint seeds and different rules for choosing affected rows.
POOL = ("thin", "sparse", "repeat", "repeat", "mask", "mask", "mix", "mix")
AUDIT = ("slice", "edge_null", "edge_null", "edge_repeat")


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def schema(db):
    """Keep primary, unique and foreign keys out of the editable columns."""
    protected = defaultdict(set)
    tables = sorted(t for t, in db.execute(
        "SELECT name FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'"))
    for t in tables:
        for _, _, parent, child_key, parent_key, *_ in db.execute(
                f"PRAGMA foreign_key_list({quote(t)})"):
            protected[t.lower()].add(child_key.lower())
            if parent_key:
                protected[parent.lower()].add(parent_key.lower())
        for _, index, unique, *_ in db.execute(f"PRAGMA index_list({quote(t)})"):
            if unique:
                for _, _, col in db.execute(f"PRAGMA index_info({quote(index)})"):
                    if col is None:
                        raise ValueError("expression index")
                    protected[t.lower()].add(col.lower())
    return {
        t: [(col, not required) for _, col, _, required, _, pk in db.execute(
            f"PRAGMA table_info({quote(t)})")
            if not pk and col.lower() not in protected[t.lower()]
            and not re.search(r"(id|code)$", col, re.I)]
        for t in tables
    }


def prune(db):
    """Remove orphan rows to a fixed point, including transitive dependants."""
    removed = 0
    while bad := db.execute("PRAGMA foreign_key_check").fetchall():
        before = db.total_changes
        for table, rowid, *_ in bad:
            db.execute(f"DELETE FROM {quote(table)} WHERE rowid=?", (rowid,))
        if db.total_changes == before:
            raise ValueError("cannot prune orphan")
        removed += db.total_changes - before
    return removed


def change(db, columns, rule, seed):
    rng = random.Random(seed)
    for name, editable in columns.items():
        t = quote(name)
        ids = [i for i, in db.execute(f"SELECT rowid FROM {t} ORDER BY rowid")]
        if len(ids) < 2:
            continue
        if rule == "slice":
            # Audit subsets retain a contiguous interval, unlike random thinning.
            start = rng.randrange(len(ids) // 2 + 1)
            db.execute(f"DELETE FROM {t} WHERE rowid NOT BETWEEN ? AND ?",
                       (ids[start], ids[start + (len(ids) - 1) // 2]))
            continue
        if rule in ("thin", "sparse"):
            rate = 0.2 if rule == "thin" else 0.6
            remove = rng.sample(ids, max(1, int(len(ids) * rate)))
            db.executemany(f"DELETE FROM {t} WHERE rowid=?", [(i,) for i in remove])
            continue
        for col, nullable in editable:
            c = quote(col)
            mask = rule in ("edge_null", "mask") or (rule == "mix" and rng.random() < .5)
            if mask and not nullable:
                continue
            if rule.startswith("edge"):
                targets = [ids[0] if seed % 2 else ids[-1]]
            else:
                targets = rng.sample(ids, max(1, len(ids) // 4))
            value = None
            if not mask:
                source = ids[len(ids) // 2] if rule.startswith("edge") else rng.choice(ids)
                value, = db.execute(f"SELECT {c} FROM {t} WHERE rowid=?", (source,)).fetchone()
                if value is None:
                    continue
            db.executemany(f"UPDATE {t} SET {c}=? WHERE rowid=? AND {c} IS NOT ?",
                           [(value, i, value) for i in targets])


def build_instances(source: Path, directory: Path, *, audit=False, exclude=()):
    """Return instance paths keyed by file hash and a full generation ledger."""
    paths, records = {}, []
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as original:
        original.execute("PRAGMA query_only=ON")
        columns = schema(original)
        if original.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("source integrity failure")
        for i, rule in enumerate(AUDIT if audit else POOL):
            seed = (1042 if audit else 42) + i
            path = directory / f"{seed}.sqlite"
            record = {"rule": rule, "seed": seed}
            records.append(record)
            if path.exists():
                raise FileExistsError(path)
            try:
                with closing(sqlite3.connect(path)) as db:
                    original.backup(db)
                    db.execute("PRAGMA trusted_schema=OFF")
                    db.execute("PRAGMA foreign_keys=OFF")
                    record["source_orphans"] = prune(db)
                    before = db.total_changes
                    change(db, columns, rule, seed)
                    if db.total_changes == before:
                        raise ValueError("no changes")
                    record["pruned"] = prune(db)
                    if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                        raise ValueError("integrity failure")
                    db.commit()
                    digest = sha256_file(path)
                    if digest in paths or digest in exclude:
                        raise ValueError("duplicate")
                    paths[digest] = path
                    record.update(hash=digest, size=path.stat().st_size)
            except (sqlite3.Error, ValueError) as exc:
                record["error"] = str(exc)
                path.unlink(missing_ok=True)
    return paths, records

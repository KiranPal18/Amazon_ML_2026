"""Disk-backed retrieval index; never materialize the complete record corpus in RAM."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from pathlib import Path

from .common import DATA_DEFAULT, VERSION, dump, fingerprint, log, rows, source_path
from .normalize import fts_tokens, record, set_aliases


def country_token(country):
    return "c" + hashlib.blake2b(country.encode(), digest_size=8).hexdigest()


def addr_key(r):
    return " ".join(sorted(r.addr_tokens))


def connect(path, readonly=False, cache_mb=96):
    if readonly:
        con = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    else:
        con = sqlite3.connect(path)
    con.execute(f"PRAGMA cache_size=-{int(cache_mb)*1024}")
    con.execute("PRAGMA temp_store=FILE")
    con.execute("PRAGMA mmap_size=268435456")
    return con


def build(data, split, path, aliases=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = path.with_suffix(".json")
    alias_data=json.loads(Path(aliases).read_text(encoding="utf-8")) if aliases else {"mapping":{"name":{},"address":{}}}
    set_aliases(alias_data["mapping"])
    identity = {"version": VERSION, "split": split, "input": fingerprint(data, split),"aliases":alias_data}
    if path.exists():
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) == identity:
            log(f"Reusing complete index {path}")
            return
        raise ValueError(f"Index {path} has different inputs/version or no completion marker; use a new --index path.")
    temp = path.with_suffix(".building.sqlite")
    if temp.exists():
        raise ValueError(f"Incomplete index {temp}; remove this explicitly to restart, or choose a new path.")
    con = connect(temp, cache_mb=192)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.executescript("""
        CREATE TABLE records (rid INTEGER PRIMARY KEY, entity_id TEXT NOT NULL,
          business_name TEXT NOT NULL, business_address TEXT NOT NULL, country TEXT NOT NULL,
          core TEXT NOT NULL, addrkey TEXT NOT NULL);
        CREATE VIRTUAL TABLE search USING fts5(terms, content='', detail=none, tokenize='ascii');
        CREATE VIRTUAL TABLE vocab USING fts5vocab(search, 'row');
    """)
    count = 0
    pending, texts = [], []
    for source in (2, 3):
        for row in rows(source_path(data, split, source)):
            r = record(row)
            count += 1
            pending.append((count, r.id, r.name, r.addr, r.country, r.c, addr_key(r)))
            texts.append((count, country_token(r.country) + " " + fts_tokens(r)))
            if len(pending) >= 10000:
                con.executemany("INSERT INTO records VALUES (?,?,?,?,?,?,?)", pending)
                con.executemany("INSERT INTO search(rowid,terms) VALUES (?,?)", texts)
                con.commit()
                pending.clear(); texts.clear()
                if count % 250000 == 0:
                    log(f"Index {split}: {count:,} records")
    if pending:
        con.executemany("INSERT INTO records VALUES (?,?,?,?,?,?,?)", pending)
        con.executemany("INSERT INTO search(rowid,terms) VALUES (?,?)", texts)
    con.commit()
    log("Creating lookup indexes and compacting FTS segments; this can take time")
    con.executescript("""
        CREATE UNIQUE INDEX entity_lookup ON records(entity_id);
        CREATE INDEX core_lookup ON records(country, core);
        CREATE INDEX addr_lookup ON records(country, addrkey);
    """)
    con.execute("INSERT INTO search(search) VALUES ('optimize')")
    con.commit()
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    con.execute("PRAGMA journal_mode=DELETE")
    con.close()
    os.replace(temp, path)
    dump(manifest, identity)
    log(f"Complete {path}: {count:,} targets, {path.stat().st_size/2**30:.2f} GiB")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=DATA_DEFAULT)
    p.add_argument("--split", choices=["train", "test"], required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--aliases")
    a = p.parse_args()
    build(a.data, a.split, a.index,a.aliases)


if __name__ == "__main__":
    main()

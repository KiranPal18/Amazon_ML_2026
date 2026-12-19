from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from pathlib import Path

DATA_DEFAULT = "dataset/student_resource/dataset"
VERSION = "1.0"


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, delimiter="\t")


def source_path(data, split, source):
    return Path(data) / split / f"{split}_source{source}.tsv"


def bucket(value, seed=42, n=10000):
    return int.from_bytes(hashlib.blake2b(f"{seed}|{value}".encode(), digest_size=8).digest(), "little") % n


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


def fingerprint(data, split):
    return {str(source): {"size": source_path(data, split, source).stat().st_size,
                         "mtime_ns": source_path(data, split, source).stat().st_mtime_ns}
            for source in (1, 2, 3)}


def batches(iterator, size):
    batch = []
    for item in iterator:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch

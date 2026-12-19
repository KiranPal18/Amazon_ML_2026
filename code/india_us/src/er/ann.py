"""FAISS IVF-SQ8 indexes over compact lexical hash vectors."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import faiss
import numpy as np

from .common import partition_name, write_json
from .embeddings import counts_for_split, embedding_path


def index_path(artifact_dir: Path, split: str, country: str, source: int) -> Path:
    return artifact_dir / split / "indexes" / f"{partition_name(country, source)}.faiss"


def build_indexes(data_dir: Path, split: str, artifact_dir: Path, dim: int,
                  nprobe: int = 48, seed: int = 43) -> None:
    counts = counts_for_split(data_dir, split, artifact_dir)
    faiss.omp_set_num_threads(min(8, max(1, os.cpu_count() or 1)))
    rng = np.random.default_rng(seed)
    for source in (2, 3):
        for country, count in counts[str(source)].items():
            emb_path = embedding_path(artifact_dir, split, country, source)
            progress = json.loads(emb_path.with_suffix(".json").read_text(encoding="utf-8"))
            if progress["done"] != count or progress["dim"] != dim:
                raise RuntimeError(f"Embeddings incomplete or wrong dimension: {emb_path}")
            output = index_path(artifact_dir, split, country, source)
            meta = output.with_suffix(".json")
            if output.exists() and meta.exists():
                saved = json.loads(meta.read_text(encoding="utf-8"))
                if saved["count"] == count and saved["dim"] == dim:
                    print(f"Already indexed {split} {country} S{source}", flush=True)
                    continue
            output.parent.mkdir(parents=True, exist_ok=True)
            vectors = np.memmap(emb_path, dtype=np.float16, mode="r", shape=(count, dim))
            nlist = min(2048, max(64, int(2 * math.sqrt(count))))
            nlist = min(nlist, max(1, count // 40))
            sample_size = min(count, max(50_000, nlist * 50))
            sample_ids = rng.choice(count, size=sample_size, replace=False)
            sample = np.ascontiguousarray(vectors[sample_ids], dtype=np.float32)
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFScalarQuantizer(
                quantizer, dim, nlist, faiss.ScalarQuantizer.QT_8bit,
                faiss.METRIC_INNER_PRODUCT,
            )
            print(f"Training IVF-SQ8 {split} {country} S{source}: {count:,} vectors, {nlist} lists", flush=True)
            index.train(sample)
            del sample
            for start in range(0, count, 50_000):
                end = min(count, start + 50_000)
                batch = np.ascontiguousarray(vectors[start:end], dtype=np.float32)
                ids = np.arange(start, end, dtype=np.int64)
                index.add_with_ids(batch, ids)
                if end % 500_000 == 0 or end == count:
                    print(f"Indexed {split} {country} S{source}: {end:,}/{count:,}", flush=True)
            if index.ntotal != count:
                raise RuntimeError(f"FAISS count mismatch for {output}")
            index.nprobe = min(nprobe, nlist)
            temp = output.with_suffix(".faiss.tmp")
            faiss.write_index(index, str(temp))
            temp.replace(output)
            write_json(meta, {"source": source, "country": country, "count": count,
                              "dim": dim, "nlist": nlist, "nprobe": index.nprobe,
                              "type": "IndexIVFScalarQuantizer-QT_8bit"})
            del vectors, index


def load_index(artifact_dir: Path, split: str, country: str, source: int,
               nprobe: int) -> faiss.Index:
    path = index_path(artifact_dir, split, country, source)
    index = faiss.read_index(str(path))
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if index.ntotal != meta["count"] or index.d != meta["dim"]:
        raise RuntimeError(f"Corrupt or stale FAISS index: {path}")
    index.nprobe = min(nprobe, index.nlist)
    return index

"""A compact, full-target address index for independent address retrieval."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import faiss
import numpy as np

from .common import partition_name, source_path, write_json
from .embeddings import counts_for_split, embedding_path

ADDRESS_DIM = 256
ADDRESS_WEIGHT = 0.2
ADDRESS_INDEX_VERSION = "address-hash-ivfsq8-v1"


def address_index_path(artifact_dir: Path, split: str, country: str,
                       source: int) -> Path:
    return (artifact_dir / "address_indexes" / split /
            f"{partition_name(country, source)}.faiss")


def build_address_indexes(data_dir: Path, split: str, lexical_dir: Path,
                          artifact_dir: Path, *, dim: int = 512,
                          nprobe: int = 48) -> None:
    counts = counts_for_split(data_dir, split, lexical_dir)
    faiss.omp_set_num_threads(min(8, max(1, os.cpu_count() or 1)))
    for source in (2, 3):
        input_path = source_path(data_dir, split, source)
        for country, count in counts[str(source)].items():
            vector_path = embedding_path(lexical_dir, split, country, source)
            progress = json.loads(vector_path.with_suffix(".json").read_text(encoding="utf-8"))
            if progress["done"] != count or progress["dim"] != dim:
                raise RuntimeError(f"Lexical target vectors are incomplete: {vector_path}")
            output = address_index_path(artifact_dir, split, country, source)
            metadata = output.with_suffix(".json")
            expected = {
                "version": ADDRESS_INDEX_VERSION, "source": source,
                "country": country, "count": count, "dim": ADDRESS_DIM,
                "source_size": input_path.stat().st_size,
                "source_mtime_ns": input_path.stat().st_mtime_ns,
                "vectors_size": vector_path.stat().st_size,
                "vectors_mtime_ns": vector_path.stat().st_mtime_ns,
            }
            if output.exists() and metadata.exists():
                saved = json.loads(metadata.read_text(encoding="utf-8"))
                if all(saved.get(key) == value for key, value in expected.items()):
                    print(f"Already indexed addresses {split} {country} S{source}", flush=True)
                    continue
            output.parent.mkdir(parents=True, exist_ok=True)
            vectors = np.memmap(vector_path, dtype=np.float16, mode="r",
                                shape=(count, dim))
            if count < 4000:
                index = faiss.IndexIDMap2(faiss.IndexFlatIP(ADDRESS_DIM))
                nlist = 0
            else:
                nlist = min(1024, max(16, int(2 * math.sqrt(count))))
                nlist = min(nlist, max(1, count // 40))
                sample_count = min(count, max(50_000, nlist * 50))
                positions = np.random.default_rng(43).choice(count, sample_count, replace=False)
                sample = np.ascontiguousarray(
                    np.asarray(vectors[positions, 256:], dtype=np.float32) / ADDRESS_WEIGHT,
                    dtype=np.float32,
                )
                index = faiss.IndexIVFScalarQuantizer(
                    faiss.IndexFlatIP(ADDRESS_DIM), ADDRESS_DIM, nlist,
                    faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT,
                )
                print(f"Training address index {split} {country} S{source}: {count:,}", flush=True)
                index.train(sample)
                del sample
            for start in range(0, count, 50_000):
                stop = min(count, start + 50_000)
                block = np.ascontiguousarray(
                    np.asarray(vectors[start:stop, 256:], dtype=np.float32) / ADDRESS_WEIGHT,
                    dtype=np.float32,
                )
                ids = np.arange(start, stop, dtype=np.int64)
                index.add_with_ids(block, ids)
            if index.ntotal != count:
                raise RuntimeError(f"Incomplete address index: {output}")
            temporary = output.with_suffix(".faiss.tmp")
            faiss.write_index(index, str(temporary))
            temporary.replace(output)
            write_json(metadata, {**expected, "nlist": nlist, "nprobe": nprobe})
            del vectors, index


def load_address_index(artifact_dir: Path, split: str, country: str,
                       source: int, nprobe: int) -> faiss.Index:
    path = address_index_path(artifact_dir, split, country, source)
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if (metadata.get("version") != ADDRESS_INDEX_VERSION
            or metadata.get("source") != source
            or metadata.get("country") != country):
        raise RuntimeError(f"Address index metadata is incompatible: {path}")
    index = faiss.read_index(str(path))
    if index.ntotal != metadata["count"] or index.d != ADDRESS_DIM:
        raise RuntimeError(f"Address index is incomplete or stale: {path}")
    if hasattr(index, "nprobe"):
        index.nprobe = min(nprobe, index.nlist)
    return index

"""Resumable multilingual E5 embedding banks for semantic retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

import faiss
import numpy as np

from .common import Record, partition_name, read_records, source_path, write_json
from .embeddings import counts_for_split

MODEL_ID = "intfloat/multilingual-e5-base"
MODEL_REVISION = "d13f1b27baf31030b7fd040960d60d909913633f"
SEMANTIC_DIM = 768
BANK_VERSION = "multilingual-e5-base-bank-v1"


def stable_fraction(value: str) -> float:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


class E5Encoder:
    """GPU-only, frozen multilingual E5 encoder with retrieval prefixes."""

    def __init__(self, *, batch_size: int = 64, max_length: int = 128,
                 cache_dir: Path | None = None) -> None:
        if batch_size < 1 or max_length < 16:
            raise ValueError("E5 batch size must be positive and max length at least 16")
        self.batch_size = batch_size
        self.max_length = max_length
        self.cache_dir = cache_dir
        self.dim = SEMANTIC_DIM
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("E5 embeddings require the CUDA GPU")
        local_snapshot = None
        if self.cache_dir is not None:
            local_snapshot = (
                self.cache_dir / "models--intfloat--multilingual-e5-base" /
                "snapshots" / MODEL_REVISION
            )
        required_cached_files = (
            "config.json", "tokenizer_config.json", "tokenizer.json",
            "sentencepiece.bpe.model", "model.safetensors",
        )
        local_files_only = bool(local_snapshot and all(
            (local_snapshot / name).is_file() for name in required_cached_files
        ))
        self._tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, padding_side="right",
            cache_dir=str(self.cache_dir) if self.cache_dir else None,
            local_files_only=local_files_only,
        )
        self._model = AutoModel.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, dtype=torch.float16,
            attn_implementation="sdpa",
            cache_dir=str(self.cache_dir) if self.cache_dir else None,
            local_files_only=local_files_only,
        ).to("cuda:0").eval()

    def encode(self, rows: list[Record], *, query: bool) -> np.ndarray:
        if not rows:
            return np.empty((0, self.dim), dtype=np.float32)
        self._load()
        import torch
        import torch.nn.functional as F

        result = np.empty((len(rows), self.dim), dtype=np.float32)
        start = 0
        batch_size = self.batch_size
        while start < len(rows):
            stop = min(start + batch_size, len(rows))
            prefix = "query: " if query else "passage: "
            texts = [prefix + row.text() for row in rows[start:stop]]
            inputs = None
            hidden = None
            mask = None
            summed = None
            counts = None
            vectors = None
            try:
                inputs = self._tokenizer(
                    texts, padding=True, truncation=True, max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {key: value.to("cuda:0") for key, value in inputs.items()}
                with torch.inference_mode():
                    hidden = self._model(**inputs).last_hidden_state
                    mask = inputs["attention_mask"].unsqueeze(-1).float()
                    summed = (hidden.float() * mask).sum(dim=1)
                    counts = mask.sum(dim=1).clamp(min=1)
                    vectors = F.normalize(summed / counts, p=2, dim=1)
                result[start:stop] = vectors.cpu().numpy()
                if not np.isfinite(result[start:stop]).all():
                    raise RuntimeError("E5 produced a non-finite embedding")
                del inputs, hidden, mask, summed, counts, vectors
                start = stop
            except torch.cuda.OutOfMemoryError:
                del inputs, hidden, mask, summed, counts, vectors
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                torch.cuda.empty_cache()
                print(f"E5 CUDA memory limit; using batch size {batch_size}", flush=True)
        return result

    def close(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            self._tokenizer = None
            import torch
            torch.cuda.empty_cache()


def bank_base(artifact_dir: Path, split: str, country: str, source: int) -> Path:
    return artifact_dir / "semantic" / split / partition_name(country, source)


def _paths(base: Path) -> tuple[Path, Path, Path, Path]:
    return (base.with_suffix(".json"), base.with_suffix(".ord.npy"),
            base.with_suffix(".f16"), base.with_suffix(".faiss"))


def _build_index(ordinal_path: Path, vector_path: Path, index_path: Path,
                 count: int, dim: int) -> None:
    if count == 0:
        return
    faiss.omp_set_num_threads(min(8, max(1, os.cpu_count() or 1)))
    ordinals = np.load(ordinal_path, mmap_mode="r")
    vectors = np.memmap(vector_path, dtype=np.float16, mode="r", shape=(count, dim))
    if count < 4000:
        index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
    else:
        nlist = min(512, max(16, int(math.sqrt(count))))
        nlist = min(nlist, max(1, count // 40))
        sample_count = min(count, max(20_000, nlist * 40))
        sample_ordinals = np.random.default_rng(43).choice(count, sample_count, replace=False)
        sample = np.ascontiguousarray(vectors[sample_ordinals], dtype=np.float32)
        index = faiss.IndexIVFScalarQuantizer(
            faiss.IndexFlatIP(dim), dim, nlist,
            faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT,
        )
        index.train(sample)
        del sample
    for start in range(0, count, 25_000):
        stop = min(count, start + 25_000)
        block = np.ascontiguousarray(vectors[start:stop], dtype=np.float32)
        ids = np.ascontiguousarray(ordinals[start:stop], dtype=np.int64)
        index.add_with_ids(block, ids)
    if index.ntotal != count:
        raise RuntimeError(f"Incomplete E5 index: {index_path}")
    temporary = index_path.with_suffix(".faiss.tmp")
    faiss.write_index(index, str(temporary))
    temporary.replace(index_path)


def build_banks(data_dir: Path, split: str, artifact_dir: Path,
                encoder: E5Encoder, *, sample_rate: float = 0.25) -> None:
    if not 0 < sample_rate <= 1:
        raise ValueError("E5 bank sample rate must lie in (0, 1]")
    counts = counts_for_split(data_dir, split, artifact_dir.parent / "entity_resolution_fast")
    for source in (2, 3):
        input_path = source_path(data_dir, split, source)
        fingerprint = {"source_size": input_path.stat().st_size,
                       "source_mtime_ns": input_path.stat().st_mtime_ns}
        ready = True
        for country in counts[str(source)]:
            meta_path, ordinal_path, vector_path, index_path = _paths(
                bank_base(artifact_dir, split, country, source)
            )
            if not meta_path.exists():
                ready = False
                continue
            saved = json.loads(meta_path.read_text(encoding="utf-8"))
            expected_ready = {
                "version": BANK_VERSION, "model": MODEL_ID,
                "model_revision": MODEL_REVISION, "split": split,
                "country": country, "source": source, "sample_rate": sample_rate,
                "max_length": encoder.max_length, "dim": encoder.dim, **fingerprint,
            }
            if any(saved.get(key) != value for key, value in expected_ready.items()):
                raise RuntimeError(f"E5 bank configuration changed: {meta_path}")
            if (saved.get("done") != saved.get("count") or not saved.get("index_ready")
                    or not ordinal_path.exists()
                    or (saved.get("count", 0) and
                        (not vector_path.exists() or not index_path.exists()))):
                ready = False
        if ready:
            print(f"Already prepared every E5 bank for {split} S{source}", flush=True)
            continue
        positions = Counter()
        selected = {country: [] for country in counts[str(source)]}
        for row in read_records(input_path):
            position = positions[row.country]
            if stable_fraction(row.entity_id) < sample_rate:
                selected[row.country].append(position)
            positions[row.country] += 1
        if dict(positions) != counts[str(source)]:
            raise RuntimeError(f"Target counts changed since lexical preparation: {input_path}")

        for country, selected_list in sorted(selected.items()):
            base = bank_base(artifact_dir, split, country, source)
            meta_path, ordinal_path, vector_path, index_path = _paths(base)
            base.parent.mkdir(parents=True, exist_ok=True)
            ordinals = np.asarray(selected_list, dtype=np.int64)
            expected = {
                "version": BANK_VERSION, "model": MODEL_ID,
                "model_revision": MODEL_REVISION, "split": split,
                "country": country, "source": source, "sample_rate": sample_rate,
                "max_length": encoder.max_length, "dim": encoder.dim,
                "count": len(ordinals), **fingerprint,
            }
            if meta_path.exists():
                saved = json.loads(meta_path.read_text(encoding="utf-8"))
                if any(saved.get(key) != value for key, value in expected.items()):
                    raise RuntimeError(f"E5 bank configuration changed: {base}. Remove its semantic folder to rebuild.")
                if not ordinal_path.exists() or not np.array_equal(np.load(ordinal_path), ordinals):
                    raise RuntimeError(f"E5 bank ordinals changed: {ordinal_path}")
            else:
                if ordinal_path.exists() or vector_path.exists() or index_path.exists():
                    raise RuntimeError(f"E5 bank has untracked files: {base}")
                temporary = ordinal_path.with_suffix(".npy.tmp")
                with temporary.open("wb") as stream:
                    np.save(stream, ordinals)
                temporary.replace(ordinal_path)
                saved = {**expected, "done": 0, "index_ready": False}
                write_json(meta_path, saved)

            count = len(ordinals)
            done = int(saved["done"])
            if not 0 <= done <= count:
                raise RuntimeError(f"Invalid E5 progress: {meta_path}")
            if count == 0:
                write_json(meta_path, {**expected, "done": 0, "index_ready": True})
                continue
            expected_bytes = count * encoder.dim * np.dtype(np.float16).itemsize
            if vector_path.exists() and vector_path.stat().st_size != expected_bytes:
                raise RuntimeError(f"E5 embedding file is truncated: {vector_path}")
            if done and not vector_path.exists():
                raise RuntimeError(f"E5 embedding file is missing: {vector_path}")
            matrix = np.memmap(
                vector_path, dtype=np.float16,
                mode="r+" if vector_path.exists() else "w+", shape=(count, encoder.dim),
            )
            if done < count:
                batch: list[Record] = []
                next_selected = done

                def flush() -> None:
                    nonlocal done, batch, saved
                    if not batch:
                        return
                    vectors = encoder.encode(batch, query=False)
                    matrix[done:done + len(batch)] = vectors.astype(np.float16)
                    matrix.flush()
                    done += len(batch)
                    saved = {**expected, "done": done, "index_ready": False}
                    write_json(meta_path, saved)
                    batch = []
                    print(f"E5 bank {split} {country} S{source}: {done:,}/{count:,}", flush=True)

                for local_ordinal, row in enumerate(
                    record for record in read_records(input_path) if record.country == country
                ):
                    if next_selected >= count:
                        break
                    if local_ordinal == ordinals[next_selected]:
                        batch.append(row)
                        next_selected += 1
                        if len(batch) >= encoder.batch_size:
                            flush()
                flush()
                if done != count or next_selected != count:
                    raise RuntimeError(f"E5 bank did not cover every selected record: {base}")
            del matrix
            if not saved.get("index_ready") or not index_path.exists():
                print(f"Indexing E5 bank {split} {country} S{source}: {count:,}", flush=True)
                _build_index(ordinal_path, vector_path, index_path, count, encoder.dim)
                write_json(meta_path, {**expected, "done": count, "index_ready": True})
            else:
                print(f"Already prepared E5 bank {split} {country} S{source}: {count:,}", flush=True)


class E5Bank:
    """Country/source bank using full-table ordinals as FAISS IDs."""

    def __init__(self, artifact_dir: Path, split: str, country: str, source: int,
                 *, sample_rate: float, max_length: int, nprobe: int = 32) -> None:
        meta_path, ordinal_path, vector_path, index_path = _paths(
            bank_base(artifact_dir, split, country, source)
        )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta["version"] != BANK_VERSION or meta["model"] != MODEL_ID
                or meta.get("model_revision") != MODEL_REVISION
                or meta.get("split") != split or meta.get("country") != country
                or meta.get("source") != source
                or meta["dim"] != SEMANTIC_DIM or meta["sample_rate"] != sample_rate
                or meta["max_length"] != max_length or meta["done"] != meta["count"]
                or not meta["index_ready"]):
            raise RuntimeError(f"E5 bank is incomplete or incompatible: {meta_path}")
        self.count = int(meta["count"])
        self.ordinals = np.load(ordinal_path, mmap_mode="r")
        if len(self.ordinals) != self.count:
            raise RuntimeError(f"E5 bank ordinal count mismatch: {ordinal_path}")
        self.positions = {int(ordinal): i for i, ordinal in enumerate(self.ordinals)}
        self.vectors = None
        self.index = None
        if self.count:
            if vector_path.stat().st_size != self.count * SEMANTIC_DIM * 2:
                raise RuntimeError(f"E5 bank vector size mismatch: {vector_path}")
            self.vectors = np.memmap(vector_path, dtype=np.float16, mode="r",
                                     shape=(self.count, SEMANTIC_DIM))
            self.index = faiss.read_index(str(index_path))
            if self.index.ntotal != self.count or self.index.d != SEMANTIC_DIM:
                raise RuntimeError(f"E5 bank FAISS index mismatch: {index_path}")
            if hasattr(self.index, "nprobe"):
                self.index.nprobe = min(nprobe, self.index.nlist)

    def search(self, vectors: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        if self.index is None:
            shape = (len(vectors), 0)
            return np.empty(shape, np.float32), np.empty(shape, np.int64)
        return self.index.search(
            np.ascontiguousarray(vectors, dtype=np.float32), min(top_k, self.count)
        )

    def similarity(self, query_vector: np.ndarray, ordinal: int) -> float | None:
        position = self.positions.get(ordinal)
        if position is None:
            return None
        return float(np.dot(query_vector, self.vectors[position].astype(np.float32)))

"""Country-aware retrieval and consistent pair features for fit and inference."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz import fuzz

from .ann import load_index
from .common import Record, read_records, source_path
from .embeddings import embedding_path

FEATURE_NAMES = (
    "cosine", "name_embedding_cosine", "address_embedding_cosine",
    "ann_rank", "source3", "name_ratio", "name_token_sort",
    "address_ratio", "address_token_sort", "name_jaccard", "address_jaccard",
    "name_exact", "name_block_exact", "address_exact", "name_number_equal",
    "name_number_conflict", "address_number_equal", "address_number_conflict",
    "query_address_missing", "target_address_missing", "name_length_ratio",
    "address_length_ratio", "name_containment", "address_containment",
)


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    return len(sa & sb) / len(sa | sb) if sa or sb else 0.0


def _num_features(a: tuple[str, ...], b: tuple[str, ...]) -> tuple[float, float]:
    if not a or not b:
        return 0.0, 0.0
    aa, bb = set(a), set(b)
    return float(bool(aa & bb)), float(not bool(aa & bb))


def pair_features(query: Record, target: Record, cosine: float,
                  name_cosine: float, address_cosine: float,
                  rank: int, source: int) -> np.ndarray:
    qn, tn = query.norm_name, target.norm_name
    qa, ta = query.norm_address, target.norm_address
    ne, nc = _num_features(query.name_numbers, target.name_numbers)
    ae, ac = _num_features(query.address_numbers, target.address_numbers)
    return np.asarray((
        cosine, name_cosine, address_cosine,
        1.0 / (rank + 1) if rank >= 0 else 0.0, float(source == 3),
        fuzz.ratio(qn, tn) / 100, fuzz.token_sort_ratio(qn, tn) / 100,
        fuzz.ratio(qa, ta) / 100 if qa and ta else 0.0,
        fuzz.token_sort_ratio(qa, ta) / 100 if qa and ta else 0.0,
        _jaccard(qn, tn), _jaccard(qa, ta), float(bool(qn) and qn == tn),
        float(bool(query.block_name) and query.block_name == target.block_name),
        float(bool(qa) and qa == ta), ne, nc, ae, ac,
        float(not qa), float(not ta),
        min(len(qn), len(tn)) / max(len(qn), len(tn), 1),
        min(len(qa), len(ta)) / max(len(qa), len(ta), 1),
        float(bool(qn) and bool(tn) and (qn in tn or tn in qn)),
        float(bool(qa) and bool(ta) and (qa in ta or ta in qa)),
    ), dtype=np.float32)


class CountryRetriever:
    def __init__(self, data_dir: Path, split: str, artifact_dir: Path,
                 country: str, dim: int, *, top_k: int = 25,
                 nprobe: int = 48, block_limit: int = 16) -> None:
        self.country = country
        self.top_k = top_k
        self.block_limit = block_limit
        self.records: dict[int, list[Record]] = {}
        self.id_lookup: dict[str, tuple[int, int]] = {}
        self.indexes = {}
        self.embeddings = {}
        self.blocks = {}
        for source in (2, 3):
            rows = [row for row in read_records(source_path(data_dir, split, source))
                    if row.country == country]
            self.records[source] = rows
            by_name: dict[str, list[int]] = defaultdict(list)
            for ordinal, row in enumerate(rows):
                self.id_lookup[row.entity_id] = (source, ordinal)
                if row.block_name:
                    by_name[row.block_name].append(ordinal)
            self.blocks[source] = by_name
            if not rows:
                continue
            self.indexes[source] = load_index(artifact_dir, split, country, source, nprobe)
            if self.indexes[source].ntotal != len(rows):
                raise RuntimeError(f"Source/index ordinal mismatch: {split} {country} S{source}")
            self.embeddings[source] = np.memmap(
                embedding_path(artifact_dir, split, country, source),
                dtype=np.float16, mode="r", shape=(len(rows), dim),
            )

    def candidates(self, queries: list[Record], vectors: np.ndarray,
                   *, gold: dict[str, set[str]] | None = None
                   ) -> tuple[list[list[str]], np.ndarray, list[int]]:
        dense: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for source, index in self.indexes.items():
            dense[source] = index.search(np.ascontiguousarray(vectors, dtype=np.float32),
                                         min(self.top_k, index.ntotal))
        candidate_ids: list[list[str]] = []
        all_features: list[np.ndarray] = []
        offsets = [0]
        for qi, query in enumerate(queries):
            found: dict[tuple[int, int], int] = {}
            for source, (_, ordinals) in dense.items():
                for rank, ordinal in enumerate(ordinals[qi]):
                    if ordinal >= 0:
                        found[(source, int(ordinal))] = rank
                block = self.blocks[source].get(query.block_name, ()) if query.block_name else ()
                if len(block) <= self.block_limit:
                    for ordinal in block:
                        found.setdefault((source, ordinal), -1)
                # Oversized common-name blocks are left to FAISS so a frequent
                # name cannot trigger a linear scan for every Source 1 query.
            if gold is not None:
                for target_id in gold.get(query.entity_id, ()):
                    loc = self.id_lookup.get(target_id)
                    if loc:
                        found.setdefault(loc, -1)
            ordered = sorted(found, key=lambda key: (key[0], found[key] < 0,
                                                       found[key] if found[key] >= 0 else key[1]))
            ids = []
            for source, ordinal in ordered:
                target = self.records[source][ordinal]
                stored = self.embeddings[source][ordinal].astype(np.float32)
                name_cosine = float(np.dot(vectors[qi, :256], stored[:256]) / (0.8 ** 2))
                address_cosine = float(np.dot(vectors[qi, 256:], stored[256:]) / (0.2 ** 2))
                cosine = 0.8 * name_cosine + 0.2 * address_cosine
                ids.append(target.entity_id)
                all_features.append(pair_features(query, target, cosine, name_cosine,
                                                  address_cosine,
                                                  found[(source, ordinal)], source))
            candidate_ids.append(ids)
            offsets.append(len(all_features))
        matrix = np.stack(all_features) if all_features else np.empty((0, len(FEATURE_NAMES)), np.float32)
        return candidate_ids, matrix, offsets

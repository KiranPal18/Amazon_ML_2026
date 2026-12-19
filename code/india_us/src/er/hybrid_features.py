"""Full-corpus lexical plus multilingual E5 candidates and pair features."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from .common import Record
from .features import CountryRetriever, FEATURE_NAMES as LEXICAL_FEATURE_NAMES, pair_features
from .hybrid_ann import load_address_index
from .hybrid_semantic import E5Bank, stable_fraction

FEATURE_NAMES = LEXICAL_FEATURE_NAMES + (
    "name_ann_rank", "address_ann_rank", "exact_name_block",
    "e5_cosine", "e5_rank", "e5_available", "e5_query_used",
    "e5_retrieved", "rrf_score",
)
PIPELINE_VERSION = "lexical-e5-rrf-xgb-v1"


def feature_code_signature() -> str:
    """Reject a saved classifier if its feature implementation changes."""
    digest = hashlib.sha256()
    folder = Path(__file__).resolve().parent
    for name in ("common.py", "encoder.py", "features.py", "hybrid_ann.py",
                 "hybrid_semantic.py", "hybrid_features.py"):
        digest.update(name.encode("utf-8"))
        digest.update((folder / name).read_bytes())
    return digest.hexdigest()


@dataclass(slots=True)
class Candidate:
    combined_rank: int = -1
    name_rank: int = -1
    address_rank: int = -1
    exact_block: bool = False
    e5_rank: int = -1


class HybridCountryRetriever(CountryRetriever):
    """All target records stay searchable through the lexical FAISS index."""

    def __init__(self, data_dir: Path, split: str, lexical_dir: Path,
                 semantic_dir: Path, country: str, dim: int, *,
                 top_k: int, name_k: int, address_k: int, nprobe: int,
                 e5_sample_rate: float, e5_max_length: int,
                 e5_nprobe: int = 32, block_limit: int = 32) -> None:
        super().__init__(data_dir, split, lexical_dir, country, dim,
                         top_k=top_k, nprobe=nprobe, block_limit=block_limit)
        self.name_k = name_k
        self.address_k = address_k
        self.address_indexes = {
            source: load_address_index(semantic_dir, split, country, source, nprobe)
            for source in self.indexes
        }
        self.e5_banks = {
            source: E5Bank(semantic_dir, split, country, source,
                           sample_rate=e5_sample_rate,
                           max_length=e5_max_length, nprobe=e5_nprobe)
            for source in self.indexes
        }

    def lexical(self, queries: list[Record], vectors: np.ndarray
                ) -> list[dict[tuple[int, int], Candidate]]:
        if len(queries) != len(vectors):
            raise ValueError("Query and lexical-vector counts differ")
        result: list[dict[tuple[int, int], Candidate]] = [dict() for _ in queries]
        if not queries:
            return result
        for source, index in self.indexes.items():
            combined = index.search(
                np.ascontiguousarray(vectors, dtype=np.float32),
                min(self.top_k, index.ntotal),
            )[1]
            name_vectors = np.ascontiguousarray(vectors, dtype=np.float32).copy()
            name_vectors[:, 256:] = 0
            name_matches = index.search(name_vectors, min(self.name_k, index.ntotal))[1]
            address_rows = [i for i, row in enumerate(queries) if row.norm_address]
            if address_rows:
                address_vectors = np.ascontiguousarray(
                    vectors[address_rows, 256:] / 0.2, dtype=np.float32
                )
                address_index = self.address_indexes[source]
                address_matches = address_index.search(
                    address_vectors, min(self.address_k, address_index.ntotal)
                )[1]
            else:
                address_matches = np.empty((0, 0), dtype=np.int64)

            for qi, row in enumerate(queries):
                found = result[qi]
                for rank, ordinal in enumerate(combined[qi]):
                    if ordinal >= 0:
                        found.setdefault((source, int(ordinal)), Candidate()).combined_rank = rank
                if row.norm_name:
                    for rank, ordinal in enumerate(name_matches[qi]):
                        if ordinal >= 0:
                            found.setdefault((source, int(ordinal)), Candidate()).name_rank = rank
                block = self.blocks[source].get(row.block_name, ()) if row.block_name else ()
                if len(block) <= self.block_limit:
                    for ordinal in block:
                        found.setdefault((source, ordinal), Candidate()).exact_block = True
            for batch_ordinal, qi in enumerate(address_rows):
                found = result[qi]
                for rank, ordinal in enumerate(address_matches[batch_ordinal]):
                    if ordinal >= 0:
                        found.setdefault((source, int(ordinal)), Candidate()).address_rank = rank
        return result

    def needs_e5(self, query: Record, query_rate: float) -> bool:
        """Use a stable query subset, independent of labels and batch ordering."""
        return bool(self.e5_banks) and stable_fraction(query.entity_id + "|e5") < query_rate

    def add_e5(self, candidates: list[dict[tuple[int, int], Candidate]],
               e5_queries: dict[int, np.ndarray], *, top_k: int) -> None:
        if not e5_queries:
            return
        query_rows = sorted(e5_queries)
        vectors = np.ascontiguousarray(
            np.stack([e5_queries[i] for i in query_rows]), dtype=np.float32
        )
        for source, bank in self.e5_banks.items():
            scores, ordinals = bank.search(vectors, top_k)
            for batch_i, qi in enumerate(query_rows):
                found = candidates[qi]
                for rank, ordinal in enumerate(ordinals[batch_i]):
                    if ordinal < 0:
                        continue
                    ordinal = int(ordinal)
                    if ordinal >= len(self.records[source]):
                        raise RuntimeError("E5 index returned an invalid target ordinal")
                    found.setdefault((source, ordinal), Candidate()).e5_rank = rank

    @staticmethod
    def _rrf(origin: Candidate) -> float:
        # Reciprocal-rank fusion combines independent name, address, combined,
        # and semantic retrieval routes. Exact-name blocks receive a rank-zero
        # contribution so they survive the per-source candidate cap.
        score = 0.0
        for rank in (origin.combined_rank, origin.name_rank,
                     origin.address_rank, origin.e5_rank):
            if rank >= 0:
                score += 1.0 / (60.0 + rank + 1.0)
        if origin.exact_block:
            score += 1.0 / 61.0
        return score

    def prune(self, candidates: list[dict[tuple[int, int], Candidate]],
              max_per_source: int) -> None:
        """Bound model latency while preserving candidates with multi-route support."""
        if max_per_source < 1:
            raise ValueError("Maximum candidates per source must be positive")
        for qi, found in enumerate(candidates):
            kept: dict[tuple[int, int], Candidate] = {}
            for source in self.indexes:
                source_rows = [(key, origin) for key, origin in found.items()
                               if key[0] == source]
                source_rows.sort(key=lambda item: (
                    -self._rrf(item[1]),
                    -int(item[1].exact_block),
                    item[1].combined_rank if item[1].combined_rank >= 0 else 10**9,
                    item[1].e5_rank if item[1].e5_rank >= 0 else 10**9,
                    item[0][1],
                ))
                kept.update(source_rows[:max_per_source])
            candidates[qi] = kept

    def add_fit_truth(self, candidates: list[dict[tuple[int, int], Candidate]],
                      rows: list[Record], truth: dict[str, set[str]],
                      fit_ids: set[str]) -> None:
        """Positive injection is used for model fitting only."""
        for qi, row in enumerate(rows):
            if row.entity_id not in fit_ids:
                continue
            for target_id in truth[row.entity_id]:
                location = self.id_lookup.get(target_id)
                if location is None:
                    # A different country label cannot be reached by this
                    # country's index. Validation recall still counts it.
                    continue
                candidates[qi].setdefault(location, Candidate())

    def materialize(self, rows: list[Record], lexical_vectors: np.ndarray,
                    candidates: list[dict[tuple[int, int], Candidate]],
                    e5_queries: dict[int, np.ndarray]
                    ) -> tuple[list[list[str]], np.ndarray, list[int]]:
        ids_by_row: list[list[str]] = []
        features: list[np.ndarray] = []
        offsets = [0]
        for qi, row in enumerate(rows):
            ids: list[str] = []
            ordered = sorted(candidates[qi], key=lambda key: (key[0], key[1]))
            e5_query = e5_queries.get(qi)
            for source, ordinal in ordered:
                target = self.records[source][ordinal]
                origin = candidates[qi][(source, ordinal)]
                stored = self.embeddings[source][ordinal].astype(np.float32)
                name_cosine = float(np.dot(lexical_vectors[qi, :256], stored[:256]) / 0.8**2)
                address_cosine = float(np.dot(lexical_vectors[qi, 256:], stored[256:]) / 0.2**2)
                combined = 0.8 * name_cosine + 0.2 * address_cosine
                e5_score = (self.e5_banks[source].similarity(e5_query, ordinal)
                            if e5_query is not None else None)
                base = pair_features(row, target, combined, name_cosine,
                                     address_cosine, origin.combined_rank, source)
                extras = np.asarray((
                    1.0 / (origin.name_rank + 1) if origin.name_rank >= 0 else 0.0,
                    1.0 / (origin.address_rank + 1) if origin.address_rank >= 0 else 0.0,
                    float(origin.exact_block),
                    e5_score if e5_score is not None else np.nan,
                    1.0 / (origin.e5_rank + 1) if origin.e5_rank >= 0 else 0.0,
                    float(e5_score is not None), float(e5_query is not None),
                    float(origin.e5_rank >= 0), self._rrf(origin),
                ), dtype=np.float32)
                ids.append(target.entity_id)
                features.append(np.concatenate((base, extras)))
            ids_by_row.append(ids)
            offsets.append(len(features))
        matrix = (np.stack(features) if features else
                  np.empty((0, len(FEATURE_NAMES)), dtype=np.float32))
        return ids_by_row, matrix, offsets

"""Generate complete, resumable test predictions and both submission TSV files."""

from __future__ import annotations

import csv
import gc
import hashlib
import heapq
import json
import time
from contextlib import ExitStack
from pathlib import Path

import cupy as cp
import numpy as np
import xgboost as xgb

from .common import write_json
from .encoder import Encoder, require_cuda
from .hybrid_features import (FEATURE_NAMES, PIPELINE_VERSION,
                              HybridCountryRetriever, feature_code_signature)
from .hybrid_semantic import MODEL_ID, MODEL_REVISION, E5Encoder, bank_base
from .predict import _bucket_rows, _query_buckets, _spool_line

# Existing US and France outputs were produced by this exact scoring pipeline;
# the only subsequent changes are country-scoped orchestration and cache reuse.
_COMPATIBLE_LEGACY_CODE_SIGNATURES = {
    "b00c8f91be183aa847d80e0900ad47b6b1e2944544b0cc294287855d73e31972",
}


def _signature(path: Path) -> dict[str, int]:
    return {"size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}


def _cached_result_matches(output: Path, marker: Path, expected_rows: int,
                           run_signature: dict, *, allow_legacy_code: bool) -> bool:
    if not output.is_file() or not marker.is_file():
        return False
    try:
        saved = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if saved.get("count") != expected_rows:
        return False
    signature = saved.get("signature", {})
    if signature == run_signature:
        return True
    if not allow_legacy_code or signature.get("code") not in _COMPATIBLE_LEGACY_CODE_SIGNATURES:
        return False
    # The model, report, query partition, E5 banks, threshold and retrieval
    # settings must still match exactly. Only the orchestrator's code hash differs.
    return {key: value for key, value in signature.items() if key != "code"} == {
        key: value for key, value in run_signature.items() if key != "code"
    }


def _code_signature() -> str:
    digest = hashlib.sha256()
    code_dir = Path(__file__).resolve().parent
    for name in ("common.py", "encoder.py", "features.py", "ann.py", "hybrid_ann.py",
                 "predict.py", "hybrid_features.py", "hybrid_semantic.py",
                 "hybrid_predict.py"):
        digest.update(name.encode("utf-8"))
        digest.update((code_dir / name).read_bytes())
    return digest.hexdigest()


def predict_hybrid(data_dir: Path, lexical_dir: Path, artifact_dir: Path,
                   output_dir: Path, lexical_encoder: Encoder,
                   e5_encoder: E5Encoder, *, top_k: int = 25,
                   name_k: int = 16, address_k: int = 12,
                   nprobe: int = 48, e5_top_k: int = 24,
                   e5_sample_rate: float = 0.25,
                   e5_query_rate: float = 1.0,
                   e5_nprobe: int = 32,
                   max_candidates_per_source: int = 48,
                   inference_batch_size: int = 1024,
                   country_filter: set[str] | None = None) -> None:
    require_cuda()
    if inference_batch_size < 1:
        raise ValueError("Inference batch size must be positive")
    report_path = artifact_dir / "training_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected = {
        "pipeline_version": PIPELINE_VERSION,
        "feature_code_signature": feature_code_signature(),
        "lexical_dimension": lexical_encoder.dim,
        "e5_model": MODEL_ID,
        "e5_model_revision": MODEL_REVISION,
        "e5_dimension": e5_encoder.dim,
        "e5_max_length": e5_encoder.max_length,
        "e5_sample_rate": e5_sample_rate,
        "e5_query_rate": e5_query_rate,
        "e5_top_k": e5_top_k,
        "e5_nprobe": e5_nprobe,
        "top_k_per_source": top_k,
        "name_k": name_k,
        "address_k": address_k,
        "nprobe": nprobe,
        "max_candidates_per_source": max_candidates_per_source,
    }
    if tuple(report["feature_names"]) != FEATURE_NAMES or any(
        report.get(key) != value for key, value in expected.items()
    ):
        raise RuntimeError("Hybrid training and inference configurations differ")
    threshold = float(report["threshold"])
    model_path = artifact_dir / "pair_model.json"
    model = xgb.XGBClassifier(device="cuda")
    model.load_model(model_path)
    model.get_booster().set_param({"device": "cuda"})
    paths, expected_count = _query_buckets(data_dir, artifact_dir)
    if country_filter:
        unknown = country_filter - set(paths)
        if unknown:
            raise ValueError(f"Unknown prediction country(s): {', '.join(sorted(unknown))}")
    spool_manifest = json.loads(
        (artifact_dir / "test" / "query_spool" / "manifest.json").read_text(encoding="utf-8")
    )
    code_signature = _code_signature()
    result_paths: list[Path] = []
    for country, query_path in paths.items():
        output = query_path.with_suffix(".result.tsv")
        marker = query_path.with_suffix(".result.json")
        e5_signatures = {
            str(source): _signature(bank_base(artifact_dir, "test", country, source).with_suffix(".json"))
            for source in (2, 3)
            if bank_base(artifact_dir, "test", country, source).with_suffix(".json").exists()
        }
        run_signature = {
            "pipeline_version": PIPELINE_VERSION,
            "code": code_signature,
            "model": _signature(model_path),
            "report": _signature(report_path),
            "query": _signature(query_path),
            "e5_banks": e5_signatures,
            "threshold": threshold,
            "retrieval": expected,
        }
        expected_rows = int(spool_manifest["countries"][country])
        selected = country_filter is None or country in country_filter
        cached = _cached_result_matches(
            output, marker, expected_rows, run_signature,
            allow_legacy_code=not selected,
        )
        if not selected:
            if not cached:
                raise RuntimeError(
                    f"Cannot reuse {country}: its completed result is missing or incompatible. "
                    "Run predict without --country to rebuild all country results."
                )
            print(f"Reusing completed prediction for {country}", flush=True)
            result_paths.append(output)
            continue
        if country_filter is None and cached:
            print(f"Already predicted {country}", flush=True)
            result_paths.append(output)
            continue
        if country_filter is not None:
            print(f"Recomputing selected country {country}", flush=True)

        retriever = HybridCountryRetriever(
            data_dir, "test", lexical_dir, artifact_dir, country,
            lexical_encoder.dim, top_k=top_k, name_k=name_k,
            address_k=address_k, nprobe=nprobe,
            e5_sample_rate=e5_sample_rate,
            e5_max_length=e5_encoder.max_length,
            e5_nprobe=e5_nprobe,
        )
        temporary = output.with_suffix(".tmp")
        processed = 0
        country_started = time.perf_counter()
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            for batch in _bucket_rows(query_path, batch_size=inference_batch_size):
                ordinals = [ordinal for ordinal, _ in batch]
                rows = [row for _, row in batch]
                lexical_vectors = lexical_encoder.encode(rows, queries=True)
                candidates = retriever.lexical(rows, lexical_vectors)
                selected_indices = [i for i, row in enumerate(rows)
                                    if retriever.needs_e5(row, e5_query_rate)]
                e5_queries: dict[int, np.ndarray] = {}
                if selected_indices:
                    semantic_vectors = e5_encoder.encode(
                        [rows[i] for i in selected_indices], query=True
                    )
                    e5_queries = {
                        i: semantic_vectors[j] for j, i in enumerate(selected_indices)
                    }
                    retriever.add_e5(candidates, e5_queries, top_k=e5_top_k)
                retriever.prune(candidates, max_candidates_per_source)
                ids, features, offsets = retriever.materialize(
                    rows, lexical_vectors, candidates, e5_queries
                )
                scores = (cp.asnumpy(model.predict_proba(cp.asarray(features))[:, 1])
                          if len(features) else np.empty(0, dtype=np.float32))
                for i, row in enumerate(rows):
                    matches = [target for target, score in
                               zip(ids[i], scores[offsets[i]:offsets[i + 1]])
                               if score >= threshold]
                    writer.writerow((ordinals[i], row.entity_id,
                                     ",".join(ids[i]), ",".join(matches)))
                processed += len(batch)
                if processed % 8192 < len(batch) or processed == expected_rows:
                    elapsed = max(time.perf_counter() - country_started, 1e-9)
                    rate = processed / elapsed
                    print(f"Predicted {country}: {processed:,}/{expected_rows:,} "
                          f"({rate:,.1f} rows/s)", flush=True)
        if processed != expected_rows:
            raise RuntimeError(f"Prediction count mismatch for {country}: {processed} != {expected_rows}")
        temporary.replace(output)
        write_json(marker, {"country": country, "count": processed,
                            "signature": run_signature})
        result_paths.append(output)
        del retriever
        gc.collect()

    e5_encoder.close()
    output_dir.mkdir(parents=True, exist_ok=True)
    match_tmp = output_dir / "matching_results.tsv.tmp"
    candidate_tmp = output_dir / "candidate_pairs.tsv.tmp"
    with ExitStack() as stack:
        streams = [stack.enter_context(path.open("r", encoding="utf-8"))
                   for path in result_paths]
        match_stream = stack.enter_context(match_tmp.open("w", encoding="utf-8", newline=""))
        candidate_stream = stack.enter_context(
            candidate_tmp.open("w", encoding="utf-8", newline="")
        )
        match_writer = csv.writer(match_stream, delimiter="\t", lineterminator="\n")
        candidate_writer = csv.writer(candidate_stream, delimiter="\t", lineterminator="\n")
        match_writer.writerow(("source1_entity_id", "matched_entity_ids"))
        candidate_writer.writerow(("source1_entity_id", "candidate_entity_ids"))
        heap = []
        for i, stream in enumerate(streams):
            row = _spool_line(stream)
            if row is not None:
                heapq.heappush(heap, (row[0], i, row))
        count = 0
        while heap:
            ordinal, i, (_, source_id, candidates, matches) = heapq.heappop(heap)
            if ordinal != count:
                raise RuntimeError(f"Missing or duplicate Source 1 ordinal {count}")
            match_writer.writerow((source_id, matches))
            candidate_writer.writerow((source_id, candidates))
            count += 1
            next_row = _spool_line(streams[i])
            if next_row is not None:
                heapq.heappush(heap, (next_row[0], i, next_row))
    if count != expected_count:
        raise RuntimeError(f"Submission row count {count} != {expected_count}")
    match_tmp.replace(output_dir / "matching_results.tsv")
    candidate_tmp.replace(output_dir / "candidate_pairs.tsv")
    print(f"Wrote both hybrid submission files with {count:,} rows", flush=True)

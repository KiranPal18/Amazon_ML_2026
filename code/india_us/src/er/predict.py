"""Resumable country batches and exact final submission serialization."""

from __future__ import annotations

import csv
import gc
import heapq
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import cupy as cp
import xgboost as xgb

from .common import Record, partition_name, read_records, source_path, write_json
from .encoder import Encoder, require_cuda
from .features import CountryRetriever, FEATURE_NAMES


def _query_buckets(data_dir: Path, artifact_dir: Path) -> tuple[dict[str, Path], int]:
    spool = artifact_dir / "test" / "query_spool"
    manifest = spool / "manifest.json"
    source1_path = source_path(data_dir, "test", 1)
    source_signature = {"size": source1_path.stat().st_size,
                        "mtime_ns": source1_path.stat().st_mtime_ns}
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        paths = {country: spool / filename for country, filename in saved["files"].items()}
        if saved.get("source_signature") == source_signature and all(
            path.exists() for path in paths.values()
        ):
            return paths, int(saved["count"])
    spool.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    counts: dict[str, int] = {}
    with ExitStack() as stack:
        writers = {}
        for ordinal, record in enumerate(read_records(source1_path)):
            country = record.country
            if country not in writers:
                path = spool / f"{partition_name(country, 1)}.tsv"
                paths[country] = path
                stream = stack.enter_context(path.open("w", encoding="utf-8", newline=""))
                writers[country] = csv.writer(stream, delimiter="\t", lineterminator="\n")
                counts[country] = 0
            writers[country].writerow((ordinal, record.entity_id, record.name,
                                       record.address, record.country))
            counts[country] += 1
    total = sum(counts.values())
    write_json(manifest, {"files": {c: p.name for c, p in paths.items()},
                          "countries": counts, "count": total,
                          "source_signature": source_signature})
    return paths, total


def _bucket_rows(path: Path, batch_size: int = 512):
    if batch_size < 1:
        raise ValueError("Inference batch size must be positive")
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        batch = []
        for row in reader:
            ordinal = int(row[0])
            record = Record.from_row({"entity_id": row[1], "business_name": row[2],
                                      "business_address": row[3], "country": row[4]})
            batch.append((ordinal, record))
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch


def _spool_line(stream):
    line = stream.readline()
    if not line:
        return None
    ordinal, sid, candidates, matches = line.rstrip("\n").split("\t")
    return int(ordinal), sid, candidates, matches


def predict(data_dir: Path, artifact_dir: Path, output_dir: Path,
            encoder: Encoder, *, top_k: int = 25, nprobe: int = 48) -> None:
    require_cuda()
    report = json.loads((artifact_dir / "training_report.json").read_text(encoding="utf-8"))
    if tuple(report["feature_names"]) != FEATURE_NAMES or report["dimension"] != encoder.dim:
        raise RuntimeError("Training and inference feature configuration differ")
    if report["top_k_per_source"] != top_k or report["nprobe"] != nprobe:
        raise RuntimeError("Retrieval parameters differ from validation settings")
    threshold = float(report["threshold"])
    model = xgb.XGBClassifier(device="cuda")
    model_path = artifact_dir / "pair_model.json"
    model.load_model(model_path)
    model.get_booster().set_param({"device": "cuda"})
    paths, expected_count = _query_buckets(data_dir, artifact_dir)
    spool_manifest = json.loads((artifact_dir / "test" / "query_spool" / "manifest.json").read_text(
        encoding="utf-8"))
    model_signature = {"size": model_path.stat().st_size,
                       "mtime_ns": model_path.stat().st_mtime_ns}
    result_paths = []
    for country, query_path in paths.items():
        output = query_path.with_suffix(".result.tsv")
        marker = query_path.with_suffix(".result.json")
        if output.exists() and marker.exists():
            saved = json.loads(marker.read_text(encoding="utf-8"))
            expected_rows = spool_manifest["countries"][country]
            if (saved.get("count") == expected_rows
                    and saved.get("threshold") == threshold
                    and saved.get("top_k") == top_k
                    and saved.get("nprobe") == nprobe
                    and saved.get("model_signature") == model_signature):
                print(f"Already predicted {country}", flush=True)
                result_paths.append(output)
                continue
        retriever = CountryRetriever(data_dir, "test", artifact_dir, country,
                                     encoder.dim, top_k=top_k, nprobe=nprobe)
        temp = output.with_suffix(".tmp")
        processed = 0
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            for batch in _bucket_rows(query_path):
                ordinals = [i for i, _ in batch]
                records = [r for _, r in batch]
                vectors = encoder.encode(records, queries=True)
                ids, features, offsets = retriever.candidates(records, vectors)
                scores = (cp.asnumpy(model.predict_proba(cp.asarray(features))[:, 1])
                          if len(features) else np.empty(0, dtype=np.float32))
                for i, row in enumerate(records):
                    matches = [candidate for candidate, score in
                               zip(ids[i], scores[offsets[i]:offsets[i + 1]])
                               if score >= threshold]
                    writer.writerow((ordinals[i], row.entity_id,
                                     ",".join(ids[i]), ",".join(matches)))
                processed += len(batch)
                if processed % 8192 < 128:
                    print(f"Predicted {country}: {processed:,} rows", flush=True)
        temp.replace(output)
        write_json(marker, {"country": country, "count": processed,
                            "threshold": threshold, "top_k": top_k,
                            "nprobe": nprobe, "model_signature": model_signature})
        result_paths.append(output)
        del retriever
        gc.collect()

    output_dir.mkdir(parents=True, exist_ok=True)
    match_tmp = output_dir / "matching_results.tsv.tmp"
    candidate_tmp = output_dir / "candidate_pairs.tsv.tmp"
    with ExitStack() as stack:
        streams = [stack.enter_context(path.open("r", encoding="utf-8"))
                   for path in result_paths]
        match_stream = stack.enter_context(match_tmp.open("w", encoding="utf-8", newline=""))
        candidate_stream = stack.enter_context(candidate_tmp.open("w", encoding="utf-8", newline=""))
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
            ordinal, i, (_, sid, candidates, matches) = heapq.heappop(heap)
            if ordinal != count:
                raise RuntimeError(f"Missing or duplicate Source 1 ordinal {count}")
            match_writer.writerow((sid, matches))
            candidate_writer.writerow((sid, candidates))
            count += 1
            next_row = _spool_line(streams[i])
            if next_row is not None:
                heapq.heappush(heap, (next_row[0], i, next_row))
    if count != expected_count:
        raise RuntimeError(f"Submission row count {count} != {expected_count}")
    match_tmp.replace(output_dir / "matching_results.tsv")
    candidate_tmp.replace(output_dir / "candidate_pairs.tsv")
    print(f"Wrote both submission files with {count:,} rows to {output_dir}", flush=True)

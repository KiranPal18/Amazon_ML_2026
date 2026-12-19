"""Resumable, country-partitioned target embedding serialization."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from .common import partition_name, read_records, source_path, write_json
from .encoder import Encoder, MODEL_ID


def counts_for_split(data_dir: Path, split: str, artifact_dir: Path) -> dict:
    path = artifact_dir / split / "counts.json"
    if path.exists():
        import json
        return json.loads(path.read_text(encoding="utf-8"))
    counts = {}
    for source in (2, 3):
        tally = Counter(row.country for row in read_records(source_path(data_dir, split, source)))
        counts[str(source)] = dict(sorted(tally.items()))
    write_json(path, counts)
    return counts


def embedding_path(artifact_dir: Path, split: str, country: str, source: int) -> Path:
    return artifact_dir / split / "embeddings" / f"{partition_name(country, source)}.f16"


def encode_targets(data_dir: Path, split: str, artifact_dir: Path, encoder: Encoder) -> None:
    counts = counts_for_split(data_dir, split, artifact_dir)
    for source in (2, 3):
        countries = counts[str(source)]
        matrices = {}
        progress_paths = {}
        progress_data = {}
        written = {}
        seen = Counter()
        buffers = {country: [] for country in countries}
        for country, count in countries.items():
            path = embedding_path(artifact_dir, split, country, source)
            progress = path.with_suffix(".json")
            progress_paths[country] = progress
            expected = {"model": MODEL_ID, "dim": encoder.dim, "count": count,
                        "source": source, "country": country}
            done = 0
            if progress.exists():
                import json
                saved = json.loads(progress.read_text(encoding="utf-8"))
                if any(saved.get(k) != v for k, v in expected.items()):
                    raise ValueError(f"Embedding configuration changed for {path}")
                done = int(saved["done"])
                if done == count:
                    expected_size = count * encoder.dim * np.dtype(np.float16).itemsize
                    if not path.exists() or path.stat().st_size != expected_size:
                        raise RuntimeError(f"Completed embedding is missing or truncated: {path}")
                    print(f"Already embedded {split} {country} S{source}: {count:,}", flush=True)
                    continue
            elif path.exists():
                raise RuntimeError(f"Untracked partial embedding file: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            matrices[country] = np.memmap(
                path, dtype=np.float16, mode="r+" if path.exists() else "w+",
                shape=(count, encoder.dim),
            )
            progress_data[country] = expected
            written[country] = done

        if not matrices:
            continue

        def flush(country: str) -> None:
            buffer = buffers[country]
            if not buffer:
                return
            start = written[country]
            end = start + len(buffer)
            matrices[country][start:end] = encoder.encode(buffer, queries=False).astype(np.float16)
            matrices[country].flush()
            written[country] = end
            write_json(progress_paths[country], {**progress_data[country], "done": end})
            buffers[country] = []
            if end % (encoder.batch_size * 8) < encoder.batch_size or end == countries[country]:
                print(f"Embedded {split} {country} S{source}: {end:,}/{countries[country]:,}", flush=True)

        for record in read_records(source_path(data_dir, split, source)):
            country = record.country
            if country not in countries:
                raise ValueError(f"Unexpected country {country!r} in {split} S{source}")
            seen[country] += 1
            if country not in matrices or seen[country] <= written[country]:
                continue
            buffers[country].append(record)
            if len(buffers[country]) >= encoder.batch_size:
                flush(country)
        # This loop releases each memmap as soon as its partition is complete.
        # Iterate over a snapshot because entries are removed below.
        for country in list(matrices):
            flush(country)
            if seen[country] != countries[country] or written[country] != countries[country]:
                raise RuntimeError(
                    f"Count mismatch for {split} {country} S{source}: "
                    f"seen={seen[country]}, written={written[country]}, expected={countries[country]}"
                )
            del matrices[country]
            print(f"Completed embeddings {split} {country} S{source}: {countries[country]:,}", flush=True)

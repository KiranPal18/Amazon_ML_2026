#!/usr/bin/env python3
"""Build final TSVs using saved predictions and the France heuristic output.

This script is intentionally standard-library-only and streams the large TSVs.
It does not train or run any model.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
OUTPUTS = ROOT / "output"
MATCH_HEADER = ["source1_entity_id", "matched_entity_ids"]
CANDIDATE_HEADER = ["source1_entity_id", "candidate_entity_ids"]
EXPECTED_QUERIES = 1_732_544
EXPECTED_FRANCE_QUERIES = 259_452


def read_tsv(path: Path, expected_header: list[str]):
    f = path.open("r", encoding="utf-8-sig", newline="")
    reader = csv.reader(f, delimiter="\t")
    try:
        header = next(reader)
    except StopIteration:
        f.close()
        raise ValueError(f"Empty TSV: {path}")
    if header != expected_header:
        f.close()
        raise ValueError(f"Unexpected header in {path}: {header!r}")
    return f, reader


def parse_ids(raw: str, role: str, source: str, line_no: int) -> list[str]:
    if not raw:
        return []
    values = raw.split(",")
    if any(not value for value in values):
        raise ValueError(f"Empty {role} ID at {source}:{line_no}")
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate {role} IDs at {source}:{line_no}")
    allowed = ("S2-", "S3-")
    if any(not value.startswith(allowed) for value in values):
        raise ValueError(f"Unexpected {role} ID prefix at {source}:{line_no}")
    return values


def rows(path: Path, header: list[str]):
    handle, reader = read_tsv(path, header)
    try:
        for line_no, row in enumerate(reader, 2):
            if len(row) != 2 or not row[0].startswith("S1-"):
                raise ValueError(f"Malformed row at {path}:{line_no}")
            yield line_no, row[0], row[1]
    finally:
        handle.close()


def load_france(path: Path) -> dict[str, list[str]]:
    france: dict[str, list[str]] = {}
    for line_no, query_id, raw_ids in rows(path, MATCH_HEADER):
        if query_id in france:
            raise ValueError(f"Duplicate France query {query_id} at {path}:{line_no}")
        france[query_id] = parse_ids(raw_ids, "matched", str(path), line_no)
    if len(france) != EXPECTED_FRANCE_QUERIES:
        raise ValueError(
            f"Expected {EXPECTED_FRANCE_QUERIES:,} France queries, found {len(france):,}. "
            "Check that the supplied heuristic TSV is the complete France result."
        )
    return france


def write_blend(matches_path: Path, candidates_path: Path, france_path: Path) -> dict:
    france = load_france(france_path)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    match_tmp = OUTPUTS / "matching_results.tsv.tmp"
    candidate_tmp = OUTPUTS / "candidate_pairs.tsv.tmp"
    match_final = OUTPUTS / "matching_results.tsv"
    candidate_final = OUTPUTS / "candidate_pairs.tsv"

    seen_queries: set[str] = set()
    used_france: set[str] = set()
    query_count = 0
    replaced_count = 0
    added_edges = 0
    matched_edges = 0
    candidate_edges = 0

    match_file, match_reader = read_tsv(matches_path, MATCH_HEADER)
    candidate_file, candidate_reader = read_tsv(candidates_path, CANDIDATE_HEADER)
    try:
        with match_tmp.open("w", encoding="utf-8", newline="") as mf, candidate_tmp.open(
            "w", encoding="utf-8", newline=""
        ) as cf:
            mw = csv.writer(mf, delimiter="\t", lineterminator="\n")
            cw = csv.writer(cf, delimiter="\t", lineterminator="\n")
            mw.writerow(MATCH_HEADER)
            cw.writerow(CANDIDATE_HEADER)

            for line_no, pair in enumerate(zip(match_reader, candidate_reader, strict=True), 2):
                match_row, candidate_row = pair
                if len(match_row) != 2 or len(candidate_row) != 2:
                    raise ValueError(f"Malformed input row around line {line_no}")
                query_id, raw_matches = match_row
                candidate_query, raw_candidates = candidate_row
                if query_id != candidate_query:
                    raise ValueError(
                        f"Input files are out of alignment at line {line_no}: "
                        f"{query_id!r} vs {candidate_query!r}"
                    )
                if not query_id.startswith("S1-") or query_id in seen_queries:
                    raise ValueError(f"Invalid or repeated S1 ID at line {line_no}: {query_id!r}")
                seen_queries.add(query_id)
                query_count += 1

                base_matches = parse_ids(raw_matches, "matched", str(matches_path), line_no)
                candidate_ids = parse_ids(raw_candidates, "candidate", str(candidates_path), line_no)
                if query_id in france:
                    final_matches = france[query_id]
                    used_france.add(query_id)
                    replaced_count += 1
                else:
                    final_matches = base_matches

                candidate_set = set(candidate_ids)
                missing = [target for target in final_matches if target not in candidate_set]
                if missing:
                    candidate_ids.extend(missing)
                    candidate_set.update(missing)
                    added_edges += len(missing)

                if any(target not in candidate_set for target in final_matches):
                    raise AssertionError(f"Match not present in candidates for {query_id}")
                mw.writerow((query_id, ",".join(final_matches)))
                cw.writerow((query_id, ",".join(candidate_ids)))
                matched_edges += len(final_matches)
                candidate_edges += len(candidate_ids)
    except BaseException:
        match_tmp.unlink(missing_ok=True)
        candidate_tmp.unlink(missing_ok=True)
        raise
    finally:
        match_file.close()
        candidate_file.close()

    if query_count != EXPECTED_QUERIES:
        match_tmp.unlink(missing_ok=True)
        candidate_tmp.unlink(missing_ok=True)
        raise ValueError(f"Expected {EXPECTED_QUERIES:,} queries, found {query_count:,}")
    absent = set(france) - used_france
    if absent:
        match_tmp.unlink(missing_ok=True)
        candidate_tmp.unlink(missing_ok=True)
        example = next(iter(absent))
        raise ValueError(f"France query not found in baseline predictions: {example}")

    os.replace(match_tmp, match_final)
    os.replace(candidate_tmp, candidate_final)
    report = {
        "query_rows": query_count,
        "france_rows_replaced": replaced_count,
        "matched_edges": matched_edges,
        "candidate_edges": candidate_edges,
        "france_matches_added_to_candidate_file": added_edges,
        "outputs": [match_final.name, candidate_final.name],
    }
    (OUTPUTS / "merge_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, default=INPUTS / "current_matching_results.tsv")
    parser.add_argument("--candidates", type=Path, default=INPUTS / "current_candidate_pairs.tsv")
    parser.add_argument("--france", type=Path, default=INPUTS / "france_heuristic_predictions.tsv")
    args = parser.parse_args()
    try:
        report = write_blend(args.matches, args.candidates, args.france)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

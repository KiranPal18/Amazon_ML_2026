"""One streaming pass over each TSV; exact census + labeled random-sample EDA."""
from __future__ import annotations

import argparse
import collections
import json
import random
import statistics
from pathlib import Path

from rapidfuzz.fuzz import ratio, token_set_ratio
from .common import DATA_DEFAULT, dump, log, rows, source_path
from .normalize import record


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)
    anchors = []
    stats = {}
    truth = {}
    counts = collections.Counter()
    def scan(split, source, selected=None):
        st = collections.Counter()
        country = collections.Counter()
        lengths = []
        examples = []
        for i, row in enumerate(rows(source_path(args.data, split, source)), 1):
            country[row["country"]] += 1
            name, addr = row["business_name"], row["business_address"]
            st["empty_name"] += not name.strip()
            st["empty_address"] += not addr.strip()
            st["non_ascii_name"] += not name.isascii()
            st["devanagari_name"] += any("\u0900" <= c <= "\u097f" for c in name)
            st["non_ascii_address"] += not addr.isascii()
            if len(examples) < 8 and (not name.isascii()):
                examples.append(row)
            if i <= 10000:
                lengths.append((len(name), len(addr)))
            if split == "train" and source == 1:
                if len(anchors) < args.sample:
                    anchors.append(row)
                else:
                    j = rng.randrange(i)
                    if j < args.sample:
                        anchors[j] = row
            if selected is not None and row["entity_id"] in selected:
                selected[row["entity_id"]] = row
            if i % 1000000 == 0:
                log(f"EDA {split} source{source}: {i:,} rows")
        st["rows"] = i if 'i' in locals() else 0
        result = dict(st)
        result.update(countries=dict(country), first_10000_mean_name_length=statistics.mean(x[0] for x in lengths),
                      first_10000_mean_address_length=statistics.mean(x[1] for x in lengths), examples=examples)
        stats[f"{split}_source{source}"] = result
        log(f"EDA {split} source{source}: {st['rows']:,} total; {dict(country)}")

    scan("train", 1)
    anchor_ids = {r["entity_id"] for r in anchors}
    selected = {}
    for row in rows(Path(args.data) / "train/train_ground_truth.tsv"):
        ids = [x for x in row["matched_entity_ids"].split(",") if x]
        counts[len(ids)] += 1
        if row["source1_entity_id"] in anchor_ids:
            truth[row["source1_entity_id"]] = ids
            selected.update(dict.fromkeys(ids))
    for s in (2, 3):
        scan("train", s, selected)
    for s in (1, 2, 3):
        scan("test", s)
    pair_counts = collections.Counter()
    by_country = collections.defaultdict(collections.Counter)
    cases = collections.defaultdict(list)
    anchor_map = {r["entity_id"]: r for r in anchors}
    for aid, mids in truth.items():
        a = record(anchor_map[aid])
        for mid in mids:
            if selected[mid] is None:
                pair_counts["missing_target"] += 1
                continue
            b = record(selected[mid])
            nr, ar = ratio(a.c, b.c) / 100, token_set_ratio(a.a, b.a) / 100
            flags = {"pairs": True, "country_mismatch": a.country != b.country,
                     "exact_name": bool(a.n) and a.n == b.n,
                     "exact_core_name": bool(a.c) and a.c == b.c,
                     "exact_address": bool(a.a) and a.a == b.a,
                     "address_token_set_95": ar >= .95, "name_ratio_below_50": nr < .5,
                     "no_shared_name_token": not (a.name_tokens & b.name_tokens),
                     "no_shared_address_token": not (a.addr_tokens & b.addr_tokens),
                     "disjoint_numbers": bool(a.numbers and b.numbers) and not (a.numbers & b.numbers),
                     "long_number_conflict": bool(a.longnums and b.longnums) and not (a.longnums & b.longnums),
                     "cross_script_name": a.name.isascii() != b.name.isascii(),
                     "strong_address_weak_name": ar >= .95 and nr < .5}
            for k, flag in flags.items():
                pair_counts[k] += flag
                by_country[a.country][k] += flag
                if flag and k not in {"pairs", "exact_name", "exact_core_name"} and len(cases[k]) < 12:
                    cases[k].append({"anchor": anchor_map[aid], "target": selected[mid],
                                     "core_name_ratio": nr, "address_token_set_ratio": ar})
    dump(out / "census.json", stats)
    dump(out / "positive_patterns.json", {"sample_anchors": len(anchors), "sample_labeled_anchors": len(truth),
         "match_count_distribution": dict(sorted(counts.items())), "pair_counts": dict(pair_counts),
         "by_country": {k: dict(v) for k, v in by_country.items()}, "examples": cases})
    dump(out / "labeled_sample.json", {"anchors": anchors, "truth": truth,
                                      "targets": [r for r in selected.values() if r]})
    lines = ["# Measured EDA", "", f"Random seed 2026; {len(anchors):,} uniformly reservoir-sampled train anchors.", "",
             "Counts below are exact full-file counts. Positive-pair patterns are sample estimates.", "",
             "| File | Rows | Countries |", "|---|---:|---|"]
    for k, v in stats.items():
        lines.append(f"| {k} | {v['rows']:,} | {v['countries']} |")
    total = sum(counts.values())
    lines += ["", f"Ground-truth anchors: {total:,}; singletons: {counts[0]:,} ({counts[0]/max(total,1):.2%}).",
              "", "| Positive-pair pattern | Count | Fraction |", "|---|---:|---:|"]
    for k, v in pair_counts.items():
        lines.append(f"| {k} | {v:,} | {v/max(pair_counts['pairs'],1):.2%} |")
    lines += ["", "These are positive-pair statistics, not heuristic precision estimates. Negative retrieval examples are required before trusting any matching rule."]
    (out / "EDA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"EDA saved to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=DATA_DEFAULT)
    p.add_argument("--out", default="reports/eda")
    p.add_argument("--sample", type=int, default=4000)
    run(p.parse_args())


if __name__ == "__main__":
    main()

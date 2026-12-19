"""Measure heuristic precision on retrieved negatives; inspect missed true links."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import pandas as pd
from .common import dump,log
from .features import pair_features
from .normalize import record
from .retrieval import Retriever


def run(a):
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    statistics=collections.defaultdict(lambda:[0,0])
    for path in sorted(Path(a.pairs).glob("part-*.parquet")):
        f=pd.read_parquet(path)
        if not len(f):
            continue
        f=f[f.partition==a.partition]
        rules={"exact_name_and_address":(f.core_exact==1)&(f.addr_sort>.99),
               "exact_name_shared_number":(f.core_exact==1)&(f.number_shared==1),
               "strong_address_weak_name":(f.at_jaccard>.9)&(f.core_ratio<.5),
               "strong_name_conflicting_number":(f.core_sort>.9)&(f.number_conflict==1),
               "ocr_improves_ratio":f.ocr_name_ratio>f.core_ratio+.10,
               "compact_improves_ratio":f.compact_name_ratio>f.core_ratio+.10,
               "cross_script_strong_address":(f.cross_script==1)&(f.at_jaccard>.8),
               "acronym_strong_address":(f.acronym_expansion==1)&(f.at_jaccard>.8),
               "alias_improves_name":f.alias_name_ratio>f.core_ratio+.10,
               "alias_improves_address":f.alias_addr_sort>f.addr_sort+.10}
        for name,mask in rules.items():
            for country in ["all"]+sorted(f.country.unique()):
                selected=mask if country=="all" else mask&(f.country==country)
                counts=statistics[(name,country)]
                counts[0]+=int(selected.sum())
                counts[1]+=int(f.loc[selected,"label"].sum())
    rows=[]
    for (name,country),(n,tp) in statistics.items():
        rows.append({"rule":name,"country":country,"support":n,"true_matches":tp,"precision":tp/n if n else None})
    pd.DataFrame(rows).to_csv(out/"heuristic_precision.tsv",sep="\t",index=False)
    selected=json.loads((Path(a.pairs)/"selected.json").read_text(encoding="utf-8"))
    anchor_rows={r["entity_id"]:r for r,truth in selected}
    meta=json.loads((Path(a.pairs)/"anchors.json").read_text(encoding="utf-8"))
    index=Retriever(a.index)
    examples=[]
    for m in meta:
        if m["partition"]!=a.partition:
            continue
        for target in m["missed"]:
            ar=record(anchor_rows[m["id"]]); br=index.by_id(target)
            examples.append({"anchor":anchor_rows[m["id"]],"missing_target":vars(br) if br else target,
                             "features":pair_features(ar,br,{},index) if br else None})
            if len(examples)>=a.examples:
                break
        if len(examples)>=a.examples:
            break
    dump(out/"retrieval_miss_examples.json",examples)
    report=json.loads((Path(a.pairs)/"retrieval_report.json").read_text(encoding="utf-8"))
    lines=["# Diagnostic conclusions","",f"Heuristic precision measured on **{a.partition}** candidate pairs, including naturally retrieved hard negatives.",
           "Rules overlap; precision is conditional on this candidate population and is not a leaderboard score.","",
           "| Rule | Country | Support | Precision |","|---|---|---:|---:|"]
    for r in rows:
        value="unmeasured" if r["precision"] is None else f"{r['precision']:.4f}"
        lines.append(f"| {r['rule']} | {r['country']} | {r['support']} | {value} |")
    lines += ["",f"Retrieval pair recall: {report['all']['pair_recall']:.4%}; oracle macro F0.5 ceiling: {report['all']['macro_f05_ceiling']:.6f}.",
              f"Up to {len(examples)} missed true links with raw fields and features are saved for inspection.",
              "Low-support precision estimates should not become automatic match rules. Numeric mismatches and name aliases remain model evidence."]
    (out/"CONCLUSIONS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    index.con.close()
    log(f"Diagnostics saved to {out}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs",default="artifacts/pairs")
    p.add_argument("--index",default="artifacts/train.sqlite")
    p.add_argument("--out",default="reports/diagnostics")
    p.add_argument("--partition",choices=["fit","dev","cal","audit"],default="fit")
    p.add_argument("--examples",type=int,default=200)
    run(p.parse_args())


if __name__=="__main__":
    main()

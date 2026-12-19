"""Sample reference entities, retrieve against ALL training targets, cache features."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import random
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from .common import DATA_DEFAULT, VERSION, batches, bucket, dump, fingerprint, log, rows, source_path
from .features import feature_rows, heuristic
from .normalize import core, record
from .retrieval import Retriever

INDEX = None


def init_worker(index, candidates, route_k, bridge):
    global INDEX
    INDEX = Retriever(index, candidates, route_k, bridge)


def split_for(row):
    # Same normalized brand stays together, including frequent chain names.
    g = bucket(row["country"].casefold()+"|"+core(row["business_name"]))
    return "fit" if g < 6000 else "dev" if g < 7500 else "cal" if g < 9000 else "audit"


def work(batch):
    output, meta = [], []
    for row, truth in batch:
        a = record(row)
        start = time.perf_counter()
        cand = INDEX.generate(a)
        fs = feature_rows(a,cand,INDEX)
        partition = split_for(row)
        got = {b.id for b,_ in cand}
        meta.append({"id":a.id,"country":a.country,"partition":partition,"truth":truth,
                     "candidates":len(cand),"found":len(got & set(truth)),
                     "missed": sorted(set(truth)-got), "seconds":time.perf_counter()-start})
        for (b,_), f in zip(cand,fs):
            output.append({"anchor":a.id,"target":b.id,"country":a.country,"partition":partition,
                           "label":int(b.id in truth),"heuristic":heuristic(f),**f})
    return output,meta


def choose(data, n, seed):
    rng = random.Random(seed)
    sample = []
    for i,row in enumerate(rows(source_path(data,"train",1)),1):
        if len(sample)<n:
            sample.append(row)
        else:
            j = rng.randrange(i)
            if j<n:
                sample[j]=row
    return sorted(sample,key=lambda r:r["entity_id"])


def prepare(args):
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    manifest = out/"manifest.json"
    index_manifest = Path(args.index).with_suffix(".json")
    if not index_manifest.exists():
        raise ValueError("Index completion manifest is missing; finish src.index first")
    index_info=json.loads(index_manifest.read_text(encoding="utf-8"))
    if index_info["split"]!="train" or index_info["input"]!=fingerprint(args.data,"train"):
        raise ValueError("Training index does not match the supplied training files")
    gt_path=Path(args.data)/"train/train_ground_truth.tsv"
    identity = {"version":VERSION,"index":index_info,
                "ground_truth":{"size":gt_path.stat().st_size,"mtime_ns":gt_path.stat().st_mtime_ns},
                "sample":args.sample,"seed":args.seed,"candidates":args.candidates,
                "route_k":args.route_k,"bridge":args.bridge}
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != identity:
            raise ValueError("Different preparation settings; use a new --out directory")
    else:
        if list(out.glob("part-*.parquet")):
            raise ValueError("Unidentified cached parts; use a new --out directory")
        dump(manifest,identity)
    selected_path=out/"selected.json"
    if selected_path.exists():
        items=json.loads(selected_path.read_text(encoding="utf-8"))
    else:
        log(f"Selecting {args.sample:,} reference entities uniformly, then reading their labels")
        selected=choose(args.data,args.sample,args.seed)
        wanted={x["entity_id"] for x in selected}
        truth={r["source1_entity_id"]:[x for x in r["matched_entity_ids"].split(",") if x]
               for r in rows(Path(args.data)/"train/train_ground_truth.tsv") if r["source1_entity_id"] in wanted}
        if set(truth)!=wanted:
            raise ValueError("Missing labels for sampled source1 entities")
        owners={}
        for row in selected:
            for t in truth[row["entity_id"]]:
                if t in owners and owners[t] != row["entity_id"]:
                    raise ValueError(f"Target {t} has multiple sampled true owners; revise grouping before training")
                owners[t]=row["entity_id"]
        items=[(row,truth[row["entity_id"]]) for row in selected]
        dump(selected_path,items)
    pending=[]
    for number,batch in enumerate(batches(items,128)):
        if not (out/f"part-{number:05}.parquet").exists() or not (out/f"part-{number:05}.json").exists():
            pending.append((number,batch))
    log(f"Feature batches remaining: {len(pending)}; workers={args.workers}")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),initializer=init_worker,
            initargs=(args.index,args.candidates,args.route_k,args.bridge)) as pool:
        # Bounded queue: Executor.map in Python 3.12 would eagerly buffer the full run.
        active={}
        it=iter(pending)
        for _ in range(args.workers*2):
            item=next(it,None)
            if item:
                active[pool.submit(work,item[1])]=item[0]
        completed=0
        while active:
            done,_=concurrent.futures.wait(active,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                number=active.pop(future)
                data,meta=future.result()
                dest=out/f"part-{number:05}.parquet"
                if data:
                    tab=pa.Table.from_pylist(data)
                    for name in tab.column_names:
                        if name not in {"anchor","target","country","partition","label"}:
                            tab=tab.set_column(tab.column_names.index(name),name,tab[name].cast(pa.float32()))
                else:
                    tab=pa.table({"anchor":pa.array([],type=pa.string()),"target":pa.array([],type=pa.string())})
                pq.write_table(tab,dest.with_suffix(".tmp"),compression="zstd")
                os.replace(dest.with_suffix(".tmp"),dest)
                dump(out/f"part-{number:05}.json",meta)
                completed+=1
                log(f"Feature batch {number}: {len(meta)} anchors, {len(data):,} pairs ({completed}/{len(pending)} this run)")
                item=next(it,None)
                if item:
                    active[pool.submit(work,item[1])]=item[0]
    all_meta=[]
    for path in sorted(out.glob("part-*.json")):
        all_meta.extend(json.loads(path.read_text(encoding="utf-8")))
    dump(out/"anchors.json",all_meta)
    report={}
    for country in ["all"]+sorted({m["country"] for m in all_meta}):
        ms=[m for m in all_meta if country=="all" or m["country"]==country]
        total=sum(len(m["truth"]) for m in ms)
        found=sum(m["found"] for m in ms)
        # Oracle metric includes singleton=1 and unretrieved true links in denominator.
        ceiling=np.mean([1. if not m["truth"] else 1.25*m["found"]/(.25*len(m["truth"])+m["found"]) for m in ms])
        report[country]={"anchors":len(ms),"true_links":total,"found_links":found,
                         "pair_recall":found/max(total,1),"macro_f05_ceiling":ceiling,
                         "all_links_found_fraction":np.mean([m["found"]==len(m["truth"]) for m in ms]),
                         "mean_candidates":np.mean([m["candidates"] for m in ms]),
                         "mean_seconds_per_anchor":np.mean([m["seconds"] for m in ms])}
    dump(out/"retrieval_report.json",report)
    log(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default=DATA_DEFAULT)
    p.add_argument("--index",default="artifacts/train.sqlite")
    p.add_argument("--out",default="artifacts/pairs")
    p.add_argument("--sample",type=int,default=12000)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--candidates",type=int,default=64)
    p.add_argument("--route-k",type=int,default=32)
    p.add_argument("--bridge",type=int,default=2)
    p.add_argument("--workers",type=int,default=2)
    prepare(p.parse_args())


if __name__=="__main__":
    main()

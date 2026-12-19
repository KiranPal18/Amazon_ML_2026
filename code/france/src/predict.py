"""Resumable inference with exact scored-candidate TSVs and bounded memory."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import time
import math
from collections import Counter
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from .common import DATA_DEFAULT, VERSION, batches, dump, fingerprint, log, rows, source_path
from .features import feature_rows, heuristic
from .metrics import decode_group
from .normalize import record
from .retrieval import Retriever

INDEX=None
BUNDLE=None
MODELS=None
DEADLINE_FAST=False


def init_worker(index,model_dir,low_memory=False,deadline_fast=False,cache_records=None):
    global INDEX,BUNDLE,MODELS,DEADLINE_FAST
    DEADLINE_FAST=deadline_fast
    BUNDLE=json.loads((Path(model_dir)/"bundle.json").read_text(encoding="utf-8"))
    INDEX=Retriever(index,low_memory=low_memory,**BUNDLE["retrieval"])
    if cache_records is not None:
        INDEX.record_limit=cache_records
    MODELS=[]
    for path in BUNDLE["models"]:
        model=CatBoostClassifier()
        model.load_model(str(Path(model_dir)/path))
        MODELS.append(model)


def infer_part(number,batch,directory):
    started=time.perf_counter()
    candidates=[]; features=[]; positions=[]
    retrieval_seconds=features_seconds=0.; retrieved_pairs=0
    for row in batch:
        a=record(row)
        timing=time.perf_counter()
        cand=INDEX.generate(a)
        retrieved_pairs+=len(cand)
        retrieval_seconds+=time.perf_counter()-timing
        timing=time.perf_counter()
        selected=([i for i,(b,_) in enumerate(cand) if i<8 or np.float32(INDEX.cheap(a,b))>=.60]
                  if DEADLINE_FAST else None)
        kept=cand if selected is None else [cand[i] for i in selected]
        positions.append((a.id,len(features),len(kept),[b.id for b,_ in kept]))
        features.extend(feature_rows(a,cand,INDEX,selected=selected))
        features_seconds+=time.perf_counter()-timing
        candidates.append((a.id,[b.id for b,_ in kept]))
    timing=time.perf_counter()
    if MODELS and features:
        X=np.array([[f[n] for n in BUNDLE["features"]] for f in features],dtype=np.float32)
        probability=np.mean([m.predict_proba(X,thread_count=1)[:,1] for m in MODELS],axis=0)
    else:
        probability=np.array([heuristic(f) for f in features])
    scoring_seconds=time.perf_counter()-timing
    root=Path(directory)
    paths={k:root/f"part-{number:06}.{k}.tsv" for k in ("matching","candidate","scores")}
    policy=BUNDLE["policy"]
    matches=0
    with paths["matching"].with_suffix(".tmp").open("w",encoding="utf-8",newline="") as mf, \
         paths["candidate"].with_suffix(".tmp").open("w",encoding="utf-8",newline="") as cf, \
         paths["scores"].with_suffix(".tmp").open("w",encoding="utf-8",newline="") as sf:
        for aid,start,n,ids in positions:
            p=probability[start:start+n]
            selected=decode_group(ids,p,policy["threshold"],policy["gate"])
            chosen=set(selected)
            assert chosen<=set(ids)
            mf.write(aid+"\t"+",".join(sorted(chosen))+"\n")
            cf.write(aid+"\t"+",".join(sorted(ids))+"\n")
            matches+=len(chosen)
            # Small optional-ownership/debug sidecar: only accepted links, all candidates already scored.
            for t,value in zip(ids,p):
                if t in chosen:
                    sf.write(f"{aid}\t{t}\t{float(value):.9f}\n")
    for path in paths.values():
        os.replace(path.with_suffix(".tmp"),path)
    result={"part":number,"anchors":len(batch),"pairs":len(features),"matches":matches,
            "retrieved_pairs":retrieved_pairs,"scoring_policy":"deadline_v2" if DEADLINE_FAST else "full",
            "seconds":time.perf_counter()-started,"retrieval_seconds":retrieval_seconds,
            "features_seconds":features_seconds,"scoring_seconds":scoring_seconds,
            "file_sizes":{kind:path.stat().st_size for kind,path in paths.items()}}
    dump(root/f"part-{number:06}.done.json",result)
    return result


def model_identity(model_dir):
    digest=hashlib.sha256()
    root=Path(model_dir)
    bundle=json.loads((root/"bundle.json").read_text(encoding="utf-8"))
    for filename in ["bundle.json"]+bundle["models"]:
        with (root/filename).open("rb") as f:
            while data:=f.read(2**20):
                digest.update(data)
    return digest.hexdigest()


def complete_parts(directory):
    """Accept old checkpoints; retry an incomplete batch if any shard is missing."""
    completed={}
    for path in Path(directory).glob('part-*.done.json'):
        try:
            info=json.loads(path.read_text(encoding='utf-8'))
            number=int(path.name.split('.')[0].split('-')[1])
            sizes=info.get('file_sizes',{})
            for kind in ('matching','candidate','scores'):
                shard=Path(directory)/f'part-{number:06}.{kind}.tsv'
                if not shard.is_file() or (kind in sizes and shard.stat().st_size!=sizes[kind]):
                    raise ValueError('Incomplete shard')
                if kind!='scores' and shard.stat().st_size==0:
                    raise ValueError('Empty shard')
            if info['part']!=number or info['anchors']<=0:
                raise ValueError('Invalid checkpoint metadata')
            completed[number]=info
        except (OSError,ValueError,KeyError,TypeError):
            log(f'Batch {path.stem} is incomplete and will be recomputed')
    return completed


def duration(seconds):
    if seconds<60:
        return f'{seconds:.0f}s'
    if seconds<3600:
        return f'{seconds/60:.1f}m'
    return f'{seconds/3600:.1f}h'


def predict(args):
    if args.workers==-1:
        args.workers=os.cpu_count() or 1
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='1'
    root=Path(args.out)
    root.mkdir(parents=True,exist_ok=True)
    manifest=root/"manifest.json"
    saved_identity=json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else None
    if args.batch_size is None:
        args.batch_size=saved_identity['batch_size'] if saved_identity else 128
    if args.workers<1 or args.batch_size<1:
        raise ValueError('Workers and batch size must be positive')
    if args.cache_records is not None and args.cache_records<1:
        raise ValueError('Record cache must be positive')
    bundle=json.loads((Path(args.model)/"bundle.json").read_text(encoding="utf-8"))
    if bundle["version"]!=VERSION:
        raise ValueError("Code/model version mismatch")
    index_info=json.loads(Path(args.index).with_suffix(".json").read_text(encoding="utf-8"))
    if index_info["split"]!="test" or index_info["input"]!=fingerprint(args.data,"test"):
        raise ValueError("Test index does not match the supplied test files")
    if index_info.get("aliases")!=bundle.get("aliases"):
        raise ValueError("Training and test alias dictionaries differ; rebuild the test index with the same --aliases")
    identity={"version":VERSION,"model_hash":model_identity(args.model),"input":fingerprint(args.data,"test"),
              "index":index_info,"batch_size":args.batch_size,"retrieval":bundle["retrieval"]}
    if saved_identity is not None and saved_identity!=identity:
        raise ValueError("Output belongs to another model/configuration; use a new --out directory")
    if saved_identity is None:
        dump(manifest,identity)
    if args.deadline_fast:
        log('DEADLINE MODE: score first 8 candidates plus every candidate with cheap score >= 0.60; '
            'preserve full-context features and all completed checkpoints')
    country_counts=Counter(r["country"].casefold() for r in rows(source_path(args.data,"test",1)))
    countries=set(country_counts)
    selected=countries if not args.country else {args.country.casefold()}
    if not selected<=countries:
        raise ValueError(f"Unknown country {selected-countries}; available {countries}")
    for country in sorted(selected):
        directory=root/country
        directory.mkdir(exist_ok=True)
        completed=complete_parts(directory)
        expected=math.ceil(country_counts[country]/args.batch_size)
        if any(number>=expected for number in completed):
            raise ValueError('Checkpoint batch number exceeds the expected country size')
        completed_anchors=sum(s['anchors'] for s in completed.values())
        other_completed=sum(sum(s['anchors'] for s in complete_parts(root/c).values()) for c in countries if c!=country)
        log(f'{country}: resuming {len(completed):,}/{expected:,} complete batches '
            f'({completed_anchors:,}/{country_counts[country]:,} records); '
            f'batch size {args.batch_size}, workers {args.workers}')
        source=(r for r in rows(source_path(args.data,"test",1)) if r["country"].casefold()==country)
        numbered=enumerate(batches(source,args.batch_size))
        def pending():
            for num,batch in numbered:
                if num not in completed:
                    yield num,batch
        iterator=iter(pending())
        session_start=time.perf_counter(); session_anchors=0
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,
                mp_context=multiprocessing.get_context("spawn"),initializer=init_worker,
                initargs=(args.index,args.model,args.workers>1,args.deadline_fast,args.cache_records)) as pool:
            active={}
            for _ in range(args.workers*2):
                item=next(iterator,None)
                if item:
                    active[pool.submit(infer_part,item[0],item[1],str(directory))]=item[0]
            while active:
                done,_=concurrent.futures.wait(active,return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    active.pop(future)
                    result=future.result()
                    completed[result['part']]=result
                    completed_anchors+=result['anchors']; session_anchors+=result['anchors']
                    rate=session_anchors/max(time.perf_counter()-session_start,.001)
                    remaining=max(0,country_counts[country]-completed_anchors)
                    all_remaining=max(0,sum(country_counts.values())-other_completed-completed_anchors)
                    log(f"{country}: part {result['part']}, {result['seconds']:.1f}s; "
                        f"{len(completed):,}/{expected:,} batches ({completed_anchors/country_counts[country]:.1%}); "
                        f"{rate:.1f} records/s; country ETA {duration(remaining/rate)}; "
                        f"all remaining ~{duration(all_remaining/rate)} + export/validation")
                    item=next(iterator,None)
                    if item:
                        active[pool.submit(infer_part,item[0],item[1],str(directory))]=item[0]
        if len(completed)!=expected or completed_anchors!=country_counts[country]:
            raise ValueError(f'Incomplete country {country}; re-run to resume')
        dump(directory/"complete.json",{"country":country,"anchors":completed_anchors,"parts":len(completed)})
    log(f"Country predictions complete under {root}; run src.submit to merge and strictly validate")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default=DATA_DEFAULT)
    p.add_argument("--index",default="artifacts/test.sqlite")
    p.add_argument("--model",default="artifacts/model")
    p.add_argument("--out",default="artifacts/predictions")
    p.add_argument("--country")
    p.add_argument("--workers",type=int,default=1,help='Processes; -1 uses every logical CPU (check RAM first)')
    p.add_argument("--batch-size",type=int,default=None,help='Reuse the saved batch size when resuming; otherwise 128')
    p.add_argument('--deadline-fast',action='store_true',help='Skip weak tail candidates, preserving full-context model features')
    p.add_argument('--cache-records',type=int,default=None,help='Normalized records cached per worker')
    try:
        predict(p.parse_args())
    except KeyboardInterrupt:
        log('Paused. Completed checkpoints are preserved; re-run the same command to resume.')
        raise SystemExit(130)


if __name__=="__main__":
    main()

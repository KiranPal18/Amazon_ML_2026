"""Merge country shards and validate every reference, target and subset with SQLite."""
from __future__ import annotations

import argparse
import collections
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from .common import DATA_DEFAULT, dump, log, rows, source_path
from .index import connect


def merge(args):
    root=Path(args.predictions)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    countries=collections.Counter(r["country"].casefold() for r in rows(source_path(args.data,"test",1)))
    for c,count in countries.items():
        done=root/c/"complete.json"
        if not done.exists() or json.loads(done.read_text(encoding="utf-8"))["anchors"]!=count:
            raise ValueError(f"Missing/incomplete predictions for {c}; expected {count:,} anchors")
    ownership=None
    if args.ownership:
        path=out/"ownership.sqlite"
        if path.exists():
            raise ValueError("ownership.sqlite already exists; use a new --out for this alternative")
        ownership=sqlite3.connect(path)
        ownership.execute("CREATE TABLE best(target TEXT PRIMARY KEY,anchor TEXT,score REAL)")
        for country in sorted(countries):
            for part in sorted((root/country).glob("part-*.scores.tsv")):
                values=[]
                with part.open(encoding="utf-8") as f:
                    for line in f:
                        a,t,p=line.rstrip("\n").split("\t")
                        values.append((t,a,float(p)))
                ownership.executemany("INSERT INTO best VALUES (?,?,?) ON CONFLICT(target) DO UPDATE SET anchor=excluded.anchor, score=excluded.score WHERE excluded.score>best.score OR (excluded.score=best.score AND excluded.anchor<best.anchor)",values)
                ownership.commit()
    paths={kind:out/filename for kind,filename in (("matching","matching_results.tsv"),("candidate","candidate_pairs.tsv"))}
    for kind,path in paths.items():
        with path.with_suffix(".tmp").open("w",encoding="utf-8",newline="") as f:
            f.write("source1_entity_id\t"+("matched_entity_ids" if kind=="matching" else "candidate_entity_ids")+"\n")
            for country in sorted(countries):
                for part in sorted((root/country).glob(f"part-*.{kind}.tsv")):
                    with part.open(encoding="utf-8") as pf:
                        for line in pf:
                            if ownership and kind=="matching":
                                a,ids=line.rstrip("\n").split("\t")
                                kept=[t for t in ids.split(",") if t and ownership.execute("SELECT anchor FROM best WHERE target=?",(t,)).fetchone()[0]==a]
                                line=a+"\t"+",".join(kept)+"\n"
                            f.write(line)
        os.replace(path.with_suffix(".tmp"),path)
    if ownership:
        ownership.close()
    validate(args.data,args.index,paths["matching"],paths["candidate"],out/"validation.sqlite")
    policies=collections.Counter()
    for country in countries:
        for marker in (root/country).glob('part-*.done.json'):
            info=json.loads(marker.read_text(encoding='utf-8'))
            policies[info.get('scoring_policy','full')]+=info['anchors']
    dump(out/"provenance.json",{"prediction_manifest":json.loads((root/"manifest.json").read_text(encoding="utf-8")),
                                 "ownership":args.ownership,"rows":sum(countries.values()),"countries":dict(countries),
                                 "scoring_policy_anchor_counts":dict(policies)})


def validate(data,index,matching,candidate,dbpath):
    from .validate_fast import validate_numeric
    with closing(connect(index,readonly=True)) as targets:
        if validate_numeric(data,matching,candidate,targets):
            return
    with closing(sqlite3.connect(Path(dbpath))) as con, closing(connect(index,readonly=True)) as targets:
        _validate(data,matching,candidate,con,targets)


def _validate(data,matching,candidate,con,targets):
    con.execute("CREATE TABLE IF NOT EXISTS required(id TEXT PRIMARY KEY,seen INTEGER NOT NULL DEFAULT 0)")
    if con.execute("SELECT count(*) FROM required").fetchone()[0]==0:
        con.executemany("INSERT INTO required(id) VALUES (?)",((r["entity_id"],) for r in rows(source_path(data,"test",1))))
        con.commit()
    con.execute("UPDATE required SET seen=0")
    total=0
    with open(matching,encoding="utf-8") as mf,open(candidate,encoding="utf-8") as cf:
        if mf.readline().rstrip("\n")!="source1_entity_id\tmatched_entity_ids" or cf.readline().rstrip("\n")!="source1_entity_id\tcandidate_entity_ids":
            raise ValueError("Invalid TSV headers")
        for ml in mf:
            cl=cf.readline()
            if not cl:
                raise ValueError("Candidate file ended early")
            a,m=ml.rstrip("\n").split("\t")
            b,c=cl.rstrip("\n").split("\t")
            if a!=b:
                raise ValueError("Merged matching/candidate row order differs")
            mids=m.split(",") if m else []
            cids=c.split(",") if c else []
            if len(mids)!=len(set(mids)) or len(cids)!=len(set(cids)) or not set(mids)<=set(cids):
                raise ValueError(f"Duplicate IDs or match outside candidates for {a}")
            if any(not t.startswith(("S2-","S3-")) for t in cids):
                raise ValueError(f"Invalid target prefix for {a}")
            result=con.execute("UPDATE required SET seen=1 WHERE id=? AND seen=0",(a,))
            if result.rowcount!=1:
                raise ValueError(f"Unknown/duplicate anchor {a}")
            if cids:
                count=targets.execute("SELECT count(*) FROM records WHERE entity_id IN ("+",".join("?" for _ in cids)+")",cids).fetchone()[0]
                if count!=len(cids):
                    raise ValueError(f"Unknown candidate target for {a}")
            total+=1
            if total%100000==0:
                con.commit(); log(f"Strict validation: {total:,} rows")
        if cf.readline():
            raise ValueError("Extra candidate rows")
    missing=con.execute("SELECT count(*) FROM required WHERE seen=0").fetchone()[0]
    if missing:
        raise ValueError(f"Missing {missing} test anchors")
    con.commit()
    log(f"PASS: {total:,} rows; all target IDs exist; matches are subsets; every test anchor exactly once")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default=DATA_DEFAULT)
    p.add_argument("--index",default="artifacts/test.sqlite")
    p.add_argument("--predictions",default="artifacts/predictions")
    p.add_argument("--out",default="output")
    p.add_argument("--ownership",action="store_true",help="Optional unvalidated collision-resolution alternative; use a separate output directory")
    merge(p.parse_args())


if __name__=="__main__":
    main()

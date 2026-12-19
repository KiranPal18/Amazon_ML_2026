"""Learn repeated spelling/abbreviation correspondences using fit labels only."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from rapidfuzz.fuzz import ratio
from .common import dump, log
from .normalize import record
from .prepare import split_for


def learn(sample,output,min_support=4,country=None):
    data=json.loads(Path(sample).read_text(encoding="utf-8"))
    targets={x["entity_id"]:x for x in data["targets"]}
    counts={k:collections.Counter() for k in ("name","address")}
    fit_anchors=0
    countries=set()
    for row in data["anchors"]:
        if split_for(row)!="fit":
            continue
        if country and row["country"].casefold()!=country.casefold():
            continue
        fit_anchors+=1
        countries.add(row["country"].casefold())
        a=record(row)
        # One vote per entity, not per duplicated target.
        seen={k:set() for k in counts}
        for tid in data["truth"][a.id]:
            if tid not in targets:
                continue
            b=record(targets[tid])
            for field,x,y in (("name",a.c,b.c),("address",a.a,b.a)):
                xt,yt=x.split(),y.split()
                common=set(xt)&set(yt)
                left=" ".join(t for t in xt if t not in common)
                right=" ".join(t for t in yt if t not in common)
                if not left or not right or max(len(left.split()),len(right.split()))>3:
                    continue
                if any(c.isdigit() for c in left+right):
                    continue
                acronym=("".join(t[0] for t in left.split())==right or "".join(t[0] for t in right.split())==left)
                similar=ratio(left,right)>= (60 if field=="name" else 75)
                if not similar and not acronym:
                    continue
                # Mapping is always longer -> shorter, eliminating directed cycles.
                old,new=sorted((left,right),key=lambda s:(-len(s),s))
                seen[field].add((old,new))
        for field in counts:
            counts[field].update(seen[field])
    mapping={k:{} for k in counts}; evidence=[]
    for field in counts:
        possible=collections.defaultdict(list)
        for (old,new),n in counts[field].items():
            possible[old].append((n,new))
        for old,options in possible.items():
            support,new=max(options)
            confidence=support/sum(n for n,_ in options)
            if support>=min_support and confidence>=.9:
                mapping[field][old]=new
                evidence.append({"field":field,"from":old,"to":new,"entity_support":support,"observed_choice_share":confidence})
    dump(output,{"mapping":mapping,"fit_anchors":fit_anchors,"countries":sorted(countries),"minimum_support":min_support,"evidence":evidence})
    log(f"Learned {len(evidence)} supported correspondences from {fit_anchors} fit-only EDA anchors")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample",default="reports/eda/labeled_sample.json")
    p.add_argument("--out",default="artifacts/aliases.json")
    p.add_argument("--min-support",type=int,default=4)
    p.add_argument("--country")
    a=p.parse_args(); learn(a.sample,a.out,a.min_support,a.country)


if __name__=="__main__":
    main()

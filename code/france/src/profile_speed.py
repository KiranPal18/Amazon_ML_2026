"""Bounded read-only prediction profiler; never writes prediction checkpoints."""
import argparse
import collections
import json
import time
from itertools import islice
from pathlib import Path

from .common import DATA_DEFAULT, dump, log, rows, source_path
from .features import feature_rows
from .normalize import record
from .retrieval import Retriever


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default=DATA_DEFAULT)
    p.add_argument('--index',default='artifacts/test.sqlite')
    p.add_argument('--country',default='france')
    p.add_argument('--skip',type=int,default=0)
    p.add_argument('--limit',type=int,default=16)
    p.add_argument('--out',default='reports/performance/profile.json')
    p.add_argument('--legacy-query',action='store_true')
    a=p.parse_args()
    ret=Retriever(a.index)
    if a.legacy_query:
        ret.zero_rank_index=False
    times=collections.defaultdict(float); counts=collections.Counter()
    def timed(name,fn):
        def call(*args,**kwargs):
            start=time.perf_counter()
            try:
                return fn(*args,**kwargs)
            finally:
                times[name]+=time.perf_counter()-start; counts[name]+=1
        return call
    for name in ('df','query','get','lookup','cheap','prefetch'):
        setattr(ret,name,timed(name,getattr(ret,name)))
    source=(r for r in rows(source_path(a.data,'test',1)) if r['country'].casefold()==a.country.casefold())
    total=0.; records=[]
    for row in islice(source,a.skip,a.skip+a.limit):
        started=time.perf_counter(); ar=record(row)
        s=time.perf_counter(); cand=ret.generate(ar); retrieval=time.perf_counter()-s
        s=time.perf_counter(); fs=feature_rows(ar,cand,ret); features=time.perf_counter()-s
        elapsed=time.perf_counter()-started; total+=elapsed
        records.append({'id':ar.id,'candidates':len(cand),'retrieval_seconds':retrieval,'features_seconds':features,'total_seconds':elapsed})
        log(f"{ar.id}: retrieve {retrieval:.4f}s, features {features:.4f}s")
    result={'country':a.country,'anchors':len(records),'total_seconds':total,'mean_seconds':total/max(1,len(records)),
            'components':{k:{'seconds':v,'calls':counts[k]} for k,v in times.items()},'records':records}
    dump(a.out,result); log(json.dumps(result['components'],indent=2)); log(f"Mean {result['mean_seconds']:.4f}s/anchor")
    ret.close()


if __name__=='__main__':
    main()

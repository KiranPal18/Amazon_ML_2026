"""Compare equivalent country-filter implementations on bounded real queries."""
import argparse
import time
from .common import DATA_DEFAULT, dump, log, rows, source_path
from .normalize import record
from .retrieval import Retriever


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limit',type=int,default=32)
    p.add_argument('--out',default='reports/performance/queries.json')
    a=p.parse_args()
    ret=Retriever('artifacts/test.sqlite',low_memory=True)
    original=ret.query; timings=[]
    def compare(expression,country,limit=None):
        if not expression:
            return []
        limit=limit or ret.route_k
        start=time.perf_counter(); old=original(expression,country,limit); before=time.perf_counter()-start
        start=time.perf_counter()
        new=[r for (r,) in ret.con.execute(
            'SELECT search.rowid FROM search CROSS JOIN records AS r ON r.rid=search.rowid '
            'WHERE search MATCH ? AND r.country=? ORDER BY search.rowid LIMIT ?',
            (expression,country,limit))]
        after=time.perf_counter()-start
        assert old==new,(expression,country,old,new)
        timings.append({'country':country,'old_seconds':before,'join_seconds':after,'count':len(old)})
        return new
    ret.query=compare
    counts={c:0 for c in ('france','india','us')}
    for row in rows(source_path(DATA_DEFAULT,'test',1)):
        c=row['country'].casefold()
        if counts.get(c,a.limit)>=a.limit:
            continue
        ret.generate(record(row)); counts[c]+=1
        if all(n==a.limit for n in counts.values()):
            break
    ret.close()
    result={'anchors':counts,'queries':len(timings),'old_seconds':sum(t['old_seconds'] for t in timings),
            'join_seconds':sum(t['join_seconds'] for t in timings),'details':timings}
    dump(a.out,result); log({k:v for k,v in result.items() if k!='details'})


if __name__=='__main__':
    main()

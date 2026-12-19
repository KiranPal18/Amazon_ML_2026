"""Bounded worker benchmark. Writes only a separate benchmark directory."""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import hashlib
import multiprocessing
import os
import time
from pathlib import Path

from .common import DATA_DEFAULT, dump, log, rows, source_path
from .predict import init_worker, infer_part


def available_gib():
    if os.name != 'nt':
        return None
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[
            (name,ctypes.c_ulonglong) for name in
            ('total','available','page_total','page_available','virtual','virtual_available','extended')]
    status=Memory(); status.length=ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.available/2**30


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default=DATA_DEFAULT)
    p.add_argument('--index',default='artifacts/test.sqlite')
    p.add_argument('--model',default='artifacts/model')
    p.add_argument('--workers',type=int,nargs='+',default=[1,2,4,6])
    p.add_argument('--per-country',type=int,default=256)
    p.add_argument('--skip',type=int,default=30000)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--out',default='reports/performance/workers.json')
    p.add_argument('--directory',default='artifacts/worker_benchmark')
    a=p.parse_args()
    # Native thread pools otherwise multiply the requested process count.
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='1'
    selected={c:[] for c in ('france','india','us')}; seen={c:0 for c in selected}
    for row in rows(source_path(a.data,'test',1)):
        c=row['country'].casefold()
        if c not in selected:
            continue
        seen[c]+=1
        if seen[c]>a.skip and len(selected[c])<a.per_country:
            selected[c].append(row)
        if all(len(v)==a.per_country for v in selected.values()):
            break
    jobs=[]
    for offset in range(0,a.per_country,a.batch_size):
        for country,source in selected.items():
            jobs.append((len(jobs),source[offset:offset+a.batch_size],country))
    results=[]; expected_digest=None
    for workers in a.workers:
        directory=Path(a.directory)/f'w{workers}'
        directory.mkdir(parents=True,exist_ok=True)
        start=time.perf_counter(); parts=[]; lowest=available_gib()
        log(f'Benchmark {workers} workers, {sum(len(j[1]) for j in jobs):,} records; free RAM {lowest:.2f} GiB')
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers,
                mp_context=multiprocessing.get_context('spawn'),initializer=init_worker,
                initargs=(a.index,a.model,True)) as pool:
            pending={pool.submit(infer_part,n,b,str(directory)):c for n,b,c in jobs}
            for future in concurrent.futures.as_completed(pending):
                result=future.result(); result['country']=pending[future]; parts.append(result)
                free=available_gib()
                if free is not None:
                    lowest=min(lowest,free)
                log(f"  {workers} workers: {result['country']} part {result['part']}: {result['seconds']:.2f}s")
        elapsed=time.perf_counter()-start; count=sum(r['anchors'] for r in parts)
        digest=hashlib.sha256()
        for n,_,_ in jobs:
            for kind in ('matching','candidate','scores'):
                digest.update((directory/f'part-{n:06}.{kind}.tsv').read_bytes())
        actual=digest.hexdigest()
        if expected_digest is None:
            expected_digest=actual
        if actual!=expected_digest:
            raise AssertionError('Worker counts produced different output')
        result={'workers':workers,'anchors':count,'wall_seconds':elapsed,'records_per_second':count/elapsed,
                'min_available_gib':lowest,'output_sha256':actual,'parts':parts}
        results.append(result); dump(a.out,results)
        log(f'{workers} workers: {count/elapsed:.2f} records/s including startup; {elapsed:.1f}s total')


if __name__=='__main__':
    main()

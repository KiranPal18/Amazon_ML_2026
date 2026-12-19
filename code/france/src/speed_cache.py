"""Materialize exact FTS token frequencies once, without rebuilding the index."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
import hashlib
import mmap
from pathlib import Path
from .common import dump, log
from .index import connect


def compact_path(index):
    return Path(index).with_suffix('.frequencies.compact')


def country_path(index):
    return Path(index).with_suffix('.countries')


def build_countries(index):
    import numpy as np
    root=country_path(index)
    if (root/'complete.json').exists():
        if json.loads((root/'complete.json').read_text(encoding='utf-8'))['identity']!=identity(index):
            raise ValueError('Stale country cache')
        log(f'Reusing country cache {root}')
        return
    root.mkdir(parents=True,exist_ok=True)
    source=connect(index,readonly=True,cache_mb=16)
    count=source.execute('SELECT max(rid) FROM records').fetchone()[0] or 0
    codes=np.lib.format.open_memmap(root/'codes.npy',mode='w+',dtype=np.uint16,shape=(count+1,))
    codes[:]=0; countries={}; start=time.perf_counter()
    for rid,country in source.execute('SELECT rid,country FROM records ORDER BY rid'):
        if country not in countries:
            if len(countries)>=65535:
                raise ValueError('Too many country labels')
            countries[country]=len(countries)+1
        codes[rid]=countries[country]
    source.close(); codes.flush(); codes._mmap.close()
    dump(root/'complete.json',{'identity':identity(index),'countries':countries,'seconds':time.perf_counter()-start})
    log(f'Exact country cache ready in {time.perf_counter()-start:.1f}s')


class CompactFrequency:
    """Shared memory-mapped sorted hashes, with exact token verification."""
    def __init__(self,index):
        import numpy as np
        root=compact_path(index)
        manifest=json.loads((root/'complete.json').read_text(encoding='utf-8'))
        if manifest['identity']!=identity(index):
            raise ValueError('Stale compact frequency cache')
        self.hashes=np.load(root/'hashes.npy',mmap_mode='r')
        self.values=np.load(root/'values.npy',mmap_mode='r')
        self.file=(root/'terms.bin').open('rb')
        self.terms=mmap.mmap(self.file.fileno(),0,access=mmap.ACCESS_READ)

    def get(self,term):
        import numpy as np
        token=term.encode('utf-8')
        h=np.uint64(int.from_bytes(hashlib.blake2b(token,digest_size=8).digest(),'little'))
        pos=int(np.searchsorted(self.hashes,h))
        while pos<len(self.hashes) and self.hashes[pos]==h:
            df,offset,length=self.values[pos]
            offset,length=int(offset),int(length)
            if self.terms[offset:offset+length]==token:
                return int(df)
            pos+=1
        return 0

    def close(self):
        self.terms.close(); self.file.close()
        self.hashes._mmap.close(); self.values._mmap.close()


def build_compact(index):
    import numpy as np
    root=compact_path(index)
    if (root/'complete.json').exists():
        check=CompactFrequency(index); check.close()
        log(f'Reusing compact frequency cache {root}')
        return
    build(index)
    root.mkdir(parents=True,exist_ok=True)
    con=connect(paths(index)[0],readonly=True,cache_mb=16)
    n=con.execute('SELECT count(*) FROM frequency').fetchone()[0]
    hashes=np.lib.format.open_memmap(root/'hashes_unsorted.npy',mode='w+',dtype=np.uint64,shape=(n,))
    values=np.lib.format.open_memmap(root/'values_unsorted.npy',mode='w+',dtype=np.uint64,shape=(n,3))
    start=time.perf_counter(); offset=0
    with (root/'terms.bin').open('wb') as terms:
        for i,(term,df) in enumerate(con.execute('SELECT term,doc FROM frequency')):
            token=term.encode('utf-8')
            hashes[i]=int.from_bytes(hashlib.blake2b(token,digest_size=8).digest(),'little')
            values[i]=(df,offset,len(token)); terms.write(token); offset+=len(token)
            if (i+1)%500000==0:
                log(f'Compact frequency cache: {i+1:,}/{n:,}')
    con.close()
    order=np.argsort(hashes,kind='stable')
    sorted_hashes=np.lib.format.open_memmap(root/'hashes.npy',mode='w+',dtype=np.uint64,shape=(n,))
    sorted_values=np.lib.format.open_memmap(root/'values.npy',mode='w+',dtype=np.uint64,shape=(n,3))
    for start_pos in range(0,n,50000):
        sl=slice(start_pos,min(n,start_pos+50000)); ix=order[sl]
        sorted_hashes[sl]=hashes[ix]; sorted_values[sl]=values[ix]
    for array in (hashes,values,sorted_hashes,sorted_values):
        array.flush(); array._mmap.close()
    # Remove only these explicitly named, newly created intermediate files.
    (root/'hashes_unsorted.npy').unlink(); (root/'values_unsorted.npy').unlink()
    dump(root/'complete.json',{'identity':identity(index),'tokens':n,'seconds':time.perf_counter()-start})
    log(f'Compact frequency cache ready in {time.perf_counter()-start:.1f}s')


def paths(index):
    index=Path(index)
    return index.with_suffix('.frequencies.sqlite'),index.with_suffix('.frequencies.json')


def identity(index):
    st=Path(index).stat()
    return {'format':1,'index_size':st.st_size,'index_mtime_ns':st.st_mtime_ns}


def ready(index):
    db,manifest=paths(index)
    return db.exists() and manifest.exists() and json.loads(manifest.read_text(encoding='utf-8'))['identity']==identity(index)


def build(index):
    db,manifest=paths(index)
    if ready(index):
        log(f'Reusing token frequency cache {db}')
        return
    if db.exists() or manifest.exists():
        raise ValueError('Frequency cache has a different source fingerprint; choose a new index/cache path')
    temp=db.with_suffix('.building.sqlite')
    # The dedicated derived cache may be rebuilt safely after interruption.
    con=sqlite3.connect(temp)
    source=connect(index,readonly=True,cache_mb=32)
    count=0; start=time.perf_counter()
    try:
        con.execute('PRAGMA cache_size=-16384')
        con.execute('DROP TABLE IF EXISTS frequency')
        con.execute('CREATE TABLE frequency(term TEXT PRIMARY KEY,doc INTEGER NOT NULL) WITHOUT ROWID')
        cursor=source.execute('SELECT term,doc FROM vocab')
        while batch:=cursor.fetchmany(10000):
            con.executemany('INSERT INTO frequency VALUES (?,?)',batch)
            con.commit()
            count+=len(batch)
            if count%250000==0:
                log(f'Frequency cache: {count:,} tokens; {time.perf_counter()-start:.1f}s')
    finally:
        con.close(); source.close()
    os.replace(temp,db)
    dump(manifest,{'identity':identity(index),'tokens':count,'seconds':time.perf_counter()-start})
    log(f'Frequency cache ready: {count:,} tokens, {db.stat().st_size/2**20:.1f} MiB')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',default='artifacts/test.sqlite')
    p.add_argument('--compact',action='store_true')
    p.add_argument('--countries',action='store_true')
    a=p.parse_args()
    if a.compact or not a.countries:
        (build_compact if a.compact else build)(a.index)
    if a.countries:
        build_countries(a.index)


if __name__=='__main__':
    main()

"""Exact, bounded-memory submission validation for canonical numeric source IDs."""
from __future__ import annotations

import numpy as np
from .common import log, rows, source_path


class UnsupportedIdentifier(ValueError):
    pass


def code(eid,allowed):
    if len(eid)<4 or eid[:3] not in allowed:
        raise UnsupportedIdentifier(f'Unexpected identifier {eid!r}')
    suffix=eid[3:]
    if not suffix.isascii() or not suffix.isdecimal():
        raise UnsupportedIdentifier(f'Non-numeric identifier {eid!r}')
    number=int(suffix)
    if number>=2**32 or str(number)!=suffix:
        raise UnsupportedIdentifier(f'Non-canonical numeric identifier {eid!r}')
    return (int(eid[1])<<32)|number


def positions(values,known,label):
    values=np.asarray(values,dtype=np.uint64)
    if not len(values):
        return np.empty(0,dtype=np.int64)
    if not len(known):
        raise ValueError(f'Unknown {label}')
    pos=np.searchsorted(known,values)
    if np.any(pos==len(known)) or not np.array_equal(known[pos],values):
        raise ValueError(f'Unknown {label}')
    return pos


def validate_numeric(data,matching,candidate,targets,country=None):
    """Return False only when source IDs need the general SQLite validator."""
    try:
        required=np.fromiter((code(r['entity_id'],('S1-',)) for r in rows(source_path(data,'test',1))
                              if country is None or r['country'].strip().casefold()==country.casefold()),dtype=np.uint64)
        required.sort()
        if len(required)>1 and np.any(required[1:]==required[:-1]):
            raise ValueError('Duplicate reference in source dataset')
        valid=np.fromiter((code(eid,('S2-','S3-')) for eid, in targets.execute('SELECT entity_id FROM records')),dtype=np.uint64)
        valid.sort()
    except UnsupportedIdentifier:
        return False
    log(f'Validation ID tables ready: {len(required):,} references, {len(valid):,} targets; '
        f'{(required.nbytes+valid.nbytes)/2**20:.1f} MiB')
    seen=np.zeros(len(required),dtype=np.bool_)
    anchor_batch=[]; target_batch=[]; total=0
    def check_batch():
        if not anchor_batch:
            return
        pos=positions(anchor_batch,required,'reference ID')
        if np.any(seen[pos]) or len(np.unique(pos))!=len(pos):
            raise ValueError('Duplicate reference row')
        positions(target_batch,valid,'candidate target ID')
        seen[pos]=True
        anchor_batch.clear(); target_batch.clear()
    with open(matching,encoding='utf-8') as mf,open(candidate,encoding='utf-8') as cf:
        if mf.readline().rstrip('\n')!='source1_entity_id\tmatched_entity_ids' or cf.readline().rstrip('\n')!='source1_entity_id\tcandidate_entity_ids':
            raise ValueError('Invalid TSV headers')
        for ml in mf:
            cl=cf.readline()
            if not cl:
                raise ValueError('Candidate file ended early')
            aid,m=ml.rstrip('\n').split('\t')
            bid,c=cl.rstrip('\n').split('\t')
            if aid!=bid:
                raise ValueError('Merged matching/candidate row order differs')
            mids=m.split(',') if m else []
            cids=c.split(',') if c else []
            ms,cs=set(mids),set(cids)
            if len(ms)!=len(mids) or len(cs)!=len(cids) or not ms<=cs:
                raise ValueError(f'Duplicate IDs or match outside candidates for {aid}')
            try:
                anchor_batch.append(code(aid,('S1-',)))
                target_batch.extend(code(t,('S2-','S3-')) for t in cids)
            except UnsupportedIdentifier as exc:
                raise ValueError(str(exc)) from exc
            total+=1
            if len(anchor_batch)>=4096:
                check_batch()
            if total%100000==0:
                log(f'Strict validation: {total:,} rows')
        if cf.readline():
            raise ValueError('Extra candidate rows')
    check_batch()
    missing=int(len(seen)-np.count_nonzero(seen))
    if missing:
        raise ValueError(f'Missing {missing} test anchors')
    log(f'PASS: {total:,} rows; all target IDs exist; matches are subsets; every test anchor exactly once')
    return True

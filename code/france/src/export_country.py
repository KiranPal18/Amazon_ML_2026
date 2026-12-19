"""Export and validate one country's completed, fully scored prediction shards."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from itertools import zip_longest
from contextlib import closing

from .common import DATA_DEFAULT, dump, log, rows, source_path
from .index import connect
from .validate_fast import validate_numeric


def export_country(data,index,predictions,out,country):
    country=country.casefold()
    root=Path(predictions)/country
    meta=json.loads((root/'complete.json').read_text(encoding='utf-8'))
    manifest=json.loads((Path(predictions)/'manifest.json').read_text(encoding='utf-8'))
    if meta['country']!=country:
        raise ValueError('Country completion marker does not match the requested country')
    batch_size=manifest['batch_size']
    expected_parts=(meta['anchors']+batch_size-1)//batch_size
    markers={int(p.name.split('.')[0].split('-')[1]):p for p in root.glob('part-*.done.json')}
    if meta['parts']!=expected_parts or set(markers)!=set(range(expected_parts)):
        raise ValueError('Country does not have every expected completed batch')
    parts={kind:[root/f'part-{i:06}.{kind}.tsv' for i in range(expected_parts)]
           for kind in ('matching','candidate')}
    for i,marker in markers.items():
        done=json.loads(marker.read_text(encoding='utf-8'))
        if done.get('scoring_policy','full')!='full':
            raise ValueError(f'Part {i} omitted candidate scores; export only full-scoring shards')
        if done['part']!=i or done['anchors']<=0 or any(not paths[i].is_file() for paths in parts.values()):
            raise ValueError(f'Part {i} is missing or incomplete')
    required={r['entity_id'] for r in rows(source_path(data,'test',1))
              if r['country'].strip().casefold()==country}
    if len(required)!=meta['anchors']:
        raise ValueError(f"Country has {len(required):,} test references but its checkpoint says {meta['anchors']:,}")

    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    destinations={'matching':out/'matching_results.tsv','candidate':out/'candidate_pairs.tsv'}
    provenance=out/'provenance.json'
    if any(p.exists() for p in [*destinations.values(),provenance]):
        raise FileExistsError(f'Output already exists under {out}; choose a new --out directory')
    temp={k:p.with_name(p.name+'.tmp') for k,p in destinations.items()}
    if any(p.exists() for p in temp.values()):
        raise FileExistsError(f'An unfinished export already exists under {out}; preserve it and choose a new --out directory')

    seen=set(); total=0
    try:
        with temp['matching'].open('w',encoding='utf-8',newline='') as mf, \
             temp['candidate'].open('w',encoding='utf-8',newline='') as cf:
            mf.write('source1_entity_id\tmatched_entity_ids\n')
            cf.write('source1_entity_id\tcandidate_entity_ids\n')
            for mp,cp in zip(parts['matching'],parts['candidate']):
                with mp.open(encoding='utf-8') as mfile,cp.open(encoding='utf-8') as cfile:
                    for ml,cl in zip_longest(mfile,cfile):
                        if ml is None or cl is None:
                            raise ValueError(f'Matching and candidate shard lengths differ in part {mp.name}')
                        aid,m=ml.rstrip('\r\n').split('\t')
                        bid,c=cl.rstrip('\r\n').split('\t')
                        if aid!=bid or aid not in required or aid in seen:
                            raise ValueError(f'Unknown, duplicated or misaligned France reference {aid}')
                        mids=m.split(',') if m else []
                        cids=c.split(',') if c else []
                        if (len(mids)!=len(set(mids)) or len(cids)!=len(set(cids))
                                or not set(mids)<=set(cids)
                                or any(not t.startswith(('S2-','S3-')) for t in cids)):
                            raise ValueError(f'Invalid or unscored match for {aid}')
                        seen.add(aid); total+=1
                        mf.write(ml if ml.endswith('\n') else ml+'\n')
                        cf.write(cl if cl.endswith('\n') else cl+'\n')
        if total!=meta['anchors'] or seen!=required:
            raise ValueError(f'Expected one row for each of {meta["anchors"]:,} France references; exported {total:,}')
        with closing(connect(index,readonly=True)) as targets:
            if not validate_numeric(data,temp['matching'],temp['candidate'],targets,country=country):
                raise ValueError('Strict numeric-ID validation is unavailable for this dataset')
        for kind in destinations:
            os.replace(temp[kind],destinations[kind])
        dump(provenance,{'country':country,'rows':total,'parts':expected_parts,
                         'scoring_policy':'full','model_hash':manifest['model_hash'],
                         'complete_competition_submission':False,
                         'note':'This country slice omits other test Source 1 rows; it is for comparison, not portal upload.'})
    finally:
        for path in temp.values():
            if path.exists():
                path.unlink()
    log(f'PASS: {total:,} {country} references; full-scoring candidates; IDs, uniqueness, subsets and rows validated')
    for path in destinations.values():
        log(str(path.resolve()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',default=DATA_DEFAULT)
    parser.add_argument('--index',default='artifacts/test.sqlite')
    parser.add_argument('--predictions',default='artifacts/predictions')
    parser.add_argument('--country',default='france')
    parser.add_argument('--out',default='output/france_only_original')
    args=parser.parse_args()
    export_country(args.data,args.index,args.predictions,args.out,args.country)


if __name__=='__main__':
    main()

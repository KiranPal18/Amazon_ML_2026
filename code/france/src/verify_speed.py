"""Check speed-only changes against old code and one existing checkpoint."""
import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from .common import DATA_DEFAULT, dump, log, rows, source_path
from .features import feature_rows
from .normalize import record
from .predict import init_worker, infer_part
from .retrieval import Retriever


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk:=f.read(2**20):
            h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default=DATA_DEFAULT)
    p.add_argument('--index',default='artifacts/test.sqlite')
    p.add_argument('--model',default='artifacts/model')
    p.add_argument('--predictions',default='artifacts/predictions')
    p.add_argument('--baseline',default='artifacts/performance_baseline/retrieval.py')
    p.add_argument('--per-country',type=int,default=8)
    p.add_argument('--out',default='reports/performance/verification.json')
    a=p.parse_args()
    roots=Path(a.predictions)
    done=sorted(roots.glob('*/*.done.json'))
    saved={str(f):sha(f) for folder in roots.iterdir() if folder.is_dir() for f in folder.iterdir() if f.suffix in {'.json','.tsv'}}
    checkpoint=done[-1] if done else None
    ids=[]; checkpoint_rows={}; countries={}
    if checkpoint:
        stem=checkpoint.name.removesuffix('.done.json')
        ids=[line.split('\t')[0] for line in (checkpoint.parent/(stem+'.matching.tsv')).read_text(encoding='utf-8').splitlines()]
    wanted=set(ids)
    # At most three short country samples plus rows from one saved checkpoint.
    census=json.loads(Path('reports/eda/census.json').read_text(encoding='utf-8'))
    labels={c.casefold() for c in census['test_source1']['countries']}
    for row in rows(source_path(a.data,'test',1)):
        c=row['country'].casefold()
        sample=countries.setdefault(c,[])
        if len(sample)<a.per_country:
            sample.append(row)
        if row['entity_id'] in wanted:
            checkpoint_rows[row['entity_id']]=row
        if len(checkpoint_rows)==len(wanted) and all(len(countries.get(c,[]))>=a.per_country for c in labels):
            break
    spec=importlib.util.spec_from_file_location('src._before_speed',a.baseline)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    feature_spec=importlib.util.spec_from_file_location('src._before_speed_features',Path(a.baseline).with_name('features.py'))
    old_features=importlib.util.module_from_spec(feature_spec); feature_spec.loader.exec_module(old_features)
    bundle=json.loads((Path(a.model)/'bundle.json').read_text(encoding='utf-8'))
    old=module.Retriever(a.index,**bundle['retrieval'])
    new=Retriever(a.index,**bundle['retrieval'])
    comparisons=[]
    for country,batch in sorted(countries.items()):
        for row in batch:
            ar=record(row)
            s=time.perf_counter(); before=old.generate(ar); bf=old_features.feature_rows(ar,before,old); old_time=time.perf_counter()-s
            s=time.perf_counter(); after=new.generate(ar); af=feature_rows(ar,after,new); new_time=time.perf_counter()-s
            candidate_equal=[(r.id,h) for r,h in before]==[(r.id,h) for r,h in after]
            names=bundle['features']
            x=np.asarray([[f[n] for n in names] for f in bf],dtype=np.float32)
            y=np.asarray([[f[n] for n in names] for f in af],dtype=np.float32)
            equal=candidate_equal and np.array_equal(x,y)
            comparisons.append({'id':ar.id,'country':country,'candidates_and_features_identical':equal,
                                'before_seconds':old_time,'after_seconds':new_time})
            log(f'{country} {ar.id}: identical={equal}, {old_time:.3f}s -> {new_time:.3f}s')
            if not equal:
                dump(a.out,{'passed':False,'comparisons':comparisons})
                raise AssertionError('Candidate/feature parity failed; do not resume mixed checkpoints')
    old.con.close(); new.close()
    checkpoint_result=None
    if checkpoint:
        dest=Path('artifacts/performance_check')/checkpoint.parent.name
        dest.mkdir(parents=True,exist_ok=True)
        number=int(stem.split('-')[1])
        init_worker(a.index,a.model,True)
        result=infer_part(number,[checkpoint_rows[eid] for eid in ids],dest)
        matches={kind:sha(dest/(stem+'.'+kind+'.tsv'))==sha(checkpoint.parent/(stem+'.'+kind+'.tsv'))
                 for kind in ('matching','candidate','scores')}
        checkpoint_result={'checkpoint':str(checkpoint),'new_seconds':result['seconds'],'identical_files':matches,
                           'old_seconds':json.loads(checkpoint.read_text(encoding='utf-8'))['seconds']}
        if not all(matches.values()):
            raise AssertionError(f'Checkpoint byte parity failed: {matches}')
        import src.predict as predict
        predict.INDEX.close()
    unchanged=all(sha(path)==digest for path,digest in saved.items())
    report={'passed':unchanged,'comparisons':comparisons,'checkpoint':checkpoint_result,
            'existing_checkpoint_files_unchanged':unchanged,'verified_file_count':len(saved)}
    dump(a.out,report)
    log(json.dumps(checkpoint_result,indent=2)); log(f'Existing checkpoint files unchanged: {unchanged}')


if __name__=='__main__':
    main()

"""Official per-anchor macro F0.5, including singleton and retrieval failures."""
from __future__ import annotations

import numpy as np


def score_sets(truth, pred):
    if not truth:
        return float(not pred)
    return 1.25*len(set(truth)&set(pred))/(.25*len(truth)+len(pred))


def decode_group(ids, probabilities, threshold, gate=0.):
    if not len(probabilities) or float(max(probabilities)) < gate:
        return []
    return [t for t,p in zip(ids,probabilities) if p>=threshold]


def evaluate(meta, frame, probabilities, threshold, gate=0.):
    # Frame order is not assumed; all reference rows, even zero-candidate rows, count.
    pred={}
    for aid,t,p in zip(frame["anchor"],frame["target"],probabilities):
        pred.setdefault(aid,[]).append((t,float(p)))
    scores=[]; prs=[]; rcs=[]; single=[]; nonsingle=[]
    for m in meta:
        found=pred.get(m["id"],[])
        chosen=set(decode_group([x[0] for x in found],[x[1] for x in found],threshold,gate))
        truth=set(m["truth"])
        tp=len(truth&chosen)
        s=score_sets(truth,chosen)
        scores.append(s)
        prs.append(tp/len(chosen) if chosen else float(not truth))
        rcs.append(tp/len(truth) if truth else float(not chosen))
        (nonsingle if truth else single).append(s)
    def mean(x):
        return float(np.mean(x)) if len(x) else None
    return {"macro_f05":mean(scores),"macro_precision":mean(prs),"macro_recall":mean(rcs),
            "singleton_accuracy":mean(single),"nonsingleton_f05":mean(nonsingle),
            "anchors":len(meta),"singleton_count":len(single),"threshold":threshold,"gate":gate}


def tune(meta,frame,probabilities):
    # Vectorized macro score: efficient even on millions of candidate pairs.
    ids={m["id"]:i for i,m in enumerate(meta)}
    if not ids:
        raise ValueError("No calibration anchors")
    ix=np.array([ids[x] for x in frame.anchor],dtype=np.int32)
    y=frame.label.to_numpy(dtype=np.float32)
    p=np.asarray(probabilities)
    n=len(meta)
    nt=np.array([len(m["truth"]) for m in meta],dtype=np.float32)
    mx=np.zeros(n,dtype=np.float32)
    np.maximum.at(mx,ix,p)
    best=None; curve=[]
    for t in list(np.round(np.arange(.01,1.001,.01),2))+[1.001]:
        keep=p>=t
        count=np.bincount(ix[keep],minlength=n)
        tp=np.bincount(ix[keep],weights=y[keep],minlength=n)
        for gate in sorted({0.,float(t),min(.995,float(t)+.05),min(.995,float(t)+.10)}):
            on=mx>=gate
            c=count*on; true=tp*on
            den=.25*nt+c
            value=np.divide(1.25*true,den,out=np.zeros(n,dtype=float),where=den>0)
            value[(nt==0)&(c==0)]=1.
            val=float(value.mean())
            result={"threshold":float(t),"gate":gate,"macro_f05":val}
            curve.append(result)
            if best is None or val>best["macro_f05"]+1e-12 or (abs(val-best["macro_f05"])<=1e-12 and t>best["threshold"]):
                best=result
    return best,curve

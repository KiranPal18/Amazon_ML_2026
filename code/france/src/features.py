"""Numeric similarity/evidence features: no business IDs or closed country encoding."""
from __future__ import annotations

import math
import re
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler
from .normalize import ADDR_STOP, compact_name, ocr_view, script_family
from .retrieval import ROUTES


def overlap(a, b):
    shared = len(a & b)
    return (shared/max(1,len(a|b)), shared/max(1,len(a)), shared/max(1,len(b)))


def weighted(a, b, prefix, index):
    weights = {t: index.idf(prefix+t) for t in a | b}
    shared = sum(weights[t] for t in a & b)
    return (shared/max(1e-9,sum(weights.values())),
            shared/max(1e-9,sum(weights[t] for t in a)),
            shared/max(1e-9,sum(weights[t] for t in b)),
            max((weights[t] for t in a & b), default=0))


def similarities(out, prefix, a, b):
    present = bool(a and b)
    out[prefix+"_exact"] = float(present and a == b)
    out[prefix+"_ratio"] = fuzz.ratio(a, b)/100 if present else 0
    out[prefix+"_sort"] = fuzz.token_sort_ratio(a, b)/100 if present else 0
    out[prefix+"_set"] = fuzz.token_set_ratio(a, b)/100 if present else 0
    out[prefix+"_length"] = min(len(a),len(b))/max(1,len(a),len(b))


def pair_features(a, b, route, index):
    f = {}
    similarities(f, "name", a.n, b.n)
    similarities(f, "core", a.c, b.c)
    similarities(f, "addr", a.a, b.a)
    for target,source,av,bv,original_a,original_b in (
            ('alias_name','core',a.alias_name,b.alias_name,a.c,b.c),
            ('alias_addr','addr',a.alias_addr,b.alias_addr,a.a,b.a)):
        if av==original_a and bv==original_b:
            for suffix in ('exact','ratio','sort','set','length'):
                f[target+'_'+suffix]=f[source+'_'+suffix]
        else:
            similarities(f,target,av,bv)
    ashort,xa,xas,amasked,acompact=a.feature_views
    bshort,xb,xbs,bmasked,bcompact=b.feature_views
    f["compact_name_ratio"] = fuzz.ratio(compact_name(a.name),compact_name(b.name))/100 if a.n and b.n else 0
    f["ocr_name_ratio"] = fuzz.ratio(ocr_view(a.c),ocr_view(b.c))/100 if a.c and b.c else 0
    f["native_ratio"] = fuzz.ratio(a.native_name,b.native_name)/100 if a.native_name and b.native_name else 0
    f["name_jaro"] = JaroWinkler.normalized_similarity(a.c,b.c) if a.c and b.c else 0
    f["skeleton_ratio"] = fuzz.ratio(a.skel,b.skel)/100 if a.skel and b.skel else 0
    f["acronym_equal"] = float(len(a.acronym)>1 and a.acronym==b.acronym)
    f["acronym_expansion"] = float((len(acompact)>1 and acompact==b.acronym) or
                                    (len(bcompact)>1 and bcompact==a.acronym))
    for prefix, x, y, token_prefix in [("nt",a.name_tokens,b.name_tokens,"n"),("at",a.addr_tokens,b.addr_tokens,"a")]:
        for suffix,value in zip(("jaccard","cover_a","cover_b"),overlap(x,y)):
            f[prefix+"_"+suffix]=value
        for suffix,value in zip(("idf_jaccard","idf_a","idf_b","rare_shared"),weighted(x,y,token_prefix,index)):
            f[prefix+"_"+suffix]=value
        f[prefix+"_count_a"],f[prefix+"_count_b"] = len(x),len(y)
    for prefix,x,y in [("number",a.numbers,b.numbers),("longnum",a.longnums,b.longnums),
                       ("shortnum",ashort,bshort)]:
        f[prefix+"_both"] = float(bool(x and y))
        f[prefix+"_same"] = float(bool(x and y) and x == y)
        f[prefix+"_shared"] = float(bool(x & y))
        f[prefix+"_conflict"] = float(bool(x and y) and not (x & y))
        f[prefix+"_jaccard"] = overlap(x,y)[0]
    f["address_content_jaccard"] = overlap(xa,xb)[0]
    f["address_content_ratio"] = fuzz.token_sort_ratio(xas,xbs)/100 if xa and xb else 0
    f["addr_number_masked"] = fuzz.token_sort_ratio(amasked,bmasked)/100 if a.a and b.a else 0
    f["same_country"] = float(a.country==b.country)
    f["target_source3"] = float(b.id.startswith("S3-"))
    f["missing_name_a"],f["missing_name_b"] = float(not a.n),float(not b.n)
    f["missing_addr_a"],f["missing_addr_b"] = float(not a.a),float(not b.a)
    f["nonascii_a"],f["nonascii_b"] = float(not a.name.isascii()),float(not b.name.isascii())
    f["cross_script"] = float(script_family(a.name)!=script_family(b.name))
    f["name_addr_product"] = f["core_sort"] * f["at_idf_jaccard"]
    f["name_number_conflict"] = f["core_set"] * f["shortnum_conflict"]
    f["address_weak_name"] = f["at_idf_jaccard"] * (1-f["core_ratio"])
    f["cheap_score"] = index.cheap(a,b)
    f["route_count"] = len(route)
    for r in ROUTES:
        f["route_"+r] = 1 / (route[r]+4) if r in route else 0
    return f


def feature_rows(a, candidates, index, selected=None):
    chosen=list(range(len(candidates))) if selected is None else list(selected)
    fs = [pair_features(a,*candidates[i],index) for i in chosen]
    if selected is None:
        best = max((f["cheap_score"] for f in fs),default=0)
        same_name=sum(f["core_exact"] for f in fs)
        same_address=sum(f["addr_exact"] for f in fs)
    else:
        # Retain the trained model's full-retrieval context even when only a
        # subset is scored. Pruning must not change any retained pair's inputs.
        best=max((index.cheap(a,b) for b,_ in candidates),default=0)
        same_name=sum(float(bool(a.c and b.c) and a.c==b.c) for b,_ in candidates)
        same_address=sum(float(bool(a.a and b.a) and a.a==b.a) for b,_ in candidates)
    for i,f in zip(chosen,fs):
        f["candidate_count"] = len(candidates)
        f["cheap_gap_best"] = best-f["cheap_score"]
        f["candidate_rank"] = i+1
        f["same_name_companions"] = same_name-f["core_exact"]
        f["same_address_companions"] = same_address-f["addr_exact"]
    return fs


def heuristic(f):
    """Baseline for measurement only; thresholds are tuned, not asserted safe."""
    name = max(f["core_sort"], .9*f["skeleton_ratio"], .9*f["acronym_expansion"])
    addr = max(f["at_idf_jaccard"], .9*f["addr_sort"])
    return max(0.,min(1., .58*name+.42*addr-.10*f["shortnum_conflict"]-.10*f["longnum_conflict"]))

"""GPU CatBoost, measured heuristic/feature ablations, calibration, untouched audit."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from .common import dump, log
from .metrics import decode_group, evaluate, tune

META={"anchor","target","country","partition","label","heuristic"}
BASIC=["name_ratio","name_sort","name_set","core_ratio","core_sort","core_set",
       "addr_ratio","addr_sort","addr_set","nt_jaccard","at_jaccard","number_jaccard"]


def load_pairs(path,max_fit_pairs=300000,max_dev_pairs=50000,train_country=None,audit_country=None):
    meta=json.loads((Path(path)/"anchors.json").read_text(encoding="utf-8"))
    selected=[]
    rng=np.random.default_rng(42)
    for part in ("fit","dev","cal","audit"):
        country=audit_country if part=="audit" else train_country
        group=[m for m in meta if m["partition"]==part and (not country or m["country"]==country.casefold())]
        if part in {"fit","dev"}:
            rng.shuffle(group)
            cap=max_fit_pairs if part=="fit" else max_dev_pairs
            count=0; kept=[]
            for m in group:
                if count+m["candidates"]>cap:
                    break
                count+=m["candidates"]; kept.append(m)
            group=kept
        selected.extend(group)
    wanted={m["id"] for m in selected}
    chunks=[]
    for p in sorted(Path(path).glob("part-*.parquet")):
        c=pd.read_parquet(p)
        c=c.loc[c.anchor.isin(wanted)]
        if len(c):
            chunks.append(c)
    if not chunks:
        raise ValueError("No candidate pairs in preparation output")
    frame=pd.concat(chunks,ignore_index=True)
    del chunks
    return frame,selected


def subset_meta(meta,partition,country=None):
    return [m for m in meta if m["partition"]==partition and (not country or m["country"]==country.casefold())]


def report_groups(meta,frame,p,policy):
    result={"all":evaluate(meta,frame,p,policy["threshold"],policy["gate"])}
    for country in sorted({m["country"] for m in meta}):
        mask=(frame.country==country).to_numpy()
        result[country]=evaluate([m for m in meta if m["country"]==country],frame.loc[mask],p[mask],policy["threshold"],policy["gate"])
    return result


def train(args):
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    if (out/"bundle.json").exists():
        raise ValueError("Completed model bundle already exists; choose a new --out directory to preserve experiments")
    frame,meta=load_pairs(args.pairs,args.max_fit_pairs,args.max_dev_pairs,args.train_country,args.audit_country)
    prep=json.loads((Path(args.pairs)/"manifest.json").read_text(encoding="utf-8"))
    alias_info=prep["index"].get("aliases",{})
    if args.train_country and any(alias_info.get("mapping",{}).values()) and alias_info.get("countries")!=[args.train_country.casefold()]:
        raise ValueError("Country-transfer audit requires no learned aliases or aliases learned exclusively in --train-country. Build a separate index/pairs cache.")
    feature_names=[c for c in frame.columns if c not in META]
    masks={part:(frame.partition==part).to_numpy() for part in ("fit","dev","cal","audit")}
    if args.train_country:
        for part in ("fit","dev","cal"):
            masks[part]&=(frame.country==args.train_country.casefold()).to_numpy()
    if args.audit_country:
        masks["audit"]&=(frame.country==args.audit_country.casefold()).to_numpy()
    metas={part:subset_meta(meta,part,args.audit_country if part=="audit" else args.train_country) for part in masks}
    for part in masks:
        if not metas[part] or not masks[part].any():
            raise ValueError(f"No {part} examples; enlarge the sample or remove country filters")
    fit_indices=np.flatnonzero(masks["fit"])
    if len(fit_indices)>args.max_fit_pairs:
        # Keep whole anchors: no negative undersampling or label-informed filtering.
        per=frame.loc[masks["fit"]].groupby("anchor",sort=False).size()
        shuffled=per.sample(frac=1,random_state=42)
        keep=set(shuffled.index[shuffled.cumsum()<=args.max_fit_pairs])
        masks["fit"]&=frame.anchor.isin(keep).to_numpy()
        fit_indices=np.flatnonzero(masks["fit"])
    labels=frame.label.to_numpy(dtype=np.float32)
    for part in ("fit","dev"):
        if len(np.unique(labels[masks[part]]))!=2:
            raise ValueError(f"{part} requires positive and negative candidates")
    cal=frame.loc[masks["cal"],list(META)].reset_index(drop=True)
    audit=frame.loc[masks["audit"],list(META)].reset_index(drop=True)
    candidates=[]
    heuristic_cal=cal.heuristic.to_numpy()
    hp,hcurve=tune(metas["cal"],cal,heuristic_cal)
    candidates.append({"name":"heuristic","policy":hp,"models":[],"features":[],
                       "cal_pred":heuristic_cal,"audit_pred":audit.heuristic.to_numpy()})
    dump(out/"thresholds_heuristic.json",hcurve)
    variants=["full"]
    if args.ablate:
        variants=["basic","no_numeric","no_script","full"]
    all_importances=[]
    for variant in variants:
        features=feature_names
        if variant=="basic":
            features=BASIC
        elif variant=="no_numeric":
            features=[x for x in feature_names if not any(k in x for k in ("number","num","postal"))]
        elif variant=="no_script":
            features=[x for x in feature_names if not any(k in x for k in ("native","skeleton","script","ascii","acronym","phonetic"))]
        X=frame[features].to_numpy(dtype=np.float32)
        fit_count=frame.loc[masks["fit"]].groupby("anchor").anchor.transform("size").to_numpy()
        weights=(1/fit_count).astype(np.float32)
        weights/=weights.mean()
        train_pool=Pool(X[masks["fit"]],labels[masks["fit"]],weight=weights,feature_names=features)
        dev_pool=Pool(X[masks["dev"]],labels[masks["dev"]],feature_names=features)
        cal_predictions=[]; audit_predictions=[]; paths=[]
        seeds=args.seeds if variant=="full" else args.seeds[:1]
        for seed in seeds:
            kwargs=dict(iterations=args.iterations,depth=args.depth,learning_rate=.045,
                        loss_function="Logloss",eval_metric="Logloss",l2_leaf_reg=7,
                        random_seed=seed,task_type=args.device,border_count=64,
                        bootstrap_type="Bernoulli",subsample=.85,thread_count=args.threads,
                        allow_writing_files=False,verbose=100)
            if args.device=="GPU":
                kwargs.update(devices="0",gpu_ram_part=args.gpu_ram_part)
            log(f"Training {variant} seed={seed}: {len(fit_indices):,} pairs, {len(features)} features, {args.device}")
            model=CatBoostClassifier(**kwargs)
            model.fit(train_pool,eval_set=dev_pool,early_stopping_rounds=120,use_best_model=True)
            path=out/f"{variant}_{seed}.cbm"
            model.save_model(str(path))
            paths.append(path.name)
            cal_predictions.append(model.predict_proba(X[masks["cal"]],thread_count=args.threads)[:,1])
            audit_predictions.append(model.predict_proba(X[masks["audit"]],thread_count=args.threads)[:,1])
            all_importances.extend({"variant":variant,"seed":seed,"feature":f,"importance":float(v)}
                                   for f,v in zip(features,model.feature_importances_))
            log(f"Saved {path}, trees={model.tree_count_}")
            del model
        cp=np.mean(cal_predictions,axis=0); ap=np.mean(audit_predictions,axis=0)
        policy,curve=tune(metas["cal"],cal,cp)
        dump(out/f"thresholds_{variant}.json",curve)
        candidates.append({"name":variant,"policy":policy,"models":paths,"features":features,
                           "cal_pred":cp,"audit_pred":ap})
        del train_pool,dev_pool,X
        gc.collect()
    # Selection sees calibration only. Audit never changes the selected bundle.
    best=max(candidates,key=lambda c:c["policy"]["macro_f05"])
    bundle={"selected":best["name"],"models":best["models"],"features":best["features"],
            "policy":best["policy"],"retrieval":{k:prep[k] for k in ("candidates","route_k","bridge")},
            "version":prep["version"],"train_country":args.train_country,"audit_country":args.audit_country,
            "aliases":prep["index"].get("aliases",{}),
            "training_args":vars(args),"python":sys.version,"platform":platform.platform()}
    results={}
    for c in candidates:
        results[c["name"]]={"calibration":c["policy"],
                             "audit":report_groups(metas["audit"],audit,c["audit_pred"],c["policy"])}
    dump(out/"metrics.json",results)
    pd.DataFrame(all_importances).to_csv(out/"feature_importance.tsv",sep="\t",index=False)
    audit_output=audit[["anchor","target","country","label","heuristic"]].copy()
    audit_output["probability"]=best["audit_pred"]
    audit_output.to_parquet(out/"audit_predictions.parquet",index=False)
    errors=[]
    grouped={k:g for k,g in audit_output.groupby("anchor",sort=False)}
    from .metrics import score_sets
    for m in metas["audit"]:
        group=grouped.get(m["id"])
        chosen=set() if group is None else set(decode_group(group.target,group.probability,best["policy"]["threshold"],best["policy"]["gate"]))
        truth=set(m["truth"])
        if chosen!=truth:
            errors.append({"anchor":m["id"],"country":m["country"],"f05":score_sets(truth,chosen),
                           "false_positives":sorted(chosen-truth),"false_negatives":sorted(truth-chosen),
                           "retrieval_misses":m["missed"]})
    dump(out/"audit_errors.json",sorted(errors,key=lambda x:x["f05"]))
    lines=["# Experiment conclusions","", "Model and thresholds were selected on calibration anchors. Audit anchors were used only for this final report.","",
           "| Variant | Calibration macro F0.5 | Audit macro F0.5 |", "|---|---:|---:|"]
    for name,r in results.items():
        lines.append(f"| {name} | {r['calibration']['macro_f05']:.6f} | {r['audit']['all']['macro_f05']:.6f} |")
    lines += ["",f"Selected by calibration: **{best['name']}**; policy: {best['policy']}.","",
              "A calibration improvement is evidence for this split, not a guaranteed leaderboard improvement. France remains unlabeled.","",
              f"Audit anchors with any mismatch: {len(errors):,}; all mismatches are in audit_errors.json.",
              "Feature importance is descriptive; feature-removal ablations provide stronger evidence of incremental value."]
    if "full" in results:
        base=results["full"]["calibration"]["macro_f05"]
        for name in ("basic","no_numeric","no_script"):
            if name in results:
                delta=base-results[name]["calibration"]["macro_f05"]
                lines.append(f"- Full minus {name}: {delta:+.6f} calibration macro F0.5. "
                             +("The extra feature group helped on calibration." if delta>0 else "No calibration gain established for the extra feature group."))
    (out/"CONCLUSIONS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    dump(out/"bundle.json",bundle)  # completion marker last
    log(f"Selected {best['name']}; audit macro F0.5={results[best['name']]['audit']['all']['macro_f05']:.6f}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs",default="artifacts/pairs")
    p.add_argument("--out",default="artifacts/model")
    p.add_argument("--device",choices=["CPU","GPU"],default="GPU")
    p.add_argument("--iterations",type=int,default=1600)
    p.add_argument("--depth",type=int,default=7)
    p.add_argument("--gpu-ram-part",type=float,default=.65)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,2026])
    p.add_argument("--max-fit-pairs",type=int,default=300000)
    p.add_argument("--max-dev-pairs",type=int,default=50000)
    p.add_argument("--ablate",action="store_true")
    p.add_argument("--train-country")
    p.add_argument("--audit-country")
    train(p.parse_args())


if __name__=="__main__":
    main()

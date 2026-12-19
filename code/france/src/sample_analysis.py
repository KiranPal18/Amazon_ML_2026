"""Additional EDA on the already extracted labeled sample; no retrieval/model run."""
import collections
import json
from pathlib import Path
from rapidfuzz.fuzz import ratio,token_set_ratio
from .common import dump,log
from .normalize import compact_name,ocr_view,record,script_family,set_aliases


def main():
    root=Path("reports/eda")
    data=json.loads((root/"labeled_sample.json").read_text(encoding="utf-8"))
    targets={x["entity_id"]:x for x in data["targets"]}
    set_aliases({})
    groups=collections.defaultdict(collections.Counter)
    for row in data["anchors"]:
        a=record(row)
        for tid in data["truth"][a.id]:
            b=record(targets[tid])
            shared=a.name_tokens&b.name_tokens
            n=ratio(a.c,b.c)/100
            flags={"pairs":True,"exact_core_name":a.c==b.c,"no_shared_name_token":not shared,
                   "different_unicode_script":script_family(a.name)!=script_family(b.name),
                   "number_conflict_after_zero_removal":bool(a.numbers and b.numbers) and not (a.numbers&b.numbers),
                   "core_name_ratio_below_50":n<.5,
                   "strong_address_weak_name":token_set_ratio(a.a,b.a)>=95 and n<.5,
                   "compact_name_gain_10pct":ratio(compact_name(a.name),compact_name(b.name))/100>n+.1,
                   "ocr_name_gain_10pct":ratio(ocr_view(a.c),ocr_view(b.c))/100>n+.1}
            for country in ("all",a.country):
                for k,v in flags.items():
                    groups[country][k]+=v
    result={k:dict(v) for k,v in groups.items()}
    dump(root/"final_normalization_patterns.json",result)
    log(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

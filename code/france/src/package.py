"""Create the required reproducible submission zip after successful inference."""
import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path
from .common import log
from .predict import model_identity


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--team",required=True)
    p.add_argument("--members",default="Not supplied")
    p.add_argument("--output",default="output")
    p.add_argument("--model",default="artifacts/model")
    p.add_argument("--zip")
    a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    output=Path(a.output); model=Path(a.model)
    provenance=json.loads((output/"provenance.json").read_text(encoding="utf-8"))
    if provenance["prediction_manifest"]["model_hash"]!=model_identity(model):
        raise ValueError("Output provenance does not match the selected model directory")
    bundle=json.loads((model/"bundle.json").read_text(encoding="utf-8"))
    metrics=json.loads((model/"metrics.json").read_text(encoding="utf-8"))
    chosen=metrics[bundle["selected"]]
    template=(root/"Documentation_template.md").read_text(encoding="utf-8")
    values={"{{TEAM}}":a.team,"{{MEMBERS}}":a.members,"{{MODEL}}":bundle["selected"],
            "{{CALIBRATION}}":json.dumps(chosen["calibration"],indent=2),
            "{{AUDIT}}":json.dumps(chosen["audit"],indent=2),
            "{{ROWS}}":str(provenance["rows"]),"{{OWNERSHIP}}":str(provenance["ownership"])}
    for old,new in values.items():
        template=template.replace(old,new)
    path=Path(a.zip or (re.sub(r"[^A-Za-z0-9_-]+","_",a.team)+"_submission.zip"))
    if path.exists():
        raise ValueError(f"{path} already exists; choose a different --zip")
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name in ("matching_results.tsv","candidate_pairs.tsv","provenance.json"):
            z.write(output/name,f"output/{name}")
        prefix="code/business_entity_resolution"
        for f in sorted((root/"src").glob("*.py")):
            z.write(f,f"{prefix}/src/{f.name}")
        for name in ("README.md","requirements.txt","requirements-lock.txt","THIRD_PARTY.md","Documentation_template.md","LICENSE"):
            if (root/name).exists():
                z.write(root/name,f"{prefix}/{name}")
        for f in sorted((root/"scripts").glob("*.ps1")):
            z.write(f,f"{prefix}/scripts/{f.name}")
        for f in sorted((root/"tests").glob("*.py")):
            z.write(f,f"{prefix}/tests/{f.name}")
        for name in ("CONCLUSIONS.md","PERFORMANCE.md","eda/EDA.md","eda/census.json","eda/final_normalization_patterns.json"):
            if (root/"reports"/name).exists():
                z.write(root/"reports"/name,f"{prefix}/reports/{name}")
        for name in ["bundle.json","metrics.json","CONCLUSIONS.md","feature_importance.tsv"]+bundle["models"]:
            z.write(model/name,f"{prefix}/models/{name}")
        z.writestr(f"{prefix}/aliases.json",json.dumps(bundle.get("aliases",{}),indent=2))
        z.writestr("Documentation_template.md",template)
    log(f"Created {path} ({path.stat().st_size/2**20:.1f} MiB)")


if __name__=="__main__":
    main()

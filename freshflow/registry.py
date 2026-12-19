"""Local model artifact manifest (integrity, not a cryptographic signature)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import hashlib

def sha256(path: Path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()

REQUIRED=("report.json","history.csv.gz","forecasts.csv.gz","next_inputs.npz","temporal_weights.pt","replay.json","replay_by_series.csv.gz","replay_daily.csv.gz")
def create(root:Path):
    meta={"release":"0.2.0","model":"TemporalQuantileNet","files":{f:{"sha256":sha256(root/f),"bytes":(root/f).stat().st_size} for f in REQUIRED}}
    (root/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    return meta

def verify(root:Path):
    meta=json.loads((root/"manifest.json").read_text())
    if meta.get("release")!="0.2.0" or set(meta.get("files",{}))!=set(REQUIRED):
        raise ValueError("Invalid release manifest")
    for f,v in meta["files"].items():
        path=root/f
        if not path.is_file() or path.stat().st_size!=v["bytes"] or sha256(path)!=v["sha256"]:
            raise ValueError(f"Artifact integrity check failed: {f}")
    return meta

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["create","verify"])
    p.add_argument("--artifacts",type=Path,default=Path("artifacts/v2"))
    a=p.parse_args()
    result=create(a.artifacts) if a.action=="create" else verify(a.artifacts)
    print(json.dumps(result,indent=2))

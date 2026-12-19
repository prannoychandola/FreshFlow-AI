"""Actual trained-model inference on the next unscored day of the frozen data snapshot.

Only load model artifacts you built yourself or verified from a trusted source.
Joblib deserialization is not safe for untrusted input.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
import sklearn
from .forecast import FEATURES,ordered_quantiles
from threadpoolctl import threadpool_limits

class SnapshotInference:
    def __init__(self, artifacts: Path):
        self.rows=pd.read_csv(artifacts/"next_features.csv.gz",dtype={"series":str,"date":str}).set_index("series")
        model=joblib.load(artifacts/"models.joblib")
        if model["version"]!=sklearn.__version__ or model["features"]!=FEATURES:
            raise RuntimeError("Model/runtime compatibility mismatch; reinstall pinned dependencies or retrain")
        self.models=model["models"]
        self.margin=model["margin"]

    def predict(self,key: str):
        if key not in self.rows.index:
            raise KeyError(key)
        row=self.rows.loc[[key]]
        with threadpool_limits(limits=2):
            q10,q50,q90=map(float,ordered_quantiles(self.models,row[FEATURES])[0])
        return {"series":key,"date":str(row.iloc[0].date),"q10":q10,"q50":q50,"q90":q90,
                "lower80":max(0.0,q10-self.margin),"upper80":q90+self.margin,"scored":False,
                "note":"Inference from the frozen benchmark snapshot; next-day demand has not been observed."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--series",required=True)
    p.add_argument("--artifacts",type=Path,default=Path("artifacts"))
    a=p.parse_args()
    print(json.dumps(SnapshotInference(a.artifacts).predict(a.series),indent=2))

if __name__=="__main__":
    main()

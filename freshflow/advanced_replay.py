"""Run fixed V2 seven-day FEFO replay on fully observable held-out sequences."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .multiday import simulate_single,Costs

POLICIES=["Seasonal naive","Rolling mean","Quantile order-up-to","Stochastic LP"]

def replay(artifacts:Path,costs=Costs(),shelf_life=3,lead=1,capacity_multiplier=3.):
    if not np.isfinite(capacity_multiplier) or capacity_multiplier<0:raise ValueError("Invalid capacity multiplier")
    forecasts=pd.read_csv(artifacts/"forecasts.csv.gz",dtype={"series":str,"origin":str})
    first=forecasts[forecasts.horizon==1]
    eligible=first.groupby("series").clean.sum()
    keys=eligible[eligible==7].index.tolist()
    if not keys:raise ValueError("No fully available seven-day sequences")
    results=[];daily=[]
    for count,(key,rows) in enumerate(forecasts[forecasts.series.isin(keys)].groupby("series"),1):
        rows=rows.sort_values(["origin","horizon"])
        actual=rows.loc[rows.horizon==1,"actual"].to_numpy()
        q=rows[["q10","q50","q90"]].to_numpy().reshape(7,7,3)
        rolling=rows["rolling"].to_numpy().reshape(7,7)
        seasonal=rows["seasonal"].to_numpy().reshape(7,7)
        capacity=max(.1,capacity_multiplier*rolling[0,0])
        for name in POLICIES:
            r=simulate_single(actual,q,rolling,seasonal,name,capacity,shelf_life,lead,costs)
            results.append({"series":key,"policy":name,"capacity":float(capacity),**r["summary"]})
            for day in r["daily"]:daily.append({"series":key,"policy":name,"capacity":float(capacity),**day})
        if count%25==0:print(f"Replay {count}/{len(keys)} series",flush=True)
    df=pd.DataFrame(results)
    detail=pd.DataFrame(daily)
    summaries=[]
    for name in POLICIES:
        selected=df[df.policy==name]
        sums=selected[["order","demand","fulfilled","shortage","expiry","holding","terminal_stock","scenario_cost"]].sum().to_dict()
        summaries.append({"policy":name,"series":len(selected),"days":len(selected)*7,**{k:float(v) for k,v in sums.items()},
                          "fill_rate":float(sums["fulfilled"]/sums["demand"]) if sums["demand"]>0 else None})
    summary={"cohort":{"series":len(keys),"days":len(keys)*7,"selection":"All new holdout series with seven fully available official evaluation days"},
        "assumptions":{"shelf_life_days":shelf_life,"lead_time_days":lead,"capacity_multiplier":capacity_multiplier,"capacity_rule":"max(0.1, multiplier × last 7-day mean before first evaluation date)",
                       "opening_stock":0,"pending_arrivals":0,"costs":vars(costs),"terminal_penalty":"same weight as expiry, but counted separately",
                       "scenario_weights":[.2,.6,.2],"conservative_capacity":"Cap first order for worst-case zero sales through lead time before commitment"},
        "policies":summaries,
        "note":"FEFO realized replay on a selected clean cohort; hypothetical normalized quantities and costs. There are no measured business savings. First day's lead-time shortage is included."}
    detail.to_csv(artifacts/"replay_daily.csv.gz",index=False,compression={"method":"gzip","mtime":0},float_format="%.9g")
    df.to_csv(artifacts/"replay_by_series.csv.gz",index=False,compression={"method":"gzip","mtime":0},float_format="%.9g")
    (artifacts/"replay.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts",type=Path,default=Path("artifacts/v2"))
    a=p.parse_args();replay(a.artifacts)
if __name__=="__main__":main()

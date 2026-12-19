"""V2 API: verified artifact loading, real inference and shared-capacity planning."""
from __future__ import annotations
import json
import os
from pathlib import Path
from functools import lru_cache
from typing import Annotated
import numpy as np
import pandas as pd
import torch
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from .advanced_train import blend,calibration_interval
from .temporal import load_model
from .multiday import optimize,Costs,InfeasiblePlan
from .registry import verify

ROOT=Path(__file__).resolve().parents[1]
ARTIFACTS=Path(os.getenv("FRESHFLOW_V2_ARTIFACTS",ROOT/"artifacts"/"v2"))
router=APIRouter(prefix="/api/v2",tags=["FreshFlow V2"])
def rows(df):return json.loads(df.to_json(orient="records",double_precision=10))

@lru_cache(maxsize=1)
def bundle():
    try:
        manifest=verify(ARTIFACTS)
        report=json.loads((ARTIFACTS/"report.json").read_text())
        replay=json.loads((ARTIFACTS/"replay.json").read_text())
        history=pd.read_csv(ARTIFACTS/"history.csv.gz",dtype={"series":str,"date":str})
        fc=pd.read_csv(ARTIFACTS/"forecasts.csv.gz",dtype={"series":str,"origin":str,"target_date":str})
        with np.load(ARTIFACTS/"next_inputs.npz",allow_pickle=False) as n:
            future={key:n[key] for key in n.files}
        model=load_model(ARTIFACTS/"temporal_weights.pt",report["protocol"]["width"])
    except (OSError,ValueError,RuntimeError,KeyError) as e:
        raise HTTPException(503,f"V2 bundle unavailable or invalid: {e}")
    sample=report["sample"]
    if (len(history)!=sample["evaluation_rows"] or len(fc)!=sample["test_origins"]*7 or
        len(future["keys"])!=sample["evaluation_series"] or
        len(np.unique(future["keys"]))!=len(future["keys"]) or
        future["x"].shape!=(sample["evaluation_series"],21,8)):
        raise HTTPException(503,"Invalid artifact dimensions")
    return {"manifest":manifest,"report":report,"replay":replay,"history":history,"forecasts":fc,"future":future,"model":model}

@router.get("/health")
def health():
    b=bundle()
    return {"status":"ok","release":b["report"]["version"],"integrity":"verified on load","eval_series":b["report"]["sample"]["evaluation_series"],"model":"Temporal CNN"}
@router.get("/report")
def report():
    return bundle()["report"]
@router.get("/registry")
def registry():
    b=bundle()
    return {"manifest":b["manifest"],"weights":"weights-only loading","integrity":"verified on initial bundle load",
            "monitoring":b["report"]["monitoring"],"limitations":"Local hash manifest detects accidental modification; no signed remote registry, access control or live drift stream."}
@router.get("/replay")
def get_replay():
    return bundle()["replay"]
@router.get("/series")
def series(q:Annotated[str,Query(max_length=50)]="",limit:Annotated[int,Query(ge=1,le=100)]=40,offset:Annotated[int,Query(ge=0)]=0):
    b=bundle()
    train=b["history"].loc[b["history"].date<"2024-06-26"]
    grouped=train.groupby(["series","city_id","store_id","product_id"],as_index=False).agg(past_mean=("observed","mean"))
    grouped=grouped.sort_values(["past_mean","series"],ascending=[False,True])
    if q:grouped=grouped[grouped.series.str.contains(q,regex=False)]
    return {"total":len(grouped),"items":rows(grouped.iloc[offset:offset+limit])}

def get_forecast(key,origin):
    b=bundle()
    if origin==b["report"]["next_unscored_date"]:
        future=b["future"]
        idx=np.flatnonzero(future["keys"]==key)
        if len(idx)!=1:raise HTTPException(404,"Unknown store-product series")
        i=int(idx[0])
        with torch.inference_mode():
            q=b["model"](torch.from_numpy(future["x"][i:i+1]),torch.from_numpy(future["calendar"][i:i+1])).numpy()*future["scale"][i:i+1,None,None]
        q=blend(q,future["rolling"][i:i+1],b["report"]["protocol"]["blend_weight"])
        lo,hi=calibration_interval(q,future["scale"][i:i+1],np.array(b["report"]["protocol"]["normalized_margins"]))
        return [{"series":key,"origin":origin,"horizon":h+1,"target_date":str((pd.Timestamp(origin)+pd.Timedelta(days=h)).date()),
                 "actual":None,"clean":False,"q10":float(q[0,h,0]),"q50":float(q[0,h,1]),"q90":float(q[0,h,2]),
                 "lower80":float(lo[0,h]),"upper80":float(hi[0,h]),"rolling":float(future["rolling"][i,h])} for h in range(7)]
    f=b["forecasts"].loc[(b["forecasts"].series==key)&(b["forecasts"].origin==origin)].sort_values("horizon")
    if len(f)!=7:raise HTTPException(404,"Forecast is not in the supported benchmark snapshot")
    # For censored and unknown targets, avoid suggesting observed sales are true demand.
    f=f.copy()
    f["actual"]=f.actual.where(f.clean)
    return rows(f)
@router.get("/forecast/{key}")
def forecast(key:str,origin:Annotated[str,Query(pattern=r"^\d{4}-\d{2}-\d{2}$")]="2024-06-26"):
    b=bundle()
    path=get_forecast(key,origin)
    history=b["history"].loc[(b["history"].series==key)&(b["history"].date<origin)].tail(28)
    return {"series":key,"origin":origin,"unscored":origin==b["report"]["next_unscored_date"],"path":path,"history":rows(history)}

Positive=Annotated[float,Field(gt=0,le=1000,allow_inf_nan=False)]
NonNegative=Annotated[float,Field(ge=0,le=1000000,allow_inf_nan=False)]
class Item(BaseModel):
    model_config=ConfigDict(extra="forbid")
    series:str=Field(pattern=r"^\d+:\d+$",max_length=32)
    fresh_stock:NonNegative=0
class Request(BaseModel):
    model_config=ConfigDict(extra="forbid")
    origin:str=Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    items:list[Item]=Field(min_length=1,max_length=8)
    shelf_life:int=Field(default=3,ge=1,le=7,strict=True)
    lead:int=Field(default=1,ge=0,le=3,strict=True)
    capacity:NonNegative|None=None
    daily_order_limit:NonNegative|None=None
    shortage:Positive=3
    expiry:Positive=1
    holding:NonNegative=.05
    ordering:NonNegative=.02
@router.post("/plan")
def plan(req:Request):
    keys=[item.series for item in req.items]
    if len(set(keys))!=len(keys):raise HTTPException(422,"Duplicate series")
    paths=[get_forecast(key,req.origin) for key in keys]
    q=np.array([[[row[k] for k in ["q10","q50","q90"]] for row in path] for path in paths])
    stock=np.zeros((len(keys),req.shelf_life))
    stock[:,-1]=[item.fresh_stock for item in req.items]
    try:
        result=optimize(q,req.shelf_life,req.lead,req.capacity,req.daily_order_limit,initial=stock,
                  costs=Costs(req.shortage,req.expiry,req.holding,req.ordering))
    except (ValueError,InfeasiblePlan) as e:
        raise HTTPException(422,str(e))
    dates=[str((pd.Timestamp(req.origin)+pd.Timedelta(days=i)).date()) for i in range(7)]
    return {"items":keys,"dates":dates,"origin":req.origin,"unscored":req.origin==bundle()["report"]["next_unscored_date"],
            "normalized_unit":True,"result":result}
@router.get("/replay/{key}")
def replay_detail(key:str):
    bundle()
    d=pd.read_csv(ARTIFACTS/"replay_daily.csv.gz",dtype={"series":str})
    sub=d[d.series==key]
    if sub.empty:raise HTTPException(404,"Series not in continuous clean replay cohort")
    return rows(sub)

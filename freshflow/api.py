"""Serves the measured benchmark and interactive historical decision replay."""
from __future__ import annotations
import json
import os
from functools import lru_cache
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from .inventory import plan, replay


ROOT=Path(__file__).resolve().parents[1]
ARTIFACT_DIR=Path(os.environ.get("FRESHFLOW_ARTIFACTS",ROOT/"artifacts"))
@asynccontextmanager
async def lifespan(app):
    if os.getenv("FRESHFLOW_RUNTIME","torch")=="numpy":
        # Warm and verify once before accepting concurrent public requests.
        from .advanced_api import bundle
        bundle()
    yield

app=FastAPI(lifespan=lifespan,title="FreshFlow AI",version="0.2.0",description="Research prototype. Historical replay using normalized quantities; not a live inventory service.")
if os.getenv("FRESHFLOW_RUNTIME","torch")=="numpy":
    from .public_limits import PublicBodyLimit
    app.add_middleware(PublicBodyLimit)
app.mount("/static",StaticFiles(directory=ROOT/"web"),name="static")

@lru_cache(maxsize=1)
def data():
    try:
        report=json.loads((ARTIFACT_DIR/"report.json").read_text())
        history=pd.read_csv(ARTIFACT_DIR/"history.csv.gz",dtype={"series":str,"date":str})
        predictions=pd.read_csv(ARTIFACT_DIR/"predictions.csv.gz",dtype={"series":str,"date":str})
    except FileNotFoundError:
        raise HTTPException(503,"Benchmark artifacts are missing; run python -m freshflow.train --download")
    if len(predictions)!=report["windows"]["test"]["rows"] or len(history)!=report["sample"]["rows"]:
        raise HTTPException(503,"Artifact row counts mismatch")
    return report,history,predictions

def records(df):
    return json.loads(df.to_json(orient="records",double_precision=10))

@app.get("/",include_in_schema=False)
def home():
    return FileResponse(ROOT/"web"/"advanced.html")

@app.get("/v1",include_in_schema=False)
def legacy():
    return FileResponse(ROOT/"web"/"index.html")

@app.get("/api/health")
def health():
    report,history,pred=data()
    return {"status":"ok","version":report["version"],"series":history.series.nunique(),"test_rows":len(pred)}

@app.get("/api/report")
def get_report():
    return data()[0]

@app.get("/api/series")
def get_series(q: Annotated[str, Query(max_length=60)]="",limit: Annotated[int, Query(ge=1,le=100)]=30,offset: Annotated[int, Query(ge=0)]=0):
    _,history,_=data()
    before=history.loc[history.date<="2024-06-11"]
    grouped=(before.groupby(["series","store_id","product_id","city_id"],as_index=False)
             .agg(mean_sales=("observed","mean"),stockout_hours=("stockout_hours","sum"))
             .sort_values(["mean_sales","series"],ascending=[False,True]))
    if q:
        grouped=grouped[grouped.series.str.contains(q,regex=False)]
    return {"total":len(grouped),"items":records(grouped.iloc[offset:offset+limit])}

@app.get("/api/series/{key}")
def get_history(key: str):
    _,history,predictions=data()
    hist=history[history.series==key]
    if hist.empty:
        raise HTTPException(404,"Unknown series")
    pred=predictions[predictions.series==key]
    return {"series":key,"history":records(hist),"predictions":records(pred)}

Cost=Annotated[float,Field(gt=0,le=1000,allow_inf_nan=False)]
Quantity=Annotated[float,Field(ge=0,le=1e6,allow_inf_nan=False)]
class PlanRequest(BaseModel):
    model_config=ConfigDict(extra="forbid")
    series: str=Field(min_length=1,max_length=50)
    date: str=Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    shortage_cost: Cost=3
    waste_cost: Cost=1
    on_hand: Quantity=0
    capacity: Quantity|None=None

@lru_cache(maxsize=1)
def inference():
    from .infer import SnapshotInference
    try:
        return SnapshotInference(ARTIFACT_DIR)
    except (FileNotFoundError,RuntimeError) as e:
        raise HTTPException(503,str(e))

@app.get("/api/next/{key}")
def next_forecast(key: str):
    try:
        return inference().predict(key)
    except KeyError:
        raise HTTPException(404,"Unknown series")

@app.post("/api/plan")
def get_plan(req: PlanRequest):
    _,_,predictions=data()
    row=predictions.loc[(predictions.series==req.series)&(predictions.date==req.date)]
    if row.empty:
        if req.date != data()[0]["next_unscored_date"]:
            raise HTTPException(404,"No forecast for that store-product-date")
        r=next_forecast(req.series)
        scored=False
    else:
        r=row.iloc[0].to_dict()
        scored=True
    result=plan(r["q10"],r["q50"],r["q90"],req.shortage_cost,req.waste_cost,req.on_hand,req.capacity)
    return {"series":req.series,"date":req.date,"forecast":{k:float(r[k]) for k in ["q10","q50","q90","lower80","upper80"]},
            "historical_replay":scored,"plan":result,"units":"normalized sales quantities; hypothetical scenario"}

@app.get("/api/replay")
def get_replay(shortage_cost: Annotated[float,Query(gt=0,le=1000)]=3,
               waste_cost: Annotated[float,Query(gt=0,le=1000)]=1,
               capacity: Annotated[float|None,Query(ge=0,le=1e6)]=None,
               series: Annotated[str|None,Query(max_length=50)]=None):
    _,_,pred=data()
    if series:
        pred=pred[pred.series==series]
        if pred.empty:
            raise HTTPException(404,"Unknown series")
    if not pred.clean.any():
        raise HTTPException(422,"No fully available days for measurable replay")
    return {"scenario":{"shortage_cost":shortage_cost,"waste_cost":waste_cost,"capacity":capacity,"series":series},
            "policies":replay(pred,shortage_cost,waste_cost,capacity),
            "note":"Independent-day replay assumes one-day shelf life and zero opening stock. Costs are hypothetical normalized weights; no actual financial or waste savings are measured."}


from .advanced_api import router as v2_router
app.include_router(v2_router)

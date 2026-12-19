import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from freshflow.api import app, data
from freshflow.forecast import point_metrics
from freshflow.inventory import replay

client=TestClient(app)

def test_artifacts_consistent():
    report,history,pred=data()
    assert len(history)==report["sample"]["rows"]
    assert len(pred)==report["windows"]["test"]["rows"]
    assert len(pred[pred.clean])==report["windows"]["test"]["clean_rows"]
    assert (history.recovered>=history.observed-1e-7).all()
    assert np.allclose(history.loc[history.clean,"observed"],history.loc[history.clean,"recovered"])
    assert (pred.q10<=pred.q50).all() and (pred.q50<=pred.q90).all()
    assert (pred.lower80<=pred.q10+1e-7).all() and (pred.upper80>=pred.q90-1e-7).all()
    clean=pred[pred.clean]
    measured=point_metrics(clean.observed,clean.q50)
    assert measured["wape"]==pytest.approx(report["forecast"]["Recovered-demand ML"]["wape"],abs=1e-7)
    for a,b in zip(replay(pred),report["simulation"]["policies"]):
        assert a["scenario_cost"]==pytest.approx(b["scenario_cost"],abs=1e-3)

def test_health_report():
    assert client.get("/").status_code==200
    h=client.get("/api/health").json()
    assert h["status"]=="ok"
    assert client.get("/api/report").json()["sample"]["series"]==h["series"]

def test_series_search_and_limit():
    r=client.get("/api/series?limit=2").json()
    assert len(r["items"])==2 and r["total"]>=2
    key=r["items"][0]["series"]
    exact=client.get("/api/series",params={"q":key}).json()
    assert any(x["series"]==key for x in exact["items"])
    assert client.get("/api/series?limit=101").status_code==422

def test_history():
    key=client.get("/api/series?limit=1").json()["items"][0]["series"]
    r=client.get("/api/series/"+key).json()
    assert len(r["history"])==97 and len(r["predictions"])==7
    assert client.get("/api/series/unknown").status_code==404

def test_plan_and_inference():
    key=client.get("/api/series?limit=1").json()["items"][0]["series"]
    hist=client.get("/api/series/"+key).json()
    body={"series":key,"date":hist["predictions"][0]["date"],"on_hand":1,"capacity":2}
    r=client.post("/api/plan",json=body)
    assert r.status_code==200 and r.json()["plan"]["after_order"]<=2
    assert r.json()["historical_replay"]
    future=client.get("/api/next/"+key)
    assert future.status_code==200
    f=future.json()
    assert f["q10"]<=f["q50"]<=f["q90"] and f["scored"] is False
    body["date"]=f["date"]
    r=client.post("/api/plan",json=body)
    assert r.status_code==200 and not r.json()["historical_replay"]
    assert r.json()["forecast"]["q50"]==f["q50"]

@pytest.mark.parametrize("body",[{"shortage_cost":0},{"on_hand":-1},{"capacity":-1},{"date":"not-a-date"},{"junk":1}])
def test_bad_plan_inputs(body):
    r=client.post("/api/plan",json={"series":"0:129","date":"2024-06-26",**body})
    assert r.status_code==422

def test_replay_endpoint_and_bad_params():
    r=client.get("/api/replay?shortage_cost=2&waste_cost=1&capacity=2")
    assert r.status_code==200 and len(r.json()["policies"])==5
    assert client.get("/api/replay?shortage_cost=0").status_code==422
    assert client.get("/api/replay?series=unknown").status_code==404

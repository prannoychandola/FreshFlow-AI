import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from freshflow.temporal import prepare,TemporalQuantileNet,loss_quantile
from freshflow.advanced_train import blend,cluster_bootstrap,psi
from freshflow.multiday import optimize,fefo_step,simulate_single,Costs,InfeasiblePlan
from freshflow.registry import verify,REQUIRED
from freshflow.api import app
from freshflow.advanced_api import bundle
from freshflow.pilot import validate,shadow

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/"artifacts"/"v2"
client=TestClient(app)

def frame():
    return pd.DataFrame({"series":["x"]*45,"date":pd.date_range("2024-01-01",periods=45),
        "observed":np.arange(45,dtype=float),"recovered":np.arange(45,dtype=float),
        "stockout_hours":0,"discount":1.,"avg_temperature":25.,"precpt":0.})

def test_temporal_no_current_or_future_measurements():
    p=frame();original=prepare(p,[25],last_target=44)
    altered=p.copy()
    for col in ["observed","recovered","stockout_hours","discount","avg_temperature","precpt"]:
        altered.loc[25:,col]=999
    changed=prepare(altered,[25],last_target=44)
    np.testing.assert_array_equal(original.x,changed.x)
    np.testing.assert_array_equal(original.calendar,changed.calendar)
    np.testing.assert_array_equal(original.scale,changed.scale)
    assert original.y[0,0]!=changed.y[0,0]

def test_horizon_mask_and_next_day():
    p=frame();e=prepare(p,[43,45],last_target=44)
    assert np.isfinite(e.y[0,:2]).all()
    assert np.isnan(e.y[0,2:]).all() and not e.clean[0,2:].any()
    assert np.isnan(e.y[1]).all() and not e.clean[1].any()

def test_temporal_quantile_order_and_trainable():
    torch.manual_seed(42);torch.set_num_threads(2)
    model=TemporalQuantileNet()
    q=model(torch.ones(4,21,8),torch.zeros(4,7,3))
    assert q.shape==(4,7,3) and torch.all(q>=0)
    assert torch.all(q[...,0]<=q[...,1]) and torch.all(q[...,1]<=q[...,2])
    l=loss_quantile(q,torch.ones(4,7),torch.ones(4,7))
    l.backward()
    assert np.isfinite(l.item()) and any(p.grad is not None for p in model.parameters())

def test_blend_keeps_order_at_zero_and_full_weight():
    q=np.array([[[1.,3.,5.],[2.,4.,7.]]]);base=np.array([[0.,8.]])
    assert np.allclose(blend(q,base,1),q)
    v=blend(q,base,0)
    np.testing.assert_allclose(v[...,1],base)
    assert (v>=0).all() and (np.diff(v,axis=-1)>=0).all()

def test_psi_same_distribution_and_cluster_diff():
    assert psi(np.arange(100),np.arange(100))==pytest.approx(0)
    assert psi(np.arange(100),np.arange(100)+100)>0
    result=cluster_bootstrap(np.ones(4),np.zeros(4),np.ones(4),np.array(["a","a","b","b"]),reps=20)
    assert result["difference_wape"]==-1 and result["upper95"]==-1

def test_fefo_mass_balance_and_expiry():
    aged,r=fefo_step([3.,4.,5.],2.,5.)
    assert r["fulfilled"]==5 and r["expiry"]==0
    np.testing.assert_allclose(aged,[2,7,0])
    assert r["available"]==pytest.approx(r["fulfilled"]+r["expiry"]+aged.sum())
    aged,r=fefo_step([3.,1.],0,1.)
    assert r["expiry"]==2 and r["holding"]==1

def test_joint_optimizer_shared_order_limits_and_lead():
    path=np.tile([2.,4.,6.],(2,7,1))
    r=optimize(path,shelf_life=3,lead=1,capacity=8,daily_order_limit=5)
    orders=np.asarray(r["orders"])
    assert orders.shape==(2,7) and np.all(orders>=0)
    assert (orders.sum(0)<=5+1e-7).all() and (orders[:,-1]==0).all()
    assert r["expected_cost"]==pytest.approx(sum(x["weight"]*x["scenario_cost"] for x in r["scenario_results"]))

def test_lp_capacity_zero_and_impossible_existing_stock():
    q=np.tile([1.,2.,3.],(1,5,1))
    r=optimize(q,capacity=0)
    assert np.asarray(r["orders"]).sum()==0
    with pytest.raises(InfeasiblePlan):
        optimize(q,capacity=1,initial=[[0,0,2]])

def test_lp_no_horizon_delivery():
    r=optimize(np.tile([1.,2.,3.],(1,2,1)),lead=2)
    assert np.asarray(r["orders"]).sum()==0

def test_replay_uses_forecast_not_future_actual_and_obeys_capacity():
    q=np.tile([1.,3.,5.],(7,7,1));base=np.full((7,7),3.)
    a=simulate_single(np.ones(7)*2,q,base,base,"Stochastic LP",6)
    b=simulate_single(np.ones(7)*9,q,base,base,"Stochastic LP",6)
    assert a["daily"][0]["order"]==pytest.approx(b["daily"][0]["order"])
    assert all(r["available"]<=6+1e-7 for r in b["daily"])
    for r in a["daily"]:assert r["demand"]==pytest.approx(r["fulfilled"]+r["shortage"])
    assert sum(r["incoming"] for r in a["daily"])==pytest.approx(sum(r["order"] for r in a["daily"]))

def test_verified_artifact_manifest(tmp_path):
    assert verify(ART)["release"]=="0.2.0"
    for name in (*REQUIRED,"manifest.json"):shutil.copyfile(ART/name,tmp_path/name)
    with (tmp_path/"temporal_weights.pt").open("ab") as f:f.write(b"tamper")
    with pytest.raises(ValueError,match="integrity"):verify(tmp_path)

def test_v2_cohort_disjoint_and_benchmark_metrics():
    v1=pd.read_csv(ROOT/"artifacts/history.csv.gz",usecols=["series"])
    b=bundle()
    assert set(v1.series).isdisjoint(set(b["history"].series))
    r=b["report"];f=b["forecasts"]
    assert len(f)==r["sample"]["test_origins"]*7
    one=f[(f.horizon==1)&f.clean]
    assert len(one)==r["sample"]["clean_day_ahead"]
    assert np.abs(one.actual-one.q50).sum()/one.actual.sum()==pytest.approx(r["day_ahead"]["Validation blend"]["wape"],abs=1e-6)
    assert ((one.actual>=one.lower80)&(one.actual<=one.upper80)).mean()==pytest.approx(r["horizons"][0]["coverage"],abs=1e-6)
    assert (f.q10<=f.q50+1e-7).all() and (f.q50<=f.q90+1e-7).all()

def test_replay_artifact_physical_invariants():
    x=pd.read_csv(ART/"replay_daily.csv.gz")
    assert (x.available<=x.capacity+1e-6).all()
    assert np.allclose(x.demand,x.fulfilled+x.shortage,atol=1e-6)
    assert np.allclose(x.available,x.fulfilled+x.expiry+x.end_stock,atol=1e-6)
    assert (x.groupby(["series","policy"]).size()==7).all()
    g=x.sort_values("day").groupby(["series","policy"])
    assert np.allclose(g["incoming"].shift(-1).fillna(0),x.sort_values("day").order,atol=1e-6)
    assert (x[x.day==7].order<=1e-6).all()

def test_pilot_validate_and_shadow(tmp_path):
    f=ROOT/"examples/pilot_normalized_sample.csv"
    panel,s,u,missing=validate(f)
    assert len(panel)==97 and s.shape==(97,16) and not missing
    result=shadow(f,ART,tmp_path)
    assert result["mode"]=="LOCAL_SHADOW_ONLY"
    assert result["series"][0]["decision"].startswith("shadow only")
    assert (tmp_path/"pilot_forecasts.csv").exists()

@pytest.mark.parametrize("failure",["duplicate","missing","unknown_column","bad_stockout"])
def test_pilot_invalid_contract(tmp_path,failure):
    df=pd.read_csv(ROOT/"examples/pilot_normalized_sample.csv")
    if failure=="duplicate":df=pd.concat([df,df.iloc[:1]])
    elif failure=="missing":df=df.iloc[1:]
    elif failure=="unknown_column":df["customer_name"]="forbidden"
    else:df.loc[0,"stockout"]=2
    path=tmp_path/"bad.csv";df.to_csv(path,index=False)
    with pytest.raises(ValueError):validate(path)

def test_advanced_api_live_model_and_joint_plan():
    assert client.get("/").status_code==200
    assert client.get("/v1").status_code==200
    assert client.get("/api/v2/health").json()["integrity"]=="verified on load"
    x=client.get("/api/v2/series?limit=2").json()["items"]
    keys=[i["series"] for i in x]
    f=client.get("/api/v2/forecast/"+keys[0],params={"origin":"2024-07-03"}).json()
    assert f["unscored"] and len(f["path"])==7 and all(row["actual"] is None for row in f["path"])
    assert f["path"][0]["q10"]<=f["path"][0]["q50"]<=f["path"][0]["q90"]
    r=client.post("/api/v2/plan",json={"origin":"2024-07-03","items":[{"series":k} for k in keys],"capacity":3,"daily_order_limit":2})
    assert r.status_code==200
    assert np.all(np.array(r.json()["result"]["orders"]).sum(0)<=2+1e-7)
    assert client.get("/api/v2/forecast/0:0?origin=2023-01-01").status_code==404
    assert client.post("/api/v2/plan",json={"origin":"2024-07-03","items":[{"series":keys[0]}]*2}).status_code==422
    assert client.post("/api/v2/plan",json={"origin":"2024-07-03","items":[{"series":keys[0],"fresh_stock":5}],"capacity":1}).status_code==422

def test_api_masks_censored_actual():
    b=bundle();f=b["forecasts"]
    bad=f[(f.horizon==1)&(~f.clean)].iloc[0]
    response=client.get("/api/v2/forecast/"+bad.series,params={"origin":bad.origin}).json()
    assert response["path"][0]["actual"] is None

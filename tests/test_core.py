import numpy as np
import pandas as pd
import pytest
from freshflow.recovery import DemandRecovery
from freshflow.forecast import make_features, ordered_quantiles, conformal_margin, point_metrics
from freshflow.inventory import plan, target_level, replay

def test_recovery_only_changes_censored_hours_and_never_reduces_sales():
    m=pd.DataFrame({"series":["a","a"]})
    sales=np.array([[1.,2.,3.,4.],[2.,3.,4.,5.]])
    recovery=DemandRecovery().fit(m,sales,np.zeros_like(sales,dtype=bool))
    sample=np.array([[1.,2.,0.,4.],[2.,3.,4.,5.]])
    unavailable=np.array([[False,False,True,False],[False,False,False,False]])
    y=recovery.transform(m,sample,unavailable)
    assert y[0]>sample[0].sum()
    assert y[1]==sample[1].sum()

def test_recovery_full_stockout_uses_finite_prior():
    m=pd.DataFrame({"series":["a"]})
    sales=np.array([[1.,2.,3.,4.]])
    model=DemandRecovery().fit(m,sales,np.zeros_like(sales,dtype=bool))
    assert model.transform(m,np.zeros_like(sales),np.ones_like(sales,dtype=bool))[0]==pytest.approx(10)

def test_recovery_rejects_no_clean_calibration():
    with pytest.raises(ValueError):
        DemandRecovery().fit(pd.DataFrame({"series":["x"]}),np.ones((1,4)),np.ones((1,4),dtype=bool))

def test_recovery_fallback_for_sparse_series():
    m=pd.DataFrame({"series":["a","b"]})
    sales=np.array([[1.,2.,3.,4.],[0.,0.,0.,0.]])
    mask=np.array([[0,0,0,0],[1,1,1,1]],dtype=bool)
    model=DemandRecovery().fit(m,sales,mask)
    assert model.profiles["b"].clean_days==0
    assert model.transform(m,sales,mask)[1]==pytest.approx(10)

def fixture_frame():
    return pd.DataFrame({"series":["x"]*25,"date":pd.date_range("2024-01-01",periods=25),
        "observed":np.arange(25,dtype=float),"recovered":np.arange(25,dtype=float),
        "city_id":1,"first_category_id":2,"profile_median":3,"profile_clean_days":10,
        "stockout_hours":0,"discount":1.0,"avg_temperature":25.,"precpt":0.})

def test_features_are_invariant_to_same_and_future_day_measurements():
    df=fixture_frame()
    before=make_features(df,"recovered")
    changed=df.copy()
    for col in ["observed","recovered","stockout_hours","discount","avg_temperature","precpt"]:
        changed.loc[20:,col]=999
    after=make_features(changed,"recovered")
    pd.testing.assert_series_equal(before.loc[20],after.loc[20])
    assert before.loc[20,"lag1"]==19
    assert before.loc[20,"mean7"]==16
    assert after.loc[21,"lag1"]==999

def test_features_do_not_cross_series_boundary():
    df=fixture_frame()
    df2=df.assign(series="y")
    both=pd.concat([df,df2],ignore_index=True)
    out=make_features(both,"observed")
    assert np.isnan(out.loc[len(df),"lag1"])
    assert out.loc[len(df)+14,"lag14"]==0

def test_quantile_crossing_and_negative_are_corrected():
    class Mock:
        def __init__(self,v): self.v=v
        def predict(self,x): return np.full(len(x),self.v)
    out=ordered_quantiles([Mock(3),Mock(-1),Mock(2)],pd.DataFrame({"x":[1,2]}))
    np.testing.assert_equal(out,[[0,2,3],[0,2,3]])

def test_conformal_uses_finite_sample_rank():
    assert conformal_margin(np.array([0,1,2,3,4]),np.zeros(5),np.zeros(5),alpha=.2)==4

def test_point_metrics_undefined_wape_on_zero_target():
    r=point_metrics([0,0],[1,2])
    assert r["wape"] is None and r["mae"]==1.5

@pytest.mark.parametrize("a,b,expected",[(1,1,5),(3,1,7.5),(1,3,3.125),(9,1,9)])
def test_target_level(a,b,expected):
    # Quantile anchors 2,5,9; at 0.75 target=7.5, at 0.25 target=3.125.
    assert target_level(2,5,9,a,b)==pytest.approx(expected)
    assert target_level(np.array([2.]),np.array([5.]),np.array([9.]),a,b)[0]==pytest.approx(expected)

def test_order_with_capacity_and_on_hand():
    r=plan(2,5,9,3,1,on_hand=2,capacity=6)
    assert r["order"]==4 and r["after_order"]==6 and r["capacity_limited"]

def test_existing_stock_over_capacity_does_not_discard_stock():
    r=plan(2,5,9,3,1,on_hand=10,capacity=6)
    assert r["order"]==0 and r["over_capacity"] and r["after_order"]==10

@pytest.mark.parametrize("q",[(2,1,3),(-1,2,3),(1,2,float("inf"))])
def test_invalid_quantiles(q):
    with pytest.raises(ValueError): plan(*q)

def test_cost_monotonic_and_quantile_clamps():
    assert plan(2,5,9,100,1)["quantile_clamped"]
    assert plan(2,5,9,5,1)["order"]>plan(2,5,9,1,5)["order"]

def test_replay_excludes_censored_and_computes_cost():
    d=pd.DataFrame({"clean":[True,False],"observed":[5,100],
        "seasonal":[3,0],"rolling":[5,0],"raw_ml":[4,0],"q10":[1,0],"q50":[5,0],"q90":[9,0]})
    result=replay(d)
    seasonal=result[0]
    assert seasonal["n"]==1 and seasonal["shortage"]==2 and seasonal["scenario_cost"]==6
    assert result[1]["scenario_cost"]==0

def test_replay_zero_demand_undefined_fill():
    d=pd.DataFrame({"clean":[True],"observed":[0],"seasonal":[0],"rolling":[0],"raw_ml":[0],"q10":[0],"q50":[0],"q90":[0]})
    assert replay(d)[0]["fill_rate"] is None

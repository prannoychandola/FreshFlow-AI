"""V2 protocol: disjoint-series seven-horizon temporal forecasting and calibration."""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib
from threadpoolctl import threadpool_limits
from .data import ensure_data, load_sample, ranked_sample, REVISION, SOURCE, sha256
from .recovery import DemandRecovery, masked_recovery
from .forecast import make_features,fit_quantile,point_metrics,conformal_margin,pinball
from .temporal import prepare, train_temporal,forecast,HORIZON,LOOKBACK,QUANTILES

def blend(q,rolling,weight):
    delta=(1-weight)*(rolling-q[...,1])
    return np.maximum(q+delta[...,None],0)

def choose_weight(q,examples):
    mask=examples.clean & np.isfinite(examples.observed)
    truth=examples.observed[mask]
    candidates=[]
    for w in [0,.25,.5,.75,1]:
        z=blend(q,examples.rolling,w)
        candidates.append({"neural_weight":w,"wape":point_metrics(truth,z[...,1][mask])["wape"]})
    best=min(candidates,key=lambda x:(x["wape"],-x["neural_weight"]))
    return best["neural_weight"],candidates

def calibration_margins(q,examples):
    m=[]
    for h in range(HORIZON):
        mask=examples.clean[:,h] & np.isfinite(examples.observed[:,h])
        scale=examples.scale[mask]
        m.append(conformal_margin(examples.observed[mask,h]/scale,q[mask,h,0]/scale,q[mask,h,2]/scale))
    return np.array(m)

def calibration_interval(q,scale,margins):
    extra=scale[:,None]*margins[None,:]
    return np.maximum(q[...,0]-extra,0),q[...,2]+extra

def psi(reference,current):
    # Bins derived from reference only. Descriptive monitoring, not a statistical test.
    ref=np.asarray(reference,dtype=float);cur=np.asarray(current,dtype=float)
    cuts=np.unique(np.quantile(ref,np.linspace(.1,.9,9)))
    edges=np.r_[-np.inf,cuts,np.inf]
    a=np.histogram(ref,bins=edges)[0].astype(float)+.5
    b=np.histogram(cur,bins=edges)[0].astype(float)+.5
    a/=a.sum();b/=b.sum()
    return float(np.sum((b-a)*np.log(b/a)))

def cluster_bootstrap(y,baseline,candidate,keys,seed=42,reps=500):
    a=pd.DataFrame({"key":keys,"y":np.abs(y),"base":np.abs(y-baseline),"candidate":np.abs(y-candidate)}).groupby("key").sum().to_numpy()
    rng=np.random.default_rng(seed)
    diffs=[]
    for _ in range(reps):
        sums=a[rng.integers(0,len(a),len(a))].sum(0)
        if sums[0]>0:diffs.append((sums[2]-sums[1])/sums[0])
    return {"reps":len(diffs),"cluster":"store-product series","difference_wape":float((a[:,2].sum()-a[:,1].sum())/a[:,0].sum()),
            "lower95":float(np.quantile(diffs,.025)),"upper95":float(np.quantile(diffs,.975))}

def save_table(df,path):
    df.to_csv(path,index=False,compression={"method":"gzip","mtime":0},float_format="%.9g")

def run(raw:Path,output:Path,dev_n=3600,eval_n=1200,epochs=8,seed=42,download=False):
    start=time.monotonic()
    if dev_n<1200 or seed!=42: raise ValueError("Release protocol requires seed 42 and >=1,200 development series to exclude viewed V1 cohort")
    output.mkdir(parents=True,exist_ok=True)
    checksums=ensure_data(raw,download)
    ranked=ranked_sample(raw,dev_n+eval_n,seed)
    dev_keys=set(ranked[:dev_n]); eval_keys=set(ranked[dev_n:])
    assert dev_keys.isdisjoint(eval_keys) and set(ranked[:1200]).isdisjoint(eval_keys)
    df,sales,unavailable=load_sample(raw,dev_n+eval_n,seed)
    isdev=(df.store_id*1_000_000+df.product_id).isin(dev_keys).to_numpy()
    calibration=(df.date<="2024-04-24").to_numpy()
    c=calibration & isdev
    dev_recovery=DemandRecovery().fit(df.loc[c].reset_index(drop=True),sales[c],unavailable[c])
    c=calibration & ~isdev
    eval_recovery=DemandRecovery().fit(df.loc[c].reset_index(drop=True),sales[c],unavailable[c],prior=dev_recovery.prior)
    recovery=dev_recovery
    recovery.profiles.update(eval_recovery.profiles)
    df["recovered"]=recovery.transform(df,sales,unavailable)
    df["profile_median"]=df.series.map(lambda k:recovery.profiles[k].median)
    df["profile_clean_days"]=df.series.map(lambda k:recovery.profiles[k].clean_days)
    dev=df.loc[isdev].reset_index(drop=True)
    test_panel=df.loc[~isdev].reset_index(drop=True)
    test_keys=test_panel.series.drop_duplicates().tolist()
    assert len(test_keys)==eval_n and len(set(dev.series)&set(test_keys))==0
    print(f"Protocol: {dev_n} dev series, {eval_n} disjoint test series; {len(df)} rows",flush=True)
    # April 25=28, June 11=75, June 12=76, June 19=83, June 26=90.
    train=prepare(dev,list(range(28,70)),last_target=75)
    selection=prepare(dev,list(range(76,83)),last_target=82)
    calibration_examples=prepare(dev,list(range(83,90)),last_target=89)
    model,trace,best_epoch=train_temporal(train,selection,seed=seed,epochs=epochs)
    del train
    selection_q=forecast(model,selection)
    weight,weight_table=choose_weight(selection_q,selection)
    cal_q=blend(forecast(model,calibration_examples),calibration_examples.rolling,weight)
    margins=calibration_margins(cal_q,calibration_examples)
    print(f"Frozen before evaluation: epoch={best_epoch}, neural blend weight={weight}, margins={margins.tolist()}",flush=True)
    # Matched HGB baselines trained on the same development series/time window.
    xo=make_features(dev,"observed");xr=make_features(dev,"recovered")
    fit_mask=(dev.date>"2024-04-24")&(dev.date<="2024-06-11")
    with threadpool_limits(limits=4):
        raw_model=fit_quantile(xo.loc[fit_mask],dev.loc[fit_mask,"observed"],.5,seed)
        rec_model=fit_quantile(xr.loc[fit_mask],dev.loc[fit_mask,"recovered"],.5,seed)
    # ONLY HERE evaluate disjoint cohort. Everything above is fixed.
    test=prepare(test_panel,list(range(90,97)),last_target=96)
    neural_q=forecast(model,test)
    final=blend(neural_q,test.rolling,weight)
    lower,upper=calibration_interval(final,test.scale,margins)
    txo=make_features(test_panel,"observed")
    txr=make_features(test_panel,"recovered")
    test_mask=test_panel.date>="2024-06-26"
    # Match order: prepare is origin-major, dataframe is series-major.
    meta=test_panel.loc[test_mask,["series","date","city_id","store_id","product_id","observed","recovered","clean","stockout_hours"]].copy()
    with threadpool_limits(limits=4):
        meta["raw_hgb"]=np.maximum(raw_model.predict(txo.loc[test_mask]),0)
        meta["recovered_hgb"]=np.maximum(rec_model.predict(txr.loc[test_mask]),0)
    meta["date"]=meta.date.dt.strftime("%Y-%m-%d")
    m=meta.set_index(["series","date"]).loc[list(zip(test.keys,test.origins))].reset_index()
    mask=test.clean[:,0] & np.isfinite(test.observed[:,0])
    assert np.allclose(m.observed.to_numpy(),test.observed[:,0],atol=1e-5)
    forecasts={}
    y=test.observed[mask,0]
    for name,values in [("Seasonal naive",test.seasonal[:,0]),("Rolling mean",test.rolling[:,0]),("Raw-sales HGB",m.raw_hgb.to_numpy()),
                        ("Recovered-demand HGB",m.recovered_hgb.to_numpy()),("Temporal CNN",neural_q[:,0,1]),("Validation blend",final[:,0,1])]:
        forecasts[name]=point_metrics(y,values[mask])
    horizon_stats=[]
    for h in range(HORIZON):
        known=test.clean[:,h]&np.isfinite(test.observed[:,h])
        target=test.observed[known,h]
        horizon_stats.append({"horizon":h+1,"n":int(known.sum()),"rolling":point_metrics(target,test.rolling[known,h]),
            "seasonal":point_metrics(target,test.seasonal[known,h]),"neural":point_metrics(target,neural_q[known,h,1]),
            "blend":point_metrics(target,final[known,h,1]),
            "coverage":float(((target>=lower[known,h])&(target<=upper[known,h])).mean()),
            "interval_width":float((upper[known,h]-lower[known,h]).mean()),
            "pinball":[pinball(target,final[known,h,i],q) for i,q in enumerate(QUANTILES)]})
    subgroup=[]
    thresholds=np.quantile(selection.scale,[.33,.67])
    group=np.digitize(test.scale,thresholds)
    for name,g in zip(["low","mid","high"],range(3)):
        selected=mask&(group==g)
        if selected.any():
            subgroup.append({"volume":name,"n":int(selected.sum()),"wape":point_metrics(test.observed[selected,0],final[selected,0,1])["wape"],
               "coverage":float(((test.observed[selected,0]>=lower[selected,0])&(test.observed[selected,0]<=upper[selected,0])).mean())})
    monitors=[("past-volume scale",calibration_examples.scale,test.scale),
              ("past stockout fraction",calibration_examples.x[:,:,2].mean(1),test.x[:,:,2].mean(1)),
              ("yesterday temperature (scaled)",calibration_examples.x[:,-1,4],test.x[:,-1,4])]
    monitoring=[]
    for name,ref,cur in monitors:
        score=psi(ref,cur)
        monitoring.append({"feature":name,"psi":score,"status":"review" if score>=.25 else "within heuristic limit",
                           "reference_mean":float(ref.mean()),"test_mean":float(cur.mean())})
    # Independently evaluate artificial recovery on NEW series, not training or V1 cohort.
    fresh_test=(~isdev)&(df.date>="2024-06-26").to_numpy()
    truth,naive,estimated=masked_recovery(df.loc[fresh_test].reset_index(drop=True),sales[fresh_test],unavailable[fresh_test],recovery,seed)
    report={"version":"0.2.0","source":SOURCE,"revision":REVISION,"source_sha256":checksums,
        "runtime":{"python":platform.python_version(),"torch":torch.__version__},"sample":{"development_series":dev_n,"evaluation_series":eval_n,
        "total_rows":len(df),"evaluation_rows":len(test_panel),"test_origins":len(test.keys),"clean_day_ahead":int(mask.sum()),
        "v1_series_overlap_in_evaluation":0,"model_development_evaluation_overlap":0,"seed":seed,"evaluation_cities":int(test_panel.city_id.nunique())},
        "protocol":{"calibration_profiles":"2024-03-28 to 2024-04-24","model_fit":"2024-04-25 to 2024-06-11",
            "selection":"2024-06-12 to 2024-06-18","interval_calibration":"2024-06-19 to 2024-06-25","evaluation":"2024-06-26 to 2024-07-02",
            "lookback":LOOKBACK,"horizon":HORIZON,"epochs":epochs,"width":model.width,"best_epoch":best_epoch,
            "blend_weight":weight,"validation_weight_candidates":weight_table,"normalized_margins":margins.tolist(),
            "train_trace":trace,"development_ids_sha256":hashlib.sha256(",".join(map(str,sorted(dev_keys))).encode()).hexdigest(),
            "evaluation_ids_sha256":hashlib.sha256(",".join(map(str,sorted(eval_keys))).encode()).hexdigest()},
        "day_ahead":forecasts,"horizons":horizon_stats,
        "recovery":{"observed_only":point_metrics(truth,naive),"recovered":point_metrics(truth,estimated),"n":len(truth)},
        "paired_wape_difference_vs_rolling":cluster_bootstrap(y,test.rolling[mask,0],final[mask,0,1],test.keys[mask]),
        "subgroups":subgroup,"monitoring":monitoring,"next_unscored_date":"2024-07-03","elapsed_seconds":round(time.monotonic()-start,2),
        "limitations":["Disjoint store-product series, not disjoint stores or products. New series use their own earlier calibration histories.",
            "Natural stockout demand is unobserved. Clean targets are selected and may not represent all demand.",
            "Past-only daily rolling origins; validation fixes models and blend before new official trial.",
            "All quantities normalized by upstream source. Multi-day policy scenarios are hypothetical and not physical inventory data.",
            "Conformal intervals and clustered bootstrap are descriptive; time and product/store dependence limit inference."]}
    # Save enough data for real next-day inference, multihorizon scenario planner and replay.
    chunks=[]
    for h in range(HORIZON):
        x=m[["series","date","city_id","store_id","product_id"]].copy()
        x=x.rename(columns={"date":"origin"})
        x["horizon"]=h+1
        x["target_date"]=(pd.to_datetime(x.origin)+pd.to_timedelta(h,unit="D")).dt.strftime("%Y-%m-%d")
        x["actual"]=test.observed[:,h]
        x["clean"]=test.clean[:,h]
        x["q10"]=final[:,h,0]; x["q50"]=final[:,h,1]; x["q90"]=final[:,h,2]
        x["lower80"]=lower[:,h];x["upper80"]=upper[:,h]
        x["rolling"]=test.rolling[:,h];x["seasonal"]=test.seasonal[:,h]
        x["neural_q50"]=neural_q[:,h,1]
        chunks.append(x)
    save_table(pd.concat(chunks,ignore_index=True),output/"forecasts.csv.gz")
    save_table(test_panel[["series","date","city_id","store_id","product_id","observed","recovered","stockout_hours","clean"]],output/"history.csv.gz")
    future=prepare(test_panel,[97],last_target=96)
    np.savez_compressed(output/"next_inputs.npz",x=future.x,calendar=future.calendar,scale=future.scale,rolling=future.rolling,
                        keys=np.asarray(future.keys,dtype="U24"),origins=np.asarray(future.origins,dtype="U10"))
    torch.save(model.state_dict(),output/"temporal_weights.pt")
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"day_ahead":forecasts,"recovery":report["recovery"],"paired":report["paired_wape_difference_vs_rolling"],
        "coverage":horizon_stats[0]["coverage"],"elapsed":report["elapsed_seconds"]},indent=2),flush=True)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=Path("data/raw"))
    p.add_argument("--output",type=Path,default=Path("artifacts/v2"))
    p.add_argument("--dev-series",type=int,default=3600)
    p.add_argument("--eval-series",type=int,default=1200)
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--download",action="store_true")
    a=p.parse_args();run(a.raw,a.output,a.dev_series,a.eval_series,a.epochs,42,a.download)
if __name__=="__main__":main()

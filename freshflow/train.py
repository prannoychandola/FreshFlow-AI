"""Reproducible benchmark and dashboard artifacts."""
from __future__ import annotations
import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import joblib
from threadpoolctl import threadpool_limits
from .data import ensure_data, load_sample, REVISION, SOURCE
from .recovery import DemandRecovery, masked_recovery
from .forecast import FEATURES, make_features, fit_quantile, ordered_quantiles, conformal_margin, point_metrics, pinball
from .inventory import replay

CAL_END = "2024-04-24"
TRAIN_END = "2024-06-11"
VAL_END = "2024-06-25"
TEST_START = "2024-06-26"

def run(raw, output, n_series, seed, download=False):
    start = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    checksums = ensure_data(raw, download)
    df, sales, unavailable = load_sample(raw, n_series, seed)
    print(f"Loaded {len(df):,} rows across {df.series.nunique()} store-product series", flush=True)
    dates = df.date
    calib = dates <= CAL_END
    train = (dates > CAL_END) & (dates <= TRAIN_END)
    val = (dates > TRAIN_END) & (dates <= VAL_END)
    test = dates >= TEST_START
    assert set(df.loc[test,"split"]) == {"eval"} and set(df.loc[~test,"split"]) == {"train"}
    recovery = DemandRecovery().fit(df.loc[calib].reset_index(drop=True), sales[calib], unavailable[calib])
    df["recovered"] = recovery.transform(df, sales, unavailable)
    df["profile_median"] = df.series.map(lambda k: recovery.profiles[k].median)
    df["profile_clean_days"] = df.series.map(lambda k: recovery.profiles[k].clean_days)
    # All calibration-derived features become valid only after fixed calibration end.
    xr = make_features(df,"recovered")
    xo = make_features(df,"observed")
    assert not xr.loc[train,["lag1","lag7","mean14"]].isna().any().any()
    with threadpool_limits(limits=4):
        print("Training raw-sales baseline and stockout-aware quantile models...", flush=True)
        raw_model = fit_quantile(xo.loc[train], df.loc[train,"observed"], .5, seed)
        models = [fit_quantile(xr.loc[train],df.loc[train,"recovered"], q,seed) for q in [.1,.5,.9]]
        validation = val & df.clean
        vq = ordered_quantiles(models,xr.loc[validation])
        margin = conformal_margin(df.loc[validation,"observed"].to_numpy(),vq[:,0],vq[:,2])
        quantiles = ordered_quantiles(models, xr.loc[test])
        raw_pred = np.maximum(raw_model.predict(xo.loc[test]),0)
    cols = ["series","date","city_id","store_id","product_id","first_category_id",
            "observed","recovered","stockout_hours","clean"]
    pred = df.loc[test,cols].copy()
    pred[["q10","q50","q90"]] = quantiles
    pred["lower80"] = np.maximum(quantiles[:,0]-margin,0)
    pred["upper80"] = quantiles[:,2]+margin
    pred["raw_ml"] = raw_pred
    pred["seasonal"] = xo.loc[test,"lag7"].to_numpy()
    pred["rolling"] = xo.loc[test,"mean7"].to_numpy()
    observable = pred.loc[pred.clean]
    y = observable.observed.to_numpy()
    forecasts = {name: point_metrics(y, observable[col]) for name,col in
                 [("Seasonal naive","seasonal"),("Rolling mean","rolling"),("Raw-sales ML","raw_ml"),
                  ("Recovered-demand ML","q50")]}
    true, naive, restored = masked_recovery(df.loc[test].reset_index(drop=True), sales[test], unavailable[test], recovery, seed)
    report = {
        "version":"0.1.0","source": SOURCE,"revision": REVISION,"source_sha256": checksums,
        "runtime":{"python":platform.python_version(),"sklearn":sklearn.__version__},
        "sample":{"series":n_series,"rows":len(df),"stores":int(df.store_id.nunique()),
                  "cities":int(df.city_id.nunique()),"products":int(df.product_id.nunique()),"seed":seed,
                  "stockout_row_rate":float((~df.clean).mean()),"selection":"SHA256-ranked store-product keys from training data only"},
        "windows":{"profile":{"start":str(df.date.min().date()),"end":CAL_END,"rows":int(calib.sum())},
                   "training":{"start":"2024-04-25","end":TRAIN_END,"rows":int(train.sum())},
                   "validation":{"start":"2024-06-12","end":VAL_END,"rows":int(val.sum()),"clean_rows":int(validation.sum())},
                   "test":{"start":TEST_START,"end":str(df.date.max().date()),"rows":int(test.sum()),"clean_rows":len(y)}},
        "forecast":forecasts,
        "interval":{"nominal_coverage":.8,"observed_coverage":float(((y>=observable.lower80)&(y<=observable.upper80)).mean()),
                    "uncalibrated_coverage":float(((y>=observable.q10)&(y<=observable.q90)).mean()),
                    "mean_width":float((observable.upper80-observable.lower80).mean()),
                    "validation_margin":margin,"pinball_q10":pinball(y,observable.q10,.1),
                    "pinball_q50":pinball(y,observable.q50,.5),"pinball_q90":pinball(y,observable.q90,.9)},
        "masked_recovery":{"observed_only":point_metrics(true,naive),"profile_recovery":point_metrics(true,restored),
                           "artificial_mask":"3–8 contiguous hours masked on clean eval days; not natural lost demand"},
        "simulation":{"assumptions":{"shortage_cost":3,"waste_cost":1,"daily_reset":True,"unit":"normalized sales quantity"},
                      "policies":replay(pred)},
        "method_notes":["06:00–21:59 business window; stock status 1 denotes stockout.",
                        "True latent demand is unknown on natural stockouts. Clean test days are an observable subset, not a randomized sample.",
                        "Profiles fitted only through April 24; models fitted April 25–June 11; conformal margin uses June 12–25; final test is official eval.",
                        "Daily rolling-origin predictions use only prior measured covariates. Quantiles sorted to prevent crossing.",
                        "Simulation uses normalized quantities and assumed cost weights, one-day perishable stock and independent day reset; no measured commercial savings.",
                        "Conformal calibration is empirical; temporally correlated retail observations do not guarantee exchangeability."],
        "elapsed_seconds":round(time.monotonic()-start,2)
    }
    history=df[cols].copy()
    # Generate the first unscored day after the dataset, using only observed history.
    future = df.groupby("series",sort=False).tail(1).copy()
    future["date"] = future.date + pd.Timedelta(days=1)
    for col in ["observed","recovered","stockout_hours","discount","avg_temperature","precpt"]:
        future[col] = np.nan
    augmented = pd.concat([df,future],ignore_index=True).sort_values(["series","date"]).reset_index(drop=True)
    xnext=make_features(augmented,"recovered")
    future_mask = augmented.date > df.date.max()
    next_rows=pd.concat([augmented.loc[future_mask,["series","date"]], xnext.loc[future_mask]],axis=1)
    next_rows.to_csv(output/"next_features.csv.gz",index=False,compression={"method":"gzip","mtime":0},float_format="%.12g")
    report["next_unscored_date"]=str(future.date.min().date())
    # Preserve a compact derived dataset for real historical replay without distributing raw parquet.
    history.to_csv(output/"history.csv.gz",index=False,compression={"method":"gzip","mtime":0},float_format="%.8g")
    pred.to_csv(output/"predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0},float_format="%.8g")
    joblib.dump({"models":models,"raw_model":raw_model,"recovery":recovery,"features":FEATURES,
                 "margin":margin,"version":sklearn.__version__},output/"models.joblib",compress=3)
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"forecast":forecasts,"mask":report["masked_recovery"],"interval":report["interval"],
                      "simulation":report["simulation"],"elapsed_seconds":report["elapsed_seconds"]},indent=2),flush=True)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=Path("data/raw"))
    p.add_argument("--output",type=Path,default=Path("artifacts"))
    p.add_argument("--series",type=int,default=1200)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--download",action="store_true")
    a=p.parse_args()
    run(a.raw,a.output,a.series,a.seed,a.download)

if __name__=="__main__":
    main()

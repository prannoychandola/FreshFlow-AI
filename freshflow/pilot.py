"""Local pilot data contract and shadow forecast evaluation.

No private data is submitted anywhere. This does not place orders.
The pretrained model is experimental on retailer-specific physical quantities.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .recovery import DemandRecovery
from .temporal import prepare,forecast,load_model
from .advanced_train import blend,calibration_margins,calibration_interval
from .forecast import point_metrics
from .registry import verify
from .data import sha256

REQUIRED={"series","date","hour","sales_qty","stockout","unit"}
OPTIONAL={"discount":1.0,"temperature_c":20.0,"rain_mm":0.0}

def validate(path:Path):
    df=pd.read_csv(path,dtype={"series":str,"date":str,"unit":str})
    if missing:=REQUIRED-set(df.columns):
        raise ValueError("Missing required columns: "+", ".join(sorted(missing)))
    if unknown:=set(df.columns)-REQUIRED-set(OPTIONAL):
        raise ValueError("Unexpected columns; provide no personal identifiers: "+", ".join(sorted(unknown)))
    if df.empty or len(df)>2_000_000:raise ValueError("CSV requires 1–2,000,000 hourly rows")
    if not df.series.str.fullmatch(r"[A-Za-z0-9_-]{1,40}",na=False).all():raise ValueError("series must be a pseudonymous alphanumeric identifier")
    if not df.unit.str.fullmatch(r"[A-Za-z0-9_-]{1,24}",na=False).all():raise ValueError("unit must be a consistent short label per series")
    if not df.date.str.fullmatch(r"\d{4}-\d{2}-\d{2}",na=False).all():raise ValueError("Dates must be ISO YYYY-MM-DD")
    df.date=pd.to_datetime(df.date,format="%Y-%m-%d",errors="raise")
    missing_context=[]
    for k,default in OPTIONAL.items():
        if k not in df:
            df[k]=default;missing_context.append(k)
    for col in ["hour","sales_qty","stockout",*OPTIONAL]:
        df[col]=pd.to_numeric(df[col],errors="raise")
        if not np.isfinite(df[col]).all():raise ValueError(f"Non-finite {col}")
    if not df.hour.isin(range(6,22)).all() or not df.stockout.isin([0,1]).all():
        raise ValueError("Every business-hour row requires hour=6..21 and stockout=0 or 1")
    if (df.sales_qty<0).any() or (df.sales_qty>1e9).any() or (df.discount<0).any() or (df.discount>2).any() or (df.rain_mm<0).any():
        raise ValueError("Quantity, discount or rainfall outside valid range")
    if df.duplicated(["series","date","hour"]).any():raise ValueError("Duplicate series/date/hour")
    if not df.groupby(["series","date"]).size().eq(16).all():raise ValueError("Each day must have all sixteen business-hour rows; do not fill unknown hours with zeros")
    if not df.groupby("series").unit.nunique().eq(1).all():raise ValueError("Unit changed within a series")
    for c in OPTIONAL:
        if not df.groupby(["series","date"])[c].nunique().eq(1).all():raise ValueError(f"{c} must be one consistent daily measurement")
    df=df.sort_values(["series","date","hour"]).reset_index(drop=True)
    panel=(df.groupby(["series","date"],as_index=False).agg(unit=("unit","first"),observed=("sales_qty","sum"),
                    stockout_hours=("stockout","sum"),discount=("discount","first"),avg_temperature=("temperature_c","first"),precpt=("rain_mm","first")))
    panel["clean"]=panel.stockout_hours.eq(0)
    grids=panel.groupby("series").date.agg(["min","max","size"])
    if not (grids["size"]>=56).all() or grids["size"].nunique()!=1 or grids["min"].nunique()!=1 or grids["max"].nunique()!=1:
        raise ValueError("Supply at least 56 aligned consecutive days per series (28 profile, 14 local calibration, >=14 shadow test)")
    if not panel.groupby("series").date.diff().dropna().eq(pd.Timedelta(days=1)).all():raise ValueError("Dates contain gaps")
    sales=df.sales_qty.to_numpy(float).reshape(-1,16)
    unavailable=df.stockout.to_numpy(bool).reshape(-1,16)
    return panel,sales,unavailable,missing_context

def shadow(path:Path,artifacts:Path,output:Path):
    panel,sales,unavailable,missing_context=validate(path)
    manifest=verify(artifacts);release=json.loads((artifacts/"report.json").read_text())
    model=load_model(artifacts/"temporal_weights.pt",release["protocol"]["width"])
    torch.set_num_threads(4)
    output.mkdir(parents=True,exist_ok=True)
    panel["age"]=panel.groupby("series").cumcount()
    panel["recovered"]=panel.observed
    # Do not pool physical quantities or scales across products with different units.
    for key,idx in panel.groupby("series",sort=False).indices.items():
        train=idx[panel.age.iloc[idx].to_numpy()<28]
        try:
            r=DemandRecovery().fit(panel.iloc[train].reset_index(drop=True),sales[train],unavailable[train])
        except ValueError as e:
            raise ValueError(f"{key}: at least one fully stocked day is required in first 28 days") from e
        panel.loc[idx,"recovered"]=r.transform(panel.iloc[idx].reset_index(drop=True),sales[idx],unavailable[idx])
    n=int(panel.age.max()+1);reports=[];pred_rows=[]
    for key,g in panel.groupby("series",sort=False):
        g=g.reset_index(drop=True)
        cal=prepare(g,list(range(28,42)),last_target=41)
        test=prepare(g,list(range(42,n)),last_target=n-1)
        qcal=blend(forecast(model,cal),cal.rolling,release["protocol"]["blend_weight"])
        qtest=blend(forecast(model,test),test.rolling,release["protocol"]["blend_weight"])
        counts=cal.clean.sum(0)
        margin=np.zeros(7)
        # If insufficient clean calibration, leave upstream standardized margin
        # and explicitly mark it unvalidated; no operational recommendations.
        upstream=np.array(release["protocol"]["normalized_margins"])
        for h in range(7):
            sel=cal.clean[:,h]
            if sel.sum()>=5:
                from .forecast import conformal_margin
                margin[h]=conformal_margin(cal.observed[sel,h]/cal.scale[sel],qcal[sel,h,0]/cal.scale[sel],qcal[sel,h,2]/cal.scale[sel])
            else:margin[h]=upstream[h]
        lo,hi=calibration_interval(qtest,test.scale,margin)
        clean=test.clean[:,0];truth=test.observed[clean,0]
        model_metrics=point_metrics(truth,qtest[clean,0,1]) if clean.any() else None
        rolling_metrics=point_metrics(truth,test.rolling[clean,0]) if clean.any() else None
        coverage=float(((truth>=lo[clean,0])&(truth<=hi[clean,0])).mean()) if clean.any() else None
        enough=bool(counts[0]>=10 and clean.sum()>=10 and truth.sum()>0)
        reports.append({"series":str(key),"unit":g.unit.iloc[0],"clean_shadow_days":int(clean.sum()),"local_calibration_counts":counts.tolist(),
                        "local_margin_supported":[bool(x>=5) for x in counts],"model":model_metrics,"rolling":rolling_metrics,"interval_coverage":coverage,
                        "data_sufficiency_for_review":enough,"decision":"shadow only; no automatic replenishment"})
        for i,origin in enumerate(test.origins):
            for h in range(7):
                pred_rows.append({"series":str(key),"unit":g.unit.iloc[0],"origin":str(origin),"target_date":str((pd.Timestamp(str(origin))+pd.Timedelta(days=h)).date()),
                                  "horizon":h+1,"q10":float(qtest[i,h,0]),"q50":float(qtest[i,h,1]),"q90":float(qtest[i,h,2]),
                                  "lower80":float(lo[i,h]),"upper80":float(hi[i,h]),"actual_clean":float(test.observed[i,h]) if test.clean[i,h] else None,
                                  "rolling":float(test.rolling[i,h])})
    result={"mode":"LOCAL_SHADOW_ONLY","input_sha256":sha256(path),"model_sha256":manifest["files"]["temporal_weights.pt"]["sha256"],
            "series":reports,"defaulted_context":missing_context,
            "notes":["Model trained on normalized FreshRetailNet data; transfer to actual physical units is unverified.",
                     "No orders are generated. Review local forecast vs baseline and collect physical inventory monitoring.",
                     "Local margins fitted on days 29–42 where enough clean observations exist; shadow begins day 43. Small sample coverage is descriptive.",
                     "Do not aggregate products with different physical units. All processing and output remain local."]}
    (output/"pilot_report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    pd.DataFrame(pred_rows).to_csv(output/"pilot_forecasts.csv",index=False)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    p.add_argument("--artifacts",type=Path,default=Path("artifacts/v2"))
    p.add_argument("--output",type=Path,default=Path("pilot-output"))
    p.add_argument("--validate-only",action="store_true")
    a=p.parse_args()
    if a.validate_only:
        df,_,_,missing=validate(a.csv)
        print(json.dumps({"status":"valid","series":df.series.nunique(),"days":len(df),"defaulted_context":missing}))
    else:print(json.dumps(shadow(a.csv,a.artifacts,a.output),indent=2))
if __name__=="__main__":main()

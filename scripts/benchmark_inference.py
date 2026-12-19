"""Local, warmed CPU model + LP performance (not a production SLA)."""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path
import numpy as np
import torch
from freshflow.advanced_api import bundle,get_forecast
from freshflow.multiday import optimize

def summarize(times):
    return {"n":len(times),"median_ms":round(statistics.median(times),3),"p95_ms":round(float(np.quantile(times,.95)),3),"max_ms":round(max(times),3)}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path("docs/performance.json"))
    a=p.parse_args();torch.set_num_threads(2)
    start=time.perf_counter();b=bundle();load_ms=(time.perf_counter()-start)*1000
    future=b["future"];key=str(future["keys"][0]);origin=b["report"]["next_unscored_date"]
    path=get_forecast(key,origin)
    q=np.array([[x[k] for k in ["q10","q50","q90"]] for x in path])
    optimize(q[None,:,:],capacity=10)
    infer=[];opt=[]
    for _ in range(60):
        t=time.perf_counter();get_forecast(key,origin);infer.append((time.perf_counter()-t)*1000)
    for _ in range(30):
        t=time.perf_counter();optimize(np.stack([q,q,q]),capacity=25,daily_order_limit=10);opt.append((time.perf_counter()-t)*1000)
    result={"environment":{"python":platform.python_version(),"torch":torch.__version__,"device":"CPU","torch_threads":2},
            "bundle_first_load_ms":round(load_ms,3),"single_series_7_day_inference":summarize(infer),"3_series_7_day_lp":summarize(opt),
            "note":"Warmed in-process timing on the development execution environment, excludes HTTP/network and concurrent load. Not a service-level guarantee."}
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()

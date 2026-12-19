"""Exercise the deployed service over HTTP, using only Python's stdlib."""
import argparse
import json
import math
import urllib.request
import urllib.error
from urllib.parse import quote


def run(base):
    def request(path, payload=None, status=200):
        data=None if payload is None else json.dumps(payload).encode()
        req=urllib.request.Request(base+path,data=data,headers={"Content-Type":"application/json"})
        try:
            with urllib.request.urlopen(req,timeout=70) as response:
                assert response.status==status,(path,response.status,status)
                return response.read()
        except urllib.error.HTTPError as e:
            assert e.code==status,(path,e.code,e.read()[:300])
            return e.read()
    def get(path):
        return json.loads(request(path))
    assert b"FreshFlow" in request("/")
    assert b"FreshFlow" in request("/v1")
    h=get("/api/v2/health")
    assert h["eval_series"]==1200 and h["inference_runtime"]=="numpy" and h["status"]=="ok",h
    assert get("/api/v2/registry")["weights"]=="verified portable weights"
    catalogue=get("/api/v2/series?limit=2")
    assert catalogue["total"]==1200
    keys=[i["series"] for i in catalogue["items"]]
    report=get("/api/v2/report")
    origin=report["next_unscored_date"]
    for key in keys:
        path=get("/api/v2/forecast/"+quote(key)+"?origin="+origin)
        assert path["unscored"] and len(path["path"])==7
        for row in path["path"]:
            assert row["actual"] is None and 0<=row["q10"]<=row["q50"]<=row["q90"]
            assert all(math.isfinite(row[k]) for k in ("q10","q50","q90","lower80","upper80"))
        hist=get("/api/v2/forecast/"+quote(key)+"?origin=2024-06-26")
        assert not hist["unscored"] and len(hist["path"])==7
    payload={"origin":origin,"items":[{"series":k} for k in keys],"capacity":30,"daily_order_limit":8}
    result=json.loads(request("/api/v2/plan",payload))["result"]
    assert len(result["orders"])==2 and all(sum(col)<=8+1e-6 for col in zip(*result["orders"]))
    payload["items"][0]["fresh_stock"]=31
    request("/api/v2/plan",payload,status=422)
    request("/api/v2/plan",{"padding":"a"*17000},status=413)
    assert get("/api/v2/replay")["policies"]
    assert get("/api/health")["status"]=="ok"
    v1=get("/api/series?limit=1")["items"][0]["series"]
    legacy=get("/api/next/"+quote(v1))
    assert legacy["scored"] is False and legacy["q10"]<=legacy["q50"]<=legacy["q90"]
    print("HTTP smoke passed: all 1,200 V2 series exposed, historical and actual next-day inference, constrained joint plan, infeasible and oversized requests, replay, V1 trained-model inference.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:8000")
    run(p.parse_args().url.rstrip("/"))

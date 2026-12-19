"""Seven-day, age-aware stochastic inventory planning and FEFO replay.

A shared order schedule is optimized across three assumed demand scenarios;
sales and end-of-day stock are scenario-specific recourse variables.
The LP does not enforce FEFO allocation; the independent replay does.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

SCENARIO_WEIGHTS=np.array([.2,.6,.2])
class InfeasiblePlan(ValueError): pass

@dataclass(frozen=True)
class Costs:
    shortage: float=3.
    expiry: float=1.
    holding: float=.05
    ordering: float=.02
    def __post_init__(self):
        if not all(math.isfinite(x) and x>=0 for x in [self.shortage,self.expiry,self.holding,self.ordering]) or self.shortage<=0 or self.expiry<=0:
            raise ValueError("Shortage and expiry costs must be positive; all costs finite and nonnegative")

def _nonneg(name,a,shape):
    a=np.asarray(a,dtype=float)
    if a.shape!=shape or not np.isfinite(a).all() or (a<0).any():
        raise ValueError(f"{name} must be finite, nonnegative, shape {shape}")
    return a

def optimize(paths, shelf_life=3, lead=1, capacity=None, daily_order_limit=None,
             initial=None,pipeline=None,costs=Costs(),weights=SCENARIO_WEIGHTS,time_limit=None):
    """paths shape (products, horizon, 3) from q10/q50/q90 demand proxies.

    Inventory buckets are remaining life 1..shelf_life. Pipeline is scheduled
    arrival quantity by day, common to all scenarios (already ordered).
    New orders placed before day t sales arrive at start of t+lead.
    The objective penalizes final surviving stock as hypothetical residual cost.
    """
    a=np.asarray(paths,dtype=float)
    if a.ndim!=3 or a.shape[2]!=3 or not (1<=a.shape[0]<=8 and 1<=a.shape[1]<=14):
        raise ValueError("Forecasts must have 1–8 products, 1–14 days, 3 quantiles")
    p,h,s=a.shape
    _nonneg("paths",a,(p,h,s))
    if (np.diff(a,axis=2)<-1e-9).any(): raise ValueError("Quantiles must be ordered")
    if not isinstance(shelf_life,int) or not 1<=shelf_life<=14 or not isinstance(lead,int) or not 0<=lead<=7:
        raise ValueError("Invalid shelf life or lead")
    life=shelf_life
    for name,val in [("capacity",capacity),("daily_order_limit",daily_order_limit)]:
        if val is not None and (not math.isfinite(val) or val<0):raise ValueError(f"Invalid {name}")
    opening=np.zeros((p,life)) if initial is None else _nonneg("initial",initial,(p,life))
    pending=np.zeros((p,h)) if pipeline is None else _nonneg("pipeline",pipeline,(p,h))
    weights=_nonneg("weights",weights,(s,))
    if not np.isclose(weights.sum(),1):raise ValueError("Scenario weights must sum to one")
    # Order quantities are first-stage decisions; sales, end stock and shortage are recourse.
    counter=0
    def allocate(shape):
        nonlocal counter
        arr=np.arange(counter,counter+int(np.prod(shape))).reshape(shape)
        counter+=arr.size
        return arr
    order=allocate((p,h))
    sold=allocate((p,s,h,life))
    remain=allocate((p,s,h,life))
    unmet=allocate((p,s,h))
    c=np.zeros(counter)
    bounds=[(0,None)]*counter
    c[order]=costs.ordering
    for t in range(h):
        if t+lead>=h:
            for i in range(p):bounds[int(order[i,t])]=(0,0)
    for k,w in enumerate(weights):
        c[unmet[:,k]]=w*costs.shortage
        c[remain[:,k,:,0]]=w*costs.expiry
        c[remain[:,k,:,1:]]=w*costs.holding
        c[remain[:,k,-1,1:]]+=w*costs.expiry # terminal leftover penalty
    eq_i=[];eq_j=[];eq_v=[];beq=[]
    ub_i=[];ub_j=[];ub_v=[];bub=[]
    def equality(terms,rhs):
        row=len(beq)
        for idx,value in terms:
            eq_i.append(row);eq_j.append(int(idx));eq_v.append(value)
        beq.append(float(rhs))
    def inequality(terms,rhs):
        row=len(bub)
        for idx,value in terms:
            ub_i.append(row);ub_j.append(int(idx));ub_v.append(value)
        bub.append(float(rhs))
    for i in range(p):
        for k in range(s):
            for t in range(h):
                for age in range(life):
                    flow=[(sold[i,k,t,age],1),(remain[i,k,t,age],1)]
                    rhs=opening[i,age] if t==0 else 0
                    if t>0 and age<life-1:flow.append((remain[i,k,t-1,age+1],-1))
                    if age==life-1:
                        rhs+=pending[i,t]
                        if t>=lead:flow.append((order[i,t-lead],-1))
                    equality(flow,rhs)
                equality([(idx,1) for idx in sold[i,k,t]]+[(unmet[i,k,t],1)],a[i,t,k])
    if capacity is not None:
        for k in range(s):
            for t in range(h):
                inequality([(idx,1) for idx in sold[:,k,t,:].ravel()]+[(idx,1) for idx in remain[:,k,t,:].ravel()],capacity)
    if daily_order_limit is not None:
        for t in range(h):inequality([(idx,1) for idx in order[:,t]],daily_order_limit)
    Aeq=coo_matrix((eq_v,(eq_i,eq_j)),shape=(len(beq),counter)).tocsr()
    Aub=coo_matrix((ub_v,(ub_i,ub_j)),shape=(len(bub),counter)).tocsr() if bub else None
    result=linprog(c,A_ub=Aub,b_ub=np.array(bub) if bub else None,A_eq=Aeq,b_eq=np.array(beq),bounds=bounds,method="highs",options={"time_limit":time_limit} if time_limit is not None else None)
    if result.status==1:
        raise TimeoutError("Planner reached its computation limit; try fewer products or a shorter shelf life.")
    if not result.success:
        raise InfeasiblePlan(f"No feasible plan ({result.message}). Check opening stock, committed arrivals and capacity.")
    v=result.x
    schedule=np.maximum(v[order],0)
    sc=[]
    for k,w in enumerate(weights):
        expiry=float(v[remain[:,k,:,0]].sum()); holding=float(v[remain[:,k,:,1:]].sum())
        terminal=float(v[remain[:,k,-1,1:]].sum()); shortage=float(v[unmet[:,k]].sum())
        sc.append({"scenario":["low","median","high"][k],"weight":float(w),"shortage":shortage,"expiry":expiry,
                   "surviving_inventory_days":holding,"terminal_stock":terminal,"total_demand":float(a[:,:,k].sum()),
                   "scenario_cost":float(shortage*costs.shortage+(expiry+terminal)*costs.expiry+holding*costs.holding+schedule.sum()*costs.ordering)})
    return {"orders":schedule.tolist(),"expected_cost":float(result.fun),"scenario_results":sc,
            "lead_time":lead,"shelf_life":life,"capacity":capacity,"daily_order_limit":daily_order_limit,
            "status":"optimal","scenario_assumption":"Three comoving low/median/high demand paths with heuristic weights 0.2 / 0.6 / 0.2, not a calibrated joint probability distribution.",
            "optimizer_note":"Scenario recourse LP may choose non-FEFO allocation; independent replay always uses FEFO. Surviving terminal stock is penalized, not counted as actual expiry."}

def fefo_step(inventory,arrival,demand):
    """Sell oldest lots first, expire remaining life-1, then age surviving stock."""
    stocks=np.asarray(inventory,dtype=float).copy()
    if stocks.ndim!=1 or not len(stocks) or not np.isfinite(stocks).all() or (stocks<0).any() or not math.isfinite(arrival) or not math.isfinite(demand) or arrival<0 or demand<0:
        raise ValueError("Invalid FEFO state")
    stocks[-1]+=arrival
    available=float(stocks.sum());remaining=demand
    for age in range(len(stocks)):
        sold=min(stocks[age],remaining)
        stocks[age]-=sold
        remaining-=sold
    expiry=float(stocks[0])
    aged=np.zeros_like(stocks)
    aged[:-1]=stocks[1:]
    return aged,{"available":available,"fulfilled":demand-remaining,"shortage":remaining,"expiry":expiry,"holding":float(aged.sum())}

def _heuristic_order(target,current,pending,forecast_today,capacity,lead,day_left):
    if lead>=day_left:return 0.
    # Rolling policy uses forecasted, not actual, future sales/aging to estimate
    # stock at delivery time. Separately respect a conservative capacity bound.
    stock=current.copy()
    conservative=current.copy()
    for t in range(lead):
        stock,_=fefo_step(stock,pending[t],float(forecast_today[t]))
        conservative,_=fefo_step(conservative,pending[t],0.)
    at_delivery=float(stock.sum()+pending[lead])
    desired=max(0.,target-at_delivery)
    room=float("inf") if capacity is None else max(0.,capacity-conservative.sum()-pending[lead])
    return min(desired,room)

def simulate_single(actual,forecasts,baseline_rolling,baseline_seasonal,policy,capacity,life=3,lead=1,costs=Costs()):
    """Single-series independent clean trajectory, rolling decisions with FEFO execution."""
    actual=np.asarray(actual,dtype=float)
    n=len(actual)
    q=np.asarray(forecasts,dtype=float)
    rolling=np.asarray(baseline_rolling,dtype=float);seasonal=np.asarray(baseline_seasonal,dtype=float)
    if n==0 or not np.isfinite(actual).all() or (actual<0).any() or q.shape[0]!=n or q.shape[1]<n or q.shape[2]!=3:
        raise ValueError("Invalid replay trajectory")
    inv=np.zeros(life);arrivals=np.zeros(n+lead+1)
    dayrows=[]
    for t in range(n):
        h=n-t; path=q[t,:h]
        pending=arrivals[t:t+h].copy()
        if lead<h:
            if policy=="Stochastic LP":
                r=optimize(path[None,:,:],life,lead,capacity,initial=inv[None,:],pipeline=pending[None,:],costs=costs)
                order=float(r["orders"][0][0])
            else:
                base=rolling[t,:h] if policy=="Rolling mean" else seasonal[t,:h] if policy=="Seasonal naive" else path[:,1]
                if policy=="Quantile order-up-to":
                    fractile=costs.shortage/(costs.shortage+costs.expiry)
                    target=float(np.interp(fractile,[.1,.5,.9],path[lead]))
                else:target=float(base[lead])
                order=_heuristic_order(target,inv,pending,base,capacity,lead,h)
            # LP capacity is scenario-constrained, but actual demand can be lower.
            # Enforce physical capacity conservatively for the first order before commitment.
            forecast_zero=inv.copy()
            for j in range(lead):
                forecast_zero,_=fefo_step(forecast_zero,float(pending[j]),0.)
            if capacity is not None:
                order=min(order,max(0.,capacity-float(forecast_zero.sum())-float(pending[lead])))
            arrivals[t+lead]+=order
        else:order=0.
        incoming=float(arrivals[t])
        new_inv,r=fefo_step(inv,incoming,float(actual[t]))
        if capacity is not None and r["available"]>capacity+1e-6:
            raise RuntimeError("Capacity violated in replay")
        inv=new_inv
        r.update(day=t+1,order=order,incoming=incoming,demand=float(actual[t]),end_stock=float(inv.sum()))
        dayrows.append(r)
    agg={k:float(sum(r[k] for r in dayrows)) for k in ["order","demand","fulfilled","shortage","expiry","holding"]}
    terminal=float(inv.sum())
    agg["terminal_stock"]=terminal
    agg["scenario_cost"]=costs.shortage*agg["shortage"]+costs.expiry*(agg["expiry"]+terminal)+costs.holding*agg["holding"]+costs.ordering*agg["order"]
    agg["fill_rate"]=agg["fulfilled"]/agg["demand"] if agg["demand"]>0 else None
    return {"summary":agg,"daily":dayrows}

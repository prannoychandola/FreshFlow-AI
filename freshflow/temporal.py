"""Direct seven-day temporal convolution quantile forecasting.

The model scales each example using only its past 21 days, predicts 3 ordered
quantiles at each horizon, and uses only calendar-known future features.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

LOOKBACK=21
HORIZON=7
CHANNELS=8
QUANTILES=(.1,.5,.9)

@dataclass
class Examples:
    x: np.ndarray
    calendar: np.ndarray
    scale: np.ndarray
    y: np.ndarray
    clean: np.ndarray
    observed: np.ndarray
    rolling: np.ndarray
    seasonal: np.ndarray
    keys: np.ndarray
    origins: np.ndarray

def prepare(panel: pd.DataFrame, dates: list[int], last_target: int=96) -> Examples:
    """Construct examples indexed by first target day; all input data precedes it."""
    panel=panel.sort_values(["series","date"]).reset_index(drop=True)
    series=panel.series.drop_duplicates().to_numpy()
    n=len(series)
    lengths=panel.groupby("series",sort=False).size().to_numpy()
    d=int(lengths[0])
    if not np.all(lengths==d):
        raise ValueError("Series must have the same consecutive date range")
    dt=panel.date.to_numpy().reshape(n,d)
    if not np.all(dt==dt[0]) or np.any(np.diff(dt[0])!=np.timedelta64(1,'D')):
        raise ValueError("Panel date grids must align and be consecutive")
    def matrix(name): return panel[name].to_numpy(dtype=np.float32).reshape(n,d)
    obs=matrix("observed"); rec=matrix("recovered"); stock=matrix("stockout_hours")/16
    disc=np.nan_to_num(matrix("discount"),nan=1,posinf=1,neginf=1)
    temp=np.nan_to_num(matrix("avg_temperature"),nan=20,posinf=20,neginf=20)
    rain=np.nan_to_num(matrix("precpt"),nan=0,posinf=0,neginf=0)
    wk=panel.date.dt.dayofweek.to_numpy().reshape(n,d)[0]
    chunks=[]
    for t in dates:
        if not LOOKBACK<=t<=d:
            raise ValueError("Invalid forecast origin")
        past=slice(t-LOOKBACK,t)
        # Local scale adapts to demand changes, using only historical measurements.
        scale=np.maximum(.1, .5*(obs[:,past].mean(1)+rec[:,past].mean(1))).astype(np.float32)
        hist=[
            np.log1p(np.minimum(obs[:,past]/scale[:,None],200)),
            np.log1p(np.minimum(rec[:,past]/scale[:,None],200)),
            stock[:,past],
            np.clip(disc[:,past],0,2),
            np.clip((temp[:,past]-20)/15,-5,5),
            np.log1p(np.clip(rain[:,past],0,200))/3,
            np.broadcast_to(np.sin(2*np.pi*wk[past]/7),(n,LOOKBACK)),
            np.broadcast_to(np.cos(2*np.pi*wk[past]/7),(n,LOOKBACK)),
        ]
        x=np.stack(hist,axis=-1).astype(np.float32)
        future_wk=(int(wk[t-1])+1+np.arange(HORIZON))%7
        calendar=np.stack([np.sin(2*np.pi*future_wk/7),np.cos(2*np.pi*future_wk/7),np.arange(HORIZON)/6],axis=-1)
        calendar=np.broadcast_to(calendar,(n,HORIZON,3)).astype(np.float32).copy()
        y=np.full((n,HORIZON),np.nan,np.float32); actual=y.copy()
        clean=np.zeros((n,HORIZON),dtype=bool)
        available=max(0,min(HORIZON,d-t,last_target+1-t))
        if available:
            y[:,:available]=rec[:,t:t+available]
            actual[:,:available]=obs[:,t:t+available]
            clean[:,:available]=stock[:,t:t+available]==0
        rolling=np.broadcast_to(obs[:,t-7:t].mean(1)[:,None],(n,HORIZON)).copy()
        seasonal=obs[:,t-7:t].copy()
        origin=(pd.Timestamp(dt[0,t-1])+pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        chunks.append((x,calendar,scale,y,clean,actual,rolling,seasonal,series,np.full(n,origin)))
    return Examples(*(np.concatenate(vals,axis=0) for vals in zip(*chunks)))

class CausalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.conv=nn.Conv1d(width,width,kernel_size=3,padding=2*dilation,dilation=dilation)
        self.norm=nn.LayerNorm(width)
        self.pad=2*dilation
    def forward(self,x):
        z=self.conv(x)[...,:-self.pad]
        z=self.norm(z.transpose(1,2)).transpose(1,2)
        return x+F.gelu(z)

class TemporalQuantileNet(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.width=width
        self.input=nn.Conv1d(CHANNELS,width,1)
        self.blocks=nn.Sequential(*(CausalBlock(width,d) for d in [1,2,4]))
        self.head=nn.Sequential(nn.Linear(2*width+3,48),nn.GELU(),nn.Linear(48,3))
    def forward(self,hist,calendar):
        z=self.blocks(self.input(hist.transpose(1,2)))
        state=torch.cat((z[:,:,-1],z.mean(-1)),dim=-1)
        state=state[:,None,:].expand(-1,calendar.size(1),-1)
        out=self.head(torch.cat((state,calendar),dim=-1))
        mid=F.softplus(out[...,0])
        lower=mid*torch.sigmoid(out[...,1])
        upper=mid+F.softplus(out[...,2])
        return torch.stack((lower,mid,upper),dim=-1)

def loss_quantile(pred,target,weight):
    q=torch.tensor(QUANTILES,dtype=pred.dtype,device=pred.device)
    err=target[...,None]-pred
    losses=torch.maximum(q*err,(q-1)*err).mean(-1)
    return (losses*weight).sum()/weight.sum().clamp_min(1e-8)

def forecast(model,examples,batch=512,device="cpu"):
    model.eval()
    result=[]
    with torch.inference_mode():
        for i in range(0,len(examples.x),batch):
            x=torch.from_numpy(examples.x[i:i+batch]).to(device)
            c=torch.from_numpy(examples.calendar[i:i+batch]).to(device)
            q=model(x,c).cpu().numpy()*examples.scale[i:i+batch,None,None]
            result.append(q)
    return np.concatenate(result,axis=0)

def validation_pinball(pred,examples):
    mask=examples.clean & np.isfinite(examples.observed)
    error=examples.observed[mask,None]-pred[mask]
    q=np.array(QUANTILES)
    return float(np.maximum(q*error,(q-1)*error).mean())

def train_temporal(train,validation,seed=42,epochs=8,width=32,batch=512,device="cpu"):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    if device=="cpu": torch.use_deterministic_algorithms(True)
    model=TemporalQuantileNet(width).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.0003)
    y=(train.y/train.scale[:,None]).astype(np.float32)
    if not np.isfinite(y).all(): raise ValueError("Training targets must lie inside training window")
    # Natural stockout labels are estimates, not ground truth: downweight to 0.35.
    # Example weighting retains emphasis on higher-volume series but caps extremes.
    volume=np.clip(train.scale/np.mean(train.scale),.1,8)
    weight=(np.where(train.clean,1.,.35)*volume[:,None]).astype(np.float32)
    rng=np.random.default_rng(seed)
    trace=[]; best=None; best_state=None
    for epoch in range(1,epochs+1):
        model.train()
        order=rng.permutation(len(y))
        total=0;count=0
        for start in range(0,len(order),batch):
            idx=order[start:start+batch]
            x=torch.from_numpy(train.x[idx]).to(device)
            c=torch.from_numpy(train.calendar[idx]).to(device)
            targets=torch.from_numpy(y[idx]).to(device)
            weights=torch.from_numpy(weight[idx]).to(device)
            opt.zero_grad(set_to_none=True)
            l=loss_quantile(model(x,c),targets,weights)
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2)
            opt.step()
            total+=float(l.detach())*len(idx);count+=len(idx)
        scheduler.step()
        val=validation_pinball(forecast(model,validation,device=device),validation)
        trace.append({"epoch":epoch,"train_weighted_pinball":total/count,"validation_clean_pinball":val})
        print(f"epoch={epoch:02d} train={total/count:.5f} val={val:.5f}",flush=True)
        if best is None or val<best:
            best=val;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.to("cpu")
    return model,trace,int(min(trace,key=lambda r:r["validation_clean_pinball"])["epoch"])

def load_model(path:Path,width:int=32):
    model=TemporalQuantileNet(width)
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    model.eval()
    return model

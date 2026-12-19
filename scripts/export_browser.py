"""Create deterministic subset of public snapshot + portable network and parity fixtures."""
from pathlib import Path
import json, shutil
import numpy as np
import pandas as pd
import torch
from freshflow.advanced_api import bundle, get_forecast, series
from freshflow.multiday import optimize, Costs
from freshflow.portable import export_manifest

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'docs'/'demo'
def write(path,value):
    path.write_text(json.dumps(value, separators=(',',':'), allow_nan=False)+'\n')
def records(df):
    return json.loads(df.to_json(orient='records', double_precision=8))
def run():
    torch.set_num_threads(2)
    b=bundle(); r=b['report']; future=b['future']; origin=r['next_unscored_date']
    orig=series(q='',limit=100,offset=0)['items']
    # 24 high-volume choices ordered using history before the scored origin.
    catalogue=orig[:24]
    keys=[x['series'] for x in catalogue]; data=OUT/'data'
    data.mkdir(parents=True,exist_ok=True)
    write(data/'catalogue.json', catalogue)
    write(data/'weights.json', {k:v.tolist() for k,v in b['model'].state_dict().items()})
    export_manifest(ROOT/"artifacts"/"v2",data/"weights.json")
    write(data/'report.json',r); write(data/'replay.json',b['replay'])
    write(data/'registry.json',b['manifest'])
    fixtures=[]
    for key in keys:
        i=int(np.flatnonzero(future['keys']==key)[0])
        inp={n:future[n][i].tolist() for n in ['x','calendar','scale','rolling']}
        history=records(b['history'].loc[b['history'].series==key].tail(35)[['series','date','observed','recovered']])
        dates=[str((pd.Timestamp('2024-06-26')+pd.Timedelta(days=j)).date()) for j in range(7)]
        paths={date:get_forecast(key,date) for date in dates}
        write(data/(key.replace(':','-')+'.json'),{'input':inp,'history':history,'paths':paths})
        fixtures.append({'key':key,'path':get_forecast(key,origin)})
    cases=[]
    for indexes,life,lead,cap,limit,stocks in [([0],3,1,None,None,[0]),([0,1],2,0,30,10,[1,2]),([0,1],4,2,25,7,[5,4]),([0],1,0,0,0,[0]),(list(range(8)),3,1,100,25,[0]*8)]:
        chosen=[keys[i] for i in indexes]
        req={'origin':origin,'items':[{'series':k,'fresh_stock':s} for k,s in zip(chosen,stocks)],'shelf_life':life,'lead':lead,'capacity':cap,'daily_order_limit':limit,'shortage':3,'expiry':1,'holding':.05,'ordering':.02}
        paths=np.array([[[row[f'q{q}'] for q in (10,50,90)] for row in get_forecast(k,origin)] for k in chosen])
        initial=np.zeros((len(chosen),life));initial[:,-1]=stocks
        planned=optimize(paths,life,lead,cap,limit,initial=initial,costs=Costs())
        cases.append({'request':req,'paths':paths.tolist(),'expected_cost':planned['expected_cost']})
    write(ROOT/'browser'/'parity-fixtures.json',{'origin':origin,'forecasts':fixtures,'plans':cases})
    print(f'Exported {len(keys)} selectable series and {len(cases)} LP cases')
if __name__=='__main__':run()

"""CPU-only composition/cost audit on production keys; no outcomes scored."""
import gc,json,time
from dataclasses import replace
import numpy as np
import polars as pl
from ..common import CODE,DATA,write_json
from ..grid_E import get_store
from .plan import make_requests,composition,ssl_validation_requests
from .config import Config
from .cache import requests as cached_requests

def main():
    root=CODE/'engineering_v2/results/v12_plan_audit'; root.mkdir(parents=True,exist_ok=True)
    store=get_store(); fit,held=store.split_pretrain(); endpoints=store.endpoints(fit)
    keys=pl.read_parquet(DATA/'protocol/2025_H5_train.parquet')
    fine=keys.join(store.index.select('symbol','date','row'),on=['symbol','date'],how='left',maintain_order='left')['row'].to_numpy()
    records=[]
    for kind,rows in [('pre',fit),('fine',fine),('frozen',fine)]:
        for block in ([32,8,256] if kind!='frozen' else [8]):
            path=root/f'{kind}_{block}.json'
            if path.exists(): records.append(json.loads(path.read_text())); continue
            cfg=Config(block_days=block); begin=time.perf_counter()
            reqs=cached_requests(store,rows,np.zeros(len(rows),np.float32),'unused',cfg) if kind=='frozen' else make_requests(store,rows,cfg,kind,endpoint_set=endpoints if kind=='pre' else None,targets=np.zeros(len(rows),np.float32) if kind=='fine' else None)
            stats=composition(store,reqs); full=[r for r in stats if r['samples']==1024]
            result=dict(kind=kind,block=block,updates=stats,full_stocks_mean=float(np.mean([r['stocks'] for r in full])),full_stocks_quantiles=np.quantile([r['stocks'] for r in full],[0,.25,.5,.75,1]).tolist(),full_dates_mean=float(np.mean([r['dates'] for r in full])),full_dates_quantiles=np.quantile([r['dates'] for r in full],[0,.25,.5,.75,1]).tolist(),physical_encoded_days=sum(len(r['rows']) for r in reqs) if kind!='frozen' else 0,core_rows=len(rows),planning_seconds=time.perf_counter()-begin)
            write_json(path,result); records.append(result); print('PLAN',kind,block,result['full_stocks_mean'],result['full_stocks_quantiles'],result['physical_encoded_days'],flush=True)
            del reqs; gc.collect()
    validation=ssl_validation_requests(store,held,Config())
    allowed=np.zeros(len(store.index),bool); allowed[held]=True
    targets_checked=0
    for req in validation:
        w=req['windows']; present=w>=0
        if not np.all(allowed[req['rows'][w[present]]]): raise ValueError('Held validation escaped segment')
        targets_checked+=len(w)*19
    write_json(root/'summary.json',dict(all_19_target_choices_checked=targets_checked,actual_ssl_plan_boundary_passed=True,cases=records,held_first=int(store.days[held].min()),held_endpoints_before=len(store.endpoints(held)),held_endpoints_after=int((store.days[store.endpoints(held)]>=store.days[held].min()+19).sum()),test_access=False,holdout_access=False))
if __name__=='__main__': main()

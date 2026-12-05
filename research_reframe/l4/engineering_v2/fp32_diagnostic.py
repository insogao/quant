# ARCHIVED FP32-INPUT AUDIT, rebuilding only after approved F32 deletion; not used by Stage F.
"""Isolated precision diagnosis, never changes the production AMP policy."""
import contextlib
import numpy as np
import polars as pl
import torch
from ..grid_E import ROOT,get_store
from ..common import CODE,sha256,write_json
from ..model import L4
from ..loading import prefetch,cpu_batch
from ..fast_inference import predict
from ...ranking_v2 import daily_ic

def main():
    store=get_store(); va=store.supervised('valid'); va=va.filter(pl.col('day_id').is_in(va['day_id'].unique().sort().head(5)))
    rows=va['row'].to_numpy(); checkpoint=ROOT/'pre_25_F2/pre_25_F2_F2_last.pt'
    model=L4().cuda().eval(); model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
    torch.backends.cuda.matmul.allow_tf32=False; original=torch.autocast
    torch.autocast=lambda *args,**kwargs:contextlib.nullcontext()
    try:
        old=[]; requests=[rows[i:i+128] for i in range(0,len(rows),128)]
        with torch.no_grad(),prefetch(requests,lambda r,pin:cpu_batch(store,r,pin=pin)) as source:
            for value in source: old.append(model(*value).float().cpu().numpy())
        old=np.concatenate(old); new,_=predict(store,model,rows)
    finally: torch.autocast=original
    before=float(daily_ic(va['day_id'].to_numpy(),old,va['truth'].to_numpy())['ic'].mean()); after=float(daily_ic(va['day_id'].to_numpy(),new,va['truth'].to_numpy())['ic'].mean())
    result=dict(checkpoint_sha256=sha256(checkpoint),rows=len(rows),days=5,precision='FP32, TF32 disabled',maximum_absolute_difference=float(np.max(np.abs(old-new))),old_ic=before,new_ic=after,ic_difference=abs(before-after))
    write_json(CODE/'engineering_v2/fp32_diagnostic.json',result); print(result,flush=True)

if __name__=='__main__': main()

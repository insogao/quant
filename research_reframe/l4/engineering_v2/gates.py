# ARCHIVED FP32-INPUT AUDIT, rebuilding only after approved F32 deletion; not used by Stage F.
import json,time
from pathlib import Path
import numpy as np
import torch
from ..common import CODE,DATA,write_json,sha256
from ..grid_E import get_store,ROOT
from ...ranking_v2 import daily_ic
from .data import PackedDataset,Reader,to_device,prepare_arrays
from .model import EngineeringL4
from .inference import predict

DEST=CODE/'engineering_v2'

def ic(va,pred): return float(daily_ic(va['day_id'].to_numpy(),pred,va['truth'].to_numpy())['ic'].mean())

def main():
    store=get_store(); prepare_arrays(store); va=store.supervised('valid'); checkpoint=ROOT/'pre_25_F2/pre_25_F2_F2_last.pt'
    model=EngineeringL4().cuda().eval(); model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
    dataset32=PackedDataset(store.mean,store.scale,'float32'); dataset16=PackedDataset(store.mean,store.scale,'float16')
    # Same frozen checkpoint, five complete validation dates; no sampled stocks.
    import polars as pl
    dates=va['day_id'].unique().sort().head(5)
    subset=va.filter(pl.col('day_id').is_in(dates)); rows=subset['row'].to_numpy(); legacy=[]
    with torch.no_grad(),Reader(dataset32,workers=6,prefetch_factor=1) as reader:
        requests=[dict(kind='window',rows=rows[i:i+128],k=20) for i in range(0,len(rows),128)]
        for item in reader.iter(requests):
            with torch.autocast('cuda',dtype=torch.bfloat16): legacy.append(model(*to_device(item)).float().cpu().numpy())
        cached,evidence=predict(store,model,rows,dataset32,reader=reader)
    legacy=np.concatenate(legacy); delta=abs(ic(subset,legacy)-ic(subset,cached)); maximum=float(np.max(np.abs(legacy-cached)))
    np.testing.assert_allclose(legacy,cached,rtol=float(torch.finfo(torch.bfloat16).eps),atol=1e-3)
    assert delta<1e-4
    write_json(DEST/'inference_gate.json',dict(passed=True,checkpoint_sha256=sha256(checkpoint),rows=len(rows),days=5,maximum_absolute_prediction_difference=maximum,absolute_daily_ic_difference=delta,bf16_rtol=float(torch.finfo(torch.bfloat16).eps),atol=1e-3,numerical_note='Batch GEMM shapes change; BF16 rounding tolerance; frozen checkpoint and identical normalized inputs',cache=evidence))
    scores={}; times={}; meta={}
    for dtype,dataset in [('float32',dataset32),('float16',dataset16)]:
        start=time.perf_counter()
        with Reader(dataset,workers=6,prefetch_factor=1) as reader: predictions,detail=predict(store,model,va['row'].to_numpy(),dataset,reader=reader)
        scores[dtype]=ic(va,predictions); times[dtype]=time.perf_counter()-start; meta[dtype]=detail
        print('PRECISION',dtype,scores[dtype],times[dtype],flush=True)
    difference=abs(scores['float32']-scores['float16']); assert difference<1e-3
    write_json(DEST/'storage_gate.json',dict(passed=True,checkpoint_sha256=sha256(checkpoint),rows=len(va),days=224,ic=scores,absolute_ic_difference=difference,tolerance=1e-3,seconds=times,cache=meta,default_dtype='float16',test_access=False))
    print('ALL PRECISION GATES PASSED',flush=True)

if __name__=='__main__': main()

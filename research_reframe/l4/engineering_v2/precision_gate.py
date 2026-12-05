# REBUILD/ARCHIVED PRECISION AUDIT ONLY: requires the deleted FP32 store; not used by Stage F.
"""D13 full-store quantization evidence and fixed-checkpoint full validation."""
import json,time
import numpy as np
import torch
from ..common import DATA,CODE,write_json,sha256,attempt
from ..grid_E import get_store,ROOT
from ..model import L4
from ...ranking_v2 import daily_ic
from .data import PackedDataset,prepare_arrays,Reader
from .inference import predict

def errors():
    dest=CODE/'engineering_v2/results/storage_errors.json'
    if dest.exists(): return json.loads(dest.read_text())
    total=np.zeros(8,np.int64); nonzero=total.copy(); underflow=total.copy(); overflow=total.copy(); nonfinite32=total.copy(); nonfinite16=total.copy(); small=total.copy(); small_zero=total.copy()
    absolute=np.zeros(8); relative=np.zeros(8); start=time.perf_counter()
    with (DATA/'store/tokens.f32').open('rb') as f,(DATA/'engineering_v2/store16/tokens.f16').open('rb') as g:
        while True:
            raw=f.read(8192*17*15*8*4)
            if not raw: break
            x=np.frombuffer(raw,np.float32).reshape(-1,8); y=np.frombuffer(g.read(len(raw)//2),np.float16).reshape(-1,8).astype(np.float32)
            finite=np.isfinite(x)&np.isfinite(y); delta=np.abs(x-y)
            absolute=np.maximum(absolute,np.where(finite,delta,0).max(0)); relative=np.maximum(relative,np.divide(delta,np.abs(x),out=np.zeros_like(x),where=(x!=0)&finite).max(0))
            total+=len(x); nonzero+=(x!=0).sum(0); underflow+=((x!=0)&(y==0)).sum(0)
            overflow+=(np.isfinite(x)&~np.isfinite(y)).sum(0); nonfinite32+=(~np.isfinite(x)).sum(0); nonfinite16+=(~np.isfinite(y)).sum(0)
            tiny=(x!=0)&(np.abs(x)<2**-14); small+=tiny.sum(0); small_zero+=(tiny&(y==0)).sum(0)
    result=dict(max_absolute=absolute.tolist(),max_relative=relative.tolist(),count=total.tolist(),nonzero=nonzero.tolist(),underflow=underflow.tolist(),overflow=overflow.tolist(),nonfinite_float32=nonfinite32.tolist(),nonfinite_float16=nonfinite16.tolist(),small_nonzero_count=small.tolist(),small_to_zero_count=small_zero.tolist(),small_definition='0 < abs(channel) < 2^-14 (float16 minimum normal); first four are log price relatives',small_zero_proportion=np.divide(small_zero,small,out=np.zeros(8),where=small!=0).tolist(),nonzero_zero_proportion=np.divide(underflow,nonzero,out=np.zeros(8),where=nonzero!=0).tolist(),seconds=time.perf_counter()-start)
    write_json(dest,result); return result

def main():
    job='engineering_v2_storage_gate'; attempt('started',job,scope='engineering_hardening',test_access=False)
    error=errors(); store=get_store(); prepare_arrays(store); va=store.supervised('valid')
    path=ROOT/'pre_25_F2/pre_25_F2_F2_last.pt'; model=L4().cuda().eval(); model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
    scores={}; times={}
    for dtype in ['float32','float16']:
        torch.cuda.empty_cache(); dataset=PackedDataset(store.mean,store.scale,dtype); begin=time.perf_counter()
        with Reader(dataset,workers=2,prefetch_factor=1) as reader: p,detail=predict(store,model,va['row'].to_numpy(),dataset,reader=reader)
        scores[dtype]=float(daily_ic(va['day_id'].to_numpy(),p,va['truth'].to_numpy())['ic'].mean()); times[dtype]=time.perf_counter()-begin
        print('PRECISION',dtype,scores[dtype],times[dtype],flush=True)
    delta=abs(scores['float32']-scores['float16']); passed=delta<1e-3 and not any(error['overflow']) and not any(error['nonfinite_float16'])
    result=dict(passed=passed,ic=scores,absolute_ic_difference=delta,tolerance=1e-3,seconds=times,rows=len(va),days=va['day_id'].n_unique(),checkpoint_sha256=sha256(path),default_dtype='float16' if passed else 'float32',test_access=False,error_report=str(CODE/'engineering_v2/results/storage_errors.json'))
    write_json(CODE/'engineering_v2/storage_gate.json',result); attempt('completed',job,scope='engineering_hardening',**result); print(json.dumps(result),flush=True)

if __name__=='__main__': main()

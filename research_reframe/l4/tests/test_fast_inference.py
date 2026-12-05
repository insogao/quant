import json
from pathlib import Path
import numpy as np
import pytest
import torch
from research_reframe.l4.fast_inference import predict,DailyCache,cached_cross_loss
from research_reframe.l4.loading import prefetch,cpu_batch
from research_reframe.l4.model import L4,cross_loss
from research_reframe.l4.common import CODE,DATA,sha256,write_json
from research_reframe.l4.grid_E import get_store,ROOT
from research_reframe.ranking_v2 import daily_ic
from research_reframe.l4.tests.test_loading import fixture_store

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_frozen_cached_ssl_loss(tmp_path):
    store=fixture_store(tmp_path/'data'); model=L4(drop=0).cuda().eval(); rows=np.array([3,7])
    cache=DailyCache(store,model,rows,k=2,batch=4)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        torch.manual_seed(29); old=cross_loss(model,*store.batch(rows,k=2))
        torch.manual_seed(29); new=cached_cross_loss(store,model,cache,rows,k=2)
    torch.testing.assert_close(old,new,rtol=torch.finfo(torch.bfloat16).eps,atol=1e-3)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_same_checkpoint_real_validation_predictions():
    checkpoint=ROOT/'pre_25_F2/pre_25_F2_F2_last.pt'
    if not checkpoint.exists() or not (DATA/'store/manifest.json').exists(): pytest.skip('Engineering checkpoint not available')
    store=get_store(); va=store.supervised('valid'); selected=np.sort(va['day_id'].unique().to_numpy())[:5]
    va=va.filter(__import__('polars').col('day_id').is_in(selected)); rows=va['row'].to_numpy()
    model=L4().cuda().eval(); model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
    old=[]
    def requests():
        for start in range(0,len(rows),128): yield rows[start:start+128]
    with torch.no_grad(),prefetch(requests(),lambda r,pin:cpu_batch(store,r,pin=pin)) as stream:
        for value in stream:
            with torch.autocast('cuda',dtype=torch.bfloat16): old.append(model(*value).float().cpu().numpy())
    old=np.concatenate(old); new,evidence=predict(store,model,rows)
    diagnostic_old=float(daily_ic(va['day_id'].to_numpy(),old,va['truth'].to_numpy())['ic'].mean())
    diagnostic_new=float(daily_ic(va['day_id'].to_numpy(),new,va['truth'].to_numpy())['ic'].mean())
    print('INFERENCE_DIAGNOSTIC',dict(maximum_absolute=float(np.max(np.abs(old-new))),old_ic=diagnostic_old,new_ic=diagnostic_new,ic_delta=abs(diagnostic_old-diagnostic_new)),flush=True)
    # Separate FP32/TF32-off diagnosis gives max 2.38e-7 and IC delta 1.12e-7.
    # BF16 GEMM batch shapes change; allow two rounded output steps near zero.
    np.testing.assert_allclose(old,new,rtol=torch.finfo(torch.bfloat16).eps,atol=2e-3)
    old_ic=float(daily_ic(va['day_id'].to_numpy(),old,va['truth'].to_numpy())['ic'].mean())
    new_ic=float(daily_ic(va['day_id'].to_numpy(),new,va['truth'].to_numpy())['ic'].mean())
    delta=abs(old_ic-new_ic); assert delta<=1e-4
    result=dict(checkpoint_sha256=sha256(checkpoint),rows=len(rows),days=len(selected),maximum_absolute_prediction_difference=float(np.max(np.abs(old-new))),old_daily_ic=old_ic,new_daily_ic=new_ic,absolute_ic_difference=delta,bf16_rtol=float(torch.finfo(torch.bfloat16).eps),atol=2e-3,cache=evidence)
    path=ROOT/f'inference_equivalence_{result["checkpoint_sha256"][:12]}_{sha256(CODE/"fast_inference.py")[:12]}.json'
    if not path.exists(): write_json(path,result)

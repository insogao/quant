"""v1.1 shares ONLY daily encoding; original 20-day cross encoder is retained."""
import copy
import numpy as np
import pytest
import torch
from research_reframe.l4.engineering_v2.model import EngineeringL4
from research_reframe.l4.engineering_v2.config import Config
from research_reframe.l4.engineering_v2.plan import make_requests
from research_reframe.l4.tests.test_engineering_v2 import dataset_fixture
from research_reframe.l4.engineering_v2.data import Reader
from research_reframe.l4.engineering_v2.engine import train
from research_reframe.l4.checkpoint import save,load

def sample(device='cpu'):
    torch.manual_seed(328)
    value=(torch.randn(28,17,15,8,device=device),torch.ones(28,17,15,6,device=device,dtype=torch.bool),torch.randn(28,3,device=device),torch.zeros(28,device=device,dtype=torch.int64))
    windows=torch.stack([torch.arange(i-19,i+1,device=device) for i in range(19,28)])
    return value,windows

def test_blocks_preserve_keys_logical_batch_and_history(tmp_path):
    store,dataset=dataset_fixture(tmp_path); rows=np.arange(8)
    config=Config(logical_batch=4,day_micro=6,block_days=2)
    requests=make_requests(store,rows,config,'fine',targets=rows.astype(np.float32))
    found=np.concatenate([r['rows'][r['core']] for r in requests]); assert sorted(found.tolist())==list(rows)
    for req in requests:
        actual=store.windows(req['rows'][req['core']],20); valid=req['windows']>=0
        assert np.array_equal(req['rows'][req['windows'][valid]],actual[valid])
        assert sum(r['count'] for r in requests if r['logical']==req['logical'])==4
    assert config.digest()==Config(logical_batch=4,day_micro=6,block_days=2).digest()

@pytest.mark.parametrize('patch_minutes',[15,5])
def test_future_and_block_boundary_and_patch_condition(patch_minutes):
    torch.set_num_threads(1); model=EngineeringL4(drop=0,patch_minutes=patch_minutes).eval(); value,windows=sample()
    with torch.no_grad():
        z,seen=model.daily(*value); all_pred=model.shared_predict(z,seen,windows)
        # Different block boundary with 19 warm-up days produces same outputs.
        cut=4; z2,s2=model.daily(*(t[cut:] for t in value)); block=model.shared_predict(z2,s2,windows[cut:]-cut)
        torch.testing.assert_close(all_pred[cut:],block,rtol=1e-5,atol=1e-6)
        changed=tuple(t.clone() for t in value); changed[0][24:]+=99; changed[2][24:]-=20
        z3,s3=model.daily(*changed); future=model.shared_predict(z3,s3,windows)
        torch.testing.assert_close(all_pred[:5],future[:5],rtol=0,atol=0)
        p=torch.ones(9,dtype=torch.long); d=torch.full((9,),19,dtype=torch.long); a=model.shared_cross(z,seen,windows,p,d); b=model.shared_cross(z,seen,windows,p+1,d)
        assert not torch.equal(a,b)
        # Own target day's input and all future are excluded from its prediction.
        target=23; z4=z.clone(); z4[target:]+=torch.randn_like(z4[target:])*100
        c=model.shared_cross(z4,seen,windows,p,d)
        torch.testing.assert_close(a[:5],c[:5],rtol=0,atol=0)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
@pytest.mark.parametrize('patch_minutes',[15,5])
@pytest.mark.parametrize('size',['1M','10M'])
def test_shared_losses_gradients_predictions_bf16(patch_minutes,size):
    torch.set_num_threads(1); value,windows=sample('cuda'); torch.manual_seed(67)
    old=EngineeringL4(size,drop=0,patch_minutes=patch_minutes).cuda(); new=copy.deepcopy(old)
    results=[]
    for model,shared in [(old,False),(new,True)]:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if shared:
                z,seen=model.daily(*value); pred=model.shared_predict(z,seen,windows)
            else:
                expanded=tuple(t.index_select(0,windows.flatten()).reshape(9,20,*t.shape[1:]) for t in value)
                pred=model(*expanded)
            loss=pred.float().square().mean()
        loss.backward(); results.append((pred.detach().float(),loss.detach(),{k:p.grad.detach().float() for k,p in model.named_parameters() if p.grad is not None}))
    p0,l0,g0=results[0]; p1,l1,g1=results[1]; maxgrad=max((g0[k]-g1[k]).abs().max().item() for k in g0)
    print('SHARED_BF16',size,patch_minutes,'prediction',float((p0-p1).abs().max()),'loss',float((l0-l1).abs()),'gradient',maxgrad,flush=True)
    torch.testing.assert_close(p0,p1,rtol=.016,atol=.004)
    torch.testing.assert_close(l0,l1,rtol=.016,atol=.004)
    # Summing duplicate BF16 activation gradients changes rounding order. Compare
    # norm-scaled max error as well as absolute error, without tiny-value rtol.
    for k in g0:
        assert (g0[k]-g1[k]).abs().max()<=.03*g0[k].abs().max()+.004,k

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cross_patch_condition_shared_vs_repeated_gradients():
    torch.set_num_threads(1); value,windows=sample('cuda'); torch.manual_seed(219)
    old=EngineeringL4(drop=0).cuda(); new=copy.deepcopy(old); results=[]; patch=torch.arange(1,10,device='cuda'); target_day=torch.arange(1,18,2,device='cuda')
    for model,shared in [(old,False),(new,True)]:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if shared: z,seen=model.daily(*value); w=windows
            else:
                expanded=tuple(t.index_select(0,windows.flatten()) for t in value)
                z,seen=model.daily(*expanded); w=torch.arange(windows.numel(),device='cuda').reshape_as(windows)
            pred=model.shared_cross(z,seen,w,patch,target_day); loss=pred.float().square().mean()
        loss.backward(); results.append((pred.detach().float(),loss.detach(),{k:p.grad.detach().float() for k,p in model.named_parameters() if p.grad is not None}))
    (p0,l0,g0),(p1,l1,g1)=results
    print('CROSS_SHARED_BF16',dict(prediction=float((p0-p1).abs().max()),loss=float((l0-l1).abs()),gradient=max(float((g0[k]-g1[k]).abs().max()) for k in g0)),flush=True)
    torch.testing.assert_close(p0,p1,rtol=.016,atol=.004); torch.testing.assert_close(l0,l1,rtol=.016,atol=.004)
    for k in g0: assert (g0[k]-g1[k]).abs().max()<=.03*g0[k].abs().max()+.004,k

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_fused_foreach_fixed_short_sequence():
    torch.set_num_threads(1); value,windows=sample('cuda'); torch.manual_seed(81)
    a=EngineeringL4(drop=0).cuda(); b=copy.deepcopy(a); histories=[]
    for model,fused in [(a,True),(b,False)]:
        opt=model.optimizer('F2',fused=fused); history=[]
        assert all(g['lr']==3e-4 for g in opt.param_groups)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z,s=model.daily(*value); loss=model.shared_predict(z,s,windows).float().square().mean()
            loss.backward(); opt.step(); history.append(float(loss.detach()))
        histories.append(history)
    print('FUSED_FOREACH_LOSSES',histories,flush=True)
    np.testing.assert_allclose(*histories,rtol=.016,atol=.002)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_fused_matches_original_unfused_single_tensor_adamw():
    torch.set_num_threads(1); value,windows=sample('cuda'); torch.manual_seed(81)
    base=EngineeringL4(drop=0).cuda(); histories=[]
    for fused in [False,True]:
        model=copy.deepcopy(base)
        opt=model.optimizer('F2') if fused else torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01,fused=False,foreach=False)
        history=[]
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z,seen=model.daily(*value); loss=model.shared_predict(z,seen,windows).float().square().mean()
            loss.backward(); opt.step(); history.append(float(loss.detach()))
        histories.append(history)
    print('LEGACY_SINGLE_TENSOR_VS_FUSED',histories,'maximum_loss_difference',float(np.max(np.abs(np.array(histories[0])-histories[1]))),flush=True)
    np.testing.assert_allclose(*histories,rtol=.016,atol=.002)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_production_loop_spawn_and_prefetch_resume_bitwise(tmp_path):
    store,dataset=dataset_fixture(tmp_path); config=Config(logical_batch=4,day_micro=6,block_days=2)
    requests=make_requests(store,np.arange(8),config,'fine',targets=np.arange(8,dtype=np.float32))
    class Interrupted(Exception): pass
    def run(workers,interrupted):
        torch.manual_seed(787); model=EngineeringL4().cuda(); opt=model.optimizer('F2')
        with Reader(dataset,workers,2) as reader:
            if interrupted:
                def pause(cursor,steps):
                    save(tmp_path/'shared_resume.pt',model,opt,dict(offset=cursor))
                    raise Interrupted()
                with pytest.raises(Interrupted): train(model,opt,reader,requests,checkpoint=pause)
            else: train(model,opt,reader,requests)
        if interrupted:
            model=EngineeringL4().cuda(); opt=model.optimizer('F2'); state=load(tmp_path/'shared_resume.pt',model,opt)
            with Reader(dataset,workers,2) as reader: train(model,opt,reader,requests,start=state['cursor']['offset'])
        return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    serial=run(0,False); parallel=run(2,False); resumed=run(2,True)
    assert all(torch.equal(serial[k],parallel[k]) for k in serial)
    assert all(torch.equal(serial[k],resumed[k]) for k in serial)

import copy
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import torch
import pytest
from research_reframe.l4.engineering_v2.model import EngineeringL4
from research_reframe.l4.engineering_v2.config import Config
from research_reframe.l4.engineering_v2.plan import ssl_validation_requests,make_requests
from research_reframe.l4.engineering_v2.data import Reader,to_device
from research_reframe.l4.engineering_v2.ssl_global import items
from research_reframe.l4.engineering_v2.engine import loss_value
from research_reframe.l4.tests.test_engineering_v2 import dataset_fixture

def test_query_patch_changes_history_gradient():
    torch.set_num_threads(1); torch.manual_seed(41); model=EngineeringL4(drop=0).eval()
    z=torch.randn(3,20,128,requires_grad=True); seen=torch.ones(3,20,dtype=torch.bool); w=torch.arange(60).reshape(3,20); d=torch.tensor([1,9,19]); gradients=[]
    for p in [1,8,16]:
        prediction=model.shared_cross(z.flatten(0,1),seen.flatten(),w,torch.full((3,),p),d)
        gradients.append(torch.autograd.grad(prediction.sum(),z,retain_graph=True)[0])
    assert (gradients[0]-gradients[1]).abs().max()>1e-5
    for g in gradients: assert torch.count_nonzero(g[torch.arange(20)[None,:]>=d[:,None]])==0

def test_production_ssl_plan_all_19_targets_inside_held():
    n=160; days=np.arange(n); store=SimpleNamespace(index=np.arange(n),days=days,sid=np.zeros(n,dtype=int))
    store.endpoints=lambda rows:rows[::5]
    store.windows=lambda rows,k:np.where(rows[:,None]+np.arange(1-k,1)>=0,rows[:,None]+np.arange(1-k,1),-1)
    held=np.arange(106,160); reqs=ssl_validation_requests(store,held,Config(logical_batch=16,day_micro=40))
    for req in reqs:
        w=req['rows'][req['windows']]
        if len(w):
            assert w.min()>=106
            for d in range(1,20): assert np.all(np.isin(w[:,d],held))

@pytest.mark.parametrize('patch_minutes',[15,5])
@pytest.mark.parametrize('device',['cpu','cuda'])
def test_global_reduction_invariant_to_physical_partition(tmp_path,patch_minutes,device):
    if device=='cuda' and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    torch.set_num_threads(1); store,dataset=dataset_fixture(tmp_path)
    # Strongly unequal mask density, including entirely absent target days.
    packed=np.memmap(store.path/'masks.u8',dtype='uint8',mode='r+',shape=(8,17,15)); packed[0:3]=0; packed[3,1:]=0; packed.flush(); del packed
    torch.manual_seed(21); initial=EngineeringL4(drop=0,patch_minutes=patch_minutes).to(device); results=[]
    for seed in range(200):
        torch.manual_seed(seed); torch.rand((8,initial.token_count),device=device)
        if int(torch.randint(1,20,(4,),device=device)[-1])==19: break
    for micro in [5,20]:
        model=copy.deepcopy(initial); cfg=Config(logical_batch=8,day_micro=micro)
        reqs=make_requests(store,np.arange(8),cfg,'pre',endpoint_set=np.array([1,3,5,7]),shuffle=False)
        torch.manual_seed(seed); total=0.
        with Reader(dataset,0,1,pin_memory=False) as reader:
            for req,item in zip(reqs,items(model,reader,reqs)):
                assert item['extra']['ssl_denominators'][1]>1
                with torch.autocast(device,dtype=torch.bfloat16,enabled=device=='cuda'):
                    loss,_=loss_value(model,to_device(item,device),{k:v.to(device) for k,v in item['extra'].items()},req)
                weighted=loss*(req['count']/req['total']); weighted.backward(); total+=float(weighted.detach())
        results.append((total,{k:p.grad for k,p in model.named_parameters() if p.grad is not None}))
    error=abs(results[0][0]-results[1][0]); maximum=max(float((g-results[1][1][name]).abs().max()) for name,g in results[0][1].items())
    print('GLOBAL_REDUCTION',device,patch_minutes,'loss_difference',error,'gradient_maximum',maximum,flush=True)
    assert error<(1e-5 if device=='cpu' else .004+.016*abs(results[0][0]))
    for name,g in results[0][1].items():
        if device=='cpu': torch.testing.assert_close(g,results[1][1][name],atol=5e-6,rtol=5e-4)
        else: assert (g-results[1][1][name]).abs().max()<=.03*g.abs().max()+.004

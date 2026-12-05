import pickle
from pathlib import Path
import numpy as np
import torch
import pytest
from research_reframe.l4.engineering_v2.data import PackedDataset,Reader,to_device
from research_reframe.l4.engineering_v2.model import EngineeringL4
from research_reframe.l4.tests.test_loading import fixture_store
from research_reframe.l4.checkpoint import save,load

def dataset_fixture(path):
    store=fixture_store(path/'data'); arrays=path/'arrays'; arrays.mkdir()
    for name in ['sid','days','lookup','metadata','boards']: np.save(arrays/(name+'.npy'),getattr(store,name))
    dataset=PackedDataset(store.mean,store.scale,'float32',root=store.path,arrays_root=arrays,mask_path=store.path/'masks.u8',nrows=8)
    return store,dataset

def test_v2_vectorized_read_and_small_spawn_state(tmp_path):
    store,dataset=dataset_fixture(tmp_path); rows=np.array([7,0,4,2,7]); value=dataset.__getitems__([dict(kind='window',rows=rows,k=3)])['value']
    assert all(torch.equal(a,b) for a,b in zip(value,store.batch(rows,device='cpu',k=3)))
    assert len(pickle.dumps(dataset))<8192

def test_v2_spawn_persistence_order_rng_and_resume(tmp_path):
    store,dataset=dataset_fixture(tmp_path); requests=[dict(kind='window',rows=np.array([i,7-i]),k=2) for i in range(4)]
    before=torch.get_rng_state().clone()
    with Reader(dataset,workers=2,prefetch_factor=1) as reader:
        a=list(reader.iter(requests)); workers={v['worker_pid'] for v in a}; b=list(reader.iter(requests))
        assert workers=={v['worker_pid'] for v in b} and len(workers)==2
    assert torch.equal(before,torch.get_rng_state())
    with Reader(dataset,workers=2,prefetch_factor=1) as reader: resumed=list(reader.iter(requests,start=2))
    assert all(torch.equal(x,y) for p,q in zip(a[2:],resumed) for x,y in zip(p['value'],q['value']))

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_v2_fused_sdpa_and_fused_optimizer_checkpoint(tmp_path):
    store,dataset=dataset_fixture(tmp_path); requests=[dict(kind='window',rows=np.array([i,7-i]),k=2) for i in range(4)]
    def run(interrupted):
        torch.manual_seed(54); torch.set_num_threads(1); model=EngineeringL4().cuda(); opt=model.optimizer('F0'); losses=[]
        assert opt.defaults['fused']
        def segment(start,end):
            with Reader(dataset,workers=2,prefetch_factor=1) as reader:
                for item in reader.iter(requests[:end],start=start):
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16): loss=model(*to_device(item)).float().square().mean()
                    loss.backward(); opt.step(); losses.append(loss.detach().cpu())
        if interrupted:
            segment(0,2); save(tmp_path/'fused.pt',model,opt,{'offset':2})
            model=EngineeringL4().cuda(); opt=model.optimizer('F0'); state=load(tmp_path/'fused.pt',model,opt); segment(state['cursor']['offset'],4)
        else: segment(0,4)
        return torch.stack(losses),{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    expected,weights=run(False); actual,other=run(True)
    assert torch.equal(expected,actual)
    assert all(torch.equal(v,other[k]) for k,v in weights.items())

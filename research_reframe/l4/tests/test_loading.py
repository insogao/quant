import numpy as np
import polars as pl
import pytest
import torch
from research_reframe.l4.loading import cpu_batch,prefetch
from research_reframe.l4.store import Store
from research_reframe.l4.model import L4
from research_reframe.l4.checkpoint import save,load

def test_worker_openmp_limit_does_not_change_main_thread():
    import ctypes,os
    from pathlib import Path
    from concurrent.futures import ThreadPoolExecutor
    from research_reframe.l4.loading import worker_initialize
    if os.name!='nt': pytest.skip('Windows-specific OpenMP runtime')
    dll=Path(torch.__file__).parent/'lib/libiomp5md.dll'
    if not dll.exists(): pytest.skip('OpenMP runtime not present')
    lib=ctypes.CDLL(str(dll)); lib.omp_get_max_threads.restype=ctypes.c_int
    before=lib.omp_get_max_threads()
    with ThreadPoolExecutor(4,initializer=worker_initialize) as pool:
        assert list(pool.map(lambda _:lib.omp_get_max_threads(),range(8)))==[1]*8
    assert lib.omp_get_max_threads()==before

def fixture_store(path):
    path.mkdir(exist_ok=True); rng=np.random.default_rng(79); n=8
    x=np.memmap(path/'tokens.f32',dtype='float32',mode='w+',shape=(n,17,15,8)); x[:]=rng.normal(size=x.shape); x.flush()
    m=np.memmap(path/'masks.u8',dtype='uint8',mode='w+',shape=(n,17,15)); m[:]=rng.integers(0,64,m.shape); m.flush()
    s=object.__new__(Store); s.path=path; s.index=pl.DataFrame({'row':range(n)}); s.x=x; s.mask=m
    s.sid=np.repeat(np.arange(2),4); s.days=np.tile(np.arange(4),2); s.lookup=np.arange(n).reshape(2,4)
    s.metadata=rng.normal(size=(n,3)).astype(np.float32); s.boards=np.arange(2,dtype=np.int64)
    s.mean=np.arange(6,dtype=np.float32)/10; s.scale=np.arange(1,7,dtype=np.float32)
    return s

def test_sorted_read_restores_exact_order(tmp_path):
    s=fixture_store(tmp_path/'data'); rows=np.array([7,0,4,2,7])
    for windows in [False,True]:
        old=s.batch(rows,device='cpu',window=windows,k=3)
        new=cpu_batch(s,rows,window=windows,k=3,pin=False)
        assert all(torch.equal(a,b) for a,b in zip(old,new))

def test_low_memory_drains_to_one(monkeypatch):
    import research_reframe.l4.loading as loading
    monkeypatch.setattr(loading,'available_memory',lambda:2*2**30)
    out=[]
    with prefetch(range(8),lambda r,pin:(torch.tensor([r]),),device='cpu',pin=False) as stream:
        for value in stream: out.append(value[0].item())
    assert out==list(range(8))

def cpu_streams(monkeypatch):
    import research_reframe.l4.pilot as pilot
    original=prefetch
    def stream(*args,**kwargs):
        kwargs.update(device='cpu',pin=False)
        return original(*args,**kwargs)
    monkeypatch.setattr(pilot,'prefetch',stream)
    return pilot

def test_epoch_sampler_and_cursor_unchanged(tmp_path,monkeypatch):
    import copy
    pilot=cpu_streams(monkeypatch); store=fixture_store(tmp_path/'data')
    def run(parallel,resume=False):
        monkeypatch.setenv('L4_PARALLEL_LOADER','1' if parallel else '0')
        rng=np.random.default_rng(55); fit=np.arange(4); endpoints=np.array([1,3]); days=rng.permutation(fit); ends=rng.permutation(endpoints)
        def collect(start,stop):
            return [(step,tuple(t.clone() for t in value)) for step,value in pilot.training_batches(store,days,ends,fit,endpoints,rng,start,stop,2,2)]
        if resume:
            a=collect(0,2); state=copy.deepcopy(rng.bit_generator.state); days=days.copy(); ends=ends.copy()
            rng=np.random.default_rng(); rng.bit_generator.state=state; a+=collect(2,4)
        else: a=collect(0,4)
        return a,rng.bit_generator.state
    expected,state=run(False)
    for resumed in [False,True]:
        actual,other=run(True,resumed)
        assert other==state
        assert all(i==j and all(torch.equal(x,y) for x,y in zip(a,b)) for (i,a),(j,b) in zip(expected,actual))

def test_fine_microbatch_order(tmp_path,monkeypatch):
    from types import SimpleNamespace
    pilot=cpu_streams(monkeypatch); store=fixture_store(tmp_path/'data'); rows=np.arange(8); order=np.array([7,3,4,0,1,6,2,5])
    values=list(pilot.fine_batches(store,None,None,SimpleNamespace(size='1M'),rows,order,0,4,'F2',2,2))
    assert [p for p,s,v in values]==[0,0,4,4]
    assert np.array_equal(np.concatenate([s for p,s,v in values]),order)
    for pos,sub,value in values:
        assert all(torch.equal(a,b) for a,b in zip(value,store.batch(rows[sub],device='cpu',k=2)))

@pytest.mark.parametrize('device',['cpu','cuda'])
def test_loading_loss_and_resume_identical(tmp_path,device):
    if device=='cuda' and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    s=fixture_store(tmp_path/'data'); requests=[np.array([7,3]),np.array([2,4]),np.array([5,1]),np.array([0,6])]
    def run(parallel,interrupt=False):
        torch.manual_seed(54); torch.set_num_threads(4 if device=='cuda' else 1); model=L4().to(device); opt=model.optimizer('F0'); losses=[]
        def segment(start,end):
            nonlocal model,opt
            with prefetch(requests[start:end],lambda r,pin:cpu_batch(s,r,k=2,pin=pin),enabled=parallel,device=device,pin=device=='cuda') as stream:
                for value in stream:
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device,dtype=torch.bfloat16,enabled=device=='cuda'): loss=model(*value).float().square().mean()
                    loss.backward(); opt.step(); losses.append(loss.detach().cpu())
        if interrupt:
            segment(0,2); save(tmp_path/'resume.pt',model,opt,{'offset':2})
            model=L4().to(device); opt=model.optimizer('F0'); state=load(tmp_path/'resume.pt',model,opt); segment(state['cursor']['offset'],4)
        else: segment(0,4)
        return torch.stack(losses),{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    reference,weights=run(False)
    for interrupted in [False,True]:
        actual,other=run(True,interrupted)
        assert torch.equal(reference,actual)
        assert all(torch.equal(v,other[k]) for k,v in weights.items())

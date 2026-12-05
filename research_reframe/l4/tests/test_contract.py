import copy
import numpy as np
import pytest
import torch
from research_reframe.l4.etl import minute_slot,encode
from research_reframe.l4.model import L4,Block,intra_loss,cross_loss,CONFIGS
from research_reframe.l4.checkpoint import save,load

def test_sessions_and_missing_zero_trade():
    minute=np.r_[570,np.arange(571,691),np.arange(781,901)]
    slot=minute_slot(minute)
    assert len(np.unique(slot))==241
    assert slot[0]==0 and slot[1]==15 and slot[120]==134 and slot[121]==135 and slot[-1]==254
    assert minute_slot([569,691,780,901]).tolist()==[-1]*4
    values=np.tile([10,11,9,10,0,0],(2,1)).astype(float)
    x,m=encode(values,np.array([10,np.nan]),np.array([240,240]),np.array([240,240]))
    assert x[0,6]==1 and x[0,7]==0 and m[0]==63
    assert x[1,:4].tolist()==[0]*4 and m[1]==48

def test_future_perturbation_and_adv_excludes_t():
    import polars as pl
    amount=np.arange(1.,51.); future=amount.copy(); future[31:]*=100
    roll=lambda a: pl.Series(a).shift(1).rolling_mean(20,min_samples=20).to_numpy()
    assert roll(amount)[30]==np.mean(amount[10:30])
    assert roll(amount)[30]==roll(future)[30]
    v=np.array([[10.,11.,9.,10.,5.,50.]])
    a=encode(v,np.array([10.]),roll(amount)[30:31],np.array([100.]))
    b=encode(v,np.array([10.]),roll(future)[30:31],np.array([100.]))
    assert np.array_equal(a[0],b[0]) and np.array_equal(a[1],b[1])

@pytest.mark.parametrize('size',CONFIGS)
def test_parameter_formula(size):
    d,h,li,lc=CONFIGS[size]; model=L4(size)
    assert sum(p.numel() for p in Block(d,h).parameters())==12*d*d+13*d
    # projection 121d, positions 77d, embeddings 8d, masks 2d,
    # metadata 4d, norms 4d, scalar head d+1, shared decoder 120d+120
    assert sum(p.numel() for p in model.parameters())==(li+lc)*(12*d*d+13*d)+337*d+121

def test_all_missing_and_pretraining_gradients():
    torch.set_num_threads(2); m=L4(drop=0)
    x=torch.zeros(2,20,17,15,8); mask=torch.zeros(2,20,17,15,6,dtype=torch.bool)
    meta=torch.zeros(2,20,3); board=torch.zeros(2,20,dtype=torch.long)
    assert torch.isfinite(m(x,mask,meta,board)).all()
    mask[:]=True; x.normal_()
    loss=intra_loss(m,x[:,0],mask[:,0],meta[:,0],board[:,0])+cross_loss(m,x,mask,meta,board)
    loss.backward(); assert torch.isfinite(loss)
    assert m.intra[0].qkv.weight.grad.abs().sum()>0 and m.cross[0].qkv.weight.grad.abs().sum()>0

def test_checkpoint_exact_resume(tmp_path):
    torch.set_num_threads(2); torch.manual_seed(42)
    model=L4(); optimizer=model.optimizer('F0')
    x=torch.randn(2,2,17,15,8); mask=torch.ones(2,2,17,15,6,dtype=torch.bool); meta=torch.zeros(2,2,3); board=torch.zeros(2,2,dtype=torch.long)
    def step(m,o):
        o.zero_grad(); loss=m(x,mask,meta,board).square().mean(); loss.backward(); o.step(); return loss.detach().clone()
    step(model,optimizer); save(tmp_path/'last.pt',model,optimizer,dict(epoch=0,offset=2,permutation=[0,1,2,3]))
    expected=step(model,optimizer); weights=copy.deepcopy(model.state_dict())
    other=L4(); opt=other.optimizer('F0'); state=load(tmp_path/'last.pt',other,opt)
    actual=step(other,opt)
    assert state['cursor']['offset']==2 and torch.equal(expected,actual)
    assert all(torch.equal(v,other.state_dict()[k]) for k,v in weights.items())

def test_f1_freezes_only_daily():
    m=L4().configure('F1')
    assert not m.intra[0].qkv.weight.requires_grad and m.cross[0].qkv.weight.requires_grad

def test_actual_context_builder_is_causal(monkeypatch):
    import datetime
    import polars as pl
    from research_reframe.l4.etl import contexts
    dates=[datetime.date(2020,1,1)+datetime.timedelta(days=i) for i in range(50)]
    source=pl.DataFrame(dict(symbol=['x']*50,date=dates,day_id=np.arange(50),open=np.ones(50)*10,high=np.ones(50)*11,low=np.ones(50)*9,close=np.ones(50)*10,amount=np.arange(1.,51.),volume=np.arange(1.,51.),bars=[241]*50))
    factors=pl.DataFrame(dict(symbol=['x','x'],d=[dates[0],dates[35]],hfq_factor=[1.,2.]))
    def read(path,**kwargs): return factors if 'all.parquet' in str(path) else source
    monkeypatch.setattr(pl,'read_parquet',read)
    first=contexts()
    source=source.with_columns(pl.when(pl.col('day_id')>30).then(pl.col('close')*10).otherwise(pl.col('close')).alias('close'),pl.when(pl.col('day_id')>30).then(pl.col('amount')*10).otherwise(pl.col('amount')).alias('amount'))
    factors=factors.with_columns(pl.when(pl.col('d')>dates[30]).then(100.).otherwise(pl.col('hfq_factor')).alias('hfq_factor'))
    second=contexts()
    cols=['reference','adv','advvol','hfq_factor','action']
    assert first.select(cols).head(31).equals(second.select(cols).head(31))
    assert first['adv'][30]==np.mean(np.arange(11.,31.))
    # Frozen normalization and the actual model prediction at T are invariant.
    moments=[]; predictions=[]; model=L4(drop=0).eval()
    for frame in [first,second]:
        values=np.tile([10.,11.,9.,10.,5.,50.],(31,1))
        encoded,packed=encode(values,frame['reference'].head(31).to_numpy(),frame['adv'].head(31).to_numpy(),frame['advvol'].head(31).to_numpy())
        valid=(packed[:,None]&(1<<np.arange(6)))!=0
        moments.append(np.where(valid[:20],encoded[:20,:6],0).sum(0))
        x=torch.zeros(1,1,17,15,8); mask=torch.zeros(1,1,17,15,6,dtype=torch.bool)
        x[0,0,0,0]=torch.tensor(encoded[30],dtype=torch.float32); mask[0,0,0,0]=torch.tensor(valid[30])
        with torch.no_grad(): predictions.append(model(x,mask,torch.zeros(1,1,3),torch.zeros(1,1,dtype=torch.long)))
    assert np.array_equal(*moments) and torch.equal(*predictions)

def test_sparse_market_windows_do_not_bridge_gaps():
    from research_reframe.l4.store import Store
    s=object.__new__(Store); s.days=np.array([0,2,0,1]); s.sid=np.array([0,0,1,1])
    s.lookup=np.array([[0,-1,1],[2,3,-1]],np.int32)
    assert s.windows(np.array([1,3]),3).tolist()==[[0,-1,1],[-1,2,3]]

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_checkpoint_resume(tmp_path):
    torch.manual_seed(72); torch.cuda.manual_seed_all(72)
    model=L4().cuda(); opt=model.optimizer('F0')
    x=torch.randn(2,2,17,15,8,device='cuda'); mask=torch.ones(2,2,17,15,6,dtype=torch.bool,device='cuda'); meta=torch.zeros(2,2,3,device='cuda'); board=torch.zeros(2,2,dtype=torch.long,device='cuda')
    def step(m,o):
        o.zero_grad()
        with torch.autocast('cuda',dtype=torch.bfloat16): loss=m(x,mask,meta,board).float().square().mean()
        loss.backward(); o.step(); return loss.detach().clone()
    step(model,opt); save(tmp_path/'cuda.pt',model,opt,{'step':1})
    expected=step(model,opt); state={k:v.clone() for k,v in model.state_dict().items()}
    other=L4().cuda(); oo=other.optimizer('F0'); load(tmp_path/'cuda.pt',other,oo)
    assert torch.equal(expected,step(other,oo))
    assert all(torch.equal(v,other.state_dict()[k]) for k,v in state.items())

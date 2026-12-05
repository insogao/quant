import datetime
import numpy as np
import polars as pl
import torch
from research_reframe.l4.model import L4,intra_loss,cross_loss
from research_reframe.l4.grid_metrics import differentiable_rank_loss,daily_order,execution_mask
from research_reframe.l4.grid_E import jobs

def test_patch5_preserves_continuous_bars_and_masks():
    model=L4(patch_minutes=5)
    x=torch.arange(17*15*8).reshape(1,17,15,8).float(); mask=torch.ones(1,17,15,6,dtype=torch.bool)
    y,m=model.patches(x,mask)
    assert y.shape==(1,49,5,8) and m.shape==(1,49,5,6)
    assert torch.equal(y[:,1:].reshape(1,240,8),x[:,1:].reshape(1,240,8))
    assert torch.equal(y[:,0,0],x[:,0,0])

def test_patch5_pretraining_gradients():
    torch.set_num_threads(2); model=L4(patch_minutes=5,drop=0)
    x=torch.randn(2,3,17,15,8); m=torch.ones(2,3,17,15,6,dtype=torch.bool); meta=torch.zeros(2,3,3); board=torch.zeros(2,3,dtype=torch.long)
    loss=intra_loss(model,x[:,0],m[:,0],meta[:,0],board[:,0])+cross_loss(model,x,m,meta,board)
    loss.backward(); assert torch.isfinite(loss) and model.cross[0].qkv.weight.grad.abs().sum()>0

def test_no_scale_invariance():
    model=L4(drop=0,no_scale=True).eval(); x=torch.randn(2,17,15,8); mask=torch.ones(2,17,15,6,dtype=torch.bool); a=torch.zeros(2,3); b=a.clone(); b[:,0]=100
    with torch.no_grad(): assert torch.equal(model.daily(x,mask,a,torch.zeros(2,dtype=torch.long))[0],model.daily(x,mask,b,torch.zeros(2,dtype=torch.long))[0])

def test_rank_direction_gradient_and_day_groups():
    p=torch.tensor([1.,3.,2.,4.],requires_grad=True); y=torch.arange(4.)
    loss=differentiable_rank_loss(p,y); loss.backward(); assert torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    assert differentiable_rank_loss(y,y)<differentiable_rank_loss(-y,y)
    d=np.repeat(np.arange(3),1024); order=daily_order(d,np.random.default_rng(42))
    assert len(np.unique(order))==3072 and all(len(np.unique(d[g]))==1 for g in order.reshape(3,1024))

def test_k60_missing_history_is_masked():
    from research_reframe.l4.store import Store
    s=object.__new__(Store); s.sid=np.array([0,0]); s.days=np.array([0,2]); s.lookup=np.array([[0,-1,1]])
    w=s.windows(np.array([1]),60); assert w.shape==(1,60) and w[0,-3:].tolist()==[0,-1,1] and (w[0,:-3]==-1).all()

def test_execution_union_adjusted_reference():
    d=datetime.date(2024,1,2)
    market=pl.DataFrame(dict(symbol=['x.XSHE']*2,date=[d,d+datetime.timedelta(days=1)],day_id=[1,2],open=[10.,5.25],close=[10.,5.25],factor=[1.,2.]))
    # Previous raw close10 adjusted by 1/2 ->5; next open5.25 hits 5% union.
    assert execution_mask(market.head(1).select('symbol','date','day_id'),market).tolist()==[False]

def test_grid_has_no_10M_training():
    q=jobs(); assert len([x for x in q if x['kind']=='fine'])==11
    assert all(x.get('size','1M')=='1M' for x in q if x['kind']!='benchmark')

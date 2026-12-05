"""Frozen-weight per-call daily cache. No cache survives an optimizer update."""
import numpy as np
import torch
from .loading import cpu_batch,prefetch
from .model import masked_mse

class DailyCache:
    def __init__(self,store,model,endpoints,k=20,batch=None):
        self.store=store; self.model=model; self.k=k
        needed=np.zeros(len(store.index),bool)
        for start in range(0,len(endpoints),4096):
            ids=store.windows(endpoints[start:start+4096],k); needed[ids[ids>=0]]=True
        self.rows=np.flatnonzero(needed)
        assert np.all(store.days[self.rows]<=store.days[endpoints].max())
        lookup=np.full(len(store.index),-1,np.int32); lookup[self.rows]=np.arange(len(self.rows),dtype=np.int32)
        self.lookup=torch.from_numpy(lookup).cuda()
        self.z=torch.empty((len(self.rows),model.d),device='cuda',dtype=torch.float32)
        self.observed=torch.empty(len(self.rows),device='cuda',dtype=torch.bool)
        batch=batch or (1024 if model.d==128 else 512)
        def requests():
            for start in range(0,len(self.rows),batch): yield self.rows[start:start+batch]
        with torch.no_grad(),prefetch(requests(),lambda r,pin:cpu_batch(store,r,window=False,pin=pin)) as stream:
            for start,value in zip(range(0,len(self.rows),batch),stream):
                with torch.autocast('cuda',dtype=torch.bfloat16): z,ok=model.daily(*value)
                self.z[start:start+len(z)]=z.float(); self.observed[start:start+len(z)]=ok

    def windows(self,rows,k=None):
        ids=torch.from_numpy(self.store.windows(rows,k or self.k)).cuda()
        ok=ids>=0; local=self.lookup[ids.clamp_min(0)].clamp_min(0)
        z=self.z[local]; valid=self.observed[local]&ok
        return torch.where(ok[...,None],z,self.model.day_mask),valid

def predict(store,model,rows,k=20,batch=4096):
    if model.training: raise ValueError('Frozen inference requires model.eval()')
    with torch.no_grad():
        cache=DailyCache(store,model,rows,k); result=[]
        for start in range(0,len(rows),batch):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z,valid=cache.windows(rows[start:start+batch],k)
                result.append(model.head(model.across(z,valid)).squeeze(-1).float().cpu().numpy())
        evidence=dict(unique_stock_days=len(cache.rows),samples=len(rows),window=k,day_cache_bytes=cache.z.numel()*4,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
    return np.concatenate(result),evidence

def cached_cross_loss(store,model,cache,rows,k=20):
    b=len(rows); device=cache.z.device
    target_day=torch.randint(1,k,(b,),device=device); patch=torch.randint(1,model.token_count,(b,),device=device)
    source=target_day[:,None]+torch.arange(k-1,device=device)[None,:]-(k-1)
    original,observed=cache.windows(rows,k)
    batch=torch.arange(b,device=device)[:,None]
    history=original[batch,source.clamp_min(0)]
    valid=observed[batch,source.clamp_min(0)]&(source>=0)
    z=model.day_mask.expand(b,k,-1).clone(); z[:,:-1]=torch.where((source>=0)[...,None],history,model.day_mask)
    valid=torch.cat([valid,torch.ones(b,1,dtype=torch.bool,device=device)],1)
    target_rows=store.windows(rows,k)[np.arange(b),target_day.cpu().numpy()]
    target=cpu_batch(store,target_rows,window=False,pin=True)
    x,mask=(target[0].cuda(non_blocking=True),target[1].cuda(non_blocking=True)); x,mask=model.patches(x,mask)
    prediction=model.reconstruct(model.across(z,valid)).reshape(b,model.patch_minutes,8)
    index=torch.arange(b,device=device)
    return masked_mse(prediction[...,:6],x[index,patch,:,:6],mask[index,patch])

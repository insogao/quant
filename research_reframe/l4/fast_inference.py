"""Frozen-weight per-call daily cache. No cache survives an optimizer update."""
import hashlib
import numpy as np
import torch
from .loading import cpu_batch,prefetch
from .model import masked_mse

class DailyCache:
    def __init__(self,store,model,endpoints,k=20,batch=None):
        self.store=store; self.model=model; self.k=k
        self.capture_identity()
        needed=np.zeros(len(store.index),bool)
        for start in range(0,len(endpoints),4096):
            ids=store.windows(endpoints[start:start+4096],k); needed[ids[ids>=0]]=True
        self.rows=np.flatnonzero(needed)
        assert np.all(store.days[self.rows]<=store.days[endpoints].max())
        lookup=np.full(len(store.index),-1,np.int32); lookup[self.rows]=np.arange(len(self.rows),dtype=np.int32)
        self.lookup_cpu=lookup; self.lookup=torch.from_numpy(lookup).pin_memory().to('cuda',non_blocking=True)
        self.z=torch.empty((len(self.rows),model.d),device='cuda',dtype=torch.float32)
        self.observed=torch.empty(len(self.rows),device='cuda',dtype=torch.bool)
        batch=batch or (1024 if model.d==128 else 512)
        def requests():
            for start in range(0,len(self.rows),batch): yield self.rows[start:start+batch]
        with torch.no_grad(),prefetch(requests(),lambda r,pin:cpu_batch(store,r,window=False,pin=pin)) as stream:
            for start,value in zip(range(0,len(self.rows),batch),stream):
                with torch.autocast('cuda',dtype=torch.bfloat16): z,ok=model.daily(*value)
                self.z[start:start+len(z)]=z.float(); self.observed[start:start+len(z)]=ok
        self.assert_frozen()

    def capture_identity(self,manifest=None):
        if self.model.training: raise ValueError('Daily cache requires a frozen evaluation pass')
        names={'inp','position','session','patch_mask','day_mask','board','meta','intra','intra_norm'}
        self.encoder_versions=tuple((name,p._version) for name,p in self.model.named_parameters() if name.split('.')[0] in names)
        self.normalization_identity=hashlib.sha256(self.store.mean.tobytes()+self.store.scale.tobytes()).hexdigest()
        self.manifest_sha256=None; self.encoder_weights_sha256=None
        if manifest is not None:
            from .engineering_v2.identity import identifier,daily_weights_sha256
            self.manifest_sha256=identifier(manifest); self.encoder_weights_sha256=daily_weights_sha256(self.model)
    def assert_frozen(self):
        if self.model.training: raise ValueError('Frozen cache cannot be used in a training pass')
        names={'inp','position','session','patch_mask','day_mask','board','meta','intra','intra_norm'}
        current=tuple((name,p._version) for name,p in self.model.named_parameters() if name.split('.')[0] in names)
        if current!=self.encoder_versions: raise ValueError('Daily encoder changed since cache creation')
        if hashlib.sha256(self.store.mean.tobytes()+self.store.scale.tobytes()).hexdigest()!=self.normalization_identity: raise ValueError('Normalization changed since cache creation')

    def windows(self,rows,k=None):
        self.assert_frozen()
        ids=self.store.windows(rows,k or self.k); ok_cpu=ids>=0
        if not hasattr(self,'lookup_cpu'): self.lookup_cpu=self.lookup.cpu().numpy()
        local_cpu=self.lookup_cpu[ids.clip(0)]
        if not np.all(local_cpu[ok_cpu]>=0): raise ValueError('Valid stock-day absent from frozen daily cache')
        local=torch.from_numpy(local_cpu.clip(0).astype(np.int64)).pin_memory().to('cuda',non_blocking=True)
        ok=torch.from_numpy(ok_cpu).pin_memory().to('cuda',non_blocking=True)
        z=self.z.index_select(0,local.flatten()).reshape(*local.shape,self.z.shape[-1]); valid=self.observed.index_select(0,local.flatten()).reshape_as(local)&ok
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
    target_day=torch.randint(1,k,(b,),device=device)
    patch=torch.randint(1,model.token_count,(b,),device=device)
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
    prediction=(model.cross_query(original,observed,patch,target_day) if hasattr(model,'cross_query') else model.reconstruct(model.across(z,valid))).reshape(b,model.patch_minutes,8)
    index=torch.arange(b,device=device)
    return masked_mse(prediction[...,:6],x[index,patch,:,:6],mask[index,patch])

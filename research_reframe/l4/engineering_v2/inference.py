import numpy as np
import torch
from contextlib import nullcontext
from ..fast_inference import DailyCache as BaseCache
from .data import batches,to_device,Reader
from .timing import Timing

class DailyCache(BaseCache):
    def __init__(self,store,model,endpoints,dataset,k=20,batch=None,workers=6,reader=None,timing=None,profiler=None,manifest=None):
        self.store=store; self.model=model; self.k=k; needed=np.zeros(len(store.index),bool)
        self.capture_identity(manifest)
        for start in range(0,len(endpoints),4096):
            ids=store.windows(endpoints[start:start+4096],k); needed[ids[ids>=0]]=True
        self.rows=np.flatnonzero(needed); lookup=np.full(len(store.index),-1,np.int32); lookup[self.rows]=np.arange(len(self.rows),dtype=np.int32)
        self.lookup_cpu=lookup; self.lookup=torch.from_numpy(lookup).pin_memory().to('cuda',non_blocking=True); self.z=torch.empty((len(self.rows),model.d),device='cuda'); self.observed=torch.empty(len(self.rows),device='cuda',dtype=torch.bool)
        batch=batch or (4096 if model.d==128 else 2048)
        timing=timing or Timing()
        requests=[dict(kind='day',rows=self.rows[i:i+batch]) for i in range(0,len(self.rows),batch)]
        with torch.no_grad(),(nullcontext(reader) if reader is not None else Reader(dataset,workers,1)) as active:
            offset=0
            for item in timing.items(active.iter(requests)):
                value=timing.cuda('host_to_device',lambda:to_device(item))
                with torch.autocast('cuda',dtype=torch.bfloat16): z,valid=timing.cuda('daily_forward',lambda:model.daily(*value))
                self.z[offset:offset+len(z)]=z.float(); self.observed[offset:offset+len(z)]=valid; offset+=len(z)
                if profiler is not None: profiler.step()
        self.assert_frozen()

def predict(store,model,rows,dataset,k=20,workers=6,reader=None,profiler=None,manifest=None):
    if model.training: raise ValueError('Inference requires eval mode')
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        timing=Timing(); cache=DailyCache(store,model,rows,dataset,k,workers=workers,reader=reader,timing=timing,profiler=profiler,manifest=manifest); result=[]
        for start in range(0,len(rows),4096):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z,valid=timing.cuda('gpu_window_gather',lambda:cache.windows(rows[start:start+4096])); out=timing.cuda('cross_forward',lambda:model.head(model.across(z,valid)).squeeze(-1).float())
                result.append(out.cpu().numpy())
                if profiler is not None: profiler.step()
        metadata=dict(unique_days=len(cache.rows),cache_bytes=cache.z.numel()*4,cache_manifest_sha256=cache.manifest_sha256,encoder_weights_sha256=cache.encoder_weights_sha256,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),phase_seconds=timing.result(),timing_note='CPU wait/read overlap GPU events; do not sum as disjoint wall-clock fractions')
    return np.concatenate(result),metadata

"""Raw profiler traces plus synchronized phase timers; validation-only inputs."""
import argparse,contextlib,json,shutil,subprocess,threading,time
from pathlib import Path
import numpy as np
import torch
from ..common import CODE,DATA,write_json,budget
from ..grid_E import get_store
from ..model import L4,intra_loss,cross_loss
from ..loading import prefetch
from .data import PackedDataset,prepare_arrays,batches,to_device
from .model import EngineeringL4

DEST=CODE/'engineering_v2/results'
CASES=['intra_train','cross_train','ssl_val','F0_train','F0_val','F1_train','F1_val','F2_train','F2_val']

class Monitor:
    def __init__(self): self.values=[]; self.stop=threading.Event()
    def __enter__(self):
        command=shutil.which('nvidia-smi')
        def run():
            while not self.stop.is_set():
                if command:
                    result=subprocess.run([command,'--query-gpu=utilization.gpu,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True)
                    try: self.values.append([float(v) for v in result.stdout.strip().splitlines()[0].split(',')])
                    except (ValueError,IndexError): pass
                self.stop.wait(.25)
        self.thread=threading.Thread(target=run,daemon=True); self.thread.start(); return self
    def __exit__(self,*args): self.stop.set(); self.thread.join()

def gpu_phase(name,fn,times):
    torch.cuda.synchronize(); begin=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
    with torch.profiler.record_function(name):
        begin.record(); result=fn(); end.record(); end.synchronize()
    times[name]+=begin.elapsed_time(end)/1000
    return result

@contextlib.contextmanager
def source(dataset,requests,version):
    if version=='before':
        dataset.open()
        if requests[0]['kind']=='cache': dataset.read_cache(requests[0]['rows'],requests[0]['cache'])
        def read(request,pin):
            item=dataset.__getitems__([request]); return tuple(t.pin_memory() for t in item['value'])+(torch.tensor(item['read_seconds']),)
        with prefetch(requests,read,device='cpu',pin=False) as iterator:
            yield (dict(value=item[:-1],read_seconds=float(item[-1])) for item in iterator)
    else:
        with batches(dataset,requests,workers=6,prefetch_factor=2) as iterator: yield iterator

def make_cache(store,model,rows,dataset,dest):
    from .inference import DailyCache
    dest.mkdir(parents=True,exist_ok=True)
    model.eval()
    with torch.no_grad(): cache=DailyCache(store,model,rows,dataset,workers=6)
    for name,a in [('z',cache.z.cpu().numpy()),('observed',cache.observed.cpu().numpy()),('lookup',cache.lookup.cpu().numpy())]:
        with (dest/(name+'.npy')).open('wb') as f: np.save(f,a)
    del cache; torch.cuda.empty_cache()

def run_case(version,size,case,store,micro_override=None):
    raise RuntimeError('Retired engineering_v1 entry point; use engineering_v2.grid after independent review, or engineering_v2.production_profile')

def main():
    raise RuntimeError('Retired engineering_v1 entry point; use engineering_v2.grid after independent review, or engineering_v2.production_profile')

if __name__=='__main__':
    raise SystemExit('Archived per-microstep diagnostic only. Production profiling uses engineering_v2.speed_trial -> engine.train (logical batch 1024).')

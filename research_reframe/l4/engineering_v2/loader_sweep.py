"""D9 measured standard DataLoader configuration under process-tree budget."""
import gc,time
from dataclasses import replace
import numpy as np
import torch
from .config import Config
from .data import Reader,to_device
from .model import EngineeringL4
from .resources import Monitor
from ..common import write_json

def sweep(store,dataset,path):
    torch.manual_seed(40); model=EngineeringL4().cuda().eval(); records=[]
    # Stock-major contiguous chunks; sufficiently many to expose loader stalls.
    rows=np.flatnonzero(store.days<800); n=1024
    requests=[dict(kind='day',rows=rows[i*n:(i+1)*n]) for i in range(48)]
    with torch.no_grad():
        for workers in [0,2,4,6]:
            for factor in [1,2]:
                with Monitor() as monitor,Reader(dataset,workers,factor) as reader:
                    begin=time.perf_counter(); iterator=iter(reader.iter(requests)); warm=0
                    for _ in range(8):
                        with torch.autocast('cuda',dtype=torch.bfloat16): model.daily(*to_device(next(iterator)))
                    torch.cuda.synchronize(); startup=time.perf_counter()-begin; start=time.perf_counter()
                    for item in iterator:
                        with torch.autocast('cuda',dtype=torch.bfloat16): model.daily(*to_device(item))
                    torch.cuda.synchronize(); seconds=time.perf_counter()-start
                record=dict(workers=reader.selected,requested_workers=workers,prefetch_factor=factor,seconds=seconds,startup_seconds=startup,samples_per_second=(len(requests)-8)*n/seconds,**monitor.result()); records.append(record)
                print('LOADER',{k:v for k,v in record.items() if k!='gpu_state_samples'},flush=True); gc.collect()
    eligible=[r for r in records if r['peak_incremental_tree_rss']<=4*2**30 and r['minimum_system_available']>=3*2**30]
    if not eligible: raise MemoryError('No loader configuration meets 4 GiB / 3 GiB gates')
    selected=max(eligible,key=lambda r:r['samples_per_second']); result=dict(records=records,selected=selected)
    write_json(path,result); del model; torch.cuda.empty_cache(); return selected

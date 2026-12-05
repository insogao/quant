"""One physical-microbatch trace; full logical-1024 production updates unchanged."""
import gc,json
from pathlib import Path
import numpy as np
import torch
from ..common import CODE,write_json,attempt
from ..grid_E import get_store
from .model import EngineeringL4
from .config import Config
from .data import PackedDataset,prepare_arrays,Reader
from .plan import make_requests,request
from .engine import train
from .resources import Monitor,enforce_tree_limit

class Bounded:
    def __init__(self,prof): self.prof=prof; self.captured=False; self.active=False; self.training=False; self.steps=0
    def start(self):
        if torch.cuda.is_initialized(): torch.cuda.synchronize()
        self.prof.__enter__(); self.active=True; self.captured=True
    def close(self):
        if self.active:
            if torch.cuda.is_initialized(): torch.cuda.synchronize()
            self.prof.__exit__(None,None,None); self.active=False
    def microstep(self,cursor,req):
        self.training=True
        if req['logical']==3 and req['last'] and not self.captured: self.start()
    def step(self):
        if self.training: self.close()
        else:
            self.steps+=1
            if self.steps==3: self.start()
            elif self.steps==4: self.close()

def main():
    torch.set_num_threads(1); store=get_store(); prepare_arrays(store); tr=store.supervised('train').head(20*1024)
    cfg=Config(size='10M',day_micro=512,workers=0,dtype='float16'); dataset=PackedDataset(store.mean,store.scale,'float16')
    base=make_requests(store,tr['row'].to_numpy(),cfg,'fine',targets=tr['target'].to_numpy()); requests=[]
    for old in base:
        core=old['rows'][old['core']]
        for offset in range(0,len(core),32):
            r=request(store,core[offset:offset+32],'fine',target=old['target'][offset:offset+32]); r.update(logical=old['logical'],total=old['total'],last=old['last'] and offset+32>=len(core),objective='fine',repeat_daily=True); requests.append(r)
    root=CODE/'engineering_v2/results/bounded_probe'; root.mkdir(parents=True,exist_ok=True)
    attempt('started','engineering_v2_bounded_profiler',scope='engineering_hardening',test_access=False)
    for mode in ['F0','F2']:
        folder=root/mode; folder.mkdir(exist_ok=True)
        if (folder/'result.json').exists(): continue
        torch.manual_seed(cfg.seed); model=EngineeringL4('10M').cuda(); opt=model.optimizer(mode)
        def export(prof):
            prof.export_chrome_trace(str(folder/'trace_bounded.json'))
            ops=[dict(op=e.key,count=e.count,cpu_us=e.self_cpu_time_total,gpu_us=getattr(e,'self_device_time_total',0),flops=e.flops or 0) for e in prof.key_averages()]
            write_json(folder/'operators_bounded.json',ops)
            (folder/'operators_bounded.txt').write_text(prof.key_averages().table(sort_by='self_device_time_total',row_limit=60),encoding='utf8')
        with Reader(dataset,0,1) as reader,Monitor() as monitor:
            prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],on_trace_ready=export,record_shapes=True,with_flops=True)
            bounded=Bounded(prof)
            try: result=train(model,opt,reader,requests,profiler=bounded)
            finally: bounded.close()
        result.update(**monitor.result()); enforce_tree_limit()
        if result['peak_tree_rss']>=12*2**30: raise MemoryError('Bounded profiler exceeded tree limit')
        write_json(folder/'result.json',result); print('BOUNDED',mode,result['seconds'],result['peak_tree_rss']/2**30,flush=True)
        del model,opt; gc.collect(); torch.cuda.empty_cache()
    attempt('completed','engineering_v2_bounded_profiler',scope='engineering_hardening',test_access=False)
if __name__=='__main__': main()

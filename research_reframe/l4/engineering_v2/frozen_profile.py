"""Profile full frozen F1 cache construction and validation, no grid/selection."""
import gc,os,time
import numpy as np
import torch
from ..common import CODE,write_json,attempt
from ..grid_E import get_store
from .model import EngineeringL4
from .data import Reader,PackedDataset,prepare_arrays
from .production_profile import profile
from .resources import Monitor,enforce_tree_limit
from .engine import evaluate_ssl
from .plan import make_requests
from .config import Config
from . import cache

class ProfileReader:
    def __init__(self,reader,profiler): self.reader=reader; self.profiler=profiler
    def iter(self,*args,**kwargs):
        for item in self.reader.iter(*args,**kwargs):
            yield item
            self.profiler.step()

def main():
    root=CODE/'engineering_v2/results/frozen_final'; root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1); store=get_store(); prepare_arrays(store)
    tr=store.supervised('train'); va=store.supervised('valid'); dataset=PackedDataset(store.mean,store.scale,'float16')
    job='engineering_v2_full_frozen_profile'; attempt('started',job,scope='engineering_hardening',test_access=False)
    for size in ['1M','10M']:
        folder=root/size; folder.mkdir(exist_ok=True)
        if (folder/'result.json').exists(): continue
        torch.manual_seed(20261128); model=EngineeringL4(size).cuda().eval(); result={}
        with Reader(dataset,workers=2,prefetch_factor=1) as reader:
            _,held=store.split_pretrain()
            cfg=Config(size=size,day_micro=1024 if size=='1M' else 512,dtype='float16',workers=2,prefetch_factor=1)
            requests=make_requests(store,held,cfg,'pre',endpoint_set=store.endpoints(held),shuffle=False)
            with Monitor() as monitor,profile(folder/'ssl_validation') as prof:
                detail=evaluate_ssl(model,ProfileReader(reader,prof),requests)
            result['ssl_validation']=dict(**detail,**monitor.result()); del requests
            with Monitor() as monitor,profile(folder/'build') as prof:
                detail=cache.build(store,model,np.concatenate([tr['row'].to_numpy(),va['row'].to_numpy()]),ProfileReader(reader,prof),folder/'cache',batch=2048 if size=='1M' else 1024)
            result['build']=dict(**detail,**monitor.result())
            with Monitor() as monitor,profile(folder/'validation') as prof:
                _,detail=cache.predict(model,ProfileReader(reader,prof),va['row'].to_numpy(),folder/'cache')
            result['validation']=dict(**detail,**monitor.result())
        write_json(folder/'result.json',dict(size=size,stages=result,test_access=False,selection=False,power_mode=os.environ.get('L4_POWER_MODE')))
        print('FROZEN_DONE',size,{k:v['seconds'] for k,v in result.items()},flush=True)
        del model; gc.collect(); torch.cuda.empty_cache(); enforce_tree_limit()
    attempt('completed',job,scope='engineering_hardening',test_access=False,result_file=str(root))
if __name__=='__main__': main()

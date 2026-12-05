"""Read-only replay of a committed Stage F cursor in a fresh CUDA process."""
import argparse,json,math,os,time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from ..common import write_json,sha256
from ..checkpoint import load
from ..grid_E import get_store
from .config import TrialConfig
from .data import PackedDataset,Reader
from .model import EngineeringL4
from .plan import make_requests
from .identity import RunManifest,verify,request_plan_sha256
from .engine import train

def main():
    p=argparse.ArgumentParser();p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path);p.add_argument('--updates',type=int,default=0);a=p.parse_args()
    if os.environ.get('CUDA_LAUNCH_BLOCKING')!='1': raise ValueError('Replay requires CUDA_LAUNCH_BLOCKING=1')
    torch.set_num_threads(1)
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=False);verify(state,state['manifest_sha256'])
    cfg=TrialConfig(**state['manifest']['config']);cursor=state['cursor'];manifest=RunManifest(state['manifest'])
    store=get_store(cfg.fold);tr=store.supervised('train',cfg.horizon,cfg.fold)
    requests=make_requests(store,tr['row'].to_numpy(),replace(cfg,seed=cfg.seed+cursor['epoch']),'fine',targets=tr['target'].to_numpy())
    if request_plan_sha256(requests)!=cursor['plan_sha256']: raise ValueError('Replay sampler identity mismatch')
    for r in requests:
        for key in ['windows','core','ends']:
            v=r[key];floor=-1 if key=='windows' else 0
            if np.any(v<floor) or np.any(v>=len(r['rows'])): raise ValueError('Out of bounds '+key)
        if np.any(r['rows']<0) or np.any(r['rows']>=len(store.index)): raise ValueError('Global row out of bounds')
        if len(r['rows'])>cfg.day_micro: raise ValueError('Microbatch exceeds unique-day bound')
    end=len(requests)
    if a.updates:
        ends=[i+1 for i in range(cursor['offset'],len(requests)) if requests[i]['last']]
        end=ends[min(a.updates,len(ends))-1]
    model=EngineeringL4(cfg.size,patch_minutes=cfg.patch_minutes,no_scale=cfg.no_scale).cuda();opt=model.optimizer(cfg.mode)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg.epochs*math.ceil(len(tr)/cfg.logical_batch))
    load(a.checkpoint,model,opt,scheduler,manifest=manifest);del state
    print('REPLAY',dict(epoch=cursor['epoch'],start=cursor['offset'],end=end,total=len(requests)),flush=True)
    begin=time.perf_counter();commits=[]
    def committed(offset,stats):
        commits.append(offset)
        print('REPLAY_COMMIT',offset,stats['optimizer_steps'],flush=True)
    with Reader(PackedDataset(store.mean,store.scale,'float16',nrows=len(store.index)),cfg.workers,cfg.prefetch_factor) as reader:
        result=train(model,opt,reader,requests[:end],start=cursor['offset'],scheduler=scheduler,commit=committed,accumulated=cursor['active'],diagnostic=True)
    write_json(a.output,dict(passed=True,checkpoint_sha256=sha256(a.checkpoint),manifest_sha256=manifest.digest(),epoch=cursor['epoch'],start=cursor['offset'],end=end,total_requests=len(requests),committed_offsets=commits,seconds=time.perf_counter()-begin,result=result,CUDA_LAUNCH_BLOCKING=1,index_assertions=True,fused_adamw=opt.param_groups[0]['fused'],research_state_written=False))

if __name__=='__main__':main()

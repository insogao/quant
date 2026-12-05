"""Serial, restartable 1M-only grid; 10M is restricted to 200-step benchmarks."""
import argparse,json,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
from . import pilot
from .common import CODE,DATA,OUT,attempt as base_attempt,write_json,sha256,budget
from .model import L4
from .checkpoint import load

ROOT=CODE/'runs/grid_E'

def journal(status,job,**fields):
    # Stable identity across restarts; exactly one started event per logical job.
    history=[json.loads(s) for s in (OUT/'research_log/attempts.jsonl').read_text(encoding='utf8').splitlines()]
    prior=[r for r in history if r.get('scope')=='grid_E' and r.get('job')==job]
    if status=='completed' and any(r['status']=='completed' for r in prior): return
    if status=='started' and any(r['status']=='started' for r in prior):
        if prior[-1]['status'] not in ['failed','completed']:
            base_attempt('failed',job,scope='grid_E',attempt_id='grid_E:'+job,error='Previous process interrupted before terminal event; resuming committed checkpoint')
        status='resumed'
    base_attempt(status,job,scope='grid_E',attempt_id='grid_E:'+job,**fields)

def get_store(fold=2025):
    store=pilot.Store(fold=fold); norm=json.loads((DATA/f'normalization_{fold}.json').read_text())
    store.mean=np.array(norm['mean'],np.float32); store.scale=np.array(norm['scale'],np.float32)
    return store

def jobs():
    tasks=[dict(job='benchmark_10M',kind='benchmark')]
    for fraction in [.25,.5,1.]:
        pre=f'pre_{int(fraction*100)}'
        tasks.append(dict(job=pre,kind='pretrain',coverage=fraction))
        for mode in ['F1','F2']: tasks.append(dict(job=f'{pre}_{mode}',kind='fine',pre=pre,mode=mode))
    tasks.append(dict(job='F0',kind='fine',mode='F0'))
    for name in ['no_scale','patch5']:
        tasks.append(dict(job=f'pre_{name}',kind='pretrain',coverage=1.,no_scale=name=='no_scale',patch_minutes=5 if name=='patch5' else 15))
        tasks.append(dict(job=name,kind='fine',pre=f'pre_{name}',mode='F1',no_scale=name=='no_scale',patch_minutes=5 if name=='patch5' else 15))
    tasks += [dict(job='K60',kind='fine',pre='pre_100',mode='F1',k=60),dict(job='rank_loss',kind='fine',pre='pre_100',mode='F1',rank_loss=True)]
    return tasks

def benchmark(store,out):
    raise RuntimeError('Retired engineering_v1 entry point; use engineering_v2.grid after independent review, or engineering_v2.production_profile')

def work(spec):
    raise RuntimeError('Retired engineering_v1 entry point; use engineering_v2.grid after independent review, or engineering_v2.production_profile')

def run():
    raise RuntimeError('Retired engineering_v1 entry point; use engineering_v2.grid after independent review, or engineering_v2.production_profile')

if __name__=='__main__':
    if (CODE/'engineering_v1_paused.json').exists():
        raise SystemExit('engineering_v1 superseded; grid launch blocked pending engineering_v2 review')
    a=argparse.ArgumentParser(); a.add_argument('--job'); args=a.parse_args()
    if args.job:
        spec=next(s for s in jobs() if s['job']==args.job)
        try:
            from .process_lock import exclusive
            with exclusive(ROOT/'GPU.lock'): work(spec)
        except BaseException:
            name=spec['job']+('_pretrain' if spec['kind']=='pretrain' else '_'+spec['mode'] if spec['kind']=='fine' else '')
            journal('failed',name,error=traceback.format_exc()); raise
    else: run()

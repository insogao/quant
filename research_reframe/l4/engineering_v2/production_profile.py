"""Final diagnostic: same production engine and logical batch for both paths.

Reference repeats independent daily forwards using the same loader/runtime;
it isolates daily sharing, not every historical v1 engineering difference.
No research selection, grid, or test labels. Default 20 committed updates.
"""
import argparse,gc,json,math,os,time,zipfile
from contextlib import nullcontext,contextmanager
from dataclasses import replace
import numpy as np
import torch
from ..common import CODE,write_json,attempt,sha256
from ..grid_E import get_store
from .config import Config
from .data import Reader,PackedDataset,prepare_arrays
from .model import EngineeringL4
from .plan import make_requests,request
from .engine import train,evaluate_ssl
from .resources import Monitor,enforce_tree_limit
from .inference import predict
from . import cache

@contextmanager
def profile(folder):
    folder.mkdir(parents=True,exist_ok=True)
    def export(p):
        p.export_chrome_trace(str(folder/'trace_bounded.json'))
        events=[dict(op=e.key,count=e.count,cpu_us=e.self_cpu_time_total,gpu_us=getattr(e,'self_device_time_total',0),flops=e.flops or 0) for e in p.key_averages()]
        write_json(folder/'operators_bounded.json',events)
        (folder/'operators_bounded.txt').write_text(p.key_averages().table(sort_by='self_device_time_total',row_limit=70),encoding='utf8')
    from .bounded_probe import Bounded
    prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],on_trace_ready=export,record_shapes=True,with_flops=True)
    bounded=Bounded(prof)
    try: yield bounded
    finally: bounded.close()

def main():
    a=argparse.ArgumentParser(); a.add_argument('--steps',type=int,default=20); a.add_argument('--timing-only',action='store_true'); args=a.parse_args()
    root=CODE/('engineering_v2/results/production_timing' if args.timing_only else 'engineering_v2/results/production_final_r2'); root.mkdir(parents=True,exist_ok=True)
    class NoProfiler:
        def step(self): pass
    context=lambda folder:nullcontext(NoProfiler()) if args.timing_only else profile(folder)
    if not (root/'source_snapshot.zip').exists():
        with zipfile.ZipFile(root/'source_snapshot.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(CODE.rglob('*.py')): z.write(p,p.relative_to(CODE).as_posix())
    torch.set_num_threads(1); store=get_store(); prepare_arrays(store)
    tr=store.supervised('train'); va=store.supervised('valid'); rows=tr['row'].to_numpy()[:args.steps*1024]
    fit,held=store.split_pretrain(); fit=fit[:args.steps*1024]; held=held[:args.steps*1024]
    job='engineering_v2_final_production_diagnostic'
    attempt('started',job,scope='engineering_hardening',test_access=False,power_mode=os.environ.get('L4_POWER_MODE'))
    results=[]
    for size in ['1M','10M']:
        for path in ['repeat_reference','shared']:
            folder=root/size/path; folder.mkdir(parents=True,exist_ok=True)
            dtype='float16'; dataset=PackedDataset(store.mean,store.scale,dtype)
            cfg=Config(size=size,workers=2,prefetch_factor=1,dtype=dtype,day_micro=1024 if size=='1M' else 512,power_mode=os.environ.get('L4_POWER_MODE','unspecified'))
            with Reader(dataset,cfg.workers,cfg.prefetch_factor) as reader:
                for phase in ['intra','cross','F0','F2','F1']:
                    dest=folder/phase; dest.mkdir(exist_ok=True)
                    if (dest/'result.json').exists(): results.append(json.loads((dest/'result.json').read_text())); continue
                    torch.manual_seed(cfg.seed); model=EngineeringL4(size).cuda(); opt=model.optimizer('F0' if phase in ['intra','cross'] else phase)
                    if phase=='F1':
                        cp=CODE/f'engineering_v2/results/speed_S_quiet_final/{size}/F1_cache'
                        requests=cache.requests(store,rows,tr['target'].to_numpy()[:len(rows)],cp,cfg)
                    else:
                        requests=make_requests(store,fit if phase in ['intra','cross'] else rows,cfg,'pre' if phase in ['intra','cross'] else 'fine',endpoint_set=store.endpoints(fit) if phase in ['intra','cross'] else None,targets=None if phase in ['intra','cross'] else tr['target'].to_numpy()[:len(rows)])
                        if path=='repeat_reference':
                            flags=np.zeros(len(store.index),bool); flags[store.endpoints(fit)]=True
                            bounded=[]; maximum=128 if size=='1M' else 32
                            for old in requests:
                                core=old['rows'][old['core']]
                                for offset in range(0,len(core),maximum):
                                    r=request(store,core[offset:offset+maximum],old['objective'],flags,None if 'target' not in old else old['target'][offset:offset+maximum])
                                    r.update(logical=old['logical'],total=old['total'],last=old['last'] and offset+maximum>=len(core),objective=old['objective'],cross_total=old['cross_total'])
                                    bounded.append(r)
                            requests=bounded
                        for req in requests:
                            if phase in ['intra','cross']: req['pre_component']=phase
                            if path=='repeat_reference': req['repeat_daily']=True
                    with Monitor() as monitor,context(dest) as prof:
                        result=train(model,opt,reader,requests,profiler=prof,diagnostic=False)
                    result.update(size=size,path=path,phase=phase,logical_batch=1024,scope='short production-loop diagnostic; not a full-epoch budget',**monitor.result())
                    result.update(configuration=json.loads(cfg.canonical()),configuration_sha256=cfg.digest(),reference_max_windows=(128 if size=='1M' else 32) if path=='repeat_reference' else None,profiler_enabled=not args.timing_only)
                    write_json(dest/'result.json',result); results.append(result)
                    print('PROFILE_DONE',size,path,phase,result['seconds'],flush=True)
                    if path=='shared' and phase=='F2':
                        model.eval(); start=time.perf_counter()
                        with Monitor() as mon,context(folder/'full_validation') as prof:
                            _,detail=predict(store,model,va['row'].to_numpy(),dataset,reader=reader,profiler=prof)
                        write_json(folder/'full_validation/result.json',{**detail,**mon.result(),'seconds':time.perf_counter()-start,'rows':len(va)})
                    if path=='shared' and phase=='cross':
                        validation=make_requests(store,held,cfg,'pre',endpoint_set=store.endpoints(held),shuffle=False)
                        with Monitor() as mon: detail=evaluate_ssl(model,reader,validation)
                        write_json(folder/'ssl_validation.json',dict(**detail,**mon.result()))
                    del model,opt,requests; gc.collect(); torch.cuda.empty_cache(); enforce_tree_limit()
                if path=='shared' and not (folder/'full_validation/result.json').exists():
                    import time as clock
                    partial=folder/'full_validation'
                    if partial.exists(): partial.rename(folder/f'full_validation.uncommitted.{clock.time_ns()}')
                    torch.manual_seed(cfg.seed); model=EngineeringL4(size).cuda().eval(); start=time.perf_counter()
                    with Monitor() as mon,context(folder/'full_validation') as prof:
                        _,detail=predict(store,model,va['row'].to_numpy(),dataset,reader=reader,profiler=prof)
                    write_json(folder/'full_validation/result.json',{**detail,**mon.result(),'seconds':time.perf_counter()-start,'rows':len(va),'fixed_seed':cfg.seed})
                    del model; gc.collect(); torch.cuda.empty_cache()
    write_json(root/'summary.json',dict(results=results,test_access=False,protocol='v1 random d plus D4',note='Before/reference uses same F16 loader and fused optimizer; isolates repeated daily computation. Historical v1 traces are separate, not used for speedup ratios.'))
    attempt('completed',job,scope='engineering_hardening',result_file=str(root/'summary.json'),test_access=False)

if __name__=='__main__': main()

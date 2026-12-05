import json,shutil,subprocess,threading,time
import numpy as np
import torch
from .loading import prefetch,cpu_batch
from .common import CODE,write_json,budget
from .model import L4
from . import pilot

def run(store):
    path=CODE/'runs/grid_E/loading_benchmark.json'
    if path.exists(): return json.loads(path.read_text())
    pilot.attempt('started','loading_200_steps')
    pilot.seed(); rows=store.supervised('train')['row'].to_numpy(); model=L4().cuda(); opt=model.optimizer('F0')
    initial_rss=budget()['rss_gib']; rss=[]; errors=[]
    samples=[]; stop=threading.Event(); command=shutil.which('nvidia-smi')
    def sample():
        while not stop.is_set():
            try: rss.append(budget()['rss_gib'])
            except BaseException as e: errors.append(str(e)); stop.set(); return
            if command:
                p=subprocess.run([command,'--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
                try: samples.append(float(p.stdout.strip().splitlines()[0]))
                except (ValueError,IndexError): pass
            stop.wait(.5)
    monitor=threading.Thread(target=sample,daemon=True); monitor.start(); torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    def requests():
        for i in range(200): yield rows[(i*128+np.arange(128))%len(rows)]
    with prefetch(requests(),lambda r,pin:cpu_batch(store,r,pin=pin)) as stream:
        for value in stream:
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16): loss=model(*value).float().square().mean()
            loss.backward(); opt.step()
    torch.cuda.synchronize(); seconds=time.perf_counter()-start; stop.set(); monitor.join()
    if errors: raise RuntimeError(errors)
    incremental=max(rss,default=initial_rss)-initial_rss
    assert incremental<=4, 'Parallel loader exceeded 4 GiB additional working set'
    speed=25600/seconds
    result=dict(steps=200,batch=128,workers=4,depth=3,seconds=seconds,samples_per_second=speed,tokens_per_second=speed*340,baseline_hot_samples_per_second=2542.886627290168,ratio=speed/2542.886627290168,gpu_utilization_mean=float(np.mean(samples)) if samples else None,gpu_utilization_range=[min(samples),max(samples)] if samples else None,peak_reserved=torch.cuda.max_memory_reserved(),memory_policy='depth reduced to1 below3GiB available; request shapes bounded, less than4GiB incremental CPU memory')
    result.update(baseline_cpu_rss_gib=initial_rss,maximum_sampled_cpu_rss_gib=max(rss,default=initial_rss),incremental_cpu_rss_gib=incremental)
    write_json(path,result); pilot.attempt('completed','loading_200_steps',**result); pilot.seed(); return result

def compare(store,path=None,version='initial'):
    path=path or CODE/'runs/grid_E/loading_hot_comparison.json'
    if path.exists(): return json.loads(path.read_text())
    job='loading_hot_comparison_200_'+version
    pilot.attempt('started',job)
    rows=store.supervised('train')['row'].to_numpy(); results=[]
    # First run warms exactly these keys; next two runs compare like-for-like.
    for label,enabled in [('warmup',True),('sorted_serial_hot',False),('sorted_parallel_hot',True)]:
        pilot.seed(); model=L4().cuda(); opt=model.optimizer('F0'); torch.cuda.synchronize(); start=time.perf_counter()
        def requests():
            for i in range(200): yield rows[(i*128+np.arange(128))%len(rows)]
        with prefetch(requests(),lambda r,pin:cpu_batch(store,r,pin=pin),enabled=enabled) as stream:
            for value in stream:
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16): loss=model(*value).float().square().mean()
                loss.backward(); opt.step()
        torch.cuda.synchronize(); seconds=time.perf_counter()-start
        results.append(dict(label=label,steps=200,seconds=seconds,samples_per_second=25600/seconds))
        del model,opt,value,loss; torch.cuda.empty_cache()
    result=dict(results=results,baseline_stage_D_hot=2542.886627290168,policy='same keys, model seed, optimizer and microbatch128; explicit warmup; no utilization subprocess polling during timed windows')
    result['loader_version']=version
    write_json(path,result); pilot.attempt('completed',job,**result); pilot.seed(); return result

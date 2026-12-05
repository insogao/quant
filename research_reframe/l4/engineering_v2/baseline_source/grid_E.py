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

def get_store():
    store=pilot.Store(); norm=json.loads((DATA/'normalization_2025.json').read_text())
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
    rows=store.supervised('train')['row'].to_numpy(); results=[]
    for batch in [64,128]:
        pilot.seed(); model=L4('10M').cuda(); opt=model.optimizer('F0'); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
        try:
            for step in range(200):
                ix=rows[(step*batch+np.arange(batch))%len(rows)]; opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16): loss=model(*store.batch(ix)).float().square().mean()
                loss.backward(); opt.step()
            torch.cuda.synchronize(); seconds=time.perf_counter()-start
            rec=dict(batch=batch,steps=200,seconds=seconds,samples_per_second=200*batch/seconds,tokens_per_second=200*batch*340/seconds,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
        except torch.cuda.OutOfMemoryError:
            rec=dict(batch=batch,steps=200,status='OOM',peak_reserved=torch.cuda.max_memory_reserved())
        results.append(rec); print(rec,flush=True)
        del model,opt; torch.cuda.empty_cache(); store.remap()
    eligible=[r for r in results if 'samples_per_second' in r and r['peak_reserved']<6.5*2**30]
    if not eligible: raise RuntimeError('Neither requested microbatch satisfies reserved <6.5 GiB')
    selected=max(eligible,key=lambda r:r['samples_per_second'])
    old=json.loads((CODE/'budget.json').read_text())['10M']; old_speed=754.1776373929093
    budget_table={k:v*old_speed/selected['samples_per_second'] for k,v in old.items()}
    return dict(results=results,selected=selected,effective_batch=1024,accumulation=1024//selected['batch'],projected_10M_hours=budget_table,projection='scaled from stage-D budget using measured throughput; 10M training grid not run')

def work(spec):
    out=ROOT/spec['job']; out.mkdir(parents=True,exist_ok=True)
    if (out/'done.json').exists(): return
    config=out/'config.json'
    descriptor=dict(spec=spec,normalization_sha256=sha256(DATA/'normalization_2025.json'),data_manifest_sha256=sha256(DATA/'store/manifest.json'))
    if config.exists(): assert json.loads(config.read_text())==descriptor
    else: write_json(config,descriptor)
    pilot.attempt=journal; pilot.seed(); store=get_store(); kind=spec['kind']
    if kind!='benchmark':
        loader_version=__import__('hashlib').sha256((sha256(CODE/'loading.py')+sha256(CODE/'fast_inference.py')).encode()).hexdigest()[:12]
        verified=ROOT/f'loader_verified_{loader_version}.json'
        if not verified.exists():
            with (ROOT/f'loader_verified_{loader_version}.log').open('a',encoding='utf8') as testlog:
                subprocess.run([sys.executable,'-X','utf8','-m','pytest',str(CODE/'tests'),'D:/quant/research_reframe/tests','-q'],stdout=testlog,stderr=subprocess.STDOUT,check=True)
            write_json(verified,dict(loading_sha256=sha256(CODE/'loading.py'),inference_sha256=sha256(CODE/'fast_inference.py'),tests='full suite including CUDA/BF16 bitwise loss/weights/resume and frozen-inference IC equivalence'))
        hot=ROOT/f'loading_hot_{loader_version}.json'
        if not hot.exists():
            from .loader_benchmark import compare
            compare(store,path=hot,version=loader_version)
        pilot.seed()
    if kind=='benchmark':
        journal('started',spec['job']); result=benchmark(store,out); journal('completed',spec['job'],**result)
    elif kind=='pretrain':
        pilot.pretrain(store,out,steps=0,batch=512 if spec.get('patch_minutes')==5 else 1024,coverage=spec['coverage'],patch_minutes=spec.get('patch_minutes',15),no_scale=spec.get('no_scale',False))
        result=json.loads((out/'pretrain.json').read_text())
    else:
        if not (ROOT/'loading_benchmark.json').exists():
            with (ROOT/'loading_verification.log').open('a',encoding='utf8') as testlog:
                subprocess.run([sys.executable,'-X','utf8','-m','pytest',str(CODE/'tests'),'D:/quant/research_reframe/tests','-q'],stdout=testlog,stderr=subprocess.STDOUT,check=True)
            from .loader_benchmark import run as measure_loading
            measure_loading(store)
        elif not (ROOT/'loading_hot_comparison.json').exists():
            with (ROOT/'loading_stream_verification.log').open('a',encoding='utf8') as testlog:
                subprocess.run([sys.executable,'-X','utf8','-m','pytest',str(CODE/'tests'),'D:/quant/research_reframe/tests','-q'],stdout=testlog,stderr=subprocess.STDOUT,check=True)
            from .loader_benchmark import compare
            compare(store)
        pilot.seed()
        model=L4('1M',patch_minutes=spec.get('patch_minutes',15),no_scale=spec.get('no_scale',False)).cuda()
        pre=ROOT/spec['pre'] if 'pre' in spec else None
        if pre: model.load_state_dict(torch.load(pre/'pretrain_best.pt',map_location='cpu',weights_only=False)['model'])
        # Cache is shared only by identical frozen daily encoders. K/rank ablations
        # reuse pre_100_F1's daily cache, without generating duplicate embeddings.
        cache_dir=ROOT/(spec['pre']+'_F1') if spec['job'] in ['K60','rank_loss'] else out
        cache_dir.mkdir(parents=True,exist_ok=True)
        cache,observed=pilot.cache_daily(store,model,cache_dir) if spec['mode']=='F1' else (None,None)
        result=pilot.finetune(store,model,out,cache,observed,mode=spec['mode'],epochs=8,k=spec.get('k',20),rank_loss=spec.get('rank_loss',False))
        best=max(result['validation'],key=lambda r:r['ic'])
        result['best']=best; result['delta_L3Rank']=best['ic']-.10560
        result['pretrain_validation_loss']=json.loads((pre/'pretrain.json').read_text())['self_supervised_validation_loss'] if pre else None
    name=spec['job']+('_pretrain' if kind=='pretrain' else '_'+spec['mode'] if kind=='fine' else '')
    journal('completed',name,**result)
    write_json(out/'done.json',dict(spec=spec,result=result))

def run():
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'all_done.json').exists():
        print('1M grid already completed; no GPU jobs started.',flush=True); return
    for spec in jobs():
        out=ROOT/spec['job']; out.mkdir(parents=True,exist_ok=True)
        if (out/'done.json').exists(): continue
        print('START',spec,flush=True)
        with (out/'stdout.log').open('a',encoding='utf8') as log,(out/'stderr.log').open('a',encoding='utf8') as err:
            code=subprocess.run([sys.executable,'-X','utf8','-u','-m','research_reframe.l4.grid_E','--job',spec['job']],stdout=log,stderr=err).returncode
        if code:
            # Keep failed job in place; restarting this driver resumes its checkpoint.
            raise RuntimeError(f'Job {spec["job"]} failed ({code}); inspect its stderr.log')
    from .grid_report import main
    main()
    write_json(ROOT/'all_done.json',dict(status='completed',stopped_before='10M training grid'))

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

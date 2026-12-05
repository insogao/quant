"""S-stage one-epoch engineering measurements. NEVER launches a research grid."""
import argparse,copy,gc,json,math,os,sys,time,traceback
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from ..common import CODE,DATA,write_json,sha256,attempt,budget
from ..grid_E import get_store
from ..checkpoint import save,Periodic
from ...ranking_v2 import daily_ic
from .config import Config
from .data import PackedDataset,prepare_arrays,Reader
from .plan import make_requests
from .model import EngineeringL4
from .engine import train,evaluate_ssl
from .resources import Monitor
from .loader_sweep import sweep
from .inference import predict
from . import cache

DEST=CODE/'engineering_v2/results'/os.environ.get('L4_S_OUTPUT','speed_S_r2')

def scored(va,pred):
    daily=daily_ic(va['day_id'].to_numpy(),pred,va['truth'].to_numpy())
    return float(daily['ic'].mean()),daily

def train_stage(name,folder,config,store,model,optimizer,reader,requests):
    path=folder/(name+'.json')
    if path.exists(): raise RuntimeError('Completed speed stage must not be silently retrained')
    periodic=Periodic(); manifest=config.canonical(); last=folder/(name+'_last.pt'); begin=time.perf_counter()
    def checkpoint(cursor,steps):
        if periodic.due(): save(last,model,optimizer,dict(offset=cursor,optimizer_steps=steps),config=manifest,engineering_only=True)
    traces=folder/name; traces.mkdir(exist_ok=True)
    def trace_ready(prof):
        target=traces/f'trace_{prof.step_num}.json'; prof.export_chrome_trace(str(target))
        events=[dict(op=e.key,count=e.count,cpu_us=e.self_cpu_time_total,gpu_us=getattr(e,'self_device_time_total',0),flops=e.flops or 0) for e in prof.key_averages()]
        write_json(traces/f'operators_{prof.step_num}.json',events)
        trace=json.loads(target.read_text())
        kernels=[e for e in trace['traceEvents'] if e.get('cat')=='kernel']
        gpu_us=sum(e['dur'] for e in kernels)
        write_json(traces/f'summary_{prof.step_num}.json',dict(counted_flops=sum(e['flops'] for e in events),kernel_only_busy_us=gpu_us,kernel_count=len(kernels),counted_busy_tflops=sum(e['flops'] for e in events)/max(gpu_us,1)/1e6,note='Kernel-only durations, excluding duplicate GPU annotations/operator times. GEMM/operator-counted FLOPs omit fused SDPA FLOPs.',attention_ops=[e['op'] for e in events if 'attention' in e['op']]))
        (traces/f'operators_{prof.step_num}.txt').write_text(prof.key_averages().table(sort_by='self_device_time_total',row_limit=80),encoding='utf8')
    torch.cuda.reset_peak_memory_stats()
    with Monitor() as monitor,torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],schedule=torch.profiler.schedule(wait=2,warmup=1,active=2,repeat=1),on_trace_ready=trace_ready,record_shapes=True,with_flops=True) as profiler:
        result=train(model,optimizer,reader,requests,checkpoint=checkpoint,profiler=profiler)
    save(last,model,optimizer,dict(offset=len(requests),epoch=1,phase='train_complete'),config=manifest,engineering_only=True)
    result.update(wall_including_checkpoint_seconds=time.perf_counter()-begin)
    result.update(monitor.result())
    write_json(path,result); print(config.size,name,json.dumps({k:v for k,v in result.items() if k!='gpu_state_samples'}),flush=True); return result

def run_size(size,store,dataset,selected):
    folder=DEST/size; folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists(): return json.loads((folder/'result.json').read_text())
    config=Config(size=size,workers=selected['workers'],prefetch_factor=selected['prefetch_factor'],day_micro=1024 if size=='1M' else 512,dtype=dataset.dtype,power_mode=os.environ.get('L4_POWER_MODE','unspecified'))
    write_json(folder/'config.json',dict(config=json.loads(config.canonical()),sha256=config.digest(),source_sha256={str(p.relative_to(CODE)):sha256(p) for p in sorted(CODE.rglob('*.py'))}))
    torch.set_num_threads(1); torch.manual_seed(config.seed); np.random.seed(config.seed)
    tr=store.supervised('train'); va=store.supervised('valid'); trainrows=tr['row'].to_numpy(); validrows=va['row'].to_numpy()
    fit,held=store.split_pretrain(); endpoints=store.endpoints(fit); held_ends=store.endpoints(held)
    print('PLAN',size,'pretraining days',len(fit),'held',len(held),'fine',len(tr),'validation',len(va),flush=True)
    job=f'engineering_v2_{DEST.name}_{size}'; attempt('started',job,scope='engineering_speed',protocol='v1.1',test_access=False,selection=False,power_mode=config.power_mode)
    model=EngineeringL4(size).cuda(); opt=model.optimizer('F0'); stats={}; begin=time.perf_counter()
    with Reader(dataset,config.workers,config.prefetch_factor) as reader:
        requests=make_requests(store,fit,config,'pre',endpoint_set=endpoints)
        print('PLAN_READY',size,'pretrain',len(requests),flush=True)
        stats['pretrain']=train_stage('pretrain',folder,config,store,model,opt,reader,requests); del requests
        requests=make_requests(store,held,config,'pre',endpoint_set=held_ends,shuffle=False)
        with Monitor() as monitor: stats['ssl_validation']=evaluate_ssl(model,reader,requests)
        stats['ssl_validation'].update(monitor.result()); del requests
        pretrained={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; del opt; gc.collect()
        opt=model.optimizer('F2'); requests=make_requests(store,trainrows,config,'fine',targets=tr['target'].to_numpy())
        print('PLAN_READY',size,'F2',len(requests),flush=True)
        stats['F2_train']=train_stage('F2_train',folder,config,store,model,opt,reader,requests); del requests
        model.eval(); t=time.perf_counter()
        with Monitor() as monitor: predictions,detail=predict(store,model,validrows,dataset,reader=reader)
        score,daily=scored(va,predictions); daily.write_parquet(folder/'F2_daily_validation_ic.parquet')
        stats['F2_validation']={'seconds':time.perf_counter()-t,'ic_sanity_only':score,**detail,**monitor.result()}; print('F2_VALID',size,{k:v for k,v in stats['F2_validation'].items() if k!='gpu_state_samples'},flush=True)
        del opt; model.load_state_dict(pretrained); opt=model.optimizer('F1'); torch.cuda.empty_cache()
        t=time.perf_counter()
        with Monitor() as monitor: stats['F1_build_cache']=cache.build(store,model,np.concatenate([trainrows,validrows]),reader,folder/'F1_cache',batch=2048 if size=='1M' else 1024)
        stats['F1_build_cache'].update(wall_seconds=time.perf_counter()-t,**monitor.result())
        requests=cache.requests(store,trainrows,tr['target'].to_numpy(),folder/'F1_cache',config)
        stats['F1_train']=train_stage('F1_train',folder,config,store,model,opt,reader,requests); del requests
        with Monitor() as monitor: predictions,detail=cache.predict(model,reader,validrows,folder/'F1_cache')
        score,daily=scored(va,predictions); daily.write_parquet(folder/'F1_daily_validation_ic.parquet')
        stats['F1_validation']=dict(**detail,ic_sanity_only=score,**monitor.result())
    result=dict(size=size,config=json.loads(config.canonical()),config_sha256=config.digest(),stages=stats,total_seconds=time.perf_counter()-begin,parameter_count=sum(p.numel() for p in model.parameters()),loader_adaptations=reader.adaptations,test_access=False,selection=False)
    write_json(folder/'result.json',result); attempt('completed',job,scope='engineering_speed',result_file=str(folder/'result.json'),test_access=False)
    del model,opt; gc.collect(); torch.cuda.empty_cache(); return result

def main():
    a=argparse.ArgumentParser(); a.add_argument('--size',choices=['1M','10M']); args=a.parse_args()
    DEST.mkdir(parents=True,exist_ok=True); gate=json.loads((CODE/'engineering_v2/storage_gate.json').read_text()); dtype=gate['default_dtype']
    store=get_store(); prepare_arrays(store); dataset=PackedDataset(store.mean,store.scale,dtype)
    selected_path=DEST/'loader_sweep.json'
    selected=json.loads(selected_path.read_text())['selected'] if selected_path.exists() else sweep(store,dataset,selected_path)
    for size in ([args.size] if args.size else ['1M','10M']): run_size(size,store,dataset,selected)

if __name__=='__main__':
    try: main()
    except Exception:
        attempt('failed','engineering_v2_S',scope='engineering_speed',error=traceback.format_exc()); raise

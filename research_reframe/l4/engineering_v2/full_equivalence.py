"""D8: full 2024 validation, repeated versus deduplicated daily encoding.

The reference repeats every window-day but chunks its independent daily encoder
to bound memory; its bidirectional cross encoder is identical to v1 forward.
No deduplication in the reference. Frozen parameters, no labels outside 2024.
"""
import gc,json,math,time,traceback
from pathlib import Path
import numpy as np
import torch
from ...ranking_v2 import daily_ic
from ..common import CODE,DATA,write_json,sha256,attempt
from ..grid_E import get_store
from .data import PackedDataset,prepare_arrays,Reader,to_device
from .model import EngineeringL4
from .inference import predict
from .resources import Monitor

DEST=CODE/'engineering_v2/results/full_equivalence'

def ic(va,pred): return float(daily_ic(va['day_id'].to_numpy(),pred,va['truth'].to_numpy())['ic'].mean())

@torch.no_grad()
def repeated(store,model,rows,dataset,folder):
    model.eval(); output=[]; counts=0; start=time.perf_counter()
    with Reader(dataset,workers=2,prefetch_factor=1) as reader:
        for begin in range(0,len(rows),4096):
            batch=rows[begin:begin+4096]; ids=store.windows(batch,20); flat=ids.ravel(); zs=[]; os=[]
            requests=[dict(kind='day',rows=flat[i:i+4096]) for i in range(0,len(flat),4096)]
            for item in reader.iter(requests):
                with torch.autocast('cuda',dtype=torch.bfloat16): z,seen=model.daily(*to_device(item))
                zs.append(z); os.append(seen); counts+=len(z)
            z=torch.cat(zs).reshape(len(batch),20,-1); seen=torch.cat(os).reshape(len(batch),20)
            with torch.autocast('cuda',dtype=torch.bfloat16): p=model.head(model.across(z,seen)).squeeze(-1)
            output.append(p.float().cpu().numpy())
            if begin%(4096*25)==0: print('REPEATED',model.patch_minutes,begin,len(rows),round(time.perf_counter()-start,1),flush=True)
    torch.cuda.synchronize(); return np.concatenate(output),dict(seconds=time.perf_counter()-start,daily_encoder_visits=counts,rows=len(rows))

def run(store,va,patch):
    folder=DEST/f'patch{patch}'; folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists(): return
    torch.manual_seed(20261128); model=EngineeringL4('1M',patch_minutes=patch).cuda().eval()
    if patch==15:
        checkpoint=CODE/'engineering_v2/results/speed_S_quiet_final/1M/F2_train_last.pt'
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
    else:
        checkpoint=folder/'fixed_seed_checkpoint.pt'
        if checkpoint.exists(): model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
        else:
            with checkpoint.open('xb') as f: torch.save(dict(model=model.state_dict(),patch_minutes=5,seed=20261128,engineering_only=True,selection=False),f)
    job=f'engineering_v2_D8_patch{patch}'; attempt('started',job,scope='engineering_hardening',test_access=False,checkpoint_sha256=sha256(checkpoint))
    dataset=PackedDataset(store.mean,store.scale,'float16'); rows=va['row'].to_numpy()
    oldpath=folder/'repeated_predictions.npy'
    if oldpath.exists():
        old=np.load(oldpath); old_detail=json.loads((folder/'repeated_measurement.json').read_text())
    else:
        with Monitor() as monitor: old,old_detail=repeated(store,model,rows,dataset,folder)
        old_detail.update(monitor.result()); np.save(oldpath,old); write_json(folder/'repeated_measurement.json',old_detail)
    # Profiler samples both cache construction and the cross encoder, while
    # timing the FULL validation call including building its unique-day cache.
    needed=np.zeros(len(store.index),bool)
    for i in range(0,len(rows),4096):
        ids=store.windows(rows[i:i+4096],20); needed[ids[ids>=0]]=True
    daily_steps=math.ceil(int(needed.sum())/4096)
    action=torch.profiler.ProfilerAction
    def schedule(step):
        if step in [2,daily_steps]: return action.WARMUP
        if step in [3,daily_steps+1]: return action.RECORD
        if step in [4,daily_steps+2]: return action.RECORD_AND_SAVE
        return action.NONE
    def export(prof):
        prof.export_chrome_trace(str(folder/f'trace_{prof.step_num}.json'))
        events=[dict(op=e.key,count=e.count,cpu_us=e.self_cpu_time_total,gpu_us=getattr(e,'self_device_time_total',0),flops=e.flops or 0) for e in prof.key_averages()]
        write_json(folder/f'operators_{prof.step_num}.json',events)
        (folder/f'operators_{prof.step_num}.txt').write_text(prof.key_averages().table(sort_by='self_device_time_total',row_limit=60),encoding='utf8')
    start=time.perf_counter()
    with Reader(dataset,workers=2,prefetch_factor=1) as reader,Monitor() as monitor,torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],schedule=schedule,on_trace_ready=export,record_shapes=True,with_flops=True) as profiler:
        new,detail=predict(store,model,rows,dataset,reader=reader,profiler=profiler)
    detail.update(seconds=time.perf_counter()-start,**monitor.result()); np.save(folder/'deduplicated_predictions.npy',new)
    maximum=float(np.max(np.abs(old-new))); difference=abs(ic(va,old)-ic(va,new))
    result=dict(patch_minutes=patch,rows=len(rows),days=va['day_id'].n_unique(),checkpoint_sha256=sha256(checkpoint),old_ic=ic(va,old),new_ic=ic(va,new),absolute_daily_ic_difference=difference,maximum_absolute_prediction_difference=maximum,bf16_rtol=.016,bf16_atol=.004,old=old_detail,new=detail,test_access=False)
    np.testing.assert_allclose(old,new,rtol=.016,atol=.004); assert difference<1e-4,result
    result['passed']=True; write_json(folder/'result.json',result); attempt('completed',job,scope='engineering_hardening',result_file=str(folder/'result.json'),ic_difference=difference,test_access=False)
    print('FULL_EQUIVALENCE',patch,maximum,difference,flush=True); del model; gc.collect(); torch.cuda.empty_cache()

def main():
    torch.set_num_threads(1); store=get_store(); prepare_arrays(store); va=store.supervised('valid')
    for patch in [15,5]: run(store,va,patch)

if __name__=='__main__':
    try: main()
    except Exception:
        attempt('failed','engineering_v2_D8',scope='engineering_hardening',error=traceback.format_exc()); raise

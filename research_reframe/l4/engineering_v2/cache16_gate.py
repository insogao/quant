"""Engineering checkpoint only: existing F32 cache vs F16, full 2024."""
import json,time,shutil
from pathlib import Path
import numpy as np
import torch
from ..common import CODE,DATA,write_json,sha256,attempt,budget
from ..grid_E import get_store
from ...ranking_v2 import daily_ic
from .model import EngineeringL4
from .data import Reader,PackedDataset,prepare_arrays
from .resources import Monitor,enforce_tree_limit
from .cache import predict

def main():
    folder=CODE/'engineering_v2/results/cache16_gate'; folder.mkdir(parents=True,exist_ok=True)
    reference=CODE/'engineering_v2/results/speed_S_quiet_final/1M/F1_cache'
    checkpoint=reference.parent/'pretrain_last.pt'; destination=DATA/'engineering_v2/cache16_gate'
    if (folder/'result.json').exists(): return
    attempt('started','engineering_cache16_gate',scope='engineering_hardening',protocol='v1.2',test_access=False,selection=False)
    x=np.load(reference/'z.npy',mmap_mode='r'); budget(x.size*2+40*2**20)
    destination.mkdir(parents=True,exist_ok=True)
    for name in ['lookup.npy','observed.npy']:
        path=destination/name
        if not path.exists():
            with (reference/name).open('rb') as source,path.open('xb') as target: shutil.copyfileobj(source,target)
        if sha256(path)!=sha256(reference/name): raise ValueError('Conversion index/mask differs')
    path=destination/'z.npy'
    if path.exists(): raise FileExistsError('Uncommitted engineering conversion retained; use a new destination')
    y=np.lib.format.open_memmap(path,mode='w+',dtype=np.float16,shape=x.shape); maximum=0.
    for start in range(0,len(x),65536):
        original=np.array(x[start:start+65536]); converted=original.astype(np.float16)
        if not np.isfinite(converted).all(): raise ValueError('Cache F16 overflow')
        y[start:start+len(original)]=converted; maximum=max(maximum,float(np.max(np.abs(original-converted.astype(np.float32)))))
        y.flush()
    y._mmap.close(); x._mmap.close()
    torch.set_num_threads(1); model=EngineeringL4('1M').cuda().eval()
    state=torch.load(checkpoint,map_location='cpu',weights_only=False); model.load_state_dict(state['model']); del state
    store=get_store(); prepare_arrays(store); va=store.supervised('valid'); rows=va['row'].to_numpy(); data=PackedDataset(store.mean,store.scale,'float16')
    result={}; predictions={}
    with Reader(data,2,1) as reader:
        for name,path in [('float32',reference),('float16',destination)]:
            with Monitor() as monitor: pred,detail=predict(model,reader,rows,path)
            daily=daily_ic(va['day_id'].to_numpy(),pred,va['truth'].to_numpy()); daily.write_parquet(folder/(name+'_daily_ic.parquet'))
            predictions[name]=pred; result[name]=dict(ic=float(daily['ic'].mean()),**detail,**monitor.result())
    delta=abs(result['float32']['ic']-result['float16']['ic']); assert delta<1e-4,delta
    payload=dict(passed=True,absolute_daily_ic_difference=delta,tolerance=1e-4,rows=len(va),days=va['day_id'].n_unique(),checkpoint_sha256=sha256(checkpoint),reference_cache_sha256=sha256(reference/'z.npy'),converted_cache_sha256=sha256(destination/'z.npy'),maximum_cache_absolute_error=maximum,maximum_prediction_absolute_error=float(np.max(np.abs(predictions['float32']-predictions['float16']))),results=result,test_access=False,selection=False,uses_v12_research_results=False)
    write_json(folder/'result.json',payload); attempt('completed','engineering_cache16_gate',scope='engineering_hardening',protocol='v1.2',test_access=False,result_file=str(folder/'result.json'))
    enforce_tree_limit(); print('CACHE16_GATE',delta,flush=True)

if __name__=='__main__': main()

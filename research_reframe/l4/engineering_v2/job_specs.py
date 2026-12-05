"""The reviewed 1M H5 research queue, descriptions only (no execution)."""
from dataclasses import replace,asdict
import json,os
from pathlib import Path
from .config import TrialConfig

def jobs(base=None):
    gate=Path(__file__).resolve().parent/'storage_gate.json'
    dtype=json.loads(gate.read_text()).get('default_dtype','float32') if gate.exists() else 'float32'
    base=base or TrialConfig(dtype=dtype,workers=4,prefetch_factor=2,day_micro=1024,power_mode=os.environ.get('L4_POWER_MODE','unspecified'))
    result=[]
    for fraction in [.25,.5,1.]:
        pre=f'pre_{int(100*fraction)}'
        result.append(dict(job=pre,config=replace(base,kind='pretrain',mode='F0',epochs=3,coverage=fraction)))
        for mode in ['F1','F2']: result.append(dict(job=f'{pre}_{mode}',pretrained=pre,config=replace(base,mode=mode,coverage=fraction)))
    result.append(dict(job='F0',config=replace(base,mode='F0')))
    result.append(dict(job='random_frozen_F1',config=replace(base,mode='F1',random_frozen=True)))
    for name,changes in [('no_scale',dict(no_scale=True)),('patch5',dict(patch_minutes=5))]:
        pre='pre_'+name
        result.append(dict(job=pre,config=replace(base,kind='pretrain',mode='F0',epochs=3,**changes)))
        result.append(dict(job=name,pretrained=pre,config=replace(base,mode='F1',**changes)))
    result.append(dict(job='K60',pretrained='pre_100',config=replace(base,mode='F1',window=60)))
    result.append(dict(job='rank_loss',pretrained='pre_100',config=replace(base,mode='F1',rank_loss=True)))
    for seed in [20261129,20261130]:
        suffix=f'_s{seed}'; parent='pre_100'+suffix
        result.append(dict(job=parent,config=replace(base,seed=seed,kind='pretrain',mode='F0',epochs=3)))
        for mode in ['F1','F2']: result.append(dict(job='pre_100_'+mode+suffix,pretrained=parent,config=replace(base,seed=seed,mode=mode)))
        result.append(dict(job='F0'+suffix,config=replace(base,seed=seed,mode='F0')))
        result.append(dict(job='random_frozen_F1'+suffix,config=replace(base,seed=seed,mode='F1',random_frozen=True)))
    for item in result: item['config'].validate_research()
    return result

def serializable(base=None):
    return [{**{k:v for k,v in item.items() if k!='config'},'config':asdict(item['config'])} for item in jobs(base)]

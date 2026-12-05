"""Capacity-only preflight; no outcomes, predictions or research scores read."""
import json,shutil
import polars as pl
from ..common import DATA,CODE,write_json
from ..access import public_scan
from .job_specs import jobs

def estimate(root=None):
    root=root or CODE/'runs/grid_E_v12'; groups={}
    for spec in jobs():
        cfg=spec['config']
        if cfg.kind!='fine' or cfg.mode!='F1': continue
        key=spec.get('pretrained',f'random_{cfg.seed}_{cfg.patch_minutes}_{cfg.no_scale}')
        groups.setdefault(key,[]).append(spec['job'])
    rows=public_scan(DATA/'store/index.parquet').filter(pl.col('date').dt.year()<2025).select(pl.len()).collect().item()
    total_rows=public_scan(DATA/'store/index.parquet').select(pl.len()).collect().item()
    per_cache=rows*(128*2+1)+total_rows*4+4096
    needed=0; reused=[]
    for key,names in groups.items():
        existing=False
        for name in names:
            binding=root/name/'cache_binding.json'
            if binding.exists():
                path=__import__('pathlib').Path(json.loads(binding.read_text())['cache_path'])
                if (path/'identity.json').exists(): existing=True
        if existing: reused.append(key)
        else: needed+=per_cache
    # Conservative headroom for both model+optimizer snapshots and all logs,
    # composition artifacts, manifests and report files. No deletion assumed.
    needed+=2*2**30
    free=shutil.disk_usage(DATA).free; margin=20*2**30
    return dict(passed=free-needed>=margin,free_bytes=free,additional_bytes=needed,reserve_bytes=margin,remaining_bytes=free-needed,shortfall_bytes=max(0,needed+margin-free),distinct_encoder_upper_bound=len(groups),cache_groups=groups,reused_groups=reused,rows_per_cache=rows,bytes_per_f16_cache=per_cache,test_access=False)

def require_capacity(root=None):
    result=estimate(root)
    if not result['passed']: raise RuntimeError(f"Disk gate failed; retain 20 GiB, shortfall {result['shortfall_bytes']/2**30:.2f} GiB; no files deleted")
    return result

if __name__=='__main__':
    result=require_capacity(); write_json(CODE/'engineering_v2/results/shared_disk_gate.json',result)
    print('DISK_GATE',result['distinct_encoder_upper_bound'],result['additional_bytes']/2**30,result['remaining_bytes']/2**30,flush=True)

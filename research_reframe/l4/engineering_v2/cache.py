"""Frozen F1 daily vectors: streamed to a separate memmap, never whole-RAM."""
import time,json,os
from pathlib import Path
import numpy as np
import torch
from .data import to_device
from ..common import write_json,sha256,budget,DATA,CODE
from .identity import bind,verify,identifier,daily_weights_sha256,RunManifest

def shared_identity(model,run_manifest):
    run=run_manifest.to_dict(); content=run['content_identity']; data=run['data']
    def file_digest(suffix):
        matches=[value for name,value in content['files'].items() if name.replace('\\','/').endswith(suffix)]
        if len(matches)!=1: raise ValueError('Missing/ambiguous verified cache input: '+suffix)
        return matches[0]
    return RunManifest(dict(schema='frozen-daily-content-cache-v1',encoder_sha256=daily_weights_sha256(model),inputs=dict(tokens=file_digest('tokens.f16'),mask=file_digest('masks.u8'),index=data['index_sha256'],normalization=data['normalization_sha256']),transform=dict(version='daily-eval-bf16-fp32norm-f16disk-v1',implementation={name:sha256(CODE/name) for name in ['model.py','engineering_v2/data.py','engineering_v2/cache.py']},torch=str(torch.__version__),cuda=torch.version.cuda,fold=run['config']['fold'],coverage='all index rows with date.year < fold; complete history for any K',dtype='float16')))

def shared_location(model,run_manifest):
    identity=shared_identity(model,run_manifest)
    return DATA/'engineering_v2/f1_shared'/identity.digest(),identity

def validate(path,manifest,model=None,verify_content=True):
    path=Path(path); document=json.loads((path/'identity.json').read_text(encoding='utf8')); verify(document,manifest)
    if model is not None and document['daily_weights_sha256']!=daily_weights_sha256(model): raise ValueError('Frozen encoder weights do not match cache identity')
    if verify_content:
        for name,digest in document['files'].items():
            if sha256(path/name)!=digest: raise ValueError('Frozen cache content digest mismatch: '+name)
    if document.get('manifest',{}).get('schema')=='frozen-daily-content-cache-v1':
        array=np.load(path/'z.npy',mmap_mode='r'); dtype=str(array.dtype); array._mmap.close()
        if dtype!='float16': raise ValueError('Shared cache storage precision mismatch')
    return document

@torch.no_grad()
def build(store,model,endpoints,reader,path,batch=2048,k=20,manifest=None,dtype='float32',all_rows=None):
    if manifest is not None and manifest.to_dict().get('schema')=='frozen-daily-content-cache-v1' and dtype!='float16': raise ValueError('Shared cache must use float16 storage')
    path=Path(path)
    if path.exists() and manifest is not None:
        if (path/'identity.json').exists():
            validate(path,manifest,model); return json.loads((path/'build.json').read_text())
        marker=path/'building.json'
        if not marker.exists(): raise FileExistsError('Unowned/incompatible cache directory: '+str(path))
        verify(json.loads(marker.read_text()),manifest)
        # Retain an interrupted cache under an explicit sibling archive name.
        parent=path.parent.resolve(); abandoned=path.with_name(path.name+f'.uncommitted.{time.time_ns()}')
        if path.resolve().parent!=parent or abandoned.resolve().parent!=parent: raise ValueError('Unsafe cache archive target')
        path.rename(abandoned)
    path.mkdir(parents=True,exist_ok=False); start=time.perf_counter(); model.eval()
    weights=daily_weights_sha256(model) if manifest is not None else None
    if manifest is not None: bind(path/'building.json',manifest,builder='l4-engineering-v2-frozen-cache',daily_weights_sha256=weights)
    if all_rows is None:
        needed=np.zeros(len(store.index),bool)
        for i in range(0,len(endpoints),4096):
            ids=store.windows(endpoints[i:i+4096],k); needed[ids[ids>=0]]=True
        rows=np.flatnonzero(needed)
    else: rows=np.asarray(all_rows,dtype=np.int64)
    width=np.dtype(dtype).itemsize; budget(len(rows)*(model.d*width+1)+len(store.index)*4)
    lookup=np.full(len(store.index),-1,np.int32); lookup[rows]=np.arange(len(rows),dtype=np.int32)
    np.save(path/'lookup.npy',lookup)
    z=np.lib.format.open_memmap(path/'z.npy',mode='w+',dtype=dtype,shape=(len(rows),model.d))
    observed=np.lib.format.open_memmap(path/'observed.npy',mode='w+',dtype=bool,shape=(len(rows),))
    requests=[dict(kind='day',rows=rows[i:i+batch]) for i in range(0,len(rows),batch)]; offset=0
    for step,item in enumerate(reader.iter(requests)):
        with torch.autocast('cuda',dtype=torch.bfloat16): vectors,valid=model.daily(*to_device(item))
        converted=vectors.float().cpu().numpy().astype(dtype)
        if not np.isfinite(converted).all(): raise ValueError('Frozen cache storage overflow/nonfinite output')
        z[offset:offset+len(vectors)]=converted; observed[offset:offset+len(vectors)]=valid.cpu().numpy(); offset+=len(vectors)
        if step%50==49:
            z.flush(); observed.flush(); z._mmap.close(); observed._mmap.close()
            z=np.load(path/'z.npy',mmap_mode='r+'); observed=np.load(path/'observed.npy',mmap_mode='r+')
    z.flush(); observed.flush(); z._mmap.close(); observed._mmap.close(); torch.cuda.synchronize()
    result=dict(seconds=time.perf_counter()-start,unique_days=len(rows),dtype=dtype,cache_bytes=len(rows)*(width*model.d+1)+len(lookup)*4)
    write_json(path/'build.json',result)
    if manifest is not None:
        if daily_weights_sha256(model)!=weights: raise ValueError('Encoder changed during frozen cache build')
        files={name:sha256(path/name) for name in ['z.npy','observed.npy','lookup.npy']}
        bind(path/'identity.json',manifest,daily_weights_sha256=weights,files=files,rows=len(rows),dimension=model.d,window=k)
    return result

def requests(store,keys,targets,path,config,manifest=None):
    from .plan import block_order
    if getattr(config,'rank_loss',False):
        from ..grid_metrics import daily_order
        order=np.asarray(keys)[daily_order(store.days[keys],np.random.default_rng(config.seed))]
    else: order=np.random.default_rng(config.seed).permutation(np.asarray(keys))
    mapping=np.full(len(store.index),-1,np.int32); mapping[keys]=np.arange(len(keys)); result=[]
    for start in range(0,len(order),config.logical_batch):
        rows=order[start:start+config.logical_batch]
        result.append(dict(kind='latent',objective='frozen',rows=rows,cache=str(path),k=getattr(config,'window',20),rank_loss=getattr(config,'rank_loss',False),target=targets[mapping[rows]],count=len(rows),total=len(rows),last=True,logical=start//config.logical_batch))
        if manifest is not None: result[-1]['cache_manifest_sha256']=identifier(manifest)
    return result

@torch.no_grad()
def predict(model,reader,rows,path,batch=4096,k=20,manifest=None):
    model.eval(); out=[]; start=time.perf_counter()
    if manifest is not None: validate(path,manifest,model,verify_content=False)
    requests=[dict(kind='cache',rows=rows[i:i+batch],cache=str(path),k=k) for i in range(0,len(rows),batch)]
    if manifest is not None:
        for request in requests: request['cache_manifest_sha256']=identifier(manifest)
    for item in reader.iter(requests):
        z,seen,valid=to_device(item)
        with torch.autocast('cuda',dtype=torch.bfloat16): p=model.head(model.across(torch.where(valid[...,None],z,model.day_mask),seen)).squeeze(-1)
        out.append(p.float().cpu().numpy())
    torch.cuda.synchronize(); return np.concatenate(out),dict(seconds=time.perf_counter()-start,rows=len(rows))

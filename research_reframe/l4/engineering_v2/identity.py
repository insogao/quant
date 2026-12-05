"""Canonical immutable identities for runs, checkpoints, caches and done files."""
import hashlib,json,platform,sys
from dataclasses import asdict,dataclass
from pathlib import Path
import numpy as np
import polars as pl
import torch
from ..common import CODE,DATA,OUT,sha256,write_json

def canonical(value): return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def digest(value): return hashlib.sha256(canonical(value).encode('utf8')).hexdigest()

@dataclass(frozen=True,init=False)
class RunManifest:
    text:str
    def __init__(self,value): object.__setattr__(self,'text',canonical(value))
    def digest(self): return hashlib.sha256(self.text.encode('utf8')).hexdigest()
    def to_dict(self): return json.loads(self.text)

def identifier(manifest):
    if isinstance(manifest,RunManifest): return manifest.digest()
    if isinstance(manifest,str): return manifest
    return digest(manifest)

def verify(document,manifest):
    expected=identifier(manifest)
    if document.get('manifest_sha256')!=expected: raise ValueError('Run manifest identity mismatch; refusing resume/reuse')
    if 'manifest' in document and digest(document['manifest'])!=expected: raise ValueError('Corrupt canonical manifest')

def bind(path,manifest,**fields):
    value=dict(manifest_sha256=identifier(manifest),manifest=manifest.to_dict() if isinstance(manifest,RunManifest) else manifest,**fields)
    path=Path(path)
    if path.exists():
        old=json.loads(path.read_text(encoding='utf8')); verify(old,manifest)
        return old
    write_json(path,value); return value

def build(config,job,pretrained=None):
    cfg=asdict(config); fold=cfg.get('fold',2025); horizon=cfg.get('horizon',5); dtype=cfg.get('dtype','float32')
    source={p.relative_to(CODE).as_posix():sha256(p) for p in sorted(CODE.rglob('*.py'))}
    reused={name:sha256(OUT/name) for name in ['dataset.py','benchmark.py','ranking_v2.py','decision_v2.py']}
    norm=DATA/f'normalization_{fold}.json'
    value=dict(schema='l4-run-manifest-v1',engineering='engineering_v2',protocol='v1.1',job=job,config=cfg,code=source,reused_modules=reused,architecture='shared independent daily encoder; unchanged bidirectional per-sample 20-day cross encoder',target='v1 uniform target day d in [1,19]; right-aligned strict past; D4 patch position/session query',pretrained_sha256=sha256(pretrained) if pretrained else None,data=dict(dtype=dtype,store_manifest_sha256=sha256(DATA/('engineering_v2/store16/manifest.json' if dtype=='float16' else 'store/manifest.json')),index_sha256=sha256(DATA/'store/index.parquet'),normalization_sha256=sha256(norm),training_keys_sha256=sha256(DATA/f'protocol/{fold}_H{horizon}_train.parquet'),validation_keys_sha256=sha256(DATA/f'protocol/{fold}_H{horizon}_valid.parquet')),sampling=dict(logical_batch=cfg.get('logical_batch',1024),seed=cfg.get('seed',20261128),supervised='frozen L3 alternate-date hash-selected keys; stock-block main-process order',pretrain='each stock-day once intraday; SHA256 endpoint per symbol/five-day block; main-process torch uniform target d=1..19 then patch; no worker RNG',cursor='next unconsumed request at committed optimizer boundary'),software=dict(python=sys.version,platform=platform.platform(),torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,polars=pl.__version__))
    value['design']=dict(review_sha256=sha256(OUT/'l4_design/L4_DESIGN_REVIEW.md'),synthesis_sha256=sha256(OUT/'l4_design/reviews/ROUND1_SYNTHESIS.md'),resolved_v11_sha256=sha256(CODE/'engineering_v2/PROTOCOL_V1_1.md'))
    value['data']['index_arrays_manifest_sha256']=sha256(DATA/'engineering_v2/index_arrays/manifest.json')
    token=DATA/('engineering_v2/store16/tokens.f16' if dtype=='float16' else 'store/tokens.f32')
    value['data']['token_file_stat']=dict(bytes=token.stat().st_size,mtime_ns=token.stat().st_mtime_ns)
    value['data']['mask_file_stat']=dict(bytes=(DATA/'store/masks.u8').stat().st_size,mtime_ns=(DATA/'store/masks.u8').stat().st_mtime_ns)
    from ..model import CONFIGS
    d,heads,li,lc=CONFIGS[cfg.get('size','1M')]; minutes=cfg.get('patch_minutes',15); tokens=1+240//minutes
    value['architecture']=dict(d=d,heads=heads,intra_layers=li,cross_layers=lc,ffn_ratio=4,pre_ln=True,dropout=.1,patch_minutes=minutes,daily_tokens=tokens,cross_window=cfg.get('window',20),bidirectional=True,shared_daily=True,target_patch_query=True,parameters=(li+lc)*(12*d*d+13*d)+(2*tokens+80+16*minutes)*d+8*minutes+1)
    value['numeric']=dict(autocast='bfloat16',parameters='float32',optimizer_states='float32',adamw='fused when CUDA supported, foreach fallback',learning_rate=3e-4,weight_decay=.01,gradient_clip=1.,scheduler='cosine per committed logical optimizer step',allow_tf32=torch.backends.cuda.matmul.allow_tf32)
    value['engineering_decisions']=dict(shared_daily_dropout=dict(semantics='one intraday dropout realization per encoded stock-day shared by all dependent windows within its block',accepted_by='architect',classification='engineering implementation detail',decision_date='2026-12-01'))
    content=CODE/f'engineering_v2/results/content_v12_{fold}_H{horizon}.json'
    if not content.exists(): raise ValueError('v1.2 verified content audit is required before building a run manifest')
    value['content_identity']=json.loads(content.read_text())
    value['protocol']='v1.2'; value['target']='uniform random d=1..19; patch/session mask QUERY before bidirectional cross encoder'
    value['sampling'].update(block_target_days=cfg.get('block_days',8),block_order='main-process RNG permutation of stock blocks',frozen_order='main-process independent row permutation; rank ablation keeps whole-day groups',reduction='logical-batch global valid-element sums/counts per SSL branch',minimum_stocks_per_full_update=100)
    value['design']['round2_sha256']=sha256(OUT/'l4_design/reviews/ROUND2_SYNTHESIS.md')
    value['design']['prereg_sha256']=sha256(OUT/'l4_design/L4_GRID_PREREG.md')
    value['architecture']['query_position']='sampled original day d; readout at d; all keys at and after d masked except query'
    value['design']['resolved_v12_sha256']=sha256(CODE/'engineering_v2/PROTOCOL_V1_2.md')
    value['engineering_decisions']['frozen_daily_cache']=dict(storage='float16, converted back to float32 before cross encoder',identity='encoder weights + verified input/index/normalization contents + transform version',coverage='all stock-days before fold; window-independent',per_run_binding=True)
    if cfg.get('scope')=='stage_F':
        value['design']['stage_F_plan_sha256']=sha256(OUT/'l4_design/L4_STAGE_F_PLAN.md')
        value['design']['stage_F_prereg_sha256']=sha256(OUT/'l4_design/L4_STAGE_F_PREREG.md')
    return RunManifest(value)

DAILY_NAMES={'inp','position','session','patch_mask','day_mask','board','meta','intra','intra_norm'}

def daily_weights_sha256(model):
    h=hashlib.sha256()
    for name,tensor in model.state_dict().items():
        if name.split('.')[0] in DAILY_NAMES:
            a=tensor.detach().cpu().contiguous().numpy(); h.update(name.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    h.update(canonical(dict(patch_minutes=model.patch_minutes,no_scale=model.no_scale)).encode())
    return h.hexdigest()

def request_plan_sha256(requests):
    h=hashlib.sha256()
    for request in requests:
        for name in sorted(request):
            value=request[name]; h.update(name.encode())
            if name=='cache' and request.get('cache_manifest_sha256'): value='by-manifest:'+request['cache_manifest_sha256']
            if isinstance(value,np.ndarray): h.update(str(value.dtype).encode()); h.update(str(value.shape).encode()); h.update(value.tobytes())
            else: h.update(canonical(value).encode())
    return h.hexdigest()

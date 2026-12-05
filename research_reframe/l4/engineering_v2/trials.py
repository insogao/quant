"""Research job adapter: all optimization is delegated to engine.train."""
import json,math,random,time
from dataclasses import replace,asdict
from pathlib import Path
import numpy as np
import torch
from ..common import CODE,DATA,budget,write_json,sha256
from ..grid_E import get_store
from .config import TrialConfig
from .model import EngineeringL4
from .data import PackedDataset,Reader,prepare_arrays
from .plan import make_requests,ssl_validation_requests,composition
from .selection import coverage
from .identity import build,RunManifest,verify,bind
from .runtime import EpochRunner,PauseRequested
from .ledger import Ledger
from .metrics import ValidationScorer
from .engine import evaluate_ssl
from .inference import predict
from . import cache

RUNS=CODE/'runs/grid_E_v12'

def source_sha256():
    from .identity import digest
    return digest({p.relative_to(CODE).as_posix():sha256(p) for p in sorted(CODE.rglob('*.py'))})

def require_review(approval=None,scope='grid_E'):
    approval=Path(approval) if approval is not None else CODE/('stage_F/APPROVED.json' if scope=='stage_F' else 'engineering_v2/APPROVED.json')
    if not approval.exists(): raise PermissionError('Independent engineering review approval is absent; research grid stays stopped')
    if scope=='stage_F' and (CODE/'stage_F/APPROVED_RECOVERY.json').exists(): approval=CODE/'stage_F/APPROVED_RECOVERY.json'
    value=json.loads(approval.read_text())
    if value.get('source_sha256')!=source_sha256() or value.get('scope')!=scope: raise PermissionError('Review approval does not match the current source/scope')
    if scope=='stage_F':
        if value.get('plan_sha256')!=sha256(CODE.parent/'l4_design/L4_STAGE_F_PLAN.md'): raise PermissionError('Stage F plan identity mismatch')
        if value.get('prereg_sha256')!=sha256(CODE.parent/'l4_design/L4_STAGE_F_PREREG.md'): raise PermissionError('Stage F preregistration identity mismatch')
    elif value.get('size')!='1M': raise PermissionError('10M research grid is not authorized')
    if value.get('protocol')!='v1.2': raise PermissionError('v1.2 requires renewed architect approval')
    if value.get('conditional'):
        gate=CODE/'engineering_v2/results/cache16_gate/result.json'
        if value.get('cache16_gate_sha256')!=sha256(gate) or not json.loads(gate.read_text()).get('passed'): raise PermissionError('Conditional cache equivalence gate identity mismatch')

def seed(value):
    random.seed(value); np.random.seed(value); torch.manual_seed(value); torch.cuda.manual_seed_all(value); torch.set_num_threads(1)

def shuffled_daily_targets(days,target,seed):
    result=np.array(target,copy=True);rng=np.random.default_rng(seed)
    for day in np.unique(days):
        take=np.flatnonzero(days==day);result[take]=rng.permutation(result[take])
    return result

def run_job(spec,all_specs,root=RUNS):
    # This is deliberately the first action; no accidental data/label/GPU work
    # can occur before the independent review gate is explicitly satisfied.
    cfg=spec['config']; require_review(scope=cfg.scope); cfg.validate_research(); root=Path(root); folder=root/spec['job']
    if cfg.dtype!='float16': raise ValueError('Architect approved F16 store only')
    from .recovery import completed,resolve_manifest
    if completed(spec,all_specs,root): return json.loads((folder/'done.json').read_text())['result']
    from .content_audit import audit
    audit(cfg.fold,cfg.horizon)
    store=get_store(cfg.fold); prepare_arrays(store); dataset=PackedDataset(store.mean,store.scale,cfg.dtype,nrows=len(store.index))
    prefile=None
    if spec.get('external_pretrained'):
        prefile=Path(spec['external_pretrained']); state=torch.load(prefile,map_location='cpu',weights_only=False)
        verify(state,state['manifest_sha256'])
        parent_cfg=state['manifest']['config']
        if parent_cfg['size']!=cfg.size or parent_cfg['fold']!=cfg.fold or parent_cfg['seed']!=cfg.seed: raise ValueError('External parent scope mismatch')
    if spec.get('pretrained'):
        parent=all_specs[spec['pretrained']]; parent_folder=root/parent['job']; prefile=parent_folder/'best.pt'
        expected=resolve_manifest(build(parent['config'],parent['job']),parent_folder)
        verify(json.loads((parent_folder/'done.json').read_text()),expected)
        state=torch.load(prefile,map_location='cpu',weights_only=False); verify(state,expected)
    manifest=resolve_manifest(build(cfg,spec['job'],prefile),folder); ledger=Ledger(spec['job'],manifest,cfg)
    if spec.get('external_pretrained'):
        for name in ['index_sha256','normalization_sha256','training_keys_sha256','validation_keys_sha256']:
            if state['manifest']['data'][name]!=manifest.to_dict()['data'][name]: raise ValueError('External pretrained data identity mismatch: '+name)
    if (folder/'done.json').exists():
        done=json.loads((folder/'done.json').read_text()); verify(done,manifest); return done['result']
    ledger.event('started',config=asdict(cfg))
    try:
        seed(cfg.seed); model=EngineeringL4(cfg.size,patch_minutes=cfg.patch_minutes,no_scale=cfg.no_scale).cuda()
        if prefile is not None: model.load_state_dict(state['model']); del state
        # Fine tuning does not inherit pretraining's amount of RNG consumption.
        seed(cfg.seed); opt=model.optimizer('F0' if cfg.kind=='pretrain' else cfg.mode)
        with Reader(dataset,cfg.workers,cfg.prefetch_factor) as reader:
            if cfg.kind=='pretrain':
                full,held=store.split_pretrain(cfg.fold); fit,endpoints,info=coverage(store,full,cfg.coverage,cfg.seed)
                if (folder/'coverage.json').exists():
                    if json.loads((folder/'coverage.json').read_text())!=info: raise ValueError('Frozen coverage identity changed')
                else: write_json(folder/'coverage.json',info)
                held_endpoints=store.endpoints(held)
                def plans(epoch): return make_requests(store,fit,replace(cfg,seed=cfg.seed+epoch),'pre',endpoint_set=endpoints)
                def evaluate(epoch):
                    requests=ssl_validation_requests(store,held,cfg)
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        torch.manual_seed(cfg.seed+25); result=evaluate_ssl(model,reader,requests)
                    return dict(score=result['loss'],self_supervised=result)
                total=cfg.epochs*math.ceil(len(fit)/cfg.logical_batch); maximize=False; patience=None
            else:
                tr=store.supervised('train',cfg.horizon,cfg.fold); va=store.supervised('valid',cfg.horizon,cfg.fold)
                rows=tr['row'].to_numpy(); target=tr['target'].to_numpy(); valid_rows=va['row'].to_numpy()
                if cfg.random_labels:
                    target=shuffled_daily_targets(store.days[rows],target,cfg.seed)
                baseline=CODE/('engineering_v2/results/l3_audit' if cfg.fold==2025 else f'engineering_v2/results/l3_audit_{cfg.fold}')
                scorer=ValidationScorer(store,va,folder/'validation',manifest,baseline,cfg.fold,cfg.horizon)
                cache_path=folder/'daily_cache'
                if cfg.mode=='F1':
                    cache_path,cache_manifest=cache.shared_location(model,manifest)
                    allowed=store.index['date'].dt.year().to_numpy()<cfg.fold
                    cache.build(store,model,np.array([],dtype=np.int64),reader,cache_path,manifest=cache_manifest,dtype='float16',all_rows=np.flatnonzero(allowed))
                    bind(folder/'cache_binding.json',manifest,cache_manifest_sha256=cache_manifest.digest(),cache_path=str(cache_path))
                    def plans(epoch): return cache.requests(store,rows,target,cache_path,replace(cfg,seed=cfg.seed+epoch),cache_manifest)
                else:
                    def plans(epoch): return make_requests(store,rows,replace(cfg,seed=cfg.seed+epoch),'fine',targets=target)
                def evaluate(epoch):
                    committed=scorer.committed(epoch)
                    if committed is not None: return committed
                    begin=time.perf_counter(); model.eval()
                    if cfg.mode=='F1': prediction,detail=cache.predict(model,reader,valid_rows,cache_path,k=cfg.window,manifest=cache_manifest)
                    else: prediction,detail=predict(store,model,valid_rows,dataset,reader=reader,manifest=manifest)
                    if cfg.scope=='stage_F':
                        output=folder/'validation'/f'epoch_{epoch:02d}_predictions.npy'
                        if not output.exists():
                            temp=output.with_name(output.name+'.pending')
                            with temp.open('xb') as stream: np.save(stream,prediction)
                            temp.rename(output)
                    return scorer(epoch,prediction,metadata=dict(validation_seconds=time.perf_counter()-begin,inference=detail))
                total=cfg.epochs*math.ceil(len(rows)/cfg.logical_batch); maximize=True; patience=cfg.patience
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,max(total,1))
            original_plans=plans
            def recorded_plans(epoch):
                requests=original_plans(epoch); stats=composition(store,requests); path=folder/f'composition_{epoch:02d}.json'
                if any(r['samples']==1024 and r['stocks']<100 for r in stats): raise ValueError('Full logical update contains fewer than 100 stocks; shorten blocks before training')
                document=dict(updates=stats,stocks_mean=float(np.mean([r['stocks'] for r in stats])),dates_mean=float(np.mean([r['dates'] for r in stats])),stocks_quantiles=np.quantile([r['stocks'] for r in stats],[0,.25,.5,.75,1]).tolist(),dates_quantiles=np.quantile([r['dates'] for r in stats],[0,.25,.5,.75,1]).tolist())
                if path.exists():
                    if json.loads(path.read_text())!=document: raise ValueError('Update composition changed')
                else: write_json(path,document)
                return requests
            runner=EpochRunner(model,opt,reader,manifest,folder,recorded_plans,evaluate,epochs=cfg.epochs,patience=patience,maximize=maximize,scheduler=scheduler,epoch_committed=lambda epoch,result:ledger.event('epoch_completed',epoch=epoch,metrics=result),pause_file=root/'PAUSE.request')
            result=runner.run()
        ledger.event('completed',result_file=str(folder/'done.json'),best_epoch=result['best_epoch'],best_score=result['best_score'],optimizer_steps=result['global_optimizer_steps']); return result
    except PauseRequested:
        ledger.event('paused',checkpoint_file=str(folder/'last.pt')); raise
    except Exception:
        import traceback
        ledger.event('failed',error=traceback.format_exc()); raise

"""Preregistered Stage F reports; predictions are validation-only."""
import json,math
from pathlib import Path
import numpy as np
import polars as pl
import torch
from scipy.stats import rankdata
from ...ranking_v2 import daily_ic
from ...benchmark import hac
from ..common import CODE,write_json,sha256
from ..grid_E import get_store
from .model import EngineeringL4
from .data import PackedDataset,Reader
from .inference import predict
from .identity import verify
from .recovery import immutable_json,immutable_text

ROOT=CODE/'runs/stage_F'; OLD=CODE/'runs/grid_E_v12'

def daily_rank(values,days):
    out=np.empty(len(values),np.float64)
    for day in np.unique(days):
        take=np.flatnonzero(days==day);out[take]=(rankdata(values[take],method='average')-.5)/len(take)
    return out

def mean_ic(days,pred,truth): return daily_ic(days,np.asarray(pred),truth)

def comparison(a,b):
    z=a.select('day','ic').join(b.select('day',pl.col('ic').alias('reference')),on='day',how='inner').sort('day')
    delta=(z['ic']-z['reference']).to_numpy();delta=delta[np.isfinite(delta)]
    t=hac(delta,6);return dict(delta=float(delta.mean()),hac6_t=t,p=math.erfc(abs(t)/math.sqrt(2)),days=len(delta))

def checkpoint_predictions(folder,store,va,dataset):
    result=json.loads((folder/'done.json').read_text())['result']; epoch=result['best_epoch']; path=folder/'validation'/f'epoch_{epoch:02d}_predictions.npy'
    if path.exists(): return np.load(path)
    archived=ROOT/'archived_1M_predictions'/(folder.name+'.npy')
    if archived.exists(): return np.load(archived)
    # Archived 1M grid predates prediction storage. Reconstruct its fixed best,
    # never select an epoch or hyperparameter using blend results.
    state=torch.load(folder/'best.pt',map_location='cpu',weights_only=False);verify(state,state['manifest_sha256'])
    cfg=state['manifest']['config'];model=EngineeringL4(cfg['size'],patch_minutes=cfg['patch_minutes'],no_scale=cfg['no_scale']).cuda().eval();model.load_state_dict(state['model']);del state
    with Reader(dataset,2,1) as reader: output,_=predict(store,model,va['row'].to_numpy(),dataset,reader=reader)
    target=ROOT/'archived_1M_predictions';target.mkdir(exist_ok=True)
    path=target/(folder.name+'.npy')
    if not path.exists(): np.save(path,output)
    del model;torch.cuda.empty_cache();return output

def report(stage,queue):
    folder=ROOT/stage;folder.mkdir(exist_ok=True);rows=[]
    inputs={s['job']:sha256(ROOT/s['job']/'done.json') for s in queue}
    commit=folder/'REPORT_COMMIT.json'
    if commit.exists():
        saved=json.loads(commit.read_text())
        if saved['inputs']!=inputs: raise ValueError('Existing stage inputs differ')
        for name,expected in saved['artifacts'].items():
            if sha256(folder/name)!=expected: raise ValueError('Existing report content differs: '+name)
        print('SKIP_STAGE_REPORT',stage,flush=True);return
    cutoff=(folder/'summary.json').stat().st_mtime_ns if (folder/'summary.json').exists() else float('inf')
    for spec in queue:
        job=ROOT/spec['job']; r=json.loads((job/'done.json').read_text())['result']
        best=next(h for h in r['history'] if h['epoch']==r['best_epoch'])['validation']
        rows.append(dict(job=spec['job'],best_epoch=r['best_epoch']+1,best_score=r['best_score'],validation=best,fixed_epochs={str(i+1):next((h['validation'] for h in r['history'] if h['epoch']==i),None) for i in [2,7]},seconds=sum(json.loads(p.read_text())['seconds'] for p in job.glob('session_*.json') if p.stat().st_mtime_ns<=cutoff)))
    output=dict(stage=stage,runs=rows,test_access=False,holdout_access=False)
    if stage=='F2':
        by={r['job']:r for r in rows};pairs={}
        for a,b in [('fold24_pre_100_F2','fold24_F0'),('fold24_pre_100_F1','fold24_random_frozen_F1')]:
            left=pl.read_parquet(by[a]['validation']['daily_file']).filter(pl.col('scope')=='all');right=pl.read_parquet(by[b]['validation']['daily_file']).filter(pl.col('scope')=='all');pairs[a+'-'+b]=comparison(left,right)
        output['main_comparisons']=pairs
    if stage=='F3':
        store=get_store();va=store.supervised('valid');dataset=PackedDataset(store.mean,store.scale,'float16');days=va['day_id'].to_numpy();truth=va['truth'].to_numpy()
        def ensemble(folders): return daily_rank(np.mean([daily_rank(checkpoint_predictions(p,store,va,dataset),days) for p in folders],axis=0),days)
        l10=ensemble([ROOT/f'pre_100_10M_F2_s{s}' for s in [20261128,20261129]])
        f10=ensemble([ROOT/f'F0_10M_s{s}' for s in [20261128,20261129]])
        l1=ensemble([OLD/('pre_100_F2'+suffix) for suffix in ['', '_s20261129','_s20261130']])
        base=pl.read_parquet(CODE/'engineering_v2/results/l3_audit/H5_validation_predictions.parquet')
        aligned=va.select('symbol','date').join(base.select('symbol','date','prediction'),on=['symbol','date'],maintain_order='left');assert not aligned['prediction'].null_count()
        l3=daily_rank(aligned['prediction'].to_numpy(),days); d3=mean_ic(days,l3,truth)
        def seed_daily(folders):
            frames=[]
            for path in folders:
                result=json.loads((path/'done.json').read_text())['result'];best=next(h['validation'] for h in result['history'] if h['epoch']==result['best_epoch'])
                frames.append(pl.read_parquet(best['daily_file']).filter(pl.col('scope')=='all').sort('day'))
            if not all(f['day'].equals(frames[0]['day']) for f in frames): raise ValueError('Seed calendars differ')
            return frames[0].with_columns(pl.Series('ic',np.mean([f['ic'].to_numpy() for f in frames],axis=0)))
        d10=seed_daily([ROOT/f'pre_100_10M_F2_s{s}' for s in [20261128,20261129]])
        df0=seed_daily([ROOT/f'F0_10M_s{s}' for s in [20261128,20261129]])
        d1=seed_daily([OLD/('pre_100_F2'+suffix) for suffix in ['', '_s20261129','_s20261130']])
        tests={name:comparison(a,b) for name,a,b in [('scale_10M_minus_1M',d10,d1),('pretrain_10M_minus_F0',d10,df0),('10M_minus_L3',d10,pl.read_parquet(CODE/'engineering_v2/results/l3_audit/H5_daily_validation_ic.parquet'))]}
        from ..grid_metrics import execution_eligibility
        keep=execution_eligibility(va,store,2025);aux={}
        for name,pred in [('10M',l10),('1M',l1)]:
            blend=.5*pred+.5*l3; residual=np.empty(len(pred))
            for day in np.unique(days):
                take=np.flatnonzero(days==day);x=l3[take]-l3[take].mean();y=pred[take]-pred[take].mean();s=float(x@x);residual[take]=y-x*(float(x@y)/s if s else 0.)
            for label,values in [('blend',blend),('orthogonal',residual)]:
                daily=mean_ic(days,values,truth);path=folder/f'{name}_{label}_daily_ic.parquet'
                if path.exists():
                    if not pl.read_parquet(path).equals(daily): raise ValueError('Existing daily report differs')
                else: daily.write_parquet(path)
                tests[name+'_'+label]=comparison(daily,d3 if label=='blend' else daily.with_columns(pl.lit(0.).alias('ic')))
                aux[name+'_'+label]=comparison(mean_ic(days[keep],values[keep],truth[keep]),mean_ic(days[keep],l3[keep],truth[keep]) if label=='blend' else daily.filter(pl.col('day').is_in(np.unique(days[keep]))).with_columns(pl.lit(0.).alias('ic')))
        maximum=0.
        for index,key in enumerate(sorted(tests,key=lambda k:tests[k]['p'])):
            maximum=max(maximum,min(1.,tests[key]['p']*(len(tests)-index)));tests[key]['holm_p']=maximum
        output.update(main_comparisons=tests,ex_auxiliary=aux,seed_mean_daily_ics=dict(pre10M=float(d10['ic'].mean()),F0_10M=float(df0['ic'].mean()),pre1M=float(d1['ic'].mean())),ensemble_ics=dict(pre10M=float(mean_ic(days,l10,truth)['ic'].mean()),pre1M=float(mean_ic(days,l1,truth)['ic'].mean())),decisions_for_architect_only=True)
    if stage=='F3':
        composition={}
        for spec in queue:
            values=[json.loads(p.read_text()) for p in (ROOT/spec['job']).glob('composition_*.json')]
            stocks=[u['stocks'] for v in values for u in v['updates']]
            composition[spec['job']]=dict(updates=len(stocks),minimum=min(stocks),mean=float(np.mean(stocks)),quantiles=np.quantile(stocks,[0,.25,.5,.75,1]).tolist())
        actual=sum(r['seconds'] for r in rows)
        tests=output['main_comparisons']
        output.update(per_update_stock_composition=composition,time_vs_budget=dict(actual_seconds=actual,preregistered_hours=[9,10],ratio_to_9h=actual/(9*3600),ratio_to_10h=actual/(10*3600)),decision_material=dict(scale_positive=tests['scale_10M_minus_1M']['delta']>0,blend_holm_significant=tests['10M_blend']['holm_p']<.05,architect_decision_required=True,no_50M_started=True))
    immutable_json(folder/'summary.json',output)
    lines=[f'# Stage {stage} validation report','', '|job|best epoch|all IC|ex IC|minutes|','|---|---:|---:|---:|---:|']
    for r in rows:
        v=r['validation'];lines.append(f"|{r['job']}|{r['best_epoch']}|{v.get('all',{}).get('ic','SSL')}|{v.get('ex_open_limit',{}).get('ic','NA')}|{r['seconds']/60:.2f}|")
    lines+=['','Fixed epochs, paired HAC6, Holm and auxiliary results:', '```json',json.dumps(output.get('main_comparisons',{}),indent=2),'```','','Full fixed3/8 metadata in summary.json. No tests or 50M run.']
    if stage=='F3':
        lines+=['','|job|all HAC6 t|paired delta vs L3|paired HAC6 t|parent SSL validation loss|','|---|---:|---:|---:|---:|']
        by={r['job']:r for r in rows}
        for spec,r in zip(queue,rows):
            a=r['validation'].get('all',{}); parent=by.get(spec.get('pretrained'),{}).get('validation',{}).get('self_supervised',{}).get('loss','NA')
            lines.append(f"|{r['job']}|{a.get('hac6_t','SSL')}|{a.get('delta_ic','NA')}|{a.get('paired_hac6_t','NA')}|{parent}|")
        lines+=['','Engineering recovery and CUDA diagnostic: see ../RECOVERY_REPORT.md. Failed/replayed work is included in session elapsed time; diagnostic-only replay is reported separately.','', 'Actual time vs preregistered budget:', '```json',json.dumps(output['time_vs_budget'],indent=2),'```','','Decision materials (architect decides; no 50M/test execution):','```json',json.dumps(output['decision_material'],indent=2),'```','','Per-update stock composition:','```json',json.dumps(output['per_update_stock_composition'],indent=2),'```']
    immutable_text(folder/'REPORT.md','\n'.join(lines)+'\n')
    immutable_json(commit,dict(inputs=inputs,artifacts={p.name:sha256(p) for p in folder.iterdir() if p.name in ['summary.json','REPORT.md'] or p.suffix=='.parquet'}))
    print('STAGE_REPORT',stage,str(folder/'REPORT.md'),flush=True)

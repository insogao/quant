"""Expanding-year, purged L0--L3 CPU benchmarks and daily paired inference."""
from pathlib import Path
import os,time,json,gc
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor,LGBMClassifier
from .dataset import OUT,CLASSIC,FILTERS,TARGETS,disk_check,add_filters

def split_masks(d,year,embargo=6):
    y=np.asarray(d['date'].dt.year());day=np.asarray(d['day_id']);end=np.asarray(d['label_end'])
    v=day[y==year-1];t=day[y==year]
    if not len(v) or not len(t):raise ValueError('Empty validation or test year')
    train=(y<=year-2)&(end<v.min()-embargo)
    valid=(y==year-1)&(day>=v.min()+embargo)&(end<t.min()-embargo)
    test=(y==year)&(day>=t.min()+embargo)
    return train,valid,test

def hac(x,lags=6):
    x=np.asarray(x,dtype=float);x=x[np.isfinite(x)];n=len(x)
    if n<3:return np.nan
    u=x-x.mean();v=u@u/n
    for k in range(1,min(lags,n-1)+1):v+=2*(1-k/(lags+1))*(u[k:]@u[:-k]/n)
    return float(x.mean()/np.sqrt(max(v,1e-20)/n))

def ic_by_day(d,pred,target):
    a=pd.DataFrame({'date':d['date'].to_numpy(),'pred':pred,'target':target})
    return a.groupby('date',sort=True).apply(lambda z:z['pred'].corr(z['target'],method='spearman') if len(z)>20 and z['pred'].nunique()>1 else np.nan,include_groups=False)

def clean_matrix(d,features):
    x=d.select(features).to_numpy(writable=True).astype(np.float32,copy=False);x[~np.isfinite(x)]=np.nan;return x

RUN_SCOPE="full"

def append_attempt(row):
    row={"scope":RUN_SCOPE,**row}
    if row.get('level')=='L2raw':row.update(exploratory=True,trial_family='L2_raw_input_control')
    with (OUT/'research_log/attempts.jsonl').open('a') as f:f.write(json.dumps(row,default=str,allow_nan=True)+'\n')

def evaluate(d,pred,y,target,level,regime,year,qlo,qhi):
    ic=ic_by_day(d,pred,y);rows=[]
    data=pd.DataFrame({'date':d['date'].to_numpy(),'y':y,'pred':pred,'q10':qlo,'q90':qhi,'market_vol':d['market_vol'].to_numpy(),'market_amount':d['market_amount'].to_numpy()})
    data=data.dropna(subset=['y','pred'])
    day_state=data.groupby('date')[['market_vol','market_amount']].first()
    for name,mask in [('ALL',np.ones(len(data),bool)),('S1',data.date<pd.Timestamp('2022-01-01')),('S2',(data.date>=pd.Timestamp('2022-01-01'))&(data.date<pd.Timestamp('2024-01-01'))),('S3',data.date>=pd.Timestamp('2024-01-01'))]:
        z=data.loc[mask];ii=ic.loc[ic.index.isin(z.date)].dropna()
        if not len(z):continue
        loss=lambda a,q:np.nanmean(np.maximum(q*a,(q-1)*a))
        rows.append(dict(level=level,training=regime,year=year,target=target,segment=name,n=len(z),days=len(ii),rankic=ii.mean(),icir=ii.mean()/ii.std() if ii.std()>0 else np.nan,hac_t=hac(ii),pinball10=loss(z.y-z.q10,.1),pinball50=loss(z.y-z.pred,.5),pinball90=loss(z.y-z.q90,.9),coverage80=np.mean((z.y>=z.q10)&(z.y<=z.q90)),brier=np.mean((z.y-z.pred)**2) if target=='reversal' else np.nan,logloss=-(z.y*np.log(np.clip(z.pred,1e-6,1-1e-6))+(1-z.y)*np.log(np.clip(1-z.pred,1e-6,1-1e-6))).mean() if target=='reversal' else np.nan))
    return rows,ic

def calibrate_predictions(raw,errors,target):
    raw=np.asarray(raw)
    if target=='reversal':return np.clip(raw,0,1),np.zeros(len(raw)),np.ones(len(raw))
    return raw+np.median(errors),raw+np.quantile(errors,.1),raw+np.quantile(errors,.9)

def fit_one(level,xtr,ytr,xv,yv,xt,features,year,target,regime,group):
    if level=='L0':
        # Training-only constant prior for distribution; persistence supplies ranks.
        if target=='future_vol5':p=xt[:,features.index('vol5')]*np.sqrt(5)
        elif target in ['next_mdd','next_mup']:p= -np.abs(xt[:,features.index('vol5')]) if target=='next_mdd' else np.abs(xt[:,features.index('vol5')])
        elif target=='reversal':p=np.full(len(xt),np.mean(ytr))
        else:p=-xt[:,features.index('ret1')]
        p=np.nan_to_num(p,nan=float(np.mean(ytr)))
        append_attempt(dict(level=level,year=year,target=target,training=regime,group=group,params={'method':'prior/persistence'},validation='not_tuned',status='completed'))
        return p,np.full(len(p),np.quantile(ytr,.1)),np.full(len(p),np.quantile(ytr,.9))
    median=np.nanmedian(xtr,axis=0);median=np.nan_to_num(median)
    xtr=np.where(np.isnan(xtr),median,xtr);xv=np.where(np.isnan(xv),median,xv);xt=np.where(np.isnan(xt),median,xt)
    best=None
    for param in ([1.,100.] if level=='L1' else [15,31]):
        started=time.perf_counter()
        append_attempt(dict(level=level,year=year,target=target,training=regime,group=group,params={'alpha' if level=='L1' else 'num_leaves':param},status='started'))
        if level=='L1':
            scaler=StandardScaler().fit(xtr);a=scaler.transform(xtr).astype(np.float64);b=scaler.transform(xv).astype(np.float64)
            model=Ridge(alpha=param).fit(a,ytr);pv=model.predict(b)
        else:
            model=LGBMRegressor(n_estimators=80,learning_rate=.06,num_leaves=param,max_depth=-1,min_child_samples=300,colsample_bytree=1.,reg_lambda=10.,verbosity=-1,n_jobs=6,random_state=20261128,device_type='cpu',deterministic=True,force_col_wise=True)
            model.fit(xtr,ytr);pv=model.predict(xv)
        loss=float(np.mean((yv-pv)**2))
        append_attempt(dict(level=level,year=year,target=target,training=regime,group=group,params={'alpha' if level=='L1' else 'num_leaves':param,'n_estimators':80 if level!='L1' else None},validation_mse=loss,train_rows=len(ytr),valid_rows=len(yv),seconds=time.perf_counter()-started,status='completed'))
        if best is None or loss<best[0]:best=(loss,model,pv,scaler if level=='L1' else None)
    _,model,pv,scaler=best
    model_dir=OUT/('smoke_models' if RUN_SCOPE=='smoke' else 'models');model_dir.mkdir(exist_ok=True)
    stem=f'{year}_{level}_{regime}_{target}_{group}'
    if level=='L1':np.savez_compressed(model_dir/(stem+'.npz'),coef=model.coef_,intercept=model.intercept_,mean=scaler.mean_,scale=scaler.scale_,median=median,features=features)
    else:
        model.booster_.save_model(str(model_dir/(stem+'.txt')))
        np.savez_compressed(model_dir/(stem+'.npz'),median=median,features=features)
    append_attempt(dict(level=level,year=year,target=target,training=regime,group=group,status='selected',validation_mse=best[0],params=model.get_params()))
    p=model.predict(scaler.transform(xt) if scaler else xt)
    # Honest empirical residual distribution calibrated solely on validation data.
    return calibrate_predictions(p,yv-pv,target)

def run(d,smoke=False,years=None,levels=None):
    global RUN_SCOPE
    RUN_SCOPE='smoke' if smoke else 'full'
    dest=OUT/('data/smoke_predictions' if smoke else 'data/predictions');dest.mkdir(exist_ok=True)
    years=years or ([2022,2023,2024,2025,2026] if not smoke else [2026])
    all_metrics=[];ics=[];source=d
    for year in years:
        # Recurse from each symbol's first available observation, never restart EMA at Jan 1.
        d=source.filter(pl.col('date').dt.year()<=year)
        if smoke:
            ids=d['day_id'].unique().sort().to_numpy();v=ids[int(len(ids)*.5)];t=ids[int(len(ids)*.75)]
            tr=(d['label_end'].to_numpy()<v-1);va=(d['day_id'].to_numpy()>=v)&(d['label_end'].to_numpy()<t-1);te=d['day_id'].to_numpy()>=t
        else:
            tr,va,te=split_masks(d,year)
            tr=tr&(d['day_id'].to_numpy()%2==0)
        # Contemporaneous trading quality only; missing historical features use train medians.
        quality=(d['bars'].to_numpy()>=200)&(d['amount'].to_numpy()>0)
        for level in (levels or ['L0','L1','L2','L3']):
            expected=[dest/f'{year}_{level}_pooled_{t}.parquet' for t in TARGETS]+[dest/f'{year}_{level}_size_proxy_{t}.parquet' for t in ['hold_resid1','hold_resid5']]
            if all(f.exists() for f in expected):continue
            features=CLASSIC+(FILTERS if level=='L3' else [])
            if level=='L3' and not all(c in d.columns for c in FILTERS):
                filters=add_filters(d.select('symbol','date','ret1','log_amount','rv'))
                x=clean_matrix(pl.concat([d.select(CLASSIC),filters.select(FILTERS)],how='horizontal'),features)
                del filters;gc.collect()
            else:x=clean_matrix(d,features)
            for regime in ['pooled','size_proxy']:
                # Size conditional models on primary targets; all auxiliary tasks pooled.
                tasks=TARGETS if regime=='pooled' else ['hold_resid1','hold_resid5']
                for target in tasks:
                    file=dest/f'{year}_{level}_{regime}_{target}.parquet'
                    if file.exists():continue
                    y=d[target].to_numpy();eligible=quality&np.isfinite(y);mtr=tr&eligible;mva=va&eligible;mte=te&quality
                    if min(mtr.sum(),mva.sum(),mte.sum())<100:continue
                    test=d.select('date','symbol','market_vol','market_amount','size_group').filter(pl.Series(mte));p=np.full(mte.sum(),np.nan);lo=p.copy();hi=p.copy()
                    groups=d['size_group'].to_numpy();tg=groups[mte]
                    for g in ([None] if regime=='pooled' else [0,1,2]):
                        a=mtr if g is None else mtr&(groups==g);b=mva if g is None else mva&(groups==g);c=np.ones(len(p),bool) if g is None else tg==g
                        if min(a.sum(),b.sum(),c.sum())<50:continue
                        pp,ll,hh=fit_one(level,x[a],y[a],x[b],y[b],x[mte][c],features,year,target,regime,g)
                        p[c]=pp;lo[c]=ll;hi[c]=hh
                    z=test.select('date','symbol').with_columns(pl.Series('prediction',p.astype(np.float32)))
                    bands={}
                    for g in ([None] if regime=='pooled' else [0,1,2]):
                        c=np.ones(len(p),bool) if g is None else tg==g
                        if not c.any():continue
                        fixed=level=='L0' or target=='reversal'
                        bands[str(g)]={'fixed':fixed,'lo':float(np.nanmedian(lo[c] if fixed else lo[c]-p[c])),'hi':float(np.nanmedian(hi[c] if fixed else hi[c]-p[c]))}
                    file.with_suffix('.json').write_text(json.dumps(bands))
                    z.write_parquet(file,compression='zstd');disk_check()
                    rows,ic=evaluate(test,p,y[mte],target,level,regime,year,lo,hi);all_metrics.extend(rows)
                    ics.append(pd.DataFrame({'date':ic.index,'rankic':ic.values,'level':level,'target':target,'training':regime,'year':year}))
                    print(f'FIT {year} {level} {regime} {target}: {mtr.sum():,}/{mva.sum():,}/{mte.sum():,}',flush=True)
            del x;gc.collect()
    return dest

def summarize(pred_dir,panel=None,report_dir=None,ic_path=None):
    report_dir=Path(report_dir or OUT/"reports");report_dir.mkdir(parents=True,exist_ok=True)
    ic_path=Path(ic_path or OUT/"data/daily_ic.parquet")
    if panel is None:panel=pl.read_parquet(OUT/"data/panel.parquet")
    metrics=[];ics=[];states=[];cal=[]
    for file in sorted(Path(pred_dir).glob('*.parquet')):
        year,level,regime,target=file.stem.split('_',3) if '_size_proxy_' not in file.stem else (None,None,None,None)
        if year is None:
            bits=file.stem.split('_');year,level=bits[:2];regime='size_proxy';target='_'.join(bits[4:])
        # pooled targets may contain underscores.
        d=pl.read_parquet(file)
        if 'actual' not in d.columns:
            ref=panel.select('date','symbol','market_vol','market_amount','size_group',pl.col(target).alias('actual')).filter(pl.col('date').dt.year()==int(year))
            d=d.join(ref,on=['date','symbol'],how='left');bands=json.loads(file.with_suffix('.json').read_text());pp=d['prediction'].to_numpy();ql=np.zeros(len(d));qh=ql.copy()
            for group,band in bands.items():
                c=np.ones(len(d),bool) if group=='None' else d['size_group'].to_numpy()==int(group)
                ql[c]=band['lo']+(0 if band['fixed'] else pp[c]);qh[c]=band['hi']+(0 if band['fixed'] else pp[c])
            d=d.with_columns(pl.Series('q10',ql),pl.Series('q90',qh))
        p=d['prediction'].to_numpy();y=d['actual'].to_numpy()
        rows,ic=evaluate(d,p,y,target,level,regime,int(year),d['q10'].to_numpy(),d['q90'].to_numpy());metrics.extend(rows)
        ics.append(pd.DataFrame({'date':ic.index,'rankic':ic.values,'level':level,'target':target,'training':regime,'year':int(year)}))
        if target=='reversal':
            a=d.to_pandas().dropna(subset=['actual','prediction']);a['bucket']=pd.cut(a.prediction,bins=np.linspace(0,1,11),include_lowest=True)
            b=a.groupby('bucket',observed=True).agg(predicted=('prediction','mean'),observed=('actual','mean'),n=('actual','count')).reset_index();b['bucket']=b.bucket.astype(str);b['level']=level;b['year']=year;cal.append(b)
    m=pd.DataFrame(metrics);ic=pd.concat(ics,ignore_index=True)
    # Recompute pooled-over-years statistics from daily IC, not means of yearly t statistics.
    result=[]
    for (level,target,training),z in ic.groupby(['level','target','training']):
        for seg,zz in [('ALL',z),('S1',z[z.date<pd.Timestamp('2022-01-01')]),('S2',z[(z.date>=pd.Timestamp('2022-01-01'))&(z.date<pd.Timestamp('2024-01-01'))]),('S3',z[z.date>=pd.Timestamp('2024-01-01')])]:
            a=zz['rankic'].dropna()
            if len(zz)==0:continue
            result.append(dict(level=level,target=target,training=training,segment=seg,days=len(a),rankic=a.mean(),icir=a.mean()/a.std() if a.std()>0 else np.nan,hac_t=hac(a)))
    increments=[]
    for (target,training),z in ic.groupby(['target','training']):
        w=z.pivot_table(index='date',columns='level',values='rankic')
        for high,low in [('L2','L1'),('L3','L2'),('L2raw','L2'),('L3','L2raw')]:
            for seg,zz in [('ALL',w),('S2',w[w.index<pd.Timestamp('2024-01-01')]),('S3',w[w.index>=pd.Timestamp('2024-01-01')])]:
                if high not in zz or low not in zz:continue
                diff=(zz[high]-zz[low]).dropna()
                increments.append(dict(target=target,training=training,segment=seg,comparison=f'{high}-{low}',days=len(diff),delta_ic=diff.mean(),paired_hac_t=hac(diff)))
    inc=pd.DataFrame(increments)
    from scipy.stats import norm
    inc['p_value']=2*norm.sf(inc.paired_hac_t.abs())
    inc['p_holm_primary']=np.nan
    ix=inc.index[(inc.training=='pooled')&(inc.segment=='ALL')&inc.target.isin(['hold_resid1','hold_resid5'])&inc.comparison.isin(['L2-L1','L3-L2'])]
    ordered=inc.loc[ix,'p_value'].sort_values();adj=np.maximum.accumulate(ordered.to_numpy()*np.arange(len(ordered),0,-1))
    inc.loc[ordered.index,'p_holm_primary']=np.minimum(1,adj)
    inc['p_holm_exploratory']=np.nan
    ex=inc.index[(inc.training=='pooled')&(inc.segment=='ALL')&inc.comparison.isin(['L2raw-L2','L3-L2raw'])]
    eo=inc.loc[ex,'p_value'].sort_values();ea=np.maximum.accumulate(eo.to_numpy()*np.arange(len(eo),0,-1))
    inc.loc[eo.index,'p_holm_exploratory']=np.minimum(1,ea)
    inc.to_csv(report_dir/'increments.csv',index=False)
    result=pd.DataFrame(result)
    for col in ['pinball10','pinball50','pinball90','coverage80','brier','logloss']:
        vals=[]
        for row in result.itertuples():
            sub=m[(m.level==row.level)&(m.target==row.target)&(m.training==row.training)&(m.segment==row.segment)]
            keep=np.isfinite(sub[col]);vals.append(np.average(sub.loc[keep,col],weights=sub.loc[keep,'n']) if keep.any() else np.nan)
        result[col]=vals
    result.to_csv(report_dir/'predictive_metrics.csv',index=False);m.to_csv(report_dir/'metrics_by_year.csv',index=False);ic.to_parquet(ic_path,index=False,compression='zstd')
    if cal:pd.concat(cal).to_csv(report_dir/'calibration.csv',index=False)
    if 'L2raw' in ic.level.unique():hac_sensitivity(ic,report_dir)
    return result,inc

def validate_predictions(pred_dir,years=None,scope='full'):
    """Reject partial checkpoints or target-dependent forecast universes before reporting."""
    years=years or [2022,2023,2024,2025,2026];summary={}
    for year in years:
        expected=[Path(pred_dir)/f'{year}_{level}_{regime}_{target}.parquet' for level in ['L0','L1','L2','L3'] for regime in ['pooled','size_proxy'] for target in (TARGETS if regime=='pooled' else ['hold_resid1','hold_resid5'])]
        if scope=='full':expected += [Path(pred_dir)/f'{year}_L2raw_pooled_hold_resid{h}.parquet' for h in [1,5]]
        missing=[str(f) for f in expected if not f.exists()]
        if missing:raise RuntimeError(f'Incomplete forecast fold: {missing[:3]}')
        reference=None
        for f in expected:
            if not f.with_suffix('.json').exists():raise RuntimeError(f'Missing calibration: {f}')
            row=pl.scan_parquet(f).select(pl.len().alias('rows'),pl.col('prediction').is_finite().sum().alias('finite'),pl.struct('date','symbol').hash(seed=20261128).sum().alias('universe_hash')).collect(engine='streaming').row(0,named=True)
            if row['rows']!=row['finite']:raise RuntimeError(f'Nonfinite predictions: {f}')
            signature=(row['rows'],row['universe_hash'])
            if reference is None:reference=signature
            elif signature!=reference:raise RuntimeError(f'Forecast universe mismatch: {f}')
        summary[str(year)]={'files':len(expected),'rows_per_file':reference[0],'universe_hash':reference[1]}
    (OUT/'research_log'/f'{scope}_prediction_validation.json').write_text(json.dumps(summary,indent=2));return summary

def export_probability_calibration(pred_dir,panel,report_dir=None):
    """Exclude unavailable future labels from both forecast and observed bin means."""
    report_dir=Path(report_dir or OUT/'reports');rows=[]
    ref=panel.select('date','symbol',pl.col('reversal').alias('actual'))
    for file in sorted(Path(pred_dir).glob('*_pooled_reversal.parquet')):
        year,level,_,_=file.stem.split('_',3)
        a=pl.read_parquet(file).join(ref.filter(pl.col('date').dt.year()==int(year)),on=['date','symbol'],how='left').to_pandas().dropna(subset=['actual','prediction'])
        a['bucket']=pd.cut(a.prediction,bins=np.linspace(0,1,11),include_lowest=True)
        b=a.groupby('bucket',observed=True).agg(predicted=('prediction','mean'),observed=('actual','mean'),n=('actual','count')).reset_index();b['bucket']=b.bucket.astype(str);b['level']=level;b['year']=year;rows.append(b)
    pd.concat(rows).to_csv(report_dir/'calibration.csv',index=False)

def hac_sensitivity(ic,report_dir=None):
    """Prespecified main lag remains six; month/quarter lags are robustness diagnostics."""
    from scipy.stats import norm
    rows=[];z=ic[(ic.training=='pooled')&ic.target.isin(['hold_resid1','hold_resid5'])]
    for target,g in z.groupby('target'):
        w=g.pivot(index='date',columns='level',values='rankic')
        for high,low in [('L2','L1'),('L3','L2'),('L2raw','L2'),('L3','L2raw')]:
            if high not in w or low not in w:continue
            diff=(w[high]-w[low]).dropna()
            for lag in [6,20,60]:
                t=hac(diff,lag);rows.append(dict(target=target,comparison=f'{high}-{low}',lags=lag,delta_ic=diff.mean(),hac_t=t,p_value=2*norm.sf(abs(t)),family='exploratory' if 'L2raw' in [high,low] else 'primary'))
    result=pd.DataFrame(rows);result['p_holm']=np.nan
    for _,g in result.groupby(['lags','family']):
        ordered=g.p_value.sort_values();adj=np.maximum.accumulate(ordered.to_numpy()*np.arange(len(ordered),0,-1));result.loc[ordered.index,'p_holm']=np.minimum(1,adj)
    result.to_csv(Path(report_dir or OUT/'reports')/'hac_sensitivity.csv',index=False);return result

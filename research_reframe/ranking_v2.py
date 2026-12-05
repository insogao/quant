"""P1: controlled cross-sectional target and ranking-objective experiments.

Identical date/hash training rows for every new model. Validation/test never sampled.
All searches use validation only; raw returns remain the test truth for RankIC.
"""
import argparse,gc,json,time,itertools,warnings
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor,LGBMRanker,early_stopping,log_evaluation
from .dataset import OUT,CLASSIC,FILTERS,add_filters,disk_check
from .benchmark import split_masks,hac

CAP=1024;SEED=20261128
MODELS={'RidgeRaw':('ridge','raw','classic'),'RidgeRank':('ridge','rank','classic'),'L2Return':('regression','raw','classic'),'L2Rank':('regression','rank','classic'),'L2rawRank':('regression','rank','raw'),'L3Rank':('regression','rank','multi'),'L2Lambda':('lambdarank','rank','classic'),'L2rawLambda':('lambdarank','rank','raw'),'L3Lambda':('lambdarank','rank','multi')}
COMPARISONS=[('L2Return','RidgeRaw'),('L2Rank','RidgeRank'),('L2Lambda','RidgeRank'),('L3Rank','L2rawRank'),('L3Lambda','L2rawLambda'),('L2rawRank','L2Rank'),('L2rawLambda','L2Lambda'),('L2Rank','L2Return'),('RidgeRank','RidgeRaw')]


def log_attempt(row,scope='v2'):
    row={'scope':scope,'trial_family':'cross_sectional_ranking_reassessment_v2','training_sample':'alternate dates, fixed hash up to1024 stocks/date','validation_test':'full',**row}
    with (OUT/'research_log/attempts.jsonl').open('a') as f:f.write(json.dumps(row,default=str,allow_nan=True)+'\n')


def daily_ic(day,pred,truth):
    x=pl.DataFrame({'day':day,'prediction':np.asarray(pred),'truth':np.asarray(truth)}).filter(pl.col('prediction').is_finite()&pl.col('truth').is_finite())
    return x.group_by('day').agg(pl.corr('prediction','truth',method='spearman').alias('ic'),pl.len().alias('n')).sort('day')


def cross_rank(day,y,quality):
    x=pl.DataFrame({'day':day,'y':y,'quality':quality}).with_columns(pl.when(pl.col('quality')).then(pl.col('y').fill_nan(None)).otherwise(None).alias('y'))
    x=x.with_columns(((pl.col('y').rank(method='average').over('day')-1)/(pl.col('y').count().over('day')-1)-.5).cast(pl.Float32).alias('rank'))
    return x['rank'].to_numpy()


def sample_rows(day,hashes,mask,cap=CAP):
    idx=np.flatnonzero(mask);order=np.lexsort((hashes[idx],day[idx]));idx=idx[order]
    values=day[idx];starts=np.r_[0,np.flatnonzero(values[1:]!=values[:-1])+1];within=np.arange(len(idx))-np.repeat(starts,np.diff(np.r_[starts,len(idx)]))
    return idx[within<cap]


def matrix(f,idx):
    return f[idx].to_numpy(writable=True).astype(np.float32,copy=False)


def impute(a,b,c):
    with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);median=np.nanmedian(np.where(np.isfinite(a),a,np.nan),axis=0)
    median=np.nan_to_num(median).astype(np.float32)
    for x in [a,b,c]:
        for j in range(x.shape[1]):
            bad=~np.isfinite(x[:,j]);x[bad,j]=median[j]
    return median


def run(smoke=False,years=None,max_trees=300,patience=30):
    scope='v2_smoke' if smoke else 'v2';dest=OUT/'data/v2'/('smoke_predictions' if smoke else 'predictions');dest.mkdir(parents=True,exist_ok=True)
    model_dir=OUT/('models_v2_smoke' if smoke else 'models_v2');model_dir.mkdir(exist_ok=True)
    cols=list(dict.fromkeys(CLASSIC+['log_amount','rv','date','symbol','day_id','label_end','bars','amount','hold_resid1','hold_resid5']))
    source=pl.read_parquet(OUT/'data'/('sample_panel.parquet' if smoke else 'panel.parquet'),columns=cols)
    years=years or ([2026] if smoke else [2022,2023,2024,2025,2026]);runtime=[]
    for year in years:
        fold=source.filter(pl.col('date').dt.year()<=year);day=fold['day_id'].to_numpy();quality=(fold['bars'].to_numpy()>=200)&(fold['amount'].to_numpy()>0)
        hashes=fold.select(pl.struct('date','symbol').hash(seed=SEED)).to_series().to_numpy()
        if smoke:
            ids=np.unique(day);v=ids[len(ids)//2];t=ids[len(ids)*3//4];tr=fold['label_end'].to_numpy()<v-1;va=(day>=v)&(fold['label_end'].to_numpy()<t-1);te=day>=t
        else:tr,va,te=split_masks(fold,year);tr=tr&(day%2==0)
        masks={}
        for h in [1,5]:
            raw=fold[f'hold_resid{h}'].to_numpy();rank=cross_rank(day,raw,quality);eligible=quality&np.isfinite(raw)
            it=sample_rows(day,hashes,tr&eligible);iv=np.flatnonzero(va&eligible);iv=iv[np.argsort(day[iv],kind='stable')];ix=np.flatnonzero(te&quality)
            masks[h]=(it,iv,ix,raw,rank)
        for feature_group in ['classic','raw','multi']:
            names=[m for m,(_,_,g) in MODELS.items() if g==feature_group]
            pending=[m for m in names if any(not (dest/f'{year}_{m}_hold_resid{h}.parquet').exists() for h in [1,5])]
            if not pending:continue
            if feature_group=='multi':
                f=add_filters(fold.select('date','symbol','ret1','log_amount','rv'));features=CLASSIC+FILTERS;frame=pl.concat([fold.select(CLASSIC),f.select(FILTERS)],how='horizontal');del f
            else:features=CLASSIC+(['log_amount','rv'] if feature_group=='raw' else []);frame=fold.select(features)
            for h in [1,5]:
                it,iv,ix,raw,rank=masks[h];xtr=matrix(frame,it);xv=matrix(frame,iv);xt=matrix(frame,ix);med=impute(xtr,xv,xt)
                groups=np.unique(day[it],return_counts=True)[1].tolist();vgroups=np.unique(day[iv],return_counts=True)[1].tolist()
                for name in names:
                    file=dest/f'{year}_{name}_hold_resid{h}.parquet'
                    if file.exists():continue
                    kind,target,_=MODELS[name];y=raw if target=='raw' else rank;best=None;start_all=time.perf_counter()
                    grid=[{'alpha':a} for a in [1.,100.]] if kind=='ridge' else [dict(num_leaves=n,min_child_samples=k) for n,k in itertools.product([15,63],[200,2000])]
                    if kind=='ridge':scaler=StandardScaler().fit(xtr);aa=scaler.transform(xtr).astype(np.float64);bb=scaler.transform(xv).astype(np.float64)
                    for params in grid:
                        disk_check();start=time.perf_counter();base=dict(year=year,level=name,target=f'hold_resid{h}',objective=kind,target_transform=target,params=params,train_rows=len(it),valid_rows=len(iv),test_rows=len(ix))
                        log_attempt({**base,'status':'started'},scope)
                        if kind=='ridge':
                            model=Ridge(**params).fit(aa,y[it]);pv=model.predict(bb);iteration=None
                        else:
                            common=dict(**params,n_estimators=max_trees,learning_rate=.05,colsample_bytree=.7,reg_lambda=10.,verbosity=-1,n_jobs=6,random_state=SEED,device_type='cpu',deterministic=True,force_col_wise=True)
                            if kind=='lambdarank':
                                model=LGBMRanker(**common,objective='lambdarank',label_gain=list(range(32)),lambdarank_truncation_level=50)
                                yt=np.minimum(31,np.floor((rank[it]+.5)*32)).astype(np.int32);yv=np.minimum(31,np.floor((rank[iv]+.5)*32)).astype(np.int32)
                                model.fit(xtr,yt,group=groups,eval_set=[(xv,yv)],eval_group=[vgroups],eval_at=[50],callbacks=[early_stopping(patience,first_metric_only=True,verbose=False),log_evaluation(0)])
                            else:
                                model=LGBMRegressor(**common,objective='regression')
                                model.fit(xtr,y[it],eval_set=[(xv,y[iv])],eval_metric='l2',callbacks=[early_stopping(patience,first_metric_only=True,verbose=False),log_evaluation(0)])
                            pv=model.predict(xv);iteration=model.best_iteration_
                        validation=daily_ic(day[iv],pv,raw[iv])['ic'].mean();validation=float(validation) if validation is not None and np.isfinite(validation) else -1.
                        log_attempt({**base,'status':'completed','validation_rankic':validation,'best_iteration':iteration,'seconds':time.perf_counter()-start,'full_params':model.get_params()},scope)
                        if best is None or validation>best[0]:best=(validation,model,params,iteration)
                    score,model,params,iteration=best
                    pred=model.predict(scaler.transform(xt).astype(np.float64) if kind=='ridge' else xt).astype(np.float32)
                    meta=dict(year=year,model=name,horizon=h,objective=kind,target_transform=target,features=features,validation_rankic=score,selected_params=params,best_iteration=iteration,train_rows=len(it),validation_rows=len(iv),test_rows=len(ix),cap_per_training_day=CAP,training_dates='even day_id',seed=SEED,max_estimators=max_trees,early_stopping_patience=patience)
                    stem=f'{year}_{name}_hold_resid{h}'
                    if kind=='ridge':np.savez_compressed(model_dir/(stem+'.npz'),coef=model.coef_,intercept=model.intercept_,mean=scaler.mean_,scale=scaler.scale_,median=med,features=features)
                    else:model.booster_.save_model(str(model_dir/(stem+'.txt')));np.savez_compressed(model_dir/(stem+'.npz'),median=med,features=features)
                    file.with_suffix('.json').write_text(json.dumps(meta,indent=2));fold.select('date','symbol')[ix].with_columns(pl.Series('prediction',pred)).write_parquet(file,compression='zstd')
                    log_attempt({**meta,'status':'selected','level':name,'seconds':time.perf_counter()-start_all},scope)
                    print('RANK_V2',year,name,h,'ICval',round(score,5),'trees',iteration,'seconds',round(time.perf_counter()-start_all,1),flush=True);disk_check()
                    if kind=='ridge':del aa,bb
                del xtr,xv,xt;gc.collect()
            del frame;gc.collect()
    return dest


def evaluate(pred_dir=None,report_dir=None):
    dest=Path(pred_dir or OUT/'data/v2/predictions');report=Path(report_dir or OUT/'reports/v2');report.mkdir(exist_ok=True)
    ref=pl.read_parquet(OUT/'data/panel.parquet',columns=['date','symbol','hold_resid1','hold_resid5']);ics=[];metrics=[];validation=[]
    for file in sorted(dest.glob('*.parquet')):
        year,name,target=file.stem.split('_',2);q=pl.read_parquet(file);z=q.join(ref.select('date','symbol',pl.col(target).alias('actual')),on=['date','symbol'],how='left')
        di=daily_ic(z['date'].cast(pl.Int32).to_numpy(),z['prediction'].to_numpy(),z['actual'].to_numpy());di=di.rename({'day':'date','ic':'rankic'}).with_columns(pl.col('date').cast(pl.Date)).to_pandas();di['model']=name;di['target']=target;di['year']=int(year);ics.append(di)
        meta=json.loads(file.with_suffix('.json').read_text());validation.append(meta)
    ic=pd.concat(ics,ignore_index=True)
    # Include old raw Ridge/L2 for diagnostic comparisons; source predictions remain untouched.
    for name,target,level in [('OldRidgeRaw',f'hold_resid{h}','L1') for h in [1,5]]+[('OldL2Return',f'hold_resid{h}','L2') for h in [1,5]]:
        for file in sorted((OUT/'data/predictions').glob(f'*_{level}_pooled_{target}.parquet')):
            year=int(file.name[:4]);z=pl.read_parquet(file).join(ref.select('date','symbol',pl.col(target).alias('actual')),on=['date','symbol'],how='left');di=daily_ic(z['date'].cast(pl.Int32).to_numpy(),z['prediction'].to_numpy(),z['actual'].to_numpy()).rename({'day':'date','ic':'rankic'}).with_columns(pl.col('date').cast(pl.Date)).to_pandas();di['model']=name;di['target']=target;di['year']=year;ic=pd.concat([ic,di],ignore_index=True)
    increments=[]
    for (name,target),z in ic.groupby(['model','target']):
        for seg,zz in [('ALL',z),('S2',z[z.date<pd.Timestamp('2024-01-01')]),('S3',z[z.date>=pd.Timestamp('2024-01-01')])]:
            a=zz.rankic.dropna();metrics.append(dict(model=name,target=target,segment=seg,days=len(a),rankic=a.mean(),icir=a.mean()/a.std(),hac_t=hac(a)))
    for target,z in ic.groupby('target'):
        w=z.pivot(index='date',columns='model',values='rankic')
        for high,low in COMPARISONS+[('RidgeRaw','OldRidgeRaw'),('L2Return','OldL2Return')]:
            if high not in w or low not in w:continue
            for seg,zz in [('ALL',w),('S2',w[w.index<pd.Timestamp('2024-01-01')]),('S3',w[w.index>=pd.Timestamp('2024-01-01')])]:
                diff=(zz[high]-zz[low]).dropna()
                for lag in [6,20,60]:
                    t=hac(diff,lag);increments.append(dict(target=target,comparison=f'{high}-{low}',segment=seg,lags=lag,days=len(diff),delta_ic=diff.mean(),hac_t=t,p_value=2*norm.sf(abs(t)),protocol_comparison=(high,low) in COMPARISONS))
    inc=pd.DataFrame(increments);inc['p_holm']=np.nan
    for (seg,lag),g in inc[inc.protocol_comparison].groupby(['segment','lags']):
        ordered=g.p_value.sort_values();adj=np.maximum.accumulate(ordered.to_numpy()*np.arange(len(ordered),0,-1));inc.loc[ordered.index,'p_holm']=np.minimum(1,adj)
    pd.DataFrame(metrics).to_csv(report/'ranking_metrics.csv',index=False);inc.to_csv(report/'ranking_increments.csv',index=False);ic.to_parquet(OUT/'data/v2/daily_ic.parquet',index=False,compression='zstd');pd.DataFrame(validation).to_json(report/'ranking_selection.json',orient='records',indent=2)
    return pd.DataFrame(metrics),inc

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--smoke',action='store_true');a.add_argument('--years',type=int,nargs='+');a.add_argument('--evaluate',action='store_true');args=a.parse_args()
    if args.evaluate:evaluate()
    else:run(smoke=args.smoke,years=args.years,max_trees=40 if args.smoke else 300,patience=5 if args.smoke else 30)

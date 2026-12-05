"""Separate experiment: remove future opening-upper candidates from training only.

Full-universe validation/test predictions remain; hyperparameters fixed to the
primary validation-selected rank-regression configuration, no test-set selection.
"""
import gc,json,time,warnings
import numpy as np
import polars as pl
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor,early_stopping,log_evaluation
from .dataset import OUT,CLASSIC,FILTERS,add_filters,disk_check
from .benchmark import split_masks
from .ranking_v2 import SEED,CAP,cross_rank,sample_rows,matrix,impute,daily_ic,log_attempt
BASES={'ExecRidgeRank':('RidgeRank','classic'),'ExecL2Rank':('L2Rank','classic'),'ExecL2rawRank':('L2rawRank','raw'),'ExecL3Rank':('L3Rank','multi')}


def run():
    dest=OUT/'data/v2/predictions';models=OUT/'models_v2'
    cols=list(dict.fromkeys(CLASSIC+['log_amount','rv','date','symbol','day_id','label_end','bars','amount','hold_resid1','hold_resid5']))
    source=pl.read_parquet(OUT/'data/panel.parquet',columns=cols)
    flags=pl.read_parquet(OUT/'data/v2/execution_flags.parquet',columns=['date','symbol','open_upper'])
    source=source.join(flags,on=['date','symbol'],how='left',maintain_order='left')
    for year in range(2022,2027):
        fold=source.filter(pl.col('date').dt.year()<=year);day=fold['day_id'].to_numpy();quality=(fold['bars'].to_numpy()>=200)&(fold['amount'].to_numpy()>0);blocked=fold['open_upper'].fill_null(False).to_numpy()
        hashes=fold.select(pl.struct('date','symbol').hash(seed=SEED)).to_series().to_numpy();tr,va,te=split_masks(fold,year);tr=tr&(day%2==0)
        masks={}
        for h in [1,5]:
            raw=fold[f'hold_resid{h}'].to_numpy();rank=cross_rank(day,raw,quality);good=quality&np.isfinite(raw)
            base_it=sample_rows(day,hashes,tr&good);it=base_it[~blocked[base_it]]
            iv=np.flatnonzero(va&good);iv=iv[np.argsort(day[iv],kind='stable')];ix=np.flatnonzero(te&quality);masks[h]=(it,iv,ix,raw,rank,len(base_it))
        for feature_group in ['classic','raw','multi']:
            names=[name for name,(_,g) in BASES.items() if g==feature_group]
            if all((dest/f'{year}_{n}_hold_resid{h}.parquet').exists() for n in names for h in [1,5]):continue
            features=CLASSIC+(['log_amount','rv'] if feature_group=='raw' else FILTERS if feature_group=='multi' else [])
            if feature_group=='multi':
                f=add_filters(fold.select('date','symbol','ret1','log_amount','rv'));frame=pl.concat([fold.select(CLASSIC),f.select(FILTERS)],how='horizontal');del f
            else:frame=fold.select(features)
            for h in [1,5]:
                it,iv,ix,raw,rank,before=masks[h];a=matrix(frame,it);b=matrix(frame,iv);c=matrix(frame,ix);median=impute(a,b,c)
                for name in names:
                    file=dest/f'{year}_{name}_hold_resid{h}.parquet'
                    if file.exists():continue
                    base,_=BASES[name];primary=json.loads((dest/f'{year}_{base}_hold_resid{h}.json').read_text());params=primary['selected_params'];start=time.perf_counter();meta={**primary,'model':name,'primary_model':base,'training_exclusion':'T+1 opening upper-price proxy, board or possible ST5','train_rows_before':before,'train_rows':len(it),'excluded_training_rows':before-len(it),'validation_filter':'none; full universe','trial_family':'executable_training_exclusion_v2'}
                    log_attempt({**meta,'status':'started','scope':'v2_exec_training'},scope='v2_exec_training')
                    if base=='RidgeRank':
                        scaler=StandardScaler().fit(a);model=Ridge(**params).fit(scaler.transform(a).astype(np.float64),rank[it]);pv=model.predict(scaler.transform(b).astype(np.float64));p=model.predict(scaler.transform(c).astype(np.float64));iteration=None
                    else:
                        model=LGBMRegressor(**params,n_estimators=primary['max_estimators'],learning_rate=.05,colsample_bytree=.7,reg_lambda=10.,verbosity=-1,n_jobs=6,random_state=SEED,device_type='cpu',deterministic=True,force_col_wise=True,objective='regression')
                        model.fit(a,rank[it],eval_set=[(b,rank[iv])],eval_metric='l2',callbacks=[early_stopping(primary['early_stopping_patience'],first_metric_only=True,verbose=False),log_evaluation(0)]);pv=model.predict(b);p=model.predict(c);iteration=model.best_iteration_
                    allscore=daily_ic(day[iv],pv,raw[iv])['ic'].mean();allowed=~blocked[iv];execscore=daily_ic(day[iv][allowed],pv[allowed],raw[iv][allowed])['ic'].mean()
                    meta.update(validation_rankic=allscore,validation_ex_open_limit_ic=execscore,best_iteration=iteration,seconds=time.perf_counter()-start)
                    stem=f'{year}_{name}_hold_resid{h}'
                    if base=='RidgeRank':np.savez_compressed(models/(stem+'.npz'),coef=model.coef_,intercept=model.intercept_,mean=scaler.mean_,scale=scaler.scale_,median=median,features=features)
                    else:model.booster_.save_model(str(models/(stem+'.txt')));np.savez_compressed(models/(stem+'.npz'),median=median,features=features)
                    file.with_suffix('.json').write_text(json.dumps(meta,indent=2));fold.select('date','symbol')[ix].with_columns(pl.Series('prediction',np.asarray(p,dtype=np.float32))).write_parquet(file,compression='zstd')
                    log_attempt({**meta,'status':'completed','level':name},scope='v2_exec_training');print('EXEC_TRAIN',year,name,h,'removed',before-len(it),'val',allscore,'seconds',round(time.perf_counter()-start,1),flush=True);disk_check()
                del a,b,c;gc.collect()
            del frame;gc.collect()
if __name__=='__main__':run()

"""Forward execution flags are label metadata, never predictor features."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import norm
from .dataset import OUT,disk_check
from .ranking_v2 import daily_ic
from .benchmark import hac
D=OUT/'data/v2';R=OUT/'reports/v2'
UNIVERSES={'all':None,'ex_one_price':'one_price_upper','ex_open_limit':'open_upper','ex_one_price_board':'one_price_board','ex_open_limit_board':'open_board'}


def build_flags(panel=None,save=True):
    if panel is None:panel=pl.read_parquet(OUT/'data/panel.parquet',columns=['date','symbol','day_id','open','high','low','prev_close','factor','amount'])
    q=panel.select('date','symbol','day_id','open','high','low','prev_close','factor','amount').sort(['symbol','date'])
    q=q.with_columns((pl.col('prev_close').cast(pl.Float64)*pl.col('factor').shift(1).over('symbol').cast(pl.Float64)/pl.col('factor').cast(pl.Float64)).alias('reference'))
    special=pl.col('symbol').str.contains('XBSE')|pl.col('symbol').str.starts_with('688')|pl.col('symbol').str.starts_with('689')|((pl.col('symbol').str.starts_with('300')|pl.col('symbol').str.starts_with('301'))&(pl.col('date')>=pl.date(2020,8,24)))
    rate=pl.when(pl.col('symbol').str.contains('XBSE')).then(.3).when(special).then(.2).otherwise(.1)
    q=q.with_columns(((pl.col('reference')*(1+rate)*100+.500000001).floor()/100).alias('board_price'),((pl.col('reference')*1.05*100+.500000001).floor()/100).alias('st5_price'))
    q=q.with_columns(((pl.col('open')-pl.col('board_price')).abs()<.0051).fill_null(False).alias('current_board'),((~special)&((pl.col('open')-pl.col('st5_price')).abs()<.0051)).fill_null(False).alias('current_st5'),(pl.col('high')==pl.col('low')).alias('current_one'),(pl.col('amount')>0).alias('current_trade'))
    q=q.with_columns((pl.col('current_st5')&~pl.col('current_board')).alias('current_st5'))
    q=q.with_columns((pl.col('current_board')|pl.col('current_st5')).alias('current_upper'))
    q=q.with_columns((pl.col('current_one')&pl.col('current_board')).alias('current_one_board'),(pl.col('current_one')&pl.col('current_upper')).alias('current_one_upper'))
    contiguous=(pl.col('day_id').shift(-1).over('symbol')-pl.col('day_id'))==1
    mapping={'open_board':'current_board','possible_st5':'current_st5','one_price_upper':'current_one_upper','one_price_board':'current_one_board','open_upper':'current_upper','next_positive_trade':'current_trade'}
    result=q.select('date','symbol',*[pl.when(contiguous).then(pl.col(src).shift(-1).over('symbol')).otherwise(None).alias(name) for name,src in mapping.items()])
    if save:result.write_parquet(D/'execution_flags.parquet',compression='zstd');disk_check()
    return result


def prediction_sources():
    for level in ['L0','L1','L2','L2raw','L3']:
        for h in [1,5]:
            for f in sorted((OUT/'data/predictions').glob(f'*_{level}_pooled_hold_resid{h}.parquet')):yield f,'Old_'+level,h
    for f in sorted((D/'predictions').glob('*.parquet')):
        _,name,target=f.stem.split('_',2);yield f,name,int(target[-1])


def evaluate():
    flags=pl.read_parquet(D/'execution_flags.parquet');ref=pl.read_parquet(OUT/'data/panel.parquet',columns=['date','symbol','hold_resid1','hold_resid5','open','factor','day_id']).sort(['symbol','date']).with_columns((pl.col('open').cast(pl.Float64)*pl.col('factor').cast(pl.Float64)).alias('ao'))
    for h in [1,5]:
        ref=ref.with_columns(pl.when(pl.col(f'hold_resid{h}').is_not_null()).then(pl.col('ao').shift(-(h+1)).over('symbol')/pl.col('ao').shift(-1).over('symbol')-1).alias(f'raw{h}'))
    ref=ref.select('date','symbol','hold_resid1','hold_resid5','raw1','raw5');all_ic=[];counts=[]
    for file,name,h in prediction_sources():
        year=int(file.name[:4]);truth=ref.filter(pl.col('date').dt.year()==year).select('date','symbol',pl.col(f'hold_resid{h}').alias('truth'),pl.col(f'raw{h}').alias('raw_label'))
        p=pl.read_parquet(file).join(truth,on=['date','symbol'],how='left').join(flags.filter(pl.col('date').dt.year()==year),on=['date','symbol'],how='left')
        for universe,field in UNIVERSES.items():
            q=p if field is None else p.filter(pl.col(field).is_not_null()&~pl.col(field)&pl.col('next_positive_trade').fill_null(False))
            di=daily_ic(q['date'].cast(pl.Int32).to_numpy(),q['prediction'].to_numpy(),q['truth'].to_numpy()).rename({'day':'date','ic':'rankic'}).with_columns(pl.col('date').cast(pl.Date)).to_pandas();di['model']=name;di['target']=f'hold_resid{h}';di['universe']=universe;di['year']=year;all_ic.append(di)
        for n in [20,50,100]:
            top=p.sort(['date','prediction','symbol'],descending=[False,True,False]).group_by('date',maintain_order=True).head(n)
            for criterion in ['one_price_upper','open_upper','one_price_board','open_board','possible_st5']:
                known=top.filter(pl.col(criterion).is_not_null());blocked=known.filter(pl.col(criterion));allowed=known.filter(~pl.col(criterion))
                counts.append(dict(model=name,year=year,horizon=h,n=n,criterion=criterion,selected=len(top),flag_known=len(known),blocked=len(blocked),blocked_known_labels=blocked['raw_label'].drop_nulls().len(),allowed_known_labels=allowed['raw_label'].drop_nulls().len(),unknown_labels=top['raw_label'].null_count(),blocked_label_mean=blocked['raw_label'].mean(),allowed_label_mean=allowed['raw_label'].mean(),blocked_label_sum=blocked['raw_label'].sum(),allowed_label_sum=allowed['raw_label'].sum()))
        print('EXEC_DIAGNOSTIC',year,name,h,flush=True);disk_check()
    ic=pd.concat(all_ic,ignore_index=True);metrics=[];deltas=[]
    for (model,target,universe),g in ic.groupby(['model','target','universe']):
        for segment,z in [('ALL',g),('S2',g[g.date<pd.Timestamp('2024-01-01')]),('S3',g[g.date>=pd.Timestamp('2024-01-01')])]:
            a=z.rankic.dropna();metrics.append(dict(model=model,target=target,universe=universe,segment=segment,days=len(a),rankic=a.mean(),hac_t=hac(a),mean_stocks=z.n.mean()))
    pairs=[('L2Rank','RidgeRank'),('L2Lambda','RidgeRank'),('L3Rank','L2rawRank'),('L3Lambda','L2rawLambda')]+[(f'Exec{x}',x) for x in ['RidgeRank','L2Rank','L2rawRank','L3Rank']]+[('ExecL2Rank','ExecRidgeRank'),('ExecL3Rank','ExecL2rawRank')]
    for (target,universe),g in ic.groupby(['target','universe']):
        w=g.pivot(index='date',columns='model',values='rankic')
        for high,low in pairs:
            if high not in w or low not in w:continue
            diff=(w[high]-w[low]).dropna()
            for lag in [6,20,60]:
                t=hac(diff,lag);deltas.append(dict(target=target,universe=universe,comparison=f'{high}-{low}',lags=lag,delta_ic=diff.mean(),hac_t=t,p_value=2*norm.sf(abs(t)),family='execution_training_control' if high.startswith('Exec') else 'ranking_reassessment'))
    diff=pd.DataFrame(deltas);diff['p_holm']=np.nan
    for _,g in diff.groupby(['universe','lags','family']):
        s=g.p_value.sort_values();a=np.maximum.accumulate(s.to_numpy()*np.arange(len(s),0,-1));diff.loc[s.index,'p_holm']=np.minimum(1,a)
    ic.to_parquet(D/'execution_daily_ic.parquet',index=False,compression='zstd');pd.DataFrame(metrics).to_csv(R/'execution_ic.csv',index=False);diff.to_csv(R/'execution_ic_deltas.csv',index=False);c=pd.DataFrame(counts);c.to_csv(R/'blocked_candidates_by_year.csv',index=False)
    group=c.groupby(['model','horizon','n','criterion'],as_index=False).agg(selected=('selected','sum'),flag_known=('flag_known','sum'),blocked=('blocked','sum'),blocked_known_labels=('blocked_known_labels','sum'),allowed_known_labels=('allowed_known_labels','sum'),unknown_labels=('unknown_labels','sum'),blocked_label_sum=('blocked_label_sum','sum'),allowed_label_sum=('allowed_label_sum','sum'))
    group['blocked_label_mean']=group.blocked_label_sum/group.blocked_known_labels.replace(0,np.nan);group['allowed_label_mean']=group.allowed_label_sum/group.allowed_known_labels.replace(0,np.nan);group['blocked_fraction']=group.blocked/group.flag_known;group.to_csv(R/'blocked_candidates.csv',index=False)

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--build',action='store_true');args=a.parse_args()
    if args.build:build_flags()
    else:evaluate()

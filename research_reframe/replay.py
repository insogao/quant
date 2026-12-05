"""Replay selected final probability models; no retraining or new selection."""
import json
import numpy as np
import polars as pl
from lightgbm import Booster
from .dataset import OUT,CLASSIC,FILTERS,add_filters,disk_check
from .benchmark import split_masks,clean_matrix,append_attempt

def probabilities(d,pred_dir=None):
    dest=pred_dir or OUT/'data/predictions'
    for year in [2022,2023,2024,2025,2026]:
        fold=d.filter(pl.col('date').dt.year()<=year).sort(['symbol','date'])
        _,_,te=split_masks(fold,year);te=te&(fold['bars'].to_numpy()>=200)&(fold['amount'].to_numpy()>0)
        test=fold.filter(pl.Series(te));base=test.select('date','symbol')
        for level in ['L2','L3']:
            stem=f'{year}_{level}_pooled_reversal_None';meta=np.load(OUT/'models'/(stem+'.npz'))
            features=meta['features'].tolist()
            if level=='L3':
                filt=add_filters(fold.select('date','symbol','ret1','log_amount','rv')).filter(pl.Series(te))
                x=clean_matrix(pl.concat([test.select(CLASSIC),filt.select(FILTERS)],how='horizontal'),features)
            else:x=clean_matrix(test,features)
            x=np.where(np.isnan(x),meta['median'],x)
            model=Booster(model_file=str(OUT/'models'/(stem+'.txt')));pred=np.clip(model.predict(x,num_threads=6),0,1).astype(np.float32)
            file=dest/f'{year}_{level}_pooled_reversal.parquet'
            base.with_columns(pl.Series('prediction',pred)).write_parquet(file,compression='zstd')
            file.with_suffix('.json').write_text(json.dumps({'None':{'fixed':True,'lo':0.,'hi':1.}}))
            append_attempt(dict(status='postprocess_corrected',year=year,level=level,target='reversal',reason='Probability is conditional mean. Median residual shift applies only to continuous targets; selected model unchanged.'))
            disk_check();print('REPLAY_PROBABILITY',year,level,flush=True)

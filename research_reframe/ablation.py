"""Exploratory L2_raw input-channel control, same folds and search as L2."""
import json,time
import numpy as np
import polars as pl
from .dataset import OUT,CLASSIC,disk_check
from .benchmark import split_masks,clean_matrix,fit_one

def run(d):
    dest=OUT/'data/predictions';dest.mkdir(exist_ok=True)
    for year in [2022,2023,2024,2025,2026]:
        fold=d.filter(pl.col('date').dt.year()<=year)
        features=CLASSIC+['log_amount','rv'];x=clean_matrix(fold,features)
        tr,va,te=split_masks(fold,year);tr=tr&(fold['day_id'].to_numpy()%2==0)
        quality=(fold['bars'].to_numpy()>=200)&(fold['amount'].to_numpy()>0)
        for h in [1,5]:
            target=f'hold_resid{h}';file=dest/f'{year}_L2raw_pooled_{target}.parquet'
            if file.exists() and file.with_suffix('.json').exists():continue
            y=fold[target].to_numpy();eligible=quality&np.isfinite(y);a=tr&eligible;b=va&eligible;c=te&quality
            p,lo,hi=fit_one('L2raw',x[a],y[a],x[b],y[b],x[c],features,year,target,'pooled',None)
            fold.select('date','symbol').filter(pl.Series(c)).with_columns(pl.Series('prediction',p.astype(np.float32))).write_parquet(file,compression='zstd')
            file.with_suffix('.json').write_text(json.dumps({'None':{'fixed':False,'lo':float(np.median(lo-p)),'hi':float(np.median(hi-p))}}));disk_check()
            print('ABLATION',year,target,'ROWS',int(a.sum()),int(b.sum()),int(c.sum()),flush=True)

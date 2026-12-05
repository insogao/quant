"""Fold2024 prerequisites, allowed train/validation only; no new L3 tuning."""
import json,shutil
import numpy as np
import polars as pl
import lightgbm as lgb
from ..common import CODE,OUT,DATA,write_json,sha256
from ..access import public_scan
from ..store import Store
from ...dataset import CLASSIC,FILTERS,add_filters
from ...ranking_v2 import matrix,impute,daily_ic
from .content_audit import audit

def prepare():
    norm=DATA/'normalization_2024.json'
    if not norm.exists():
        store=Store(fold=2024); fit,_=store.split_pretrain(); store.fit_normalization(fit,norm)
        del store
    base=CODE/'engineering_v2/results/l3_audit_2024'; base.mkdir(parents=True,exist_ok=True)
    if not (base/'H5.json').exists():
        cols=list(dict.fromkeys(CLASSIC+['log_amount','rv','symbol','date','day_id','bars','amount','hold_resid5']))
        source=public_scan(OUT/'data/panel.parquet').filter(pl.col('date').dt.year()<2024).select(cols).collect(engine='streaming')
        filters=add_filters(source.select('date','symbol','ret1','log_amount','rv'))
        frame=pl.concat([source.select(CLASSIC),filters.select(FILTERS)],how='horizontal')
        tr=pl.read_parquet(DATA/'protocol/2024_H5_train.parquet'); va=pl.read_parquet(DATA/'protocol/2024_H5_valid.parquet')
        index=source.select('symbol','date').with_row_index('_i')
        it=tr.join(index,on=['symbol','date'],maintain_order='left')['_i'].to_numpy(); iv=va.join(index,on=['symbol','date'],maintain_order='left')['_i'].to_numpy()
        xtr=matrix(frame,it); xv=matrix(frame,iv); impute(xtr,xv,np.empty((0,xtr.shape[1]),np.float32))
        original=OUT/'models_v2/2024_L3Rank_hold_resid5.txt'; model=lgb.Booster(model_file=str(original)); pred=model.predict(xv,num_threads=4)
        daily=daily_ic(source['day_id'].to_numpy()[iv],pred,source['hold_resid5'].to_numpy()[iv]); daily.write_parquet(base/'H5_daily_validation_ic.parquet')
        va.select('symbol','date','day_id').with_columns(pl.Series('prediction',pred)).write_parquet(base/'H5_validation_predictions.parquet')
        tree=base/original.name
        with original.open('rb') as s,tree.open('xb') as d: shutil.copyfileobj(s,d)
        write_json(base/'H5.json',dict(fold=2024,horizon=5,frozen_train_sha256=sha256(DATA/'protocol/2024_H5_train.parquet'),tree_sha256=sha256(tree),validation_ic=float(daily['ic'].mean()),train_rows=len(tr),validation_rows=len(va),method='archived booster with train-key median imputation; no retuning',test_access=False))
    audit(2024,5)

if __name__=='__main__': prepare()

"""Validation-only execution mask and daily differentiable rank objective."""
import hashlib
import numpy as np
import polars as pl
import torch
from .common import OUT
from .access import public_scan
from ..decision_v2 import at_limit
from ..ranking_v2 import daily_ic
from ..benchmark import hac

def daily_order(days,rng):
    groups=[np.flatnonzero(days==d) for d in np.unique(days)]
    assert all(len(g)==1024 for g in groups), 'Daily loss requires full 1024-stock groups'
    return np.concatenate([groups[i] for i in rng.permutation(len(groups))])

def differentiable_rank_loss(pred,target,tau=.1):
    # r_i = 1/2 + sum_j sigmoid((p_i-p_j)/tau); self term contributes 1/2.
    # L = 1 - Pearson(r, target_rank). Computed independently for one trading day.
    rank=.5+torch.sigmoid((pred[:,None]-pred[None,:])/tau).sum(1)
    a=rank-rank.mean(); b=target-target.mean()
    return 1-(a*b).sum()/(a.square().sum()*b.square().sum()).clamp_min(1e-12).sqrt()

def execution_mask(keys,market):
    # Caller supplies data through validation end only; future validation outcomes
    # are used exclusively for evaluation eligibility, never for model inputs.
    q=market.sort(['symbol','date']).with_columns(
        pl.col('open').shift(-1).over('symbol').alias('next_open'),
        pl.col('date').shift(-1).over('symbol').alias('next_date'),
        pl.col('day_id').shift(-1).over('symbol').alias('next_day'),
        (pl.col('close').cast(pl.Float64)*pl.col('factor').cast(pl.Float64)/pl.col('factor').shift(-1).over('symbol').cast(pl.Float64)).alias('next_reference'))
    z=keys.join(q.select('symbol','date','next_open','next_date','next_day','next_reference'),on=['symbol','date'],how='left',maintain_order='left')
    flags=[]
    for r in z.iter_rows(named=True):
        known=r['next_day']==r['day_id']+1 and r['next_reference'] is not None and np.isfinite(r['next_reference']) and r['next_reference']>0 and r['next_open'] is not None and np.isfinite(r['next_open'])
        if not known: raise ValueError('Unknown next-day execution reference in eligible validation keys')
        flags.append(not at_limit(r['symbol'],r['next_date'],r['next_open'],r['next_reference'],True,'price_band'))
    return np.array(flags,bool)

def execution_eligibility(va,store,fold=None):
    fold=fold if fold is not None else getattr(store,'fold',2025)
    key=(fold,hashlib.sha256(va.select('symbol','date','day_id').hash_rows(seed=20261128).to_numpy().tobytes()).hexdigest())
    if not hasattr(store,'execution_masks'): store.execution_masks={}
    if key not in store.execution_masks:
        market=(public_scan(OUT/'data/panel.parquet').filter(pl.col('date').dt.year()<fold)
            .select('symbol','date','day_id','open','close','factor').collect())
        store.execution_masks[key]=execution_mask(va.select('symbol','date','day_id'),market)
    return store.execution_masks[key]

def validation_metrics(va,pred,store,fold=None):
    ok=execution_eligibility(va,store,fold)
    ic=daily_ic(va['day_id'].to_numpy()[ok],pred[ok],va['truth'].to_numpy()[ok])['ic'].drop_nulls().to_numpy()
    return dict(ic=float(ic.mean()),hac6_t=hac(ic),days=len(ic),rows=int(ok.sum()))

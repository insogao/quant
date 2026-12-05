"""Reproduce L3Rank test RankIC from saved v2 boosters (no retraining).

Mirrors ranking_v2.run feature/test-mask/impute logic; compares to reports/v2/ranking_metrics.csv.
"""
import sys
sys.path.insert(0, r'D:\quant')
import numpy as np, pandas as pd, polars as pl, lightgbm as lgb
from research_reframe.dataset import OUT, CLASSIC, FILTERS, add_filters
from research_reframe.benchmark import split_masks, hac
from research_reframe.ranking_v2 import daily_ic

cols = list(dict.fromkeys(CLASSIC + ['log_amount', 'rv', 'date', 'symbol', 'day_id', 'label_end', 'bars', 'amount', 'hold_resid1', 'hold_resid5']))
src = pl.read_parquet(OUT / 'data/panel.parquet', columns=cols)
rows = []
for year in [2022, 2023, 2024, 2025, 2026]:
    fold = src.filter(pl.col('date').dt.year() <= year)
    quality = (fold['bars'].to_numpy() >= 200) & (fold['amount'].to_numpy() > 0)
    _, _, te = split_masks(fold, year)
    ix = np.flatnonzero(te & quality)
    f = add_filters(fold.select('date', 'symbol', 'ret1', 'log_amount', 'rv'))
    frame = pl.concat([fold.select(CLASSIC), f.select(FILTERS)], how='horizontal')
    xt = frame[ix].to_numpy(writable=True).astype(np.float32, copy=False)
    del f, frame
    for h in [1, 5]:
        stem = OUT / 'models_v2' / f'{year}_L3Rank_hold_resid{h}'
        meta = np.load(str(stem) + '.npz', allow_pickle=True)
        assert list(meta['features']) == CLASSIC + FILTERS
        x = xt.copy()
        for j in range(x.shape[1]):
            bad = ~np.isfinite(x[:, j]); x[bad, j] = meta['median'][j]
        pred = lgb.Booster(model_file=str(stem) + '.txt').predict(x).astype(np.float32)
        truth = fold[f'hold_resid{h}'].to_numpy()[ix]
        di = daily_ic(fold['date'].cast(pl.Int32).to_numpy()[ix], pred, truth).to_pandas()
        di['date'] = pd.to_datetime(di['day'], unit='D'); di['h'] = h; rows.append(di)
        print(year, h, 'IC', round(di.ic.mean(), 5), flush=True)
ic = pd.concat(rows)
for h, z in ic.groupby('h'):
    for seg, zz in [('ALL', z), ('S2', z[z.date < '2024-01-01']), ('S3', z[z.date >= '2024-01-01'])]:
        a = zz.ic.dropna(); print(f'hold_resid{h}', seg, len(a), round(a.mean(), 6), round(hac(a), 3))

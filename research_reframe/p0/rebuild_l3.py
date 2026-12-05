"""Rebuild frozen L3Rank test predictions (2022-2026-09) from models_v2 boosters, memory-safe.

Same logic as tools/repro_l3.py / ranking_v2.run, but filters are computed per symbol batch
(filters are causal per symbol, so values equal those computed on each expanding fold).
"""
from common import *
import gc
import numpy as np, pandas as pd, lightgbm as lgb
from research_reframe.dataset import CLASSIC, FILTERS, add_filters
from research_reframe.benchmark import hac
from research_reframe.ranking_v2 import daily_ic

watchdog()
YEARS = [2022, 2023, 2024, 2025, 2026]
dest = DP0 / 'l3_predictions'
cols = list(dict.fromkeys(CLASSIC + ['log_amount', 'rv', 'date', 'symbol', 'day_id', 'bars', 'amount', 'hold_resid1', 'hold_resid5']))

cal = scan_panel().select('date', 'day_id').unique().collect().sort('date')
first_test_day = {y: int(cal.filter(pl.col('date').dt.year() == y)['day_id'].min()) + 6 for y in YEARS}
symbols = scan_panel().select('symbol').unique().collect()['symbol'].sort().to_list()
boosters, medians = {}, {}
for y in YEARS:
    for h in [1, 5]:
        stem = OUT / 'models_v2' / f'{y}_L3Rank_hold_resid{h}'
        meta = np.load(str(stem) + '.npz', allow_pickle=True)
        assert list(meta['features']) == CLASSIC + FILTERS
        boosters[y, h] = lgb.Booster(model_file=str(stem) + '.txt'); medians[y, h] = meta['median']

out = {(y, h): [] for y in YEARS for h in [1, 5]}
B = 600
for b in range(0, len(symbols), B):
    batch = symbols[b:b + B]
    d = scan_panel().filter(pl.col('symbol').is_in(batch)).select(cols).collect().sort(['symbol', 'date'])
    f = add_filters(d.select('date', 'symbol', 'ret1', 'log_amount', 'rv'))
    assert (f['symbol'] == d['symbol']).all() and (f['date'] == d['date']).all()
    year = d['date'].dt.year().to_numpy(); day = d['day_id'].to_numpy()
    quality = (d['bars'].to_numpy() >= 200) & (d['amount'].to_numpy() > 0)
    for y in YEARS:
        ix = np.flatnonzero((year == y) & (day >= first_test_day[y]) & quality)
        if not len(ix): continue
        xt = pl.concat([d.select(CLASSIC), f.select(FILTERS)], how='horizontal')[ix].to_numpy(writable=True).astype(np.float32, copy=False)
        for h in [1, 5]:
            x = xt.copy(); med = medians[y, h]
            for j in range(x.shape[1]):
                bad = ~np.isfinite(x[:, j]); x[bad, j] = med[j]
            pred = boosters[y, h].predict(x, num_threads=6).astype(np.float32)
            out[y, h].append(d.select('date', 'symbol', f'hold_resid{h}')[ix].with_columns(pl.Series('prediction', pred)))
        del xt, x
    del d, f; gc.collect()
    print('batch', b, 'peak GiB', round(peak_gib(), 2), flush=True)

ref = pd.read_csv(OUT / 'reports/v2/ranking_metrics.csv'); ref = ref[ref.model == 'L3Rank']
rows = []
for h in [1, 5]:
    ics = []
    for y in YEARS:
        p = pl.concat(out[y, h]).sort(['date', 'symbol'])
        p.select('date', 'symbol', 'prediction').write_parquet(dest / f'{y}_L3Rank_hold_resid{h}.parquet', compression='zstd')
        di = daily_ic(p['date'].cast(pl.Int32).to_numpy(), p['prediction'].to_numpy(), p[f'hold_resid{h}'].to_numpy()).to_pandas()
        di['date'] = pd.to_datetime(di['day'], unit='D'); ics.append(di)
    ic = pd.concat(ics)
    for seg, z in [('ALL', ic), ('S2', ic[ic.date < '2024-01-01']), ('S3', ic[ic.date >= '2024-01-01'])]:
        a = z.ic.dropna(); r = ref[(ref.target == f'hold_resid{h}') & (ref.segment == seg)].iloc[0]
        rows.append(dict(h=h, segment=seg, days=len(a), rankic=a.mean(), hac_t=hac(a), ref_days=r.days, ref_rankic=r.rankic, diff=a.mean() - r.rankic))
res = pd.DataFrame(rows); print(res.to_string())
res.to_csv(DP0 / 'l3_rebuild_ic_check.csv', index=False)
ok = bool((res['diff'].abs() < 1e-6).all() and (res.days == res.ref_days).all())
print('REBUILD_OK', ok, 'peak GiB', round(peak_gib(), 2))
log_attempt(dict(status='completed' if ok else 'failed', item='P0-1', job='rebuild_l3_predictions', max_abs_ic_diff=float(res['diff'].abs().max()), peak_rss_gib=peak_gib(), code_sha256=sha256(__file__)))

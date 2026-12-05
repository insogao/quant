"""Shared helpers for S1 (convertible-bond channel). Writes only to s1/ and data/s1/."""
import sys
sys.path.insert(0, r'D:\quant\research_reframe\p0')
from common import *   # noqa: F401,F403  (watchdog, CUTOFF, read_panel, sha256, ...)
import numpy as np, pandas as pd
from scipy.stats import norm
from research_reframe.benchmark import hac
from research_reframe.decision import performance

S1 = OUT / 's1'; DS1 = OUT / 'data/s1'
CB = Path(r'D:\quant\cb_quant_db\data')
V = 20000.
REFORM = pd.Timestamp('2022-08-01')
D = datetime.date


def log_s1(row):
    row = {'trial_family': 's1_cb', 'scope': 's1', 'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(), **row}
    with ATTEMPTS.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, default=str, ensure_ascii=False) + '\n')


def cb_fee(value, price, sig, adv, mult=1., stamp=0.):
    sig = np.where(np.isfinite(sig), sig, .02); adv = np.where(np.isfinite(adv) & (adv > 0), adv, 1e7)
    f = np.maximum(5., value * .0001) + value * np.maximum(.0001, .0005 / price) + value * np.minimum(.1, np.maximum(sig, 0) * np.sqrt(value / adv))
    return f * mult + value * stamp


def net_return(p_in, p_out, sig_in, adv_in, sig_out, adv_out, mult=1., stamp=0.):
    gross = p_out / p_in - 1
    fb = cb_fee(V, p_in, sig_in, adv_in, mult)
    vs = V * (1 + gross); fs = cb_fee(vs, p_out, sig_out, adv_out, mult, stamp)
    return gross, (vs - fs) / (V + fb) - 1


def tstats(df, col, date='date'):
    t = df[np.isfinite(df[col])]
    if len(t) < 3: return dict(trades=len(t))
    daily = t.groupby(date)[col].mean(); ht = hac(daily.to_numpy())
    return dict(trades=len(t), days=len(daily), mean=float(t[col].mean()), daily_mean=float(daily.mean()), median=float(t[col].median()), win=float((t[col] > 0).mean()), hac_t=ht, p_one=float(1 - norm.cdf(ht)) if np.isfinite(ht) else np.nan)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, j in enumerate(o): run = max(run, (m - r) * p[j]); adj[j] = min(1, run)
    return adj


def portfolio(df, col, cal, date='date'):
    s = df[np.isfinite(df[col])].groupby(date)[col].mean().reindex(cal).fillna(0.)
    segs = [('ALL', np.ones(len(cal), bool)), ('S1', cal < '2022-01-01'), ('S2', (cal >= '2022-01-01') & (cal < '2024-01-01')), ('S3', cal >= '2024-01-01'), ('pre', cal < REFORM), ('post', cal >= REFORM)]
    return [dict(segment=seg, active_days=int((s[m] != 0).sum()), **performance(s[m].to_numpy())) for seg, m in segs if m.any()]


def limit_price(ref, rate, up=True):
    return ((ref * (1 + rate if up else 1 - rate)) * 100 + .500000001).floor() / 100

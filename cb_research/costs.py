"""Execution-cost calibration (Revision 01). Read-only on cb_quant_db.

Separates three things the original calibration conflated:
- signed drift open -> VWAP15 (a market move, not a cost; applied symmetrically to buys and sells),
- half-spread (a cost, from local ticks with buy/sell flags and Abdi-Ranaldo on 1m bars),
- square-root impact k*sigma*sqrt(participation), sigma = trailing 20-session close-to-close vol known at T.
The original |VWAP15/open-1| median stays available as the stress model (cost_model='abs_median').
Tick data (2026-10/11) lie outside the research window; they are used only to estimate a cost
parameter, never as a signal, as allowed by the handoff (section 0: ticks only for impact cost).
"""
import duckdb
import numpy as np
import pandas as pd
from cb_research.config import DATA, OUT, END

BINS = [0, 1e7, 5e7, np.inf]
LABELS = ['<1000万', '1000-5000万', '>=5000万']
DEFAULT_HALF_SPREAD_BPS = 5.0   # used when amount bin is unknown
DEFAULT_SIGMA = 0.02


def amount_bin(a):
    return pd.cut(pd.Series(np.asarray(a, dtype=float)), BINS, labels=LABELS)


def winsorized_mean(x, q=0.01):
    x = pd.Series(x).dropna()
    if not len(x): return np.nan
    lo, hi = x.quantile(q), x.quantile(1 - q)
    return float(x.clip(lo, hi).mean())


def tick_half_spread(ticks):
    """Effective half-spread per bond-day: within each minute, (VWAP of buyer-initiated - VWAP of
    seller-initiated)/2/mid, amount-weighted over minutes. bs_flag 0=buy, 1=sell, 2=neutral/auction."""
    t = ticks[ticks.bs_flag.isin([0, 1]) & (ticks.volume > 0)].copy()
    t['minute'] = t.time_str.str[:5]; t['amt'] = t.price * t.volume * 10
    g = t.groupby(['symbol', 'trading_date', 'minute', 'bs_flag']).agg(a=('amt', 'sum'), v=('volume', 'sum')).reset_index()
    g['vw'] = g.a / (g.v * 10)
    w = g.pivot_table(index=['symbol', 'trading_date', 'minute'], columns='bs_flag', values=['vw', 'a']).dropna()
    if not len(w): return pd.Series(dtype=float)
    mid = (w[('vw', 0)] + w[('vw', 1)]) / 2
    hs = (w[('vw', 0)] - w[('vw', 1)]) / 2 / mid; wt = w[('a', 0)] + w[('a', 1)]
    df = pd.DataFrame(dict(hs=hs.to_numpy(), wt=wt.to_numpy()), index=w.index)
    return df.groupby(level=[0, 1]).apply(lambda z: np.average(z.hs, weights=z.wt))


def abdi_ranaldo(bars):
    """Abdi-Ranaldo (2017) half-spread per bond-day from 1m close/high/low: s^2=4E[(c-eta_t)(c-eta_t+1)]."""
    b = bars.sort_values(['bond_code', 'datetime']).copy()
    b['lc'] = np.log(b.close); b['eta'] = (np.log(b.high) + np.log(b.low)) / 2
    b['eta_next'] = b.groupby(['bond_code', 'd']).eta.shift(-1)
    b['prod'] = (b.lc - b.eta) * (b.lc - b.eta_next)
    r = b.groupby(['bond_code', 'd']).agg(s2=('prod', 'mean'), n=('prod', 'count'), amt=('amount', 'sum')).reset_index()
    r['hs'] = np.sqrt((4 * r.s2).clip(lower=0)) / 2
    return r


def estimate_spreads():
    c = duckdb.connect()
    ticks = c.sql(f"""SELECT symbol,trading_date,time_str,price,volume,bs_flag FROM
        read_parquet('{DATA}/parquet/bond_ticks/source=pytdxdata/**/*.parquet',union_by_name=true)""").df()
    tick_open = ticks[(ticks.time_str >= '09:30:00') & (ticks.time_str < '09:45:00')]
    day_amt = (ticks.price * ticks.volume * 10).groupby([ticks.symbol, ticks.trading_date]).sum()
    tk = pd.concat([day_amt.rename('day_amount'), tick_half_spread(tick_open).rename('hs_open'), tick_half_spread(ticks[ticks.time_str >= '09:30:00']).rename('hs_all')], axis=1).reset_index()
    tk['bin'] = amount_bin(tk.day_amount).to_numpy()
    base = c.sql(f"SELECT substr(symbol,3) bond_code,datetime,high,low,close,amount,0 pr FROM read_parquet('{DATA}/parquet/bond_minute/**/*.parquet',union_by_name=true) WHERE period='1m'").df()
    extra = c.sql(f"SELECT code bond_code,make_timestamp(year,month,day,hour,minute,0) datetime,high,low,close,amount,1 pr FROM read_parquet('{DATA}/supplement/1m/*.parquet',union_by_name=true)").df()
    bars = pd.concat([base, extra]).sort_values('pr').drop_duplicates(['bond_code', 'datetime'])
    bars = bars[(bars.high > 0) & (bars.low > 0) & (bars.close > 0) & (bars.datetime < pd.Timestamp(END) + pd.Timedelta(days=1))].copy()
    bars['d'] = bars.datetime.dt.normalize()
    mod = bars.datetime.dt.hour * 60 + bars.datetime.dt.minute
    ar_all = abdi_ranaldo(bars); ar_all = ar_all[ar_all.n >= 100]
    ar_open = abdi_ranaldo(bars[(mod > 570) & (mod <= 585)]).rename(columns=dict(hs='hs_open'))[['bond_code', 'd', 'hs_open']]
    ar = ar_all.merge(ar_open, on=['bond_code', 'd'], how='left'); ar['bin'] = amount_bin(ar.amt).to_numpy()
    rows = []
    for lab in LABELS:
        a = tk[tk.bin == lab]; b = ar[ar.bin == lab]
        rows.append(dict(bin=lab, tick_days=len(a), tick_open_median_bps=a.hs_open.median() * 1e4, tick_all_median_bps=a.hs_all.median() * 1e4,
                         ar_days=len(b), ar_open_median_bps=b.hs_open.median() * 1e4, ar_all_median_bps=b.hs.median() * 1e4,
                         ar_open_p75_bps=b.hs_open.quantile(.75) * 1e4))
    s = pd.DataFrame(rows)
    # Main half-spread: the largest of the opening-window medians (conservative across estimators).
    s['half_spread_bps'] = s[['tick_open_median_bps', 'ar_open_median_bps', 'ar_all_median_bps']].max(axis=1).fillna(DEFAULT_HALF_SPREAD_BPS)
    return s


def calibrate_costs(p, dates, codes, v, spreads=None):
    """Returns (cost arrays, calibration table). Bins use the T (signal-day) amount, never T+1."""
    spreads = estimate_spreads() if spreads is None else spreads
    x = p[['bond_code', 'trading_date', 'open', 'amount_model']].merge(v[v.valid_vwap][['bond_code', 'trading_date', 'vwap15']], on=['bond_code', 'trading_date'])
    x['signed'] = x.vwap15 / x.open - 1; x['bin'] = amount_bin(x.amount_model).to_numpy()
    drift = x.groupby('bin', observed=False).signed.agg(n='size', signed_median='median', signed_mean='mean', abs_median=lambda a: a.abs().median())
    drift['signed_wmean'] = [winsorized_mean(x.loc[x.bin == lab, 'signed']) for lab in drift.index]
    table = spreads.set_index('bin').join(drift * pd.Series(dict(n=1, signed_median=1e4, signed_mean=1e4, abs_median=1e4, signed_wmean=1e4)), how='outer').reindex(LABELS)
    table = table.rename(columns=dict(signed_median='signed_median_bps', signed_mean='signed_mean_bps', abs_median='abs_median_bps', signed_wmean='signed_wmean_bps', n='vwap_days'))
    table['bias_bps'] = table.signed_median_bps.fillna(0)
    wide = lambda col: p.pivot(index='trading_date', columns='bond_code', values=col).reindex(index=dates, columns=codes)
    amt = wide('amount_model').shift(1).to_numpy()
    bias = np.zeros(amt.shape); hs = np.full(amt.shape, DEFAULT_HALF_SPREAD_BPS / 1e4)
    for lab, mask in zip(LABELS, [amt < 1e7, (amt >= 1e7) & (amt < 5e7), amt >= 5e7]):
        bias[mask] = table.loc[lab, 'bias_bps'] / 1e4; hs[mask] = table.loc[lab, 'half_spread_bps'] / 1e4
    close = wide('close')
    # sigma for day i uses returns through i-1 (signal day); skips missing quotes without filling.
    sigma = close.pct_change(fill_method=None).rolling(20, min_periods=10).std().shift(1).to_numpy()
    sigma = np.where(np.isfinite(sigma), sigma, DEFAULT_SIGMA)
    table.to_csv(OUT / 'cost_calibration.csv')
    return dict(bias=bias, half_spread=hs, sigma=sigma), table.reset_index()

"""Local snapshot industry event study; all signal rules fixed ex ante."""
import re
import numpy as np
import pandas as pd
from cb_research.attribution import bs_delta
from cb_research.config import DATA, START, END, SEGMENTS

RULES = {'launch5_volume': (5, 1.2), 'launch10_volume': (10, 1.2), 'launch5_volume_strict': (5, 1.5)}


def sw_level1(code):
    # The local feed uses X + 2/4/6 hierarchy digits, not exchange index
    # tickers (801xxx). X30xx and X30xxxx therefore share the X30 parent.
    if not isinstance(code, str) or not re.fullmatch(r'X\d{2}(?:\d{2}){0,2}', code): return None
    return code[:3]


def load_stocks(dates):
    import duckdb
    c = duckdb.connect()
    s = c.sql(f"SELECT * FROM read_parquet('{DATA}/underlying_daily_from_1m/*.parquet') WHERE trading_date BETWEEN '{START}' AND '{END}'").df()
    s['underlying_code'] = s.symbol.str[:6];s['trading_date'] = pd.to_datetime(s.trading_date).astype('datetime64[ns]')
    if s.duplicated(['underlying_code', 'trading_date']).any(): raise ValueError('Duplicate stock bars')
    f = pd.read_parquet(DATA/'stock_adjustment_factors/all.parquet');f['underlying_code'] = f.symbol.str[:6];f['d'] = pd.to_datetime(f.d).astype('datetime64[ns]')
    s['factor'] = np.nan
    for code, ix in s.groupby('underlying_code').groups.items():
        g = f[f.underlying_code.eq(code)].sort_values('d').drop_duplicates('d', keep='last')
        if g.empty: continue
        left = s.loc[ix, ['trading_date']].sort_values('trading_date')
        z = pd.merge_asof(left, g[['d', 'hfq_factor']], left_on='trading_date', right_on='d', direction='backward')
        s.loc[left.index, 'factor'] = z.hfq_factor.to_numpy()
    for col in ['open', 'close']: s['adj_'+col] = s[col]*s.factor
    s = s.sort_values(['underlying_code', 'trading_date'])
    # Calculate on full exchange grid to avoid treating a suspension jump as a
    # single ordinary daily return. Event terminals retain the last known mark.
    blocks = []
    for _, g in s.groupby('underlying_code', sort=False):
        z = g.set_index('trading_date').reindex(dates);z['underlying_code'] = g.underlying_code.iloc[0]
        z['ret'] = z.adj_close.where(z.volume.gt(0)).pct_change(fill_method=None)
        blocks.append(z.reset_index(names='trading_date'))
    return pd.concat(blocks, ignore_index=True)


def industry_series(stocks, membership, dates):
    s = stocks.merge(membership[['underlying_code', 'industry']], on='underlying_code', how='left', validate='m:1')
    s = s[s.industry.notna()]
    z = s.groupby(['trading_date', 'industry']).agg(ret=('ret', 'mean'), amount=('amount', 'sum'),
                observed=('ret', 'count'), members=('underlying_code', 'size')).reset_index()
    out = []
    for industry, g in z.groupby('industry'):
        a = g.set_index('trading_date').reindex(dates)
        # Missing industry sessions are NA; no launch through a missing return.
        a['index'] = (1+a.ret.fillna(0)).cumprod()
        a['high60'] = a['index'].shift(1).rolling(60, min_periods=60).max()
        a['amount_ratio'] = a.amount/a.amount.shift(1).rolling(20, min_periods=20).mean()
        for h in [5, 10]: a[f'mom{h}'] = a['index']/a['index'].shift(h)-1
        a['industry'] = industry;out.append(a.reset_index(names='trading_date'))
    z = pd.concat(out, ignore_index=True)
    for h in [5, 10]: z[f'rank{h}'] = z.groupby('trading_date')[f'mom{h}'].rank(pct=True)
    for name, (h, amount) in RULES.items():
        z[name] = z[f'rank{h}'].ge(.9) & z['index'].gt(z.high60) & z.amount_ratio.ge(amount) & z.observed.ge(3)
    return z


def event_study(p, stocks, membership, sectors, dates):
    """T+1 open -> session T+h close; h=1 is next-session intraday.

    CB pools selected at T and kept even if the future exit close is missing.
    Stock limit-adjusted version leaves cash for suspected locked-limit buys.
    Delta is the signal-day BS option delta times signal parity/price.
    """
    pp = p.merge(membership[['underlying_code', 'industry']], on='underlying_code', how='left', validate='m:1')
    sc = sorted(stocks.underlying_code.unique());bc = sorted(p.bond_code.unique())
    def wide(frame, key, col, cols): return frame.pivot(index='trading_date', columns=key, values=col).reindex(index=dates, columns=cols)
    so = wide(stocks, 'underlying_code', 'adj_open', sc);sm = wide(stocks, 'underlying_code', 'adj_close', sc).ffill()
    rawopen = wide(stocks, 'underlying_code', 'open', sc)
    high = wide(stocks, 'underlying_code', 'high', sc);low = wide(stocks, 'underlying_code', 'low', sc)
    rawclose = wide(stocks, 'underlying_code', 'close', sc)
    bo = wide(p, 'bond_code', 'open', bc);bm = wide(p, 'bond_code', 'close', bc).ffill()
    stock_members = membership.groupby('industry').underlying_code.apply(list).to_dict()
    si = {x: j for j, x in enumerate(sc)};bi = {x: j for j, x in enumerate(bc)}
    panel_by_date = {d: g for d, g in pp.groupby('trading_date')}
    rows = []
    for rule in RULES:
        events = sectors[sectors[rule]].sort_values(['industry', 'trading_date'])
        # Each industry has a 20-session cooldown: clustered repeated launches
        # are not treated as separate independent events.
        previous = {}
        for ev in events.itertuples():
            i = dates.get_loc(ev.trading_date)
            if i-previous.get(ev.industry, -100) < 20: continue
            previous[ev.industry] = i
            a = panel_by_date.get(ev.trading_date, pp.iloc[:0]);a = a[a.industry.eq(ev.industry) & a.eligible_clean_bound]
            if a.empty: continue
            stocks_ix = [si[c] for c in stock_members.get(ev.industry, []) if c in si and pd.notna(rawclose.iloc[i, si[c]])]
            for h in [1, 5, 10, 20]:
                if i+h >= len(dates): continue
                sr = {}; blocked = {}
                for j in stocks_ix:
                    entry = so.iloc[i+1, j];terminal = sm.iloc[i+h, j]
                    sr[sc[j]] = terminal/entry-1 if entry > 0 and np.isfinite(terminal) else 0.
                    growth = sc[j].startswith(('300', '301', '688', '689')) and dates[i+1] >= pd.Timestamp('2020-08-24')
                    limit = .195 if growth else .095
                    # One-price opening/whole-day high-low lock is a conservative
                    # daily-bar proxy. ST 5% and actual queue fills are unknown.
                    gap = rawopen.iloc[i+1, j]/rawclose.iloc[i, j]-1
                    blocked[sc[j]] = bool(gap >= limit and high.iloc[i+1, j] == low.iloc[i+1, j])
                for bucket, z in [('all', a), ('low_premium', a[a.premium_pct.lt(30)]), ('high_premium', a[a.premium_pct.ge(30)])]:
                    if z.empty: continue
                    cb = [];paired_stock = [];adjusted = [];valid_delta = 0;no_open = 0
                    for b in z.itertuples():
                        j = bi[b.bond_code];entry = bo.iloc[i+1, j];terminal = bm.iloc[i+h, j]
                        r = terminal/entry-1 if entry > 0 and np.isfinite(terminal) else 0.;no_open += int(not entry > 0)
                        rs = sr.get(b.underlying_code, np.nan)
                        cb.append(r);paired_stock.append(rs)
                        delta = bs_delta([b.conversion_value], [b.stock_vol60], [b.remaining_years])[0]
                        e = delta*b.conversion_value/b.close
                        if np.isfinite(e) and np.isfinite(rs): adjusted.append(r-e*rs);valid_delta += 1
                    rows.append(dict(rule=rule, date=dates[i], industry=ev.industry, horizon=h, bucket=bucket, n_cb=len(z),
                        cb_return=np.mean(cb), industry_stock_return=np.mean(list(sr.values())) if sr else np.nan,
                        stock_executable_return=np.mean([0 if blocked[c] else r for c, r in sr.items()]) if sr else np.nan,
                        paired_stock_return=np.nanmean(paired_stock) if np.isfinite(paired_stock).any() else np.nan,
                        delta_adjusted=np.mean(adjusted) if adjusted else np.nan, delta_coverage=valid_delta/len(z),
                        cb_no_open=no_open/len(z), locked_fraction=np.mean(list(blocked.values())) if blocked else np.nan))
    detail = pd.DataFrame(rows);summaries = []
    if detail.empty: return detail, pd.DataFrame()
    for seg, (start, end) in {'ALL': (START, END), **SEGMENTS}.items():
        sub = detail[detail.date.between(start, end)]
        for (rule, h, bucket), z in sub.groupby(['rule', 'horizon', 'bucket']):
            up = z[z.industry_stock_return.gt(0)];down = z[z.industry_stock_return.lt(0)]
            u = up.cb_return.mean()/up.industry_stock_return.mean() if len(up) else np.nan
            d = down.cb_return.mean()/down.industry_stock_return.mean() if len(down) else np.nan
            # Aggregate by signal day before inference; industries on one day
            # share market shocks. HAC >= horizon accounts for overlapping paths.
            from cb_research.attribution import hac_regression
            day = z.groupby('date').delta_adjusted.mean();fit = hac_regression(day, pd.DataFrame(index=day.index), lags=h)
            summaries.append(dict(segment=seg, rule=rule, horizon=h, bucket=bucket, events=len(z), signal_dates=z.date.nunique(),
                cb_return=z.cb_return.mean(), stock_return=z.industry_stock_return.mean(), stock_executable=z.stock_executable_return.mean(),
                delta_adjusted=z.delta_adjusted.mean(), delta_hac_t=fit.t.iloc[0] if fit is not None else np.nan,
                up_capture=u, down_capture=d, capture_ratio=u/d if d > 0 else np.nan, up_events=len(up), down_events=len(down),
                delta_coverage=z.delta_coverage.mean(), locked_fraction=z.locked_fraction.mean(), cb_no_open=z.cb_no_open.mean()))
    return detail, pd.DataFrame(summaries)

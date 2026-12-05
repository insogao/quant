"""A vs double-low: holdings, bidirectional HAC, conditional IC and drawdowns."""
import numpy as np
import pandas as pd
from scipy import stats
from cb_research.factor_statistics import forward_returns, PERIODS
from cb_research.attribution import hac_regression
from cb_research.stage3 import RISK_CODES


def overlap_and_regressions(p, market, results):
    selections = {};overlap = [];regressions = []
    pools = {date: g for date, g in p[p.eligible_clean_bound].groupby('trading_date')}
    for n in [20, 50]:
        for freq in ['weekly', 'monthly']:
            aname = f'a{n}_{freq}_main'
            for bname, bn, bf in [(f'dl{n}_{freq}_clean', n, freq), ('dl50_monthly_clean', 50, 'monthly')]:
                if (aname, bname) in selections: continue
                selections[aname, bname] = True
                dates = market.dates[sorted(market.schedule(freq))]
                # Observe each A decision against the most recent available DL
                # decision; this also handles weekly A vs monthly reference.
                last_b = set();b_days = market.schedule(bf);bsets = {}
                for i, date in enumerate(market.dates):
                    if i in b_days:
                        pool = pools.get(date, p.iloc[:0])
                        last_b = set(pool.sort_values(['double_low', 'bond_code']).bond_code.head(bn))
                    bsets[date] = last_b
                for date, g in p[p.trading_date.isin(dates)].groupby('trading_date'):
                    aa = set(g[g.eligible_clean_bound & g.factor_a_main.notna()].sort_values(['factor_a_main', 'bond_code']).bond_code.head(n))
                    bb = bsets[date];union = aa | bb
                    overlap.append(dict(strategy=aname, reference=bname, date=date,
                                        jaccard=len(aa & bb)/len(union) if union else np.nan,
                                        selected_A=len(aa), selected_DL=len(bb), common=len(aa & bb)))
                ar = results[aname].set_index('date').ret;br = results[bname].set_index('date').ret
                eq = results['equal_weekly_clean'].set_index('date').ret
                for seg, (start, end) in PERIODS.items():
                    aa = ar.loc[start:end];bb = br.loc[start:end]
                    for direction, y, x in [('A_on_DL', aa-eq, bb-eq), ('DL_on_A', bb-eq, aa-eq)]:
                        fit = hac_regression(y, x.to_frame('reference_excess'), lags=5)
                        if fit is None: continue
                        fit['strategy'] = aname;fit['reference'] = bname;fit['segment'] = seg;fit['direction'] = direction
                        fit['return_correlation'] = aa.corr(bb);regressions.append(fit)
    return pd.DataFrame(overlap), pd.concat(regressions, ignore_index=True)


def conditional_ic(p, dates):
    daily = []
    for h in [5, 20]:
        a = p[p.eligible_clean_bound & p.factor_a_main.notna()][['bond_code', 'trading_date', 'factor_a_main', 'double_low']].merge(
            forward_returns(p, dates, h), on=['bond_code', 'trading_date'], how='left')
        for date, g in a.groupby('trading_date', sort=True):
            g = g.dropna(subset=['forward_return'])
            if len(g) < 30: continue
            dl = g.double_low.rank(pct=True).to_numpy();av = (-g.factor_a_main).rank(pct=True).to_numpy();y = g.forward_return.rank(pct=True).to_numpy()
            # Partial rank IC with flexible DL-score controls: cubic rank and
            # DL quintile fixed effects; both A and future return residualized.
            buckets = np.minimum((dl*5).astype(int), 4)
            x = np.column_stack([np.ones(len(g)), dl, dl**2, dl**3, *[(buckets == k).astype(float) for k in range(1, 5)]])
            ra = av-x@np.linalg.lstsq(x, av, rcond=None)[0];ry = y-x@np.linalg.lstsq(x, y, rcond=None)[0]
            partial = np.corrcoef(ra, ry)[0, 1] if np.std(ra) > 1e-10 else np.nan
            within = [];spreads = []
            for k in range(5):
                z = g.iloc[np.flatnonzero(buckets == k)].sort_values(['factor_a_main', 'bond_code'])
                if len(z) < 5: continue
                within.append(stats.spearmanr(-z.factor_a_main, z.forward_return).statistic)
                size = max(1, len(z)//5);spreads.append(z.forward_return.head(size).mean()-z.forward_return.tail(size).mean())
            daily.append(dict(date=date, horizon=h, partial_rank_ic=partial, within_dl_ic=np.nanmean(within),
                              double_sort_spread=np.mean(spreads), n=len(g)))
    d = pd.DataFrame(daily);rows = []
    for seg, (start, end) in PERIODS.items():
        for h, g in d[d.date.between(start, end)].groupby('horizon'):
            row = dict(segment=seg, horizon=h, days=len(g))
            for col in ['partial_rank_ic', 'within_dl_ic', 'double_sort_spread']:
                y = g.set_index('date')[col];fit = hac_regression(y, pd.DataFrame(index=y.index), lags=h)
                row[col] = y.mean();row[col+'_hac_t'] = fit.t.iloc[0] if fit is not None else np.nan
            rows.append(row)
    return d, pd.DataFrame(rows)


def drawdown_sources(d, detail, name, names):
    wealth = pd.Series(np.r_[1., np.cumprod(1+d.ret.to_numpy())])
    trough = int((wealth/wealth.cummax()-1).idxmin());peak = int(wealth.iloc[:trough+1].idxmax())
    # wealth index k is close of daily row k-1; P&L interval excludes peak.
    begin = d.date.iloc[peak];end = d.date.iloc[trough-1]
    a = d[d.date.between(begin, end)];link = (1+a.set_index('date').ret).cumprod().shift(1, fill_value=1.)
    z = detail[detail.date.between(begin, end)].copy();z['linked'] = z.contribution*z.date.map(link)
    bonds = z.groupby('bond_code').linked.sum().sort_values()
    if not np.isclose(bonds.sum(), wealth.iloc[trough]/wealth.iloc[peak]-1, atol=1e-8): raise AssertionError('Drawdown attribution mismatch')
    top = bonds.head(20).rename('drawdown_contribution').reset_index();top['name'] = top.bond_code.map(names)
    top['focus_credit_event'] = top.bond_code.isin(RISK_CODES);top['strategy'] = name
    monthly = z.groupby(z.date.dt.to_period('M').astype(str)).linked.sum().rename('drawdown_contribution').reset_index()
    monthly['strategy'] = name
    negative = -bonds[bonds.lt(0)].sum()
    known = -bonds.reindex(list(RISK_CODES), fill_value=0).clip(upper=0).sum()
    summary = dict(strategy=name, peak_date=d.date.iloc[peak-1] if peak else 'initial_cash', first_loss_date=begin,
                   trough_date=end, max_drawdown=wealth.iloc[trough]/wealth.iloc[peak]-1,
                   focus_credit_negative_contribution=-known, all_negative_contribution=-negative,
                   focus_fraction_of_negative=known/negative if negative > 0 else np.nan,
                   other_credit_events_unknown=True)
    return summary, top, monthly

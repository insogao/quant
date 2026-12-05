"""Stage 3 priors: source-floor DL, in-pool A, individual-stock B and open-gap D.

Scores are lower-is-better. No signal depends on future observations or on the
availability of a future execution bar. Source valuations remain candidates.
"""
import numpy as np
import pandas as pd
from cb_research.attribution import bs_delta

B_SIGNALS = ['b_mom20', 'b_mom60', 'b_rev5', 'b_vol60', 'b_amount20']


def stock_features(stocks, dates):
    blocks = []
    for code, g in stocks.groupby('underlying_code', sort=False):
        z = g.set_index('trading_date').reindex(dates).copy()
        close = z.adj_close.where(z.volume.gt(0))
        ret = close.pct_change(fill_method=None)
        for h in [5, 20, 60]: z[f's_mom{h}'] = close/close.shift(h)-1
        z['s_vol60'] = ret.rolling(60, min_periods=60).std()*np.sqrt(252)
        amount = z.amount.where(z.volume.gt(0) & z.amount.gt(0))
        z['s_amount20'] = np.log(amount.rolling(20, min_periods=20).mean())
        # Adjustment on both legs removes mechanical split/dividend gaps subject
        # to the existing local adjustment-factor timing caveat.
        z['s_gap'] = z.adj_open/close.shift(1)-1
        z['underlying_code'] = code
        blocks.append(z.reset_index(names='trading_date'))
    return pd.concat(blocks, ignore_index=True)


def attach_stock_signals(p, stocks, dates):
    s = stock_features(stocks, dates)
    cols = ['underlying_code', 'trading_date', 's_gap', 's_mom5', 's_mom20', 's_mom60', 's_vol60', 's_amount20']
    p = p.merge(s[cols], on=['underlying_code', 'trading_date'], how='left', validate='m:1')
    p['b_delta'] = bs_delta(p.conversion_value, p.s_vol60, p.remaining_years)
    p['b_elasticity'] = p.b_delta*p.conversion_value/p.close.where(p.close.gt(0))
    for c, raw, sign in [('b_mom20', 's_mom20', -1), ('b_mom60', 's_mom60', -1),
                         ('b_rev5', 's_mom5', 1), ('b_vol60', 's_vol60', 1), ('b_amount20', 's_amount20', 1)]:
        p[c] = sign*p.b_elasticity*p[raw]
    return p


def new_double_low(p):
    p = p.copy()
    valid = p.eligible_clean_bound & p.pure_premium_source.notna() & p.pure_premium_source.gt(-100)
    for col in ['ndl_rank', 'ndl_sum']: p[col] = np.nan
    a = p.loc[valid]
    p.loc[valid, 'ndl_rank'] = a.groupby('trading_date').pure_premium_source.rank(pct=True) + a.groupby('trading_date').premium_pct.rank(pct=True)
    p.loc[valid, 'ndl_sum'] = a.pure_premium_source+a.premium_pct
    # Traditional DL on exactly the same signal-day available source universe.
    p['ndl_common_dl'] = p.double_low.where(valid)
    return p


def pool_signals(p, n, column, prefix):
    """Select DL 2N first, then rank; missing factor never admits a 2N+1 bond.

    Tilt holds the original DL N: missing factor is neutral. Normalize the
    1.5/1/.5 multipliers inside that pool so total exposure remains one.
    """
    score = pd.Series(np.nan, index=p.index);tilt = pd.Series(1., index=p.index)
    filt = pd.Series(1., index=p.index)
    for _, g in p[p.eligible_clean_bound].groupby('trading_date', sort=False):
        g = g.sort_values(['double_low', 'bond_code'])
        pool = g.head(2*n);score.loc[pool.index] = pool[column]
        base = g.head(n);observed = base[base[column].notna()].sort_values([column, 'bond_code'])
        if len(observed):
            k = len(observed)//3
            if k:
                tilt.loc[observed.index[:k]] = 1.5;tilt.loc[observed.index[-k:]] = .5
                filt.loc[observed.index[-k:]] = 0.
        tilt.loc[base.index] /= tilt.loc[base.index].mean()
    p[prefix+'_pool'] = score;p[prefix+'_tilt'] = tilt;p[prefix+'_filter'] = filt
    return p


def gap_signals(p, dates):
    """At T open, use T-1 delta, parity/price, premium and clean universe.

    Reindex before shift: a missing session cannot silently become yesterday.
    Same-day close/amount/valuation never enters the gap signal or the pool.
    """
    blocks = []
    for code, g in p.groupby('bond_code', sort=False):
        z = g.set_index('trading_date').reindex(dates).copy()
        lag = z[['b_elasticity', 'premium_pct', 'conversion_value', 'b_delta', 'eligible_clean_bound', 'close']].shift(1)
        z['d_gap_b'] = z.open/lag.close.where(lag.close.gt(0))-1
        z['d_u'] = lag.b_elasticity*z.s_gap-z.d_gap_b
        z['d_eligible'] = lag.eligible_clean_bound.fillna(False).astype(bool) & z.open.gt(0) & z.s_gap.notna() & z.d_u.notna()
        z['d_score'] = (-z.d_u).where(z.d_eligible & z.d_u.gt(0))
        z['d_up_score'] = z.d_score.where(z.s_gap.ge(.005))
        z['d_premium_lag'] = lag.premium_pct;z['d_parity_lag'] = lag.conversion_value;z['d_delta_lag'] = lag.b_delta
        z['bond_code'] = code
        # Return only existing panel rows, with original ordering restored by key.
        blocks.append(z.loc[g.trading_date].reset_index(names='trading_date'))
    return pd.concat(blocks, ignore_index=True)

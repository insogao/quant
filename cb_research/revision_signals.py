"""Predeclared light credit and market-temperature signals. No return tuning."""
import numpy as np
import pandas as pd


def light_credit(p):
    p = p.copy()
    p['credit_score'] = p[['credit_near_delist', 'credit_crash', 'credit_short_discount']].sum(axis=1)
    # Economic prior: require two different hard conditions, rather than fitting
    # a percentile cutoff to a sample with very few confirmed defaults.
    p['credit_exclude_light'] = p.credit_score.ge(2)
    p['credit_half'] = np.where(p.credit_score.ge(1), .5, 1.)
    return p


def temperature(p, dates):
    a = p[p.eligible_clean_bound].copy()
    a['pure_bond_premium'] = (a.close/a.bond_floor_candidate.where(a.bond_floor_candidate.gt(0))-1)*100
    out = a.groupby('trading_date').agg(price=('close', 'median'), premium=('premium_pct', 'median'),
                pure_premium=('pure_bond_premium', 'median'), floor=('bond_floor_candidate', 'median'),
                eligible=('bond_code', 'size'), floor_observed=('pure_bond_premium', 'count')).reindex(dates)
    out['price_relative_floor'] = out.price/out.floor
    # 110/125 are explicitly chosen economic priors, never optimized here.
    out['price_fixed'] = (1-(out.price-110)/30).clip(.5, 1).fillna(.5)
    for col in ['price', 'premium', 'pure_premium']:
        vals = out[col].to_numpy(float);q = np.full(len(vals), np.nan)
        for i, val in enumerate(vals):
            history = vals[:i];history = history[np.isfinite(history)]
            if len(history) >= 200 and np.isfinite(val):
                q[i] = (np.sum(history < val)+.5*np.sum(history == val))/len(history)
        out[col+'_quantile'] = q
        # 2020 warm-up: neutral full exposure; 2021+ uses strictly prior history.
        out[col+'_expanding'] = np.where(out.index.year <= 2020, 1., np.where(np.isfinite(q), 1-.5*q, 1.))
    return out


def complete_cycles(q):
    """Count low-high-low OR high-low-high with 20/80% hysteresis.

    Nonoverlapping complete cycles consume two consecutive extreme transitions;
    incomplete beginning/end swings are not counted. Not statistical iid proof.
    """
    extremes = [];state = None
    for date, val in q.items():
        new = 'low' if val <= .2 else 'high' if val >= .8 else None
        if new is not None and new != state:
            extremes.append(dict(date=date, state=new));state = new
    cycles = max(0, (len(extremes)-1)//2)
    return cycles, pd.DataFrame(extremes, columns=['date', 'state'])

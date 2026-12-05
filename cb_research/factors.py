"""Stage 3 A/C definitions. All transformations use at most the current close.

No estimated conversion prices, exit snapshots, future return availability or
static credit ratings enter the main signals. Fixed knots and credit thresholds
are economic priors, not estimates selected on backtest returns.
"""
import numpy as np
import pandas as pd

KNOTS = np.log(np.array([20., 50., 80., 100., 130., 200., 500.]) / 100)
PARTS = ['mechanical', 'market', 'relative']


def spline_basis(x):
    """Restricted cubic spline, linear tails, fixed economic parity knots."""
    x = np.asarray(x, dtype=float)
    def d(k):
        return (np.maximum(x-k, 0)**3-np.maximum(x-KNOTS[-1], 0)**3)/(KNOTS[-1]-k)
    return np.column_stack([np.ones(len(x)), x, *[d(k)-d(KNOTS[-2]) for k in KNOTS[:-2]]])


def features(panel, dates):
    """Rolling windows are exchange sessions, even for a sparse input panel."""
    p = panel.sort_values(['bond_code', 'trading_date']).copy()
    cols = ['stock_vol60', 'stock_mom60', 'below_one_streak', 'balance_lag1', 'balance_lag20', 'floor_lag1']
    for c in cols: p[c] = np.nan
    for _, ix in p.groupby('bond_code', sort=False).groups.items():
        g = p.loc[ix].set_index('trading_date').reindex(dates)
        stock = g.stock_adjusted_close.where(~g.stock_halted.fillna(True).astype(bool))
        rs = stock.pct_change(fill_method=None)
        values = dict(stock_vol60=rs.rolling(60, min_periods=60).std()*np.sqrt(252),
                      stock_mom60=stock/stock.shift(60)-1,
                      balance_lag1=g.remaining_balance_candidate.shift(1),
                      balance_lag20=g.remaining_balance_candidate.shift(20),
                      floor_lag1=g.bond_floor_candidate.shift(1))
        below = g.stock_close.lt(1) & ~g.stock_halted.fillna(True).astype(bool)
        streak = np.zeros(len(g), dtype=int)
        for j, yes in enumerate(below): streak[j] = (streak[j-1] if j else 0)+1 if yes else 0
        values['below_one_streak'] = pd.Series(streak, index=dates)
        for c, val in values.items(): p.loc[ix, c] = val.reindex(p.loc[ix, 'trading_date']).to_numpy()
    low = p.close.lt(120) & p.has_quote
    # 1.5 yuan provides a buffer to the 1 yuan face-value delisting line.
    p['credit_near_delist'] = low & (p.stock_close.lt(1.5) | p.below_one_streak.ge(5))
    # Large 60-session drawdown AND high volatility avoids a single noisy trigger.
    p['credit_crash'] = low & p.stock_mom60.le(-.40) & p.stock_vol60.ge(.60)
    p['credit_short_discount'] = p.has_quote & p.close.lt(100) & p.remaining_years.between(0, 1, inclusive='both')
    p['credit_exclude'] = p[['credit_near_delist', 'credit_crash', 'credit_short_discount']].any(axis=1)
    # Source floor has no verified publication clock. Only a labelled sensitivity.
    p['credit_floor_candidate'] = low & p.floor_lag1.gt(0) & (p.close/p.floor_lag1).lt(.80)
    p['credit_exclude_floor'] = p.credit_exclude | p.credit_floor_candidate
    p['credit_reason'] = ''
    for c in ['near_delist', 'crash', 'short_discount']:
        hit = p['credit_'+c]
        p.loc[hit, 'credit_reason'] = p.loc[hit, 'credit_reason'] + c + '|'
    return p


def residual_signal(p, size='lag1', rating=False, clean=True):
    """Daily OLS on spline, maturity, stock volatility and optional log balance.

    Missing candidate balance uses same-day median plus missing indicator; no
    issuance-size substitution or backfill. Volatility needs 60 valid returns.
    Snapshot-rating mode is explicitly a look-ahead diagnostic.
    """
    result = pd.Series(np.nan, index=p.index)
    diagnostics = []
    eligible = p.eligible_clean_bound if clean else p.eligible_inclusive
    for date, g in p.groupby('trading_date', sort=True):
        valid = eligible.loc[g.index] & g.conversion_value.gt(0) & g.premium_pct.gt(-100) & g.remaining_years.ge(0) & g.stock_vol60.notna()
        a = g.loc[valid]
        if len(a) < 30: continue
        x = spline_basis(np.log(a.conversion_value.to_numpy()/100))
        controls = [a.remaining_years.to_numpy(), a.stock_vol60.to_numpy()]
        if size != 'none':
            bal = a['balance_'+size].where(a['balance_'+size].gt(0))
            logged = np.log(bal)
            controls.extend([logged.fillna(logged.median() if logged.notna().any() else 0).to_numpy(), logged.isna().astype(float).to_numpy()])
        for c in controls:
            sd = np.std(c)
            x = np.column_stack([x, (c-np.mean(c))/(sd if sd > 1e-12 else 1)])
        if rating:
            dummies = pd.get_dummies(a.rating.fillna('UNKNOWN'), dtype=float).to_numpy()
            x = np.column_stack([x, dummies[:, 1:]])
        y = np.log1p(a.premium_pct.to_numpy()/100)
        beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-10)
        result.loc[a.index] = y-x@beta
        diagnostics.append(dict(date=date, n=len(a), rank=rank, columns=x.shape[1], residual_sd=np.std(y-x@beta),
                                size_observed=int(a['balance_'+size].notna().sum()) if size != 'none' else 0))
    return result, pd.DataFrame(diagnostics)


def premium_decomposition(p, dates):
    """Exact log split using two-order (Shapley) parity/curve changes.

    A curve shape change is part of 'market', not just a parallel intercept shift.
    Residual differences are descriptive relative revaluation, not proven alpha.
    """
    p = p.copy()
    coefficients = {}
    fitted = pd.Series(np.nan, index=p.index)
    for date, g in p.groupby('trading_date', sort=True):
        a = g[g.eligible_clean_bound & g.conversion_value.gt(0) & g.premium_pct.gt(-100)]
        if len(a) < 30: continue
        b = np.linalg.lstsq(spline_basis(np.log(a.conversion_value.to_numpy()/100)), np.log1p(a.premium_pct.to_numpy()/100), rcond=1e-10)[0]
        coefficients[date] = b
        good = g.conversion_value.gt(0)
        fitted.loc[g.index[good]] = spline_basis(np.log(g.loc[good, 'conversion_value'].to_numpy()/100))@b
    p['curve_fit'] = fitted
    rows = []
    previous_dates = dict(zip(dates[1:], dates[:-1]))
    coefficient_frame = pd.DataFrame.from_dict(coefficients, orient='index')
    for _, ix in p.groupby('bond_code', sort=False).groups.items():
        g = p.loc[ix].sort_values('trading_date').copy()
        v = g.conversion_value.to_numpy();y = np.log1p(g.premium_pct.to_numpy()/100)
        fitted_g = g.curve_fit.to_numpy()
        out = np.full((len(g), 3), np.nan)
        xp = spline_basis(np.log(v/100))
        bnew = coefficient_frame.reindex(g.trading_date).to_numpy()
        bold = np.vstack([np.full((1, xp.shape[1]), np.nan), bnew[:-1]])
        xprev = np.vstack([np.full((1, xp.shape[1]), np.nan), xp[:-1]])
        old0 = np.sum(xprev*bold, axis=1);old1 = np.sum(xp*bold, axis=1)
        new0 = np.sum(xprev*bnew, axis=1);new1 = np.sum(xp*bnew, axis=1)
        out[:, 0] = .5*(old1-old0+new1-new0)
        out[:, 1] = .5*(new0-old0+new1-old1)
        out[1:, 2] = np.diff(y-fitted_g)
        adjacent = g.trading_date.map(previous_dates).eq(g.trading_date.shift(1)).to_numpy()
        out[~adjacent] = np.nan
        delta = np.r_[np.nan, np.diff(y)]
        valid = g.close.gt(0) & g.close.shift(1).gt(0) & ~g.valuation_inconsistent & ~g.valuation_inconsistent.shift(1, fill_value=False)
        out[~valid.to_numpy()] = np.nan
        z = g[['bond_code', 'trading_date']].rename(columns={'trading_date': 'date'})
        z['delta_log_premium'] = delta
        z['stage2_premium'] = np.where(valid, np.expm1(delta), np.nan)
        multiplier = np.divide(np.expm1(delta), delta, out=np.ones(len(g)), where=np.abs(delta) > 1e-12)
        for j, c in enumerate(PARTS):
            z[c+'_log'] = out[:, j];z[c] = out[:, j]*multiplier
        z['split_available'] = np.isfinite(out).all(axis=1)
        rows.append(z)
    z = pd.concat(rows, ignore_index=True)
    good = z.split_available
    if not np.allclose(z.loc[good, [c+'_log' for c in PARTS]].sum(axis=1), z.loc[good, 'delta_log_premium'], atol=1e-10): raise AssertionError('Log split does not reconcile')
    if not np.allclose(z.loc[good, PARTS].sum(axis=1), z.loc[good, 'stage2_premium'], atol=1e-10): raise AssertionError('Simple split does not reconcile')
    return z, pd.DataFrame([dict(date=d, **{f'b{i}': x for i, x in enumerate(b)}) for d, b in coefficients.items()])

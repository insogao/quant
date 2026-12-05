import numpy as np
import pandas as pd
from cb_research.factors import features, residual_signal, premium_decomposition, spline_basis, PARTS
from cb_research.factor_statistics import forward_returns, cscv_pbo, deflated_sharpe
from cb_research.engine.core import Market, Spec, run
from cb_research.compare import compare


def panel_fixture(n=40, days=85):
    dates = pd.bdate_range('2023-01-02', periods=days)
    rng = np.random.default_rng(22);rows = []
    for k in range(n):
        stock = (2+k/10)*np.exp(np.cumsum(rng.normal(0, .02, days)))
        parity = 40+2*k+np.linspace(0, 8, days)
        for i, date in enumerate(dates):
            premium = 100*(np.exp(.3-.45*np.log(parity[i]/100)+.0005*i+.005*np.sin(k+i))-1)
            rows.append(dict(bond_code=f'{k:06d}', trading_date=date, close=parity[i]*(1+premium/100), open=100.,
                             amount=1e9, has_quote=True, eligible_clean_bound=True, eligible_clean=True, eligible_inclusive=True,
                             valuation_inconsistent=False, stock_halted=False, stock_adjusted_close=stock[i], stock_close=stock[i],
                             remaining_balance_candidate=1+k/10+i/100, remaining_balance=np.nan, bond_floor_candidate=90.,
                             remaining_years=3.-i/252, conversion_value=parity[i], premium_pct=premium, rating='A' if k%2 else 'AA',
                             redemption_announced_asof=np.nan, double_low=100+k))
    return pd.DataFrame(rows), dates


def test_spline_has_linear_tails():
    low = spline_basis(np.array([-5., -4., -3.]))
    high = spline_basis(np.array([3., 4., 5.]))
    assert np.allclose(np.diff(low, n=2, axis=0), 0)
    assert np.allclose(np.diff(high, n=2, axis=0), 0, atol=1e-12)


def test_split_reconciles_and_separates_known_linear_curve_move():
    p, dates = panel_fixture(days=4)
    # A known curve moves up 1bp/day; parity moves along the negative slope.
    p.premium_pct = 100*np.expm1(.3-.5*np.log(p.conversion_value/100)+p.trading_date.map(dict(zip(dates, np.arange(4)*.0001))))
    z, _ = premium_decomposition(p, dates);a = z[z.split_available]
    assert np.allclose(a[[c+'_log' for c in PARTS]].sum(axis=1), a.delta_log_premium)
    assert np.allclose(a[PARTS].sum(axis=1), a.stage2_premium)
    assert np.allclose(a.market_log, .0001, atol=1e-10)
    assert np.max(np.abs(a.relative_log)) < 1e-10
    assert a.mechanical_log.lt(0).all()


def test_signal_future_invariance_snapshot_rating_excluded_and_balance_lag():
    p, dates = panel_fixture();a = features(p, dates)
    s, _ = residual_signal(a)
    altered = p.copy();future = altered.trading_date.gt(dates[75])
    altered.loc[future, ['stock_close', 'stock_adjusted_close', 'remaining_balance_candidate', 'premium_pct']] *= 5
    altered.rating = 'CCC'
    b = features(altered, dates);t, _ = residual_signal(b)
    old = a.trading_date.le(dates[75])
    assert np.allclose(s[old], t[old], equal_nan=True)
    g = a[a.bond_code.eq('000000')]
    assert np.isnan(g.balance_lag1.iloc[0])
    assert g.balance_lag1.iloc[1] == 1.
    assert g.stock_vol60.iloc[:60].isna().all()


def test_sparse_calendar_windows_and_below_one_streak_reset():
    p, dates = panel_fixture(n=1, days=70)
    p.stock_close = .9;p.stock_adjusted_close = np.linspace(1, 2, len(p))
    p = p[p.trading_date.ne(dates[10])]
    a = features(p, dates).set_index('trading_date')
    assert a.loc[dates[11], 'below_one_streak'] == 1
    assert np.isnan(a.loc[dates[60], 'stock_vol60'])
    # Lag20 means exchange sessions, rather than 20 observed rows.
    assert np.isclose(a.loc[dates[30], 'balance_lag20'], np.nan, equal_nan=True)


def test_credit_main_ignores_future_labels_and_candidate_floor():
    p, dates = panel_fixture(n=1, days=4)
    p.close = 110.;p.stock_close = [2., 1.4, 1., .9]
    a = features(p, dates)
    assert a.credit_exclude.tolist() == [False, True, True, True]
    p.rating = 'CCC';p['bond_name'] = 'ST转退';p.bond_floor_candidate = 1000.
    b = features(p, dates)
    assert a.credit_exclude.equals(b.credit_exclude)
    assert b.credit_exclude_floor.iloc[1]


def test_forward_diagnostic_keeps_exited_bond_and_missing_order_cash():
    p, dates = panel_fixture(n=2, days=5)
    p.loc[p.bond_code.eq('000000') & p.trading_date.ge(dates[2]), ['close', 'open']] = np.nan
    z = forward_returns(p, dates, 3).set_index(['trading_date', 'bond_code'])
    expected = p.loc[p.bond_code.eq('000000') & p.trading_date.eq(dates[1]), 'close'].iloc[0]/100-1
    assert np.isclose(z.loc[(dates[0], '000000'), 'forward_return'], expected)
    assert z.loc[(dates[1], '000000'), 'forward_return'] == 0
    assert not z.loc[(dates[1], '000000'), 'next_open_available']


def test_engine_factor_and_credit_trade_next_session_without_deleting_pnl():
    p, dates = panel_fixture(n=2, days=5)
    p['factor_a_main'] = np.where(p.bond_code.eq('000000'), -1., 1.)
    p['credit_exclude'] = p.bond_code.eq('000000') & p.trading_date.ge(dates[1])
    p.loc[p.bond_code.eq('000000'), 'close'] = [100., 100., 50., 50., 50.]
    p.loc[p.bond_code.eq('000001'), 'close'] = 100.
    p.loc[p.bond_code.eq('000000') & p.trading_date.eq(dates[2]), 'open'] = 50.
    t = pd.DataFrame({'bond_code': ['000000', '000001'], 'effective_exit': pd.NaT})
    d, trades, _ = run(Market(p, dates, t), Spec('x', kind='factor', signal_column='factor_a_main', n=1,
                                              frequency='daily', credit_filter=True, capital=1000, commission_bps=0), record=True)
    assert trades.date.iloc[0] == dates[1]
    sell = trades[trades.side.eq(-1) & trades.bond_code.eq('000000')]
    assert sell.date.iloc[0] == dates[2]
    assert np.isclose(d.ret.iloc[2], -.5)


def test_cscv_known_dominant_strategy_and_cumulative_dsr_trials():
    rng = np.random.default_rng(3);base = rng.normal(0, .01, 1000)
    a = pd.DataFrame({'dominant': base+.005, 'other': base-.005})
    z = cscv_pbo(a)
    assert len(z) == 70 and not z.overfit.any()
    logs = [dict(status='started') for _ in range(10)]
    logs += [dict(status='completed', role='stage3_factor_a', metrics={'sharpe': x}) for x in [.5, 1, 1.5]]
    d1 = deflated_sharpe({'a': pd.DataFrame({'ret': base+.001})}, logs).iloc[0]
    d2 = deflated_sharpe({'a': pd.DataFrame({'ret': base+.001})}, logs+[dict(status='started') for _ in range(100)]).iloc[0]
    assert d2.trial_count_upper_bound == 110
    assert d2.DSR_iid_approx < d1.DSR_iid_approx


def test_compare_includes_factor_strategies_and_credit_tail(tmp_path):
    m = pd.DataFrame({'strategy':['a20_weekly_main', 'c_dl20_weekly'], 'segment':'S2', 'annual_return':[.1,.2], 'max_drawdown':[-.1,-.2]})
    m.to_csv(tmp_path/'metrics.csv', index=False)
    pd.DataFrame({'strategy':['c_dl20_weekly'], 'segment':['S2'], 'worst_5pct_week_mean':[-.04]}).to_csv(tmp_path/'credit_tail.csv', index=False)
    z = compare(tmp_path, tmp_path)
    assert set(z.strategy) == set(m.strategy)
    assert z.loc[z.strategy.eq('c_dl20_weekly'), 'worst_5pct_week_mean_difference'].iloc[0] == 0


def test_credit_audit_does_not_count_post_suspension_warning_as_early(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from cb_research import stage3
    p, dates = panel_fixture(n=5, days=85)
    p.bond_code = p.bond_code.map(dict(zip(sorted(p.bond_code.unique()), stage3.RISK_CODES)))
    p.close = 110.;p.open = 110.;p.stock_close = 2.;p.stock_adjusted_close = 2.
    blue = p.bond_code.eq('123015')
    missing = blue & p.trading_date.between(dates[10], dates[34])
    p.loc[missing, ['close','open']] = np.nan
    p.loc[missing, ['has_quote','eligible_clean_bound']] = False
    p.loc[blue & p.trading_date.ge(dates[40]), 'stock_close'] = 1.4
    p = features(p, dates)
    monkeypatch.setattr(stage3, 'DATA', tmp_path)
    warnings, _, _ = stage3.credit_audit(p, dates, SimpleNamespace(schedule=lambda freq: {0, 40, 60}))
    row = warnings.set_index('bond_code').loc['123015']
    assert row.event_reference == dates[10]
    assert row.first_warning == dates[40]
    assert row.session_lead == -30
    assert not row.before_event and not row.warned_in_last60

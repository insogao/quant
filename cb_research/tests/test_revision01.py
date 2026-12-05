"""Revision 01: cost model, unfilled classification, carry-forward, tradable sizing, stale rules."""
import numpy as np
import pandas as pd
import pytest
from cb_research.engine.core import Market, Spec, run, exec_price, sqrt_impact, UNFILLED_KINDS
from cb_research.costs import tick_half_spread, abdi_ranaldo, amount_bin, winsorized_mean
from cb_research.revision import exit_date_suspects

ZERO = dict(commission_bps=0, impact_k=0)


def mk(prices, codes=('A',), start='2024-01-02', amount=1e9, score=None, exits=None, opens=None):
    """prices: dict code -> list of closes (nan = no quote). opens default = closes."""
    n = len(next(iter(prices.values()))); dates = pd.bdate_range(start, periods=n); rows = []
    for c in codes:
        cl = np.asarray(prices[c], float); op = np.asarray((opens or {}).get(c, cl), float)
        am = amount[c] if isinstance(amount, dict) else amount
        rows.append(pd.DataFrame(dict(bond_code=c, trading_date=dates, close=cl, open=op, amount=am,
            double_low=(score or {}).get(c, cl), eligible_clean=np.isfinite(cl), eligible_inclusive=np.isfinite(cl),
            remaining_balance=np.nan, redemption_announced_asof=np.nan)))
    p = pd.concat(rows, ignore_index=True)
    ex = exits or {}
    t = pd.DataFrame(dict(bond_code=list(codes), effective_exit=[dates[ex[c]] if c in ex else pd.NaT for c in codes], exit_type='delisting', redemption_price=np.nan))
    return Market(p, dates, t)


# ---------------- cost model ----------------
def test_exec_price_symmetric_and_impact():
    assert exec_price(100, 1, 0.0003, 0.0002, 0) == pytest.approx(100.05)
    assert exec_price(100, -1, 0.0003, 0.0002, 0) == pytest.approx(99.95)
    assert exec_price(100, 1, 0, 0, 10) == pytest.approx(100.1)
    assert sqrt_impact(1.0, 0.02, 1e4, 1e8) == pytest.approx(0.02 * 0.01)
    assert sqrt_impact(1.0, 0.5, 1e8, 1e8) == 0.10          # capped
    assert sqrt_impact(0, 0.02, 1e4, 1e8) == 0 and sqrt_impact(1, 0.02, 1e4, np.nan) == 0


def test_spread_model_bias_is_not_cost_and_spread_is():
    m = mk({'A': [100., 100., 100., 100.]})
    m.bias = np.full(m.close.shape, -0.001); m.half_spread = np.full(m.close.shape, 0.0003)
    d, tr, _ = run(m, Spec('x', capital=1000, **ZERO), record=True)
    b = tr.iloc[0]
    assert b.base_price == pytest.approx(100 * 0.999) and b.price == pytest.approx(100 * 0.999 * 1.0003)
    # cost counts only the spread around the drifted base, never the drift itself
    assert d.cost.sum() == pytest.approx(b.quantity * b.base_price * 0.0003)


def test_vwap_used_after_2024_07_plus_half_spread_and_no_bias():
    m = mk({'A': [100., 110., 110., 110.]}, start='2024-07-01')
    m.vwap[1, 0] = 112; m.bias = np.full(m.close.shape, 0.01); m.half_spread = np.full(m.close.shape, 0.0005)
    _, tr, _ = run(m, Spec('x', capital=1000, **ZERO), record=True)
    assert tr.iloc[0].fill_source == 'vwap15' and tr.iloc[0].price == pytest.approx(112 * 1.0005)


def test_abs_median_stress_reproduces_original_formula():
    m = mk({'A': [100., 110., 110., 110.]})
    m.slippage = np.full(m.close.shape, 0.002); m.half_spread = np.full(m.close.shape, 0.5); m.bias = np.full(m.close.shape, 0.5)
    _, tr, _ = run(m, Spec('x', capital=1000, commission_bps=0, cost_model='abs_median'), record=True)
    assert tr.iloc[0].price == pytest.approx(110 * 1.002)   # spread/bias arrays are ignored in stress model


def test_impact_uses_sigma_and_participation():
    m = mk({'A': [100., 100., 100., 100.]}, amount=1e6)
    m.sigma = np.full(m.close.shape, 0.02)
    _, tr, _ = run(m, Spec('x', capital=10_000, commission_bps=0, impact_k=1.0), record=True)
    b = tr.iloc[0]
    assert b.impact == pytest.approx(0.02 * np.sqrt(b.impact_notional / 1e6))
    assert b.price == pytest.approx(100 * (1 + b.impact))


# ---------------- unfilled classification ----------------
def test_unfilled_no_quote_sell_and_capacity_and_zero_capacity():
    # A loses its quote on the execution day of the 2nd signal; B has zero amount; C is capacity-bound.
    m = mk({'A': [100., 100., 100., 100., 100., np.nan, np.nan, 100.], 'B': [100.] * 8, 'C': [100.] * 8}, codes=('A', 'B', 'C'),
           amount={'A': 1e9, 'B': 0.0, 'C': 2000.0}, score={'A': [1, 1, 1, 1, 9, 9, 9, 9], 'B': [2] * 8, 'C': [3] * 8})
    d, tr, _ = run(m, Spec('x', n=3, capital=3000, size_on_tradable=False, **ZERO), record=True)
    first = d.iloc[1]
    assert first.unfilled_zero_capacity == pytest.approx(1000)             # B: no amount at all
    assert first.unfilled_capacity == pytest.approx(1000 - 200)            # C: 10% of 2000
    assert d.unfilled_no_quote.sum() == 0                                   # A stays quoted until day 5
    assert np.isclose(d.unfilled.sum(), sum(d['unfilled_' + k].sum() for k in UNFILLED_KINDS))


def test_unfilled_cash_from_unsellable_holding_and_fix():
    # Two bonds; after first week A stops quoting (redeemed tail); signal wants to sell A and buy B.
    px = {'A': [100.] * 5 + [np.nan] * 5, 'B': [100.] * 10}
    sc = {'A': [1.] * 10, 'B': [2.] * 10}
    m = mk(px, codes=('A', 'B'), score=sc)
    old = run(m, Spec('old', n=1, capital=1000, size_on_tradable=False, buy_scaling='code_order', stale_rule='mark', **ZERO))[0]
    new = run(m, Spec('new', n=1, capital=1000, stale_rule='mark', **ZERO))[0]
    assert old.unfilled_no_quote.sum() > 0 and old.unfilled_cash.sum() > 0
    assert new.unfilled_no_quote.sum() == 0 and new.unfilled_cash.sum() == 0
    assert new.frozen_value.max() == pytest.approx(1000)


def test_closed_is_classified_and_carry_does_not_rebuy_exited_bond():
    m = mk({'A': [100.] * 6}, amount=2000.0, exits={'A': 3})
    d, tr, _ = run(m, Spec('x', capital=1000, carry_days=5, **ZERO), record=True)
    buys = tr[tr.kind == 'rebalance']
    assert (buys.date <= m.dates[3]).all()               # same-day fills precede settlement; none after exit
    assert d.unfilled_closed.sum() == 0                  # target zeroed on exit, nothing pending


# ---------------- carry forward ----------------
def test_carry_forward_fills_over_following_days():
    m = mk({'A': [100.] * 6}, amount=4000.0)   # capacity 400/day; target 1000
    ab = run(m, Spec('abandon', capital=1000, frequency='monthly', **ZERO), record=True)
    cr = run(m, Spec('carry', capital=1000, frequency='monthly', carry_days=5, **ZERO), record=True)
    assert ab[1].quantity.sum() == pytest.approx(4)                    # one attempt only
    assert cr[1].quantity.sum() == pytest.approx(10)                   # 4 + 4 + 2 over three days
    assert ab[0].unfilled.sum() == pytest.approx(600) and cr[0].unfilled.sum() == pytest.approx(0)
    assert ab[0].requested.sum() == pytest.approx(cr[0].requested.sum())  # requested counted once per order


def test_carry_limit_and_replacement():
    m = mk({'A': [100.] * 6}, amount=1000.0)   # 100/day
    d = run(m, Spec('c', capital=1000, frequency='monthly', carry_days=2, **ZERO))[0]
    assert d.filled.sum() == pytest.approx(300)            # 1 + 2 attempts
    assert d.unfilled.sum() == pytest.approx(700)
    assert d.unfilled_capacity.sum() == pytest.approx(700)


# ---------------- sizing and scaling ----------------
def test_pro_rata_buy_scaling_is_order_independent():
    m = mk({'A': [100., 100., 100.], 'B': [100., 100., 100.]}, codes=('A', 'B'), opens={'A': [100., 125., 100.], 'B': [100., 125., 100.]})
    _, tr, _ = run(m, Spec('p', n=2, capital=1000, **ZERO), record=True)
    q = tr.groupby('bond_code').quantity.sum()
    assert q['A'] == pytest.approx(q['B']) and q.sum() * 125 == pytest.approx(1000)
    _, tr2, _ = run(m, Spec('c', n=2, capital=1000, buy_scaling='code_order', **ZERO), record=True)
    q2 = tr2.groupby('bond_code').quantity.sum()
    assert q2['A'] == pytest.approx(5) and q2['B'] == pytest.approx(3)


# ---------------- stale rules ----------------
def test_presumed_exit_after_n_sessions_uses_last_price_and_no_future():
    px = [100., 100., 90.] + [np.nan] * 8 + [50.]
    m = mk({'A': px})
    d, tr, _ = run(m, Spec('x', capital=1000, frequency='monthly', stale_rule='presumed_exit', stale_days=3, **ZERO), record=True)
    ex = tr[tr.kind == 'stale_presumed_exit'].iloc[0]
    assert ex.date == m.dates[5] and ex.price == 90                 # 3rd consecutive missing session
    assert d.nav.iloc[-1] == pytest.approx(d.nav.iloc[5])          # later 50 close never touches the book
    mark = run(m, Spec('m', capital=1000, frequency='monthly', stale_rule='mark', **ZERO))[0]
    assert mark.nav.iloc[-1] < d.nav.iloc[-1]                      # original rule keeps it and marks 50


def test_haircut_and_writeoff():
    m = mk({'A': [100., 100.] + [np.nan] * 5})
    h = run(m, Spec('h', capital=1000, frequency='monthly', stale_rule='haircut_exit', stale_days=2, stale_haircut=0.2, **ZERO))[0]
    w = run(m, Spec('w', capital=1000, frequency='monthly', stale_rule='haircut_exit', stale_days=2, stale_haircut=1.0, **ZERO))[0]
    assert h.nav.iloc[-1] == pytest.approx(800) and w.nav.iloc[-1] == pytest.approx(0)


def test_default_stale_rule_freezes_and_excludes_from_sizing():
    # A stops quoting for good; B keeps trading. Main rule: A stays marked at its last price, no
    # orders, and the next rebalance sizes B only on cash + B (not on A's frozen value).
    m = mk({'A': [100.] * 3 + [np.nan] * 9, 'B': [100.] * 12}, codes=('A', 'B'), score={'A': [1.] * 12, 'B': [2.] * 12})
    d, tr, _ = run(m, Spec('x', n=2, capital=1000, **ZERO), record=True)
    assert not (tr.kind == 'stale_presumed_exit').any()
    assert (tr[tr.bond_code == 'A'].date <= m.dates[1]).all()
    assert d.stale_value.iloc[-1] == pytest.approx(500) and d.frozen_value.dropna().max() == pytest.approx(500)


def test_noquote_streak_counter():
    m = mk({'A': [1., np.nan, np.nan, 1., np.nan]})
    assert m.noquote_streak[:, 0].tolist() == [0, 1, 2, 0, 1]


# ---------------- calibration helpers ----------------
def test_tick_half_spread_recovers_bounce():
    rows = []
    for mnt in range(5):
        rows += [dict(symbol='x', trading_date='d', time_str=f'09:3{mnt}:0{j}', price=100.02 if j % 2 == 0 else 99.98, volume=10, bs_flag=0 if j % 2 == 0 else 1) for j in range(4)]
    hs = tick_half_spread(pd.DataFrame(rows))
    assert hs.iloc[0] == pytest.approx(0.02 / 100, rel=1e-6)


def test_abdi_ranaldo_zero_for_no_bounce_positive_for_bounce():
    t = pd.date_range('2024-07-01 09:31', periods=200, freq='min')
    flat = pd.DataFrame(dict(bond_code='a', datetime=t, d=t.normalize(), high=100., low=100., close=100., amount=1.))
    assert abdi_ranaldo(flat).hs.iloc[0] == pytest.approx(0)
    c = np.where(np.arange(200) % 2 == 0, 100.05, 99.95)
    b = pd.DataFrame(dict(bond_code='a', datetime=t, d=t.normalize(), high=100.05, low=99.95, close=c, amount=1.))
    assert abdi_ranaldo(b).hs.iloc[0] > 0


def test_amount_bins_and_winsorized_mean():
    assert amount_bin([5e6, 2e7, 6e7]).astype(str).tolist() == ['<1000万', '1000-5000万', '>=5000万']
    assert winsorized_mean([0] * 98 + [1000, -1000]) == pytest.approx(0)


def test_exit_date_suspects_flags_long_tail():
    dates = pd.bdate_range('2021-01-04', periods=60)
    idx = pd.DataFrame(dict(trading_date=dates))
    p = pd.DataFrame(dict(bond_code=['A'] * 5 + ['B'] * 55, trading_date=list(dates[:5]) + list(dates[:55]), has_quote=True))
    t = pd.DataFrame(dict(bond_code=['A', 'B'], bond_name=['a', 'b'], effective_exit=[dates[59], dates[58]], delisting_date=pd.NaT,
                          maturity_date=[dates[59], dates[58]], exit_method=None, inferred_maturity_endpoint=[True, False]))
    s = exit_date_suspects(p, t, idx)
    assert s.bond_code.tolist() == ['A'] and s.tail_sessions.iloc[0] == 55 and s.endpoint_kind.iloc[0] == 'maturity_date_as_endpoint'
    t2 = t.assign(inferred_maturity_endpoint=False, delisting_date=t.effective_exit)
    assert exit_date_suspects(p, t2, idx).endpoint_kind.iloc[0] == 'delisting_date_near_maturity'

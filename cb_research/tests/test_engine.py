import numpy as np
import pandas as pd
from cb_research.engine.core import Market,Spec,run,settle

def market(prices=(100.,110.,90.,95.),amount=1e9,exit_i=None,redemption=None):
    dates=pd.bdate_range('2024-01-02',periods=len(prices))
    p=pd.DataFrame(dict(bond_code='A',trading_date=dates,close=prices,open=prices,amount=amount,double_low=prices,eligible_clean=True,eligible_inclusive=True,remaining_balance=np.nan,redemption_announced_asof=np.nan))
    t=pd.DataFrame(dict(bond_code=['A'],effective_exit=[dates[exit_i] if exit_i is not None else pd.NaT],exit_type=['maturity' if redemption else 'delisting'],redemption_price=[redemption or np.nan]))
    return Market(p,dates,t)

def test_t_signal_next_day_price():
    m=market();d,tr,pos=run(m,Spec('x',capital=1000,commission_bps=0),record=True)
    assert tr.iloc[0].date==m.dates[1] and tr.iloc[0].signal_date==m.dates[0]
    assert tr.iloc[0].price==110
    assert d.iloc[0].nav==1000
    assert np.isclose(d.iloc[2].nav,1000*90/110)

def test_capacity_and_cash():
    m=market(amount=100);d,tr,_=run(m,Spec('x',capital=1000,commission_bps=2),record=True)
    assert (tr.quantity*tr.price<=tr.day_amount*0.1+1e-8).all()
    assert d.unfilled.sum()>900 and (d.cash>=-1e-8).all()

def test_exit_settlement():
    m=market(exit_i=2,redemption=105);d,tr,pos=run(m,Spec('x',capital=1100,commission_bps=0),record=True)
    ex=tr[tr.kind=='exit'].iloc[0]
    assert ex.price==105 and ex.quantity==10
    assert d.iloc[2].nav==1050 and d.iloc[-1].nav==1050
    assert not (pos.date>=m.dates[2]).any()

def test_delist_last_price_not_par():
    m=market(exit_i=2);d,tr,_=run(m,Spec('x',capital=1100,commission_bps=0),record=True)
    assert tr[tr.kind=='exit'].iloc[0].price==90
    assert d.iloc[-1].nav==900

def test_missing_quote_keeps_holding():
    m=market(prices=(100.,110.,np.nan,95.));d,tr,pos=run(m,Spec('x',capital=1100,commission_bps=0),record=True)
    assert d.iloc[2].nav==1100 and d.iloc[2].stale_value==1100
    assert d.iloc[3].nav==950

def test_quality_flag_does_not_delete_position():
    m=market();m.eligible[True][2:]=False
    d,tr,pos=run(m,Spec('x',capital=1100,commission_bps=0),record=True)
    assert d.iloc[2].nav==900 and len(tr)==1

def test_vwap_execution_and_fallback():
    m=market();m.dates=pd.bdate_range('2024-07-01',periods=4);m.vwap[1,0]=112
    d,tr,_=run(m,Spec('x',capital=1120,commission_bps=0),record=True)
    assert tr.iloc[0].price==112 and tr.iloc[0].fill_source=='vwap15'

def test_redemption_policy():
    assert settle('forced_redemption',150,101,'hold_redemption')==(101,'verified_redemption')
    assert settle('forced_redemption',150,101,'last_close')==(150,'last_tradable_price')
    assert settle('maturity',75,np.nan)==(75,'missing_redemption_fallback')

def test_no_trade_on_signal_day_and_no_signal_future_dependency():
    a=market();b=market(prices=(100.,1000.,2.,999.))
    _,ta,_=run(a,Spec('x',capital=1000,commission_bps=0),record=True)
    _,tb,_=run(b,Spec('x',capital=1000,commission_bps=0),record=True)
    assert ta.iloc[0].signal_date==tb.iloc[0].signal_date
    assert ta.iloc[0].date>ta.iloc[0].signal_date

def test_min_balance_unknown_is_not_known_small():
    m=market();d,tr,_=run(m,Spec('x',min_balance=1),record=True)
    assert tr.empty and (d.nav==1e6).all()

def test_hold_redemption_cash_is_delayed():
    m=market(prices=(100.,110.,150.,140.,130.));m.exits={2:[0]}
    m.exit_meta[0]=dict(exit_type='forced_redemption',redemption_price=101.,redemption_date=m.dates[4],endpoint=m.dates[2])
    d,tr,_=run(m,Spec('x',capital=1100,commission_bps=0,exit_policy='hold_redemption'),record=True)
    assert d.iloc[2].cash==0 and d.iloc[2].nav==1500
    assert d.iloc[3].nav==1500 and d.iloc[4].cash==1010
    assert tr.iloc[-1].kind=='redemption_cash'

def test_signal_change_in_future_does_not_change_chosen_bond():
    m=market();n=market();n.score[1:]=-999
    _,ta,_=run(m,Spec('x',capital=1000,commission_bps=0),record=True)
    _,tb,_=run(n,Spec('x',capital=1000,commission_bps=0),record=True)
    assert ta.iloc[0].bond_code==tb.iloc[0].bond_code

def test_last_observation_is_not_verified_exit_day():
    m=market(prices=(100.,110.,90.,np.nan,np.nan),exit_i=4)
    # A missing trailing bar must not free cash by inferring the last observed quote was an exit.
    d,tr,pos=run(m,Spec('x',capital=1100,commission_bps=0),record=True)
    assert d.iloc[3].cash==0 and d.iloc[3].stale_value==900
    assert tr[tr.kind=='exit'].iloc[0].date==m.dates[4]

def test_independent_cash_ledger_reproduces_nav():
    m=market(prices=(100.,110.,90.,95.),exit_i=3)
    d,tr,pos=run(m,Spec('x',capital=1100,commission_bps=2),record=True)
    flow=(-tr.side*tr.quantity*tr.price-tr.fee).groupby(tr.date).sum().reindex(m.dates).fillna(0)
    cash=1100+flow.cumsum()
    value=pos.groupby('date').value.sum().reindex(m.dates).fillna(0)
    assert np.allclose(cash.to_numpy()+value.to_numpy(),d.nav.to_numpy())
    assert np.allclose(cash.to_numpy(),d.cash.to_numpy())

def test_redemption_transfer_is_not_cash_or_double_quantity_sale():
    m=market(prices=(100.,110.,150.,140.,130.));m.exits={2:[0]}
    m.exit_meta[0]=dict(exit_type='forced_redemption',redemption_price=101.,redemption_date=m.dates[4],endpoint=m.dates[2])
    d,tr,pos=run(m,Spec('x',capital=1100,commission_bps=0,exit_policy='hold_redemption'),record=True)
    flow=tr.groupby('date').cash_flow.sum().reindex(m.dates).fillna(0)
    assert np.allclose(1100+flow.cumsum().to_numpy(),d.cash.to_numpy())
    values=pos.groupby('date').value.sum().reindex(m.dates).fillna(0)
    assert np.allclose(d.cash.to_numpy()+values.to_numpy(),d.nav.to_numpy())
    assert tr[tr.kind=='lock_redemption'].cash_flow.iloc[0]==0
    assert tr[tr.kind=='redemption_cash'].quantity_change.iloc[0]==0

def test_nontrading_exit_does_not_make_cash_available_early():
    dates=pd.to_datetime(['2024-01-04','2024-01-05','2024-01-08','2024-01-09'])
    p=pd.DataFrame(dict(bond_code='A',trading_date=dates,close=[100.,110.,90.,95.],open=[100.,110.,90.,95.],amount=1e9,double_low=100.,eligible_clean=True,eligible_inclusive=True,remaining_balance=np.nan,redemption_announced_asof=np.nan))
    t=pd.DataFrame(dict(bond_code=['A'],effective_exit=[pd.Timestamp('2024-01-07')],exit_type=['maturity'],redemption_price=[105.]))
    m=Market(p,dates,t);d,tr,_=run(m,Spec('x',capital=1100,commission_bps=0),record=True)
    assert d.iloc[1].cash==0 and tr[tr.kind=='exit'].iloc[0].date==pd.Timestamp('2024-01-08')

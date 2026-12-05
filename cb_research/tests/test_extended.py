import numpy as np
import pandas as pd
from cb_research.tests.test_factors import panel_fixture
from cb_research.extended_signals import new_double_low, pool_signals, stock_features, gap_signals
from cb_research.extended_analysis import gap_returns, gap_intraday, cross_diagnostics, mean_hac
from cb_research.engine.core import Market, Spec, run
from cb_research.methods_revision import selection_key
from dataclasses import asdict


def test_new_dl_uses_source_percent_units_and_same_universe():
    p, dates=panel_fixture(n=4,days=2)
    p['pure_premium_source']=p.bond_code.map({'000000':10.,'000001':20.,'000002':-10.})
    z=new_double_low(p);g=z[z.trading_date.eq(dates[0])]
    assert np.isnan(g.loc[g.bond_code.eq('000003'),'ndl_sum']).all()
    assert np.isnan(g.loc[g.bond_code.eq('000003'),'ndl_common_dl']).all()
    assert np.allclose(g.ndl_sum.dropna(),(g.pure_premium_source+g.premium_pct).dropna())
    assert g.ndl_rank.dropna().between(2/3,2).all()


def test_pool_first_excludes_better_factor_outside_2n_and_missing_does_not_refill():
    p, _=panel_fixture(n=8,days=1);p['a']=[np.nan,4,3,2,-100,-200,-300,-400]
    z=pool_signals(p,2,'a','ap')
    assert set(z.loc[z.ap_pool.notna(),'bond_code'])=={'000001','000002','000003'}
    assert z.ap_pool.min()==2


def test_a_tilt_is_self_financing_and_retains_original_names():
    p,dates=panel_fixture(n=9,days=3);p['a']=-p.bond_code.astype(int);p.open=100.;p.close=100.
    z=pool_signals(p,6,'a','ap');g=z[z.trading_date.eq(dates[0])].sort_values('bond_code')
    assert g.ap_tilt.head(6).sum()==6 and g.ap_tilt.tolist()==[.5,.5,1,1,1.5,1.5,1,1,1]
    m=Market(z,dates,pd.DataFrame({'bond_code':g.bond_code,'effective_exit':pd.NaT}))
    m.weight_multipliers={'ap':z.pivot(index='trading_date',columns='bond_code',values='ap_tilt').to_numpy()}
    d,tr,pos=run(m,Spec('tilt',n=6,weight_column='ap',commission_bps=0),record=True)
    held=pos[pos.date.eq(dates[1])]
    assert held.value.sum()==1e6 and set(held.bond_code)==set(g.bond_code.head(6))


def stock_fixture(dates):
    close=np.linspace(10,15,len(dates))
    return pd.DataFrame({'underlying_code':'x','trading_date':dates,'adj_open':close,'adj_close':close,'volume':100.,'amount':1e7})


def test_stock_features_use_exchange_calendar_no_future_fill():
    dates=pd.bdate_range('2020-01-01',periods=90);s=stock_fixture(dates)
    a=stock_features(s,dates)
    s.loc[s.trading_date.gt(dates[70]),['adj_open','adj_close','amount']]*=5
    b=stock_features(s,dates)
    pd.testing.assert_frame_equal(a[a.trading_date.le(dates[70])],b[b.trading_date.le(dates[70])])
    sparse=stock_features(s[s.trading_date.ne(dates[40])],dates)
    assert sparse.loc[sparse.trading_date.eq(dates[70]),'s_vol60'].isna().all()


def gap_fixture():
    p,dates=panel_fixture(n=2,days=5);p.open=102.;p.close=100.;p['b_elasticity']=.5;p['b_delta']=.5;p['s_gap']=.06
    return p,dates


def test_d_uses_prior_close_delta_parity_eligibility_and_not_current_close():
    p,dates=gap_fixture();a=gap_signals(p,dates)
    d=a[a.trading_date.eq(dates[2])]
    assert np.allclose(d.d_u,.5*.06-.02)
    p.loc[p.trading_date.eq(dates[2]),['close','conversion_value','premium_pct','b_elasticity']]=999
    p.loc[p.trading_date.eq(dates[2]),'eligible_clean_bound']=False
    b=gap_signals(p,dates)
    assert np.allclose(d.d_u,b.loc[b.trading_date.eq(dates[2]),'d_u'])
    assert b.loc[b.trading_date.eq(dates[2]),'d_eligible'].all()
    p=p[p.trading_date.ne(dates[1])];c=gap_signals(p,dates)
    assert not c.loc[c.trading_date.eq(dates[2]),'d_eligible'].any()


def test_d_nextday_engine_never_trades_same_open():
    p,dates=gap_fixture();p=gap_signals(p,dates)
    m=Market(p,dates,pd.DataFrame({'bond_code':sorted(p.bond_code.unique()),'effective_exit':pd.NaT}))
    m.signals['d']=p.pivot(index='trading_date',columns='bond_code',values='d_score').to_numpy()
    d,tr,_=run(m,Spec('d',kind='factor',frequency='daily',signal_column='d',commission_bps=0),record=True)
    assert (tr.date>tr.signal_date).all() and tr.date.min()==dates[2]


def test_d_vwap_missing_execution_cash_and_terminal_missing_keeps_mark():
    p,dates=gap_fixture();p=gap_signals(p,dates)
    v=pd.DataFrame({'bond_code':['000000'],'trading_date':[dates[2]],'vwap15':[101.],'valid_vwap':[True]})
    a=gap_returns(p,dates,v)
    # All fixture dates precede supported 2024-07 era, so no synthetic VWAP returns.
    assert a.d_vwap_cash.isna().all()
    p.loc[p.trading_date.eq(dates[3]),'open']=np.nan
    z=gap_returns(p,dates,v)
    assert z.loc[z.trading_date.eq(dates[2]),'d_nextopen_close'].eq(0).all()


def test_intraday_d_never_falls_back_to_open_and_cashflows_reconcile():
    p,dates=gap_fixture();dates=pd.bdate_range('2024-07-01',periods=5)
    p['trading_date']=list(dates)*2;p=gap_signals(p,dates);p.close=105.
    # Score already created at the open. One of the two selected slots lacks VWAP.
    v=pd.DataFrame({'bond_code':['000000']*4,'trading_date':dates[1:],'vwap15':101.,'valid_vwap':True,'amount':1e8})
    m=Market(p,dates,pd.DataFrame({'bond_code':['000000','000001'],'effective_exit':pd.NaT}))
    d,tr,pos=gap_intraday(m,p,v,Spec('vwap',n=2,signal_column='d_score',commission_bps=0))
    assert set(tr.fill_source)=={'vwap15','close'}
    assert d.unfilled_no_quote.sum()>0 and d.open_fallback_orders.sum()==0
    assert np.isclose(d.nav.iloc[-1]-1e6,tr.cash_flow.sum())
    assert (tr[tr.side.eq(1)].base_price==101).all()


def test_cross_section_units_and_hac_not_bond_day_iid():
    p,dates=panel_fixture(n=30,days=20);p['score']=p.bond_code.astype(int);p['r']=-p.score/1000
    ic,q,d=cross_diagnostics(p,'score','r',{'all':p.eligible_clean_bound},'x',5)
    assert ic.loc[ic.segment.eq('ALL'),'days'].iloc[0]==20
    assert np.isclose(ic.loc[ic.segment.eq('ALL'),'rank_ic'].iloc[0],1)
    assert q.loc[q.segment.eq('ALL') & q.group.eq(1),'mean_return'].iloc[0] > q.loc[q.segment.eq('ALL') & q.group.eq(5),'mean_return'].iloc[0]
    assert mean_hac([1,np.nan,2,3])['observations']==3


def test_new_selection_rules_deduplicate_reruns_but_not_signal_changes():
    a=selection_key({'spec':asdict(Spec('a',kind='factor',signal_column='ap50_pool'))})
    assert a==selection_key({'spec':asdict(Spec('rerun',kind='factor',signal_column='ap50_pool',commission_bps=10))})
    assert a!=selection_key({'spec':asdict(Spec('other',kind='factor',signal_column='b_mom20_pool'))})


def test_compare_includes_new_diagnostics(tmp_path):
    from cb_research.compare import compare_diagnostics
    pd.DataFrame({'signal':['b_mom20'],'horizon':[5],'bucket':['all'],'segment':['ALL'],'rank_ic':[.1]}).to_csv(tmp_path/'b_ic.csv',index=False)
    z=compare_diagnostics(tmp_path,tmp_path)
    assert z.difference.eq(0).all() and z.table.eq('b_ic.csv').all()


def test_intraday_missing_close_does_not_cancel_an_executed_buy():
    p,dates=gap_fixture();dates=pd.bdate_range('2024-07-01',periods=5);p.trading_date=list(dates)*2
    p=gap_signals(p,dates);p.close=105.
    p.loc[p.trading_date.eq(dates[1]) & p.bond_code.eq('000000'),'close']=np.nan
    v=pd.DataFrame({'bond_code':['000000']*4,'trading_date':dates[1:],'vwap15':101.,'valid_vwap':True,'amount':1e8})
    m=Market(p,dates,pd.DataFrame({'bond_code':['000000','000001'],'effective_exit':pd.NaT}))
    d,tr,pos=gap_intraday(m,p,v,Spec('vwap',n=2,signal_column='d_score',commission_bps=0))
    assert len(tr[tr.date.eq(dates[1]) & tr.side.eq(1)])==1
    assert d.stale_value.iloc[1]>0 and pos.date.eq(dates[1]).any()
    assert np.isclose(d.nav.iloc[-1]-1e6,tr.cash_flow.sum())


def test_partial_ic_diagnostic_handles_pandas_readonly_arrays():
    from cb_research.extended_analysis import partial_diagnostics
    p,dates=panel_fixture(n=40,days=30)
    p['b_elasticity']=.3+np.sin(p.bond_code.astype(int))*.1
    for i,col in enumerate(['b_mom20','b_mom60','b_rev5','b_vol60','b_amount20']):
        p[col]=np.sin(p.bond_code.astype(int)*(i+1))
    summary,daily=partial_diagnostics(p,dates,'B')
    assert set(summary.signal)=={'b_mom20','b_mom60','b_rev5','b_vol60','b_amount20'}
    assert set(summary.horizon)=={5,20} and len(daily)>0
    assert daily.n.eq(40).all()


def test_intraday_capacity_applies_to_window_not_entire_day():
    p,dates=gap_fixture();dates=pd.bdate_range('2024-07-01',periods=5);p.trading_date=list(dates)*2
    p=gap_signals(p,dates);p.close=105.
    v=pd.DataFrame({'bond_code':['000000']*4,'trading_date':dates[1:],'vwap15':101.,'valid_vwap':True,'amount':10000.})
    m=Market(p,dates,pd.DataFrame({'bond_code':['000000','000001'],'effective_exit':pd.NaT}))
    d,tr,pos=gap_intraday(m,p,v,Spec('vwap',n=2,signal_column='d_score',commission_bps=0))
    assert tr.loc[tr.side.eq(1),'cash_flow'].abs().le(1000+1e-8).all()
    assert d.unfilled_capacity.sum()>0


def test_intraday_stale_holding_settles_only_on_explicit_endpoint():
    p,dates=gap_fixture();dates=pd.bdate_range('2024-07-01',periods=5);p.trading_date=list(dates)*2
    p=gap_signals(p,dates);p.loc[p.bond_code.eq('000000') & p.trading_date.ge(dates[1]),'close']=np.nan
    v=pd.DataFrame({'bond_code':['000000'],'trading_date':[dates[1]],'vwap15':[101.],'valid_vwap':[True],'amount':[1e8]})
    terms=pd.DataFrame({'bond_code':['000000','000001'],'effective_exit':[dates[3],pd.NaT]})
    m=Market(p,dates,terms)
    d,tr,pos=gap_intraday(m,p,v,Spec('vwap',n=2,signal_column='d_score',commission_bps=0))
    assert d.stale_value.iloc[2]>0 and d.stale_value.iloc[3]==0
    assert tr.loc[tr.kind.eq('exit'),'date'].tolist()==[dates[3]]
    assert np.isclose(d.nav.iloc[-1]-1e6,tr.cash_flow.sum())

from dataclasses import asdict
import numpy as np
import pandas as pd
import pytest
from cb_research.tests.test_factors import panel_fixture
from cb_research.engine.core import Market, Spec, run
from cb_research.methods_revision import trial_census, selection_key, correlation_clusters, revised_dsr
from cb_research.revision_signals import light_credit, temperature, complete_cycles
from cb_research.factors import features
from cb_research.sector_launch import sw_level1, industry_series, event_study, RULES
from cb_research.stage3 import bond_pnl
from cb_research.revision_analysis import drawdown_sources
from cb_research.compare import compare, compare_diagnostics


def test_selection_census_excludes_reruns_random_sensitivity_and_failed_batch(tmp_path):
    d = tmp_path/'batch';d.mkdir();(d/'metrics.csv').write_text('strategy\nx\n')
    f = d/'x.parquet';pd.DataFrame({'date':pd.bdate_range('2020-01-01', periods=3), 'ret':[0,.01,-.01]}).to_parquet(f)
    rows = []
    for ident, s, role, status in [('one', Spec('one'), 'baseline', 'completed'),
                                 ('again', Spec('again'), 'baseline', 'completed'),
                                 ('random', Spec('r', kind='random'), 'baseline', 'completed'),
                                 ('cost', Spec('dl_cost10', commission_bps=10), 'baseline', 'completed'),
                                 ('failed', Spec('failure', n=50), 'baseline', 'failed')]:
        row = dict(attempt_id=ident, role=role, spec=asdict(s), artifact='batch/x.parquet', metrics={'sharpe':1})
        rows.extend([{**row, 'status':'started'}, {**row, 'status':status}])
    rows += [dict(attempt_id='pipe', status='started'), dict(attempt_id='pipe', status='completed')]
    audit, chosen = trial_census(rows, root=tmp_path)
    assert len(chosen) == 1 and audit.counted.sum() == 1
    assert audit.category.value_counts().to_dict() == {'strategy_selection':2,'random_benchmark':1,'nuisance_sensitivity':1,'failed_or_incomplete':1,'diagnostic_or_pipeline':1}
    assert selection_key(rows[0]) == selection_key(rows[2])
    assert selection_key(rows[0]) == selection_key(dict(spec=asdict(Spec('execution_old',cost_model='abs_median',capital=1e8))))
    # A partially completed failed batch cannot enter N.
    (d/'metrics.csv').unlink()
    assert not trial_census(rows, root=tmp_path)[1]


def test_correlation_clusters_recover_duplicate_independent_paths_and_no_future_fill():
    rng = np.random.default_rng(10);a = rng.normal(0,.01,1000);b = rng.normal(0,.01,1000)
    r = pd.DataFrame({'a':a, 'a_copy':a, 'b':b, 'b_copy':b})
    membership, info, _ = correlation_clusters(r)
    lab = membership.set_index('strategy').cluster
    assert info['N_eff'] == 2 and lab.a == lab.a_copy and lab.b == lab.b_copy and lab.a != lab.b
    with pytest.raises(ValueError): correlation_clusters(r.assign(a=np.nan))
    _, identical, _ = correlation_clusters(r[['a', 'a_copy']])
    assert identical['N_eff'] == 1


def test_effective_dsr_is_invariant_to_operational_started_records():
    rng = np.random.default_rng(4)
    r = pd.DataFrame({str(i):rng.normal(.0004+i*.0001,.01,700) for i in range(4)})
    results = {'x':pd.DataFrame({'ret':r['0']})}
    d1, _, _, _ = revised_dsr(results, r, [])
    d2, _, _, _ = revised_dsr(results, r, [dict(status='started') for _ in range(1000)])
    assert d1.DSR_effective_iid.iloc[0] == d2.DSR_effective_iid.iloc[0]
    assert d2.legacy_started_upper.iloc[0] == 1000


def test_light_credit_two_conditions_and_half_weight_are_distinct():
    p, dates = panel_fixture(n=1, days=4);p.close = 90;p.stock_close = 1.4
    p.remaining_years = [3.,3.,.5,.5]
    z = light_credit(features(p, dates))
    assert z.credit_score.tolist() == [1,1,2,2]
    assert z.credit_exclude_light.tolist() == [False,False,True,True]
    assert z.credit_half.eq(.5).all()


def make_market(n=1, days=6):
    p, dates = panel_fixture(n=n, days=days);p.open=100.;p.close=100.;p.double_low=100.
    t = pd.DataFrame({'bond_code':sorted(p.bond_code.unique()), 'effective_exit':pd.NaT})
    return p, dates, Market(p, dates, t)


def test_exposure_changes_trade_next_day_and_cash_interest_is_ledger_income():
    p, dates, m = make_market();m.exposures = {'temperature':np.array([1.,.5,.5,1.,1.,1.])}
    s = Spec('timing', n=1, frequency='monthly', exposure_column='temperature', commission_bps=0, capital=1000, cash_rate=.02)
    d, tr, pos = run(m,s,record=True)
    assert tr.date.tolist() == [dates[1],dates[2],dates[4]]
    assert tr.side.tolist() == [1,-1,1]
    assert d.cash.iloc[2] > 499
    assert (tr.date > tr.signal_date).all()
    assert np.isclose(d.nav.iloc[-1]-1000, d.cash_income.sum())
    # Future temperature cannot affect any earlier trades or returns.
    m.exposures['temperature'][-1] = .5
    changed, _, _ = run(m,s)
    assert np.allclose(d.ret,changed.ret)


def test_half_weight_keeps_risky_name_and_cash_without_redistribution():
    _, dates, m = make_market(n=2)
    m.weight_multipliers = {'risk':np.tile([.5,1.],(len(dates),1))}
    d, tr, pos = run(m,Spec('half',kind='equal',frequency='monthly',weight_column='risk',commission_bps=0,capital=1000),record=True)
    held = pos[pos.date.eq(dates[1])].set_index('bond_code').value
    assert np.allclose(held.to_numpy(),[250,500]) and np.isclose(d.cash.iloc[1],250)
    assert set(tr.bond_code) == set(m.codes)


def test_temperature_uses_only_strictly_prior_history_and_warmup():
    dates = pd.bdate_range('2020-01-02',periods=600)
    p = pd.DataFrame({'trading_date':dates,'bond_code':'a','eligible_clean_bound':True,'close':np.linspace(100,150,600),
                      'premium_pct':np.linspace(1,60,600),'bond_floor_candidate':90.})
    a = temperature(p,dates)
    assert a.loc[dates[199],'price_quantile'] != a.loc[dates[199],'price_quantile']
    assert a.loc[dates[200],'price_quantile'] == 1
    assert a.loc['2020','price_expanding'].eq(1).all()
    assert a.loc[dates[-1],'price_fixed'] == .5
    p.loc[p.trading_date.gt(dates[400]),['close','premium_pct','bond_floor_candidate']] *= 5
    b = temperature(p,dates)
    pd.testing.assert_frame_equal(a.loc[:dates[400]],b.loc[:dates[400]])


def test_cycle_counter_hysteresis_nonoverlap_and_incomplete_tail():
    q = pd.Series([.1,.3,.1,.9,.5,.1,.9,.5],index=pd.bdate_range('2020-01-01',periods=8))
    n, extrema = complete_cycles(q)
    assert n == 1 and extrema.state.tolist() == ['low','high','low','high']


def test_sw_prefix_hierarchy_rejects_ticker_and_missing():
    assert sw_level1('X3001') == sw_level1('X300202') == 'X30'
    assert sw_level1('801730') is None and sw_level1('') is None and sw_level1(None) is None
    assert sw_level1('X300') is None


def test_sector_launch_signals_are_future_invariant():
    dates = pd.bdate_range('2020-01-01', periods=100)
    records=[];members=[]
    for industry in range(10):
        for stock in range(3):
            code=f'{industry*3+stock:06d}';members.append(dict(underlying_code=code,industry=f'X{industry:02d}'))
            for i,date in enumerate(dates):records.append(dict(underlying_code=code,trading_date=date,ret=.001+industry*.0001,
                                                               amount=1000*(3 if i==80 else 1)))
    stocks=pd.DataFrame(records);membership=pd.DataFrame(members)
    a=industry_series(stocks,membership,dates)
    assert a.loc[a.trading_date.eq(dates[80]) & a.industry.eq('X09'),'launch5_volume'].all()
    stocks.loc[stocks.trading_date.gt(dates[80]),['ret','amount']]=10
    b=industry_series(stocks,membership,dates)
    pd.testing.assert_frame_equal(a[a.trading_date.le(dates[80])],b[b.trading_date.le(dates[80])])


def test_event_study_keeps_unfilled_cb_cash_and_flags_locked_stock():
    p,dates=panel_fixture(n=2,days=100);p['underlying_code']='000000';p['stock_vol60']=.3
    p.close=100.;p.open=100.;p.loc[p.trading_date.ge(dates[66]),'close']=110.
    p.loc[p.bond_code.eq('000000') & p.trading_date.eq(dates[66]),'open']=np.nan
    membership=pd.DataFrame({'underlying_code':['000000'],'industry':['X30']})
    stocks=pd.DataFrame({'trading_date':dates,'underlying_code':'000000','open':10.,'close':10.,'adj_open':10.,'adj_close':10.,'high':10.,'low':10.})
    stocks.loc[stocks.trading_date.eq(dates[66]),['open','high','low','close','adj_open','adj_close']]=11.
    stocks.loc[stocks.trading_date.ge(dates[67]),['close','adj_close']]=12.
    sectors=pd.DataFrame({'trading_date':[dates[65]],'industry':['X30'],**{rule:[True] for rule in RULES}})
    events,summary=event_study(p,stocks,membership,sectors,dates)
    row=events[(events.rule.eq('launch5_volume')) & events.horizon.eq(5) & events.bucket.eq('all')].iloc[0]
    assert np.isclose(row.cb_return,.05) and row.cb_no_open == .5
    assert row.locked_fraction == 1 and row.stock_executable_return == 0
    assert np.isclose(row.industry_stock_return,12/11-1)


def test_drawdown_attribution_reconciles_peak_to_trough():
    p,dates,m=make_market(days=6);p.close=[100.,100.,120.,100.,80.,100.];p.open=p.close
    m=Market(p,dates,pd.DataFrame({'bond_code':['000000'],'effective_exit':pd.NaT}))
    d,tr,pos=run(m,Spec('a',kind='equal',frequency='monthly',commission_bps=0,capital=1e6),record=True)
    detail=bond_pnl(m,d,tr,pos)
    summary,top,months=drawdown_sources(d,detail,'a',{'000000':'test'})
    assert summary['peak_date'] == dates[2] and summary['trough_date'] == dates[4]
    assert np.isclose(top.drawdown_contribution.sum(),80/120-1)
    assert np.isclose(months.drawdown_contribution.sum(),summary['max_drawdown'])


def test_compare_exposes_all_summary_and_effective_dsr(tmp_path):
    pd.DataFrame({'strategy':['a'],'segment':['ALL'],'annual_return':[.1],'total_return':[.5]}).to_csv(tmp_path/'metrics.csv',index=False)
    pd.DataFrame({'strategy':['a'],'DSR_effective_iid':[.9],'N_selection':[20],'N_eff':[3],'DSR_legacy_1876':[.01]}).to_csv(tmp_path/'revised_dsr.csv',index=False)
    d=compare(tmp_path,tmp_path)
    assert d.DSR_effective_iid_difference.iloc[0] == 0 and d.total_return_difference.iloc[0] == 0


def test_diagnostic_comparison_preserves_missing_old_event_results(tmp_path):
    old=tmp_path/'old';new=tmp_path/'new';old.mkdir();new.mkdir()
    pd.DataFrame({'family':['A_main'],'PBO':[.8]}).to_csv(new/'revised_pbo.csv',index=False)
    d=compare_diagnostics(old,new)
    assert d.old.isna().all() and d.difference.isna().all()
    same=compare_diagnostics(new,new)
    assert same.difference.eq(0).all()


def test_explicit_pipeline_failure_excludes_completed_strategies(tmp_path):
    d=tmp_path/'batch';d.mkdir();(d/'metrics.csv').write_text('ok')
    pd.DataFrame({'ret':[.1]}).to_parquet(d/'x.parquet')
    x=dict(attempt_id='strategy',batch='batch',role='baseline',spec=asdict(Spec('x')),artifact='batch/x.parquet',metrics={'sharpe':1})
    rows=[dict(attempt_id='pipe',role='backtest_pipeline',status='started'),{**x,'status':'started'},
          {**x,'status':'completed'},dict(attempt_id='pipe',role='backtest_pipeline',status='failed')]
    audit,selected=trial_census(rows,root=tmp_path)
    assert not selected and audit.counted.sum() == 0

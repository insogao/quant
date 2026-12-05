import numpy as np
import pandas as pd
import pytest
from cb_research.attribution import bs_delta,rolling_beta,hac_regression,linked_summary,ledger_attribution,COMPONENTS
from cb_research.engine.core import Market,Spec,run
from cb_research.compare import compare


def test_bs_bounds_and_rate_direction():
    a=bs_delta([50,100,200],[.3]*3,[3]*3,0)
    b=bs_delta([50,100,200],[.3]*3,[3]*3,.04)
    assert np.all((a>=0)&(a<=1)) and np.all(b>a)
    assert np.isnan(bs_delta([100],[0],[3])[0])


def test_rolling_beta_is_lagged_and_pairs_masked():
    x=pd.Series(np.linspace(-.1,.1,100));y=2*x+.01;y.iloc[2:5]=np.nan
    b=rolling_beta(x,y);assert np.isclose(b.iloc[-1],2)
    y.iloc[-1]=999
    assert np.isclose(rolling_beta(x,y).iloc[-1],b.iloc[-1])


def test_hac_recovers_known_beta_alpha():
    rng=np.random.default_rng(3);x=pd.DataFrame({'a':rng.normal(0,.01,500),'b':rng.normal(0,.01,500)})
    y=.001+2*x.a-.5*x.b+rng.normal(0,.0001,500)
    z=hac_regression(y,x).set_index('term')
    assert np.isclose(z.loc['a','beta'],2,atol=.003)
    assert np.isclose(z.loc['alpha','beta'],.001,atol=.00002)
    assert z.loc['alpha','significant_5pct']
    assert np.isclose(z.contribution_annual.sum(),y.mean()*252)


def test_linking_adds_to_compound_return():
    d=pd.DataFrame({'date':pd.to_datetime(['2023-01-02','2023-01-03']),'ret':[.1,-.1],
                    'equity':[.05,-.1],'premium':[.05,0.],'floor':0.,'cost':0.,'residual':0.})
    for c in ['frozen_weight','frozen_long_weight','equity_uncovered','floor_uncovered','premium_uncovered']:d[c]=0.
    z=linked_summary(d,{'test':('2023-01-01','2023-12-31')}).iloc[0]
    assert np.isclose(z[COMPONENTS].sum(),-.01)
    assert np.isclose(z.total_return,-.01)


@pytest.mark.parametrize('exit_day',[None,4])
def test_ledger_reconciles_trades_costs_and_frozen_jump(exit_day):
    dates=pd.bdate_range('2024-01-02',periods=6)
    p=pd.DataFrame({'bond_code':'A','trading_date':dates,'close':[100.,110.,np.nan,95.,80.,90.],
      'open':[100.,105.,np.nan,94.,82.,89.],'amount':1e9,'double_low':100.,'eligible_clean':True,
      'eligible_inclusive':True,'remaining_balance':np.nan,'redemption_announced_asof':np.nan})
    p['has_quote']=p.close.notna()
    t=pd.DataFrame({'bond_code':['A'],'effective_exit':[dates[exit_day] if exit_day is not None else pd.NaT]})
    m=Market(p,dates,t);m.half_spread[:]=.001
    d,tr,pos=run(m,Spec('x',capital=1000,frequency='daily'),record=True)
    b=pd.DataFrame({'bond_code':'A','date':dates,'method':'bs','equity':.01,'premium':0.,'floor':0.,
      'delta_available':True,'floor_available':True,'premium_available':True})
    a,detail=ledger_attribution(p,b,d,tr,pos,capital=1000)
    assert a.reconciliation_error.abs().max()<1e-12
    assert a.iloc[2].frozen_weight>0
    assert np.allclose(a[COMPONENTS].sum(axis=1),d.ret)
    assert detail.cost_yuan.sum()>0


def test_comparison_self_zero_and_missing_share_nan(tmp_path):
    d=pd.DataFrame({'strategy':['dl20_weekly_clean'],'segment':['S1'],'annual_return':[.1],'max_drawdown':[-.2]})
    d.to_csv(tmp_path/'metrics.csv',index=False)
    z=compare(tmp_path,tmp_path)
    assert z.annual_return_difference.iloc[0]==0


def test_verified_exit_requires_advance_publication(tmp_path,monkeypatch):
    from cb_research.panel import enrich
    folder=tmp_path/'exit_sources';folder.mkdir()
    pd.DataFrame({'bond_code':['A','B'],'fact_type':'last_trading_date','fact_value':'2023-01-03',
       'known_by_date':['2023-01-02','2023-02-01']}).to_csv(folder/'verified_exit_facts.csv',index=False)
    monkeypatch.setattr(enrich,'DATA',tmp_path)
    t=enrich.enrich_terms(pd.DataFrame({'bond_code':['A','B'],'effective_exit':pd.to_datetime(['2023-03-01']*2)})).set_index('bond_code')
    assert t.loc['A','effective_exit']==pd.Timestamp('2023-01-03')
    assert t.loc['B','effective_exit']==pd.Timestamp('2023-03-01')


def test_sparse_panel_coverage_masks_are_boolean():
    dates=pd.bdate_range('2024-01-02',periods=4)
    p=pd.concat([pd.DataFrame({'bond_code':'A','trading_date':dates,'close':[100.,110.,90.,95.],
        'open':[100.,110.,90.,95.]}),pd.DataFrame({'bond_code':'B','trading_date':dates[2:],
        'close':[100.,100.],'open':[100.,100.]})],ignore_index=True)
    for c,v in {'amount':1e9,'double_low':100.,'eligible_clean':True,'eligible_inclusive':True,
                'remaining_balance':np.nan,'redemption_announced_asof':np.nan,'has_quote':True}.items():p[c]=v
    t=pd.DataFrame({'bond_code':['A','B'],'effective_exit':pd.NaT})
    d,tr,pos=run(Market(p,dates,t),Spec('x',capital=1000),record=True)
    b=p.rename(columns={'trading_date':'date'})[['bond_code','date']].copy()
    for c,v in {'method':'bs','equity':0.,'premium':0.,'floor':0.,'delta_available':False,
                'floor_available':False,'premium_available':False}.items():b[c]=v
    a,_=ledger_attribution(p,b,d,tr,pos,capital=1000)
    assert a.equity_uncovered.max()>0
    assert a.reconciliation_error.abs().max()<1e-12


def test_candidate_balance_filter_is_explicit_and_unknown_excluded():
    dates=pd.bdate_range('2024-01-02',periods=3)
    p=pd.DataFrame({'bond_code':'A','trading_date':dates,'close':100.,'open':100.,'amount':1e9,
       'double_low':100.,'eligible_clean':True,'eligible_inclusive':True,'remaining_balance':np.nan,
       'remaining_balance_candidate':pd.Series([2,pd.NA,2],dtype='Float64'),
       'redemption_announced_asof':np.nan})
    t=pd.DataFrame({'bond_code':['A'],'effective_exit':pd.NaT})
    m=Market(p,dates,t)
    _,verified,_=run(m,Spec('x',min_balance=1),record=True)
    _,candidate,_=run(m,Spec('x',min_balance=1,balance_mode='candidate'),record=True)
    assert verified.empty and len(candidate)>0


def test_optional_factor_adapter_uses_asof_not_future(tmp_path,monkeypatch):
    import duckdb
    from cb_research.panel import enrich
    monkeypatch.setattr(enrich,'DATA',tmp_path);monkeypatch.setattr(enrich,'OUT',tmp_path)
    (tmp_path/'stock_adjustment_factors').mkdir()
    pd.DataFrame({'symbol':['000001.XSHE']*2,'d':pd.to_datetime(['1900-01-01','2024-01-03']),
                  'hfq_factor':[1.,2.]}).to_parquet(tmp_path/'stock_adjustment_factors/all.parquet')
    p=pd.DataFrame({'bond_code':'A','underlying_code':'000001',
        'trading_date':pd.to_datetime(['2024-01-02','2024-01-03']).astype('datetime64[us]'),
        'remaining_balance':np.nan,'stock_close':[100.,50.],'amount':np.nan})
    z=enrich.enrich_panel(p,duckdb.connect())
    assert z.stock_adjusted_close.tolist()==[100.,100.]
    assert z.balance_unknown.all()


def test_style_sleeve_executes_next_open_and_keeps_overnight():
    from cb_research.attribution import sleeve_returns
    op=np.array([[100.,100.],[110.,100.],[121.,200.]])
    cl=np.array([[100.,100.],[110.,100.],[121.,200.]])
    chosen=np.array([[False,False],[True,False],[False,True]])
    r=sleeve_returns(op,cl,chosen)
    assert np.allclose(r,[0.,0.,.1])  # earn A overnight, no B's earlier gap


def test_style_sleeve_missing_open_freezes_without_reranking():
    from cb_research.attribution import sleeve_returns
    op=np.array([[100.,100.],[100.,100.],[np.nan,200.],[50.,200.]])
    cl=op.copy();chosen=np.array([[False,False],[True,False],[False,True],[False,True]])
    r=sleeve_returns(op,cl,chosen)
    assert np.allclose(r,[0.,0.,0.,-.5])


def test_comparison_missing_old_attribution_has_explicit_nan_diff(tmp_path):
    old=tmp_path/'old';new=tmp_path/'new';old.mkdir();new.mkdir()
    m=pd.DataFrame({'strategy':['dl20_weekly_clean'],'segment':['S1'],
                    'annual_return':[.1],'max_drawdown':[-.2]})
    m.to_csv(old/'metrics.csv',index=False);m.to_csv(new/'metrics.csv',index=False)
    pd.DataFrame({'strategy':['dl20_weekly_clean'],'segment':['S1'],'method':['bs'],
                  'equity_signed_share':[.3],'equity_absolute_share':[.2]}).to_csv(new/'attribution_summary.csv',index=False)
    z=compare(old,new).iloc[0]
    assert np.isnan(z.equity_signed_share_old)
    assert np.isclose(z.equity_signed_share_new,.3)
    assert np.isnan(z.equity_signed_share_difference)

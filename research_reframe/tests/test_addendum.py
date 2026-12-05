import numpy as np
import pandas as pd
import polars as pl
from research_reframe.addendum import ols_hac,clusters_fast,build_factors,market_inputs,characteristic_factors,st_flags,reconstruct_stock_pnl
from research_reframe.decision_v2 import Policy,run_ledger
from cb_research.methods_revision import correlation_clusters
from research_reframe.tests.test_decision_v2 import market,signal


def test_hac_recovers_known_coefficients_and_lag0_sandwich():
    rng=np.random.default_rng(17);x=rng.normal(size=(300,2));u=rng.normal(scale=.01,size=300);y=.001+x@np.array([.7,-.3])+u
    f=ols_hac(y,x,0);X=np.column_stack([np.ones(len(x)),x]);b=np.linalg.lstsq(X,y,rcond=None)[0];e=y-X@b;A=np.linalg.inv(X.T@X);expected=A@(X.T@(X*e[:,None]**2))@A*300/297
    np.testing.assert_allclose(f['beta'],b);np.testing.assert_allclose(f['se']**2,np.diag(expected),rtol=1e-9)


def test_vectorized_clustering_matches_readonly_reference():
    rng=np.random.default_rng(19);a=rng.normal(size=(180,1));b=rng.normal(size=(180,1));m=pd.DataFrame(np.concatenate([a,a+.02*rng.normal(size=a.shape),b,-b,b+.03*rng.normal(size=b.shape)],axis=1))
    old,info,_=correlation_clusters(m);new,newinfo,_,_=clusters_fast(m)
    np.testing.assert_equal(old.cluster.to_numpy()[:,None]==old.cluster.to_numpy(),new.cluster.to_numpy()[:,None]==new.cluster.to_numpy());assert newinfo['N_eff']==info['N_eff'];np.testing.assert_allclose(newinfo['silhouette'],info['silhouette'])


def test_st_proxy_is_point_in_time_and_excludes_growth_boards():
    p=market([10.,10.,10.5,10.5]).with_columns(pl.lit('600000.XSHG').alias('symbol'),pl.Series('high',[10.1,10.1,10.5,10.6]),pl.Series('low',[9.9,9.9,10.5,10.4]))
    a=st_flags(p,save=False);assert a['suspected_pit'].to_list()==[False,False,True,True]
    b=st_flags(p.head(2),save=False);assert not b['suspected_pit'].any()
    b=st_flags(p.with_columns(pl.lit('300001.XSHE').alias('symbol')),save=False);assert not b['event5'].any()


def test_stock_pnl_reconstruction_includes_split_costs_and_cash():
    p=market([10.,10.,5.5,5.6],[1.,1.,2.,2.]);d,e,s=run_ledger(p,signal(p),Policy(n=1,buy_blocks=False,sell_blocks=False))
    dates=pd.DatetimeIndex(p['date'].to_list());marks=(p['close']*p['factor']).to_numpy()[:,None]
    stocks,w,c,sd,cr=reconstruct_stock_pnl(e,d,dates,['A'],marks)
    assert abs(stocks.net_pnl.sum()-(d.nav.iloc[-1]-1e6))<1e-6
    np.testing.assert_allclose(c.net_return,d.return_,atol=1e-12);assert c.identity_error.abs().max()<1e-6


def test_characteristic_factors_use_prior_close_groups_not_same_day():
    dates=pd.date_range('2024-01-01',periods=4);marks=np.ones((4,10))*10;marks[1:]*=np.array([1.,1.01,1.02])[:,None];marks[1,0]=11;marks[1,9]=9
    arrays={'size_proxy':np.tile(np.arange(1,11),(4,1)).astype(float),'ret5':np.tile(np.arange(1,11),(4,1)).astype(float)};eligible=np.ones((4,10),bool)
    f=characteristic_factors(dates,marks,arrays,eligible);changed={k:v.copy() for k,v in arrays.items()};changed['size_proxy'][1]=np.arange(10,0,-1);g=characteristic_factors(dates,marks,changed,eligible)
    assert f.micro.iloc[0]==g.micro.iloc[0] and np.isclose(f.micro.iloc[0],.05)
    assert np.isclose(f.reversal.iloc[0],.1)
    marks2=marks.copy();marks2[3]*=100
    z=characteristic_factors(dates,marks2,arrays,eligible);pd.testing.assert_frame_equal(f.iloc[:2],z.iloc[:2])

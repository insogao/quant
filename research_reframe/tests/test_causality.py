import datetime as dt
import numpy as np
import polars as pl
from research_reframe.dataset import aggregate_minutes,add_features,add_labels,CLASSIC,FILTERS

def fixture(n=130):
    rows=[]
    date=dt.date(2020,1,2)
    for i in range(n):
        for j,s in enumerate(['000001.XSHE','600000.XSHG','688001.XSHG']):
            p=10*np.exp(.001*i+.002*np.sin(i+j))
            rows.append(dict(symbol=s,date=date+dt.timedelta(days=i),open=p,high=p*1.02,low=p*.98,close=p*1.001,volume=1e6+i,amount=1e7+i*1e3,bars=241,open30=.001,close30=.002,morning=.003,afternoon=.004,min_skew=.1,rv=.02,down_share=.5,pv_corr=.1,open_volume_share=.2,close_volume_share=.2,mdd=-.03,mup=.02))
    return pl.DataFrame(rows)

def test_features_have_no_future_dependency():
    d=fixture();cut=dt.date(2020,4,10)
    a=add_features(d);b=add_features(d.filter(pl.col('date')<=cut))
    aa=a.filter(pl.col('date')<=cut).select(CLASSIC+FILTERS).to_numpy();bb=b.select(CLASSIC+FILTERS).to_numpy()
    np.testing.assert_allclose(aa,bb,equal_nan=True)

def test_changed_future_cannot_change_features():
    d=fixture();cut=dt.date(2020,4,10)
    z=d.with_columns(pl.when(pl.col('date')>cut).then(pl.col('close')*2).otherwise(pl.col('close')).alias('close'))
    a=add_features(d).filter(pl.col('date')<=cut);b=add_features(z).filter(pl.col('date')<=cut)
    np.testing.assert_allclose(a.select(CLASSIC+FILTERS).to_numpy(),b.select(CLASSIC+FILTERS).to_numpy(),equal_nan=True)

def test_labels_execution_endpoints_and_missing_terminal():
    a=add_labels(add_features(fixture(15)))
    s=a.filter(pl.col('symbol')=='000001.XSHE')
    assert np.isclose(s['exec1'][0],s['close'][1]/s['open'][1]-1)
    assert np.isclose(s['exec5'][0],s['close'][5]/s['open'][1]-1,atol=1e-7)
    assert s['exec5'][-5:].null_count()==5

def test_suspected_action_invalidates_crossing_label_not_intraday():
    d=fixture(20).with_columns(pl.when((pl.col('symbol')=='000001.XSHE')&(pl.col('date')>=dt.date(2020,1,12))).then(pl.col('open')*.5).otherwise(pl.col('open')).alias('open'),pl.when((pl.col('symbol')=='000001.XSHE')&(pl.col('date')>=dt.date(2020,1,12))).then(pl.col('close')*.5).otherwise(pl.col('close')).alias('close'))
    a=add_labels(add_features(d)).filter(pl.col('symbol')=='000001.XSHE')
    assert a['suspect_action'][10]
    assert a['overnight'][10] is None
    assert a['exec5'][6] is None
    assert a['exec1'][9] is None
    assert a['intraday'][10] is not None

def test_missing_stock_session_not_bridged():
    d=fixture(20).filter(~((pl.col('symbol')=='000001.XSHE')&(pl.col('date')==dt.date(2020,1,12))))
    a=add_labels(add_features(d)).filter(pl.col('symbol')=='000001.XSHE')
    assert a['exec1'][9] is None

def test_auction_timezone_and_segment_paths():
    rows=[]
    for minute,p in [(570,10),(600,11),(690,10.5),(781,10.6),(870,10.4),(900,10.8)]:
        t=dt.datetime(2020,1,2,minute//60,minute%60,tzinfo=dt.timezone(dt.timedelta(hours=8)))
        rows.append(dict(symbol='A',ts=int(t.timestamp()*1000),open=p,high=p,low=p,close=p,volume=100.,amount=p*100))
    a=aggregate_minutes(pl.DataFrame(rows)).row(0,named=True)
    assert a['date']==dt.date(2020,1,2)
    assert np.isclose(a['open30'],.1)
    assert np.isclose(a['mdd'],10.4/11-1)

def test_year_split_has_two_sided_embargo():
    from research_reframe.benchmark import split_masks
    dates=[dt.date(y,1,1)+dt.timedelta(days=i) for y in [2020,2021,2022,2023] for i in range(100)]
    d=pl.DataFrame({'date':dates,'day_id':range(len(dates)),'label_end':np.arange(len(dates))+5})
    tr,va,te=split_masks(d,2023)
    day=d['day_id'].to_numpy();end=d['label_end'].to_numpy()
    assert end[tr].max()<day[va].min()-5
    assert end[va].max()<day[te].min()-5
    assert (d.filter(pl.Series(tr))['date'].dt.year()<=2021).all()

def test_training_scaling_does_not_depend_on_test():
    from sklearn.preprocessing import StandardScaler
    a=np.arange(60).reshape(20,3);train=np.arange(10)
    scaler=StandardScaler().fit(a[train]);mean=scaler.mean_.copy()
    a[10:]=100000
    np.testing.assert_equal(StandardScaler().fit(a[train]).mean_,mean)

def test_executable_labels_match_open_to_open():
    a=add_labels(add_features(fixture(20))).filter(pl.col('symbol')=='000001.XSHE')
    assert np.isclose(a['hold_exec1'][0],a['open'][2]/a['open'][1]-1,atol=1e-7)
    assert np.isclose(a['hold_exec5'][0],a['open'][6]/a['open'][1]-1,atol=1e-7)
    assert a['hold_exec5'][-6:].null_count()==6

def test_future_factor_does_not_change_past_features(tmp_path):
    d=fixture();cut=dt.date(2020,4,10)
    f=pl.DataFrame({'symbol':['000001.XSHE']*2,'d':[dt.date(1900,1,1),dt.date(2020,4,15)],'hfq_factor':[1.,100.]})
    p=tmp_path/'f.parquet';f.write_parquet(p)
    a=add_features(d,p).filter(pl.col('date')<=cut);b=add_features(d.filter(pl.col('date')<=cut),p)
    np.testing.assert_allclose(a.select(CLASSIC+FILTERS).to_numpy(),b.select(CLASSIC+FILTERS).to_numpy(),equal_nan=True)

def test_known_factor_adjusts_action_return_and_labels(tmp_path):
    d=fixture(20);when=(pl.col('symbol')=='000001.XSHE')&(pl.col('date')>=dt.date(2020,1,12))
    changed=d.with_columns([pl.when(when).then(pl.col(col)*.5).otherwise(pl.col(col)).alias(col) for col in ['open','high','low','close']])
    f=pl.DataFrame({'symbol':['000001.XSHE']*2,'d':[dt.date(1900,1,1),dt.date(2020,1,12)],'hfq_factor':[1.,2.]});path=tmp_path/'factor.parquet';f.write_parquet(path)
    a=add_labels(add_features(changed,path)).filter(pl.col('symbol')=='000001.XSHE')
    b=add_labels(add_features(d)).filter(pl.col('symbol')=='000001.XSHE')
    assert a['actual_action'][10] and not a['suspect_action'][10]
    np.testing.assert_allclose(a['ret1'].to_numpy(),b['ret1'].to_numpy(),atol=1e-7,equal_nan=True)
    np.testing.assert_allclose(a['hold_exec5'].to_numpy(),b['hold_exec5'].to_numpy(),atol=1e-7,equal_nan=True)

def test_yearly_filter_recompute_matches_full_history_exactly():
    from research_reframe.dataset import add_filters
    from polars.testing import assert_frame_equal
    rng=np.random.default_rng(20261128)
    symbols=rng.choice(['000001.XSHE','600000.XSHG','688001.XSHG'],2,replace=False).tolist()
    base=add_features(fixture(1000),include_filters=False).filter(pl.col('symbol').is_in(symbols)).select('symbol','date','ret1','log_amount','rv')
    full=add_filters(base)
    for year in [2021,2022]:
        # Expanding history initializes recursive EMA once, at each symbol's first observation.
        annual=add_filters(base.filter(pl.col('date').dt.year()<=year))
        boundary=dt.date(year,1,1)
        near=pl.col('date').is_between(boundary-dt.timedelta(days=10),boundary+dt.timedelta(days=10))
        left=full.filter(near).select(['symbol','date']+FILTERS)
        right=annual.filter(near).select(['symbol','date']+FILTERS)
        assert_frame_equal(left,right,check_exact=True)

def test_probability_keeps_conditional_mean_not_binary_median():
    from research_reframe.benchmark import calibrate_predictions
    y=np.r_[np.zeros(30),np.ones(70)];raw=np.full(100,.7)
    p,_,_=calibrate_predictions(raw,y-raw,'reversal')
    np.testing.assert_allclose(p,.7)
    assert np.mean((p-y)**2)<np.mean((np.ones(100)-y)**2)

def test_real_panel_year_boundaries_match_full_history_exactly():
    import pytest
    from research_reframe.dataset import OUT,add_filters
    from polars.testing import assert_frame_equal
    path=OUT/'data/panel.parquet'
    if not path.exists():pytest.skip('Run after building the real panel')
    scan=pl.scan_parquet(path)
    lifetimes=scan.group_by('symbol').agg(pl.col('date').min().alias('first'),pl.col('date').max().alias('last')).filter((pl.col('first')<=pl.date(2020,1,31))&(pl.col('last')>=pl.date(2026,9,1))).collect()
    candidates=lifetimes['symbol'].sort().to_list()
    symbols=np.random.default_rng(20261128).choice(candidates,4,replace=False).tolist()
    base=scan.filter(pl.col('symbol').is_in(symbols)).select('symbol','date','ret1','log_amount','rv').collect()
    full=add_filters(base)
    checked=0
    for year in range(2021,2027):
        annual=add_filters(base.filter(pl.col('date').dt.year()<=year))
        boundary=dt.date(year,1,1)
        near=pl.col('date').is_between(boundary-dt.timedelta(days=10),boundary+dt.timedelta(days=10))
        a=full.filter(near).select(['symbol','date']+FILTERS)
        b=annual.filter(near).select(['symbol','date']+FILTERS)
        assert len(a)>0
        assert_frame_equal(a,b,check_exact=True);checked+=len(a)
    assert checked>100

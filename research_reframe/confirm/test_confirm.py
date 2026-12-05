import datetime as dt
import json
import numpy as np
import pandas as pd
import polars as pl
import pytest
from .core import stats,holm,net,stock_days,INTRADAY
from .run import claim,report
from .sealed_interface import read_guarded_bundle

def test_lock_consumed_even_after_failure(tmp_path):
    p=tmp_path/'once.lock'; claim(p,{'status':'consumed'})
    with pytest.raises(FileExistsError): claim(p,{})
    assert json.loads(p.read_text())['status']=='consumed'

def test_sealed_interface_fails_closed():
    with pytest.raises(PermissionError): read_guarded_bundle({})

def test_holm_missing_rule_keeps_three_slots():
    assert np.allclose(holm([.01,1.,.04]),[.03,1.,.08])
    assert stats([])['p']==1

def test_hac_matches_original_and_ci():
    from research_reframe.benchmark import hac
    x=np.random.default_rng(4).normal(.01,.1,400)
    r=stats(x); assert r['t']==hac(x)
    assert r['ci_low']<r['mean']<r['ci_high']

def test_cost_matches_s1():
    import sys
    from .core import OUT
    sys.path.insert(0,str(OUT/'s1'))
    from s1_common import net_return
    p=np.array([99.,130.,160.]); out=p*1.01; sig=np.array([.02,np.nan,.01]); adv=np.array([1e7,np.nan,2e6])
    assert np.array_equal(net(p,out,sig,adv,sig,adv),net_return(p,out,sig,adv,sig,adv)[1])

def test_historical_board_and_adjustment():
    dates=[dt.date(2019,8,1)+dt.timedelta(days=i) for i in range(6)]
    p=pl.DataFrame({'date':dates,'symbol':['300001.XSHE']*6,'close':[10.,10.,5.,5.,5.,5.],'open':[10.,10.,5.,5.,5.,5.],'high':[10.,10.,5.,5.,5.,5.],'low':[10.,10.,5.,5.,5.,5.],'amount':[1e7]*6,'prev_close':[10.,10.,10.,5.,5.,5.],'factor':[1.,1.,2.,2.,2.,2.],'suspect_action':[False]*6})
    s=stock_days(p,historical=True)
    assert s['rate'].to_list()==[.1]*6
    assert s['sret'][2]==0
    star=stock_days(p.with_columns(pl.lit('688001.XSHG').alias('symbol')),historical=True)
    assert star['rate'].to_list()==[.2]*6

def test_synthetic_daily_builder(tmp_path):
    from .historical import build_panel
    source=tmp_path/'synthetic_daily'; source.mkdir()
    for year in range(2011,2020):
        dates=pd.bdate_range(f'{year}-01-01',periods=210)
        rows=[]
        for j in range(3):
            for i,date in enumerate(dates):
                p=10+j+i*.001
                rows.append(dict(ts=int(date.tz_localize('UTC').timestamp()*1000),symbol=f'60000{j}.XSHG',open=p,high=p+.1,low=p-.1,close=p+.01,amount=1e7,volume=1e6,source='synthetic'))
        pl.DataFrame(rows).write_parquet(source/f'{year}.parquet')
    factors=tmp_path/'factors.parquet'
    pl.DataFrame({'symbol':[f'60000{j}.XSHG' for j in range(3)],'d':[dt.date(1900,1,1)]*3,'hfq_factor':[1.]*3}).write_parquet(factors)
    panel,audit=build_panel(source,tmp_path/'built',factors)
    d=pl.read_parquet(panel/'*.parquet')
    assert audit['duplicates']==0 and len(d)==5670
    assert all(d[c].null_count()==len(d) for c in INTRADAY)
    assert d['hold_resid5'].is_not_null().sum()>5000
    residual=d.group_by('date').agg(pl.col('hold_resid5').mean()).drop_nulls()
    assert residual['hold_resid5'].abs().max()<1e-8
    assert d['intraday_missing'].all()

def test_report_starts_with_returns():
    text=report([],[],'historical')
    assert text.index('收益组')<text.index('主检验')

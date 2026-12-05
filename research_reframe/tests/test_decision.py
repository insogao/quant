import datetime as dt
import numpy as np
import pandas as pd
import polars as pl
from research_reframe.decision import trade_cost,simulate

def test_cost_stamp_sell_only_and_date_change():
    assert trade_cost(1e5,.02,1e8,True,'2023-08-27')-trade_cost(1e5,.02,1e8,False,'2023-08-27')==100
    assert np.isclose(trade_cost(1e5,.02,1e8,True,'2023-08-28')-trade_cost(1e5,.02,1e8,False,'2023-08-28'),50)

def test_tplus1_no_same_day_exit_and_blocked_sell_carries():
    dates=[dt.date(2023,1,1)+dt.timedelta(days=i) for i in range(6)]
    p=pl.DataFrame({'date':dates,'symbol':['A']*6,'open':[10.,10.,9.,10.,10.,10.],'high':[10.1,10.1,9.,10.1,10.1,10.1],'low':[9.9,9.9,9.,9.9,9.9,9.9],'close':[10.,10.,9.,10.,10.,10.],'prev_close':[10.]*6,'factor':[1.]*6,'vol20':[.02]*6,'size_proxy':[1e8]*6,'amount':[1e8]*6,'suspect_action':[False]*6})
    pred=pl.DataFrame({'date':[dates[0]],'symbol':['A'],'prediction':[1.]})
    d,z=simulate(p,pred,1,1)
    assert d.positions.to_list()==[0,1,1,0,0,0]
    assert z['blocked_sell']==1 and z['trades']==2
    assert d.nav.iloc[2]<d.nav.iloc[1]*.95  # Frozen holdings still mark the loss daily.

def test_one_price_up_buy_is_cash_not_delayed_stale_order():
    dates=[dt.date(2023,1,1)+dt.timedelta(days=i) for i in range(4)]
    p=pl.DataFrame({'date':dates,'symbol':['A']*4,'open':[10.,11.,10.,10.],'high':[10.1,11.,10.1,10.1],'low':[9.9,11.,9.9,9.9],'close':[10.,11.,10.,10.],'prev_close':[10.,10.,11.,10.],'factor':[1.]*4,'vol20':[.02]*4,'size_proxy':[1e8]*4,'amount':[1e8]*4,'suspect_action':[False]*4})
    pred=pl.DataFrame({'date':[dates[0]],'symbol':['A'],'prediction':[1.]})
    d,z=simulate(p,pred,1,1)
    assert z['blocked_buy']==1 and z['trades']==0
    assert (d.positions==0).all() and (d.net_return==0).all()

def test_unaffordable_sell_fee_cannot_borrow_cash():
    from research_reframe.decision import performance
    dates=[dt.date(2023,1,1)+dt.timedelta(days=i) for i in range(5)]
    p=pl.DataFrame({'date':dates,'symbol':['A']*5,'open':[10.,10.,.000001,.000001,.000001],'high':[10.1,10.1,.000002,.000002,.000002],'low':[9.9,9.9,.0000005,.0000005,.0000005],'close':[10.,10.,.000001,.000001,.000001],'prev_close':[10.,10.,10.,.000001,.000001],'factor':[1.]*5,'vol20':[.02]*5,'size_proxy':[1e8]*5,'amount':[1e8]*5,'suspect_action':[False]*5})
    pred=pl.DataFrame({'date':[dates[0]],'symbol':['A'],'prediction':[1.]})
    d,z=simulate(p,pred,1,1,capital=10.)
    assert not z['capital_exhausted'] and z['unaffordable_fee_orders']==3
    assert z['trades']==1
    assert (d.cash>=0).all() and (d.nav>=0).all() and (d.net_return>=-1).all()

def test_zero_equity_performance_is_finite_total_loss():
    from research_reframe.decision import performance
    p=performance([-1.,0.,0.])
    assert p['annual_return']==-1 and p['max_drawdown']==-1 and p['cumulative']==-1

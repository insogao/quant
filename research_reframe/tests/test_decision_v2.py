import datetime as dt
import numpy as np
import polars as pl
from research_reframe.decision_v2 import Policy,run_ledger,fees,buy_value

def market(opens,factors=None):
    n=len(opens);factors=factors or [1.]*n
    return pl.DataFrame({'date':[dt.date(2023,1,1)+dt.timedelta(days=i) for i in range(n)],'symbol':['A']*n,'open':opens,'high':[p*1.01 for p in opens],'low':[p*.99 for p in opens],'close':opens,'factor':factors,'vol20':[.02]*n,'size_proxy':[1e8]*n,'amount':[1e8]*n,'prev_close':[opens[0],*opens[:-1]],'suspect_action':[False]*n})

def signal(p):return p.head(1).select('date','symbol').with_columns(pl.lit(1.).alias('prediction'))

def test_known_split_nav_matches_open_label():
    p=market([10.,10.,5.,5.],[1.,1.,2.,2.]);d,t,s=run_ledger(p,signal(p),Policy(n=1,h=1,costfree=True,buy_blocks=False,sell_blocks=False))
    sell=t[t.event.eq('sell')].iloc[0]
    expected=5*2/(10*1)-1
    assert abs(sell.gross_return-expected)<1e-12
    np.testing.assert_allclose(d.nav,1e6,atol=1e-6)
    assert s['final_asset_pnl_identity_error']<1e-6

def test_cash_dividend_total_return_factor_matches_label():
    p=market([10.,10.,9.8,9.8],[1.,1.,10/9.8,10/9.8]);d,t,_=run_ledger(p,signal(p),Policy(n=1,costfree=True,buy_blocks=False,sell_blocks=False))
    assert abs(t[t.event.eq('sell')].gross_return.iloc[0])<1e-12
    np.testing.assert_allclose(d.nav,1e6,atol=1e-6)

def test_open_nav_return_and_labels_align_not_close_mark_each_day():
    p=market([10.,10.,11.,11.]).with_columns(pl.Series('close',[10.,10.5,11.,11.]))
    d,t,_=run_ledger(p,signal(p),Policy(n=1,costfree=True,buy_blocks=False,sell_blocks=False))
    assert abs(d.open_nav_before.iloc[2]/d.open_nav_before.iloc[1]-1-.1)<1e-12
    assert abs(t[t.event.eq('sell')].gross_return.iloc[0]-.1)<1e-12
    assert abs(d.return_.iloc[1]-.05)<1e-12
    assert abs(d.nav.iloc[-1]/1e6-1-.1)<1e-12

def test_fee_budget_and_components_exact():
    for budget in [4.,5.,10.,2000.,20000.,50000.]:
        x=buy_value(budget,.03,1e7)
        if budget<=5:assert x==0;continue
        f=fees(x,.03,1e7,False,'2023-01-01')
        assert abs(x+sum(f.values())-budget)<1e-7
        assert abs(f['commission']+f['minimum_premium']-max(5,.0002*x))<1e-10

def test_end_to_end_cash_and_pnl_identities_with_costs():
    p=market([10.,10.,11.,10.]);d,t,s=run_ledger(p,signal(p),Policy(n=1))
    assert (d.cash>=0).all() and d.identity_error.abs().max()<1e-6
    assert abs(s['final_asset_pnl_identity_error'])<1e-6

def test_split_day_one_price_direction_uses_adjusted_reference():
    p=market([10.,5.5,5.5,5.5],[1.,2.,2.,2.]).with_columns(pl.Series('high',[10.1,5.5,5.6,5.6]),pl.Series('low',[9.9,5.5,5.4,5.4]))
    d,t,stats=run_ledger(p,signal(p),Policy(n=1,costfree=True))
    assert stats['blocked_buy']==1 and stats['trades']==0
    # The v1 raw-previous-close test misclassifies the adjusted +10% one-price day as down.
    _,old,old_stats=run_ledger(p,signal(p),Policy(n=1,costfree=True,adjust_limit_reference=False))
    assert old_stats['blocked_buy']==0 and len(old[old.event.eq('buy')])==1

def test_one_price_small_rise_is_not_automatically_a_limit_up():
    p=market([10.,10.1,10.2,10.2]).with_columns(pl.Series('high',[10.1,10.1,10.3,10.3]),pl.Series('low',[9.9,10.1,10.1,10.1]))
    _,t,s=run_ledger(p,signal(p),Policy(n=1,costfree=True))
    assert s['blocked_buy']==0 and len(t[t.event.eq('buy')])==1

def test_all_equal_tickets_fill_without_float32_cash_drift():
    rows=[];pred=[]
    for i in range(40):
        for j in range(50):
            date=dt.date(2023,1,1)+dt.timedelta(days=i);op=10*1.001**i*(1+j*.0003)
            rows.append(dict(date=date,symbol=f'A{j:02d}',open=op,high=op*1.01,low=op*.99,close=op,factor=1.01329+j*.001,prev_close=op/1.001,vol20=.02,size_proxy=1e8,amount=1e8,suspect_action=False));pred.append(dict(date=date,symbol=f'A{j:02d}',prediction=float(50-j)))
    p=pl.DataFrame(rows).sort(['symbol','date']);q=pl.DataFrame(pred)
    d,_,_=run_ledger(p,q,Policy(n=50,costfree=True,buy_blocks=False,sell_blocks=False))
    assert (d.positions.iloc[1:]==50).all()
    assert abs(d.nav.iloc[-1]-1e6*1.001**38)<1e-6

def test_single_h5_buffer_retains_top_2n_and_holds_only_n():
    rows=[];pred=[]
    for i in range(9):
        ranking=['A','B','C','D'] if i<4 else ['C','D','A','B']
        for symbol in ['A','B','C','D']:
            date=dt.date(2023,1,1)+dt.timedelta(days=i)
            rows.append(dict(date=date,symbol=symbol,open=10.,high=10.1,low=9.9,close=10.,factor=1.,prev_close=10.,vol20=.02,size_proxy=1e8,amount=1e8,suspect_action=False));pred.append(dict(date=date,symbol=symbol,prediction=float(4-ranking.index(symbol))))
    p=pl.DataFrame(rows).sort(['symbol','date']);q=pl.DataFrame(pred)
    d,t,_=run_ledger(p,q,Policy(n=2,h=5,structure='single',buffer=True,costfree=True))
    _,fixed,_=run_ledger(p,q,Policy(n=2,h=5,structure='single',buffer=False,costfree=True))
    assert d.positions.max()==2
    assert len(t[t.event.isin(['buy','sell'])])==2
    assert len(fixed[fixed.event.isin(['buy','sell'])])==6

def test_sale_order_cannot_create_false_fee_rejections():
    rows=[];pred=[]
    for i in range(4):
        for symbol in ['A','B']:
            op=.000001 if symbol=='A' and i>=2 else 10.
            rows.append(dict(date=dt.date(2023,1,1)+dt.timedelta(days=i),symbol=symbol,open=op,high=op*1.01,low=op*.99,close=op,factor=1.,prev_close=10.,vol20=.02,size_proxy=1e8,amount=1e8,suspect_action=False))
            if i==0:pred.append(dict(date=dt.date(2023,1,1),symbol=symbol,prediction=2. if symbol=='A' else 1.))
    p=pl.DataFrame(rows).sort(['symbol','date']);q=pl.DataFrame(pred)
    d,t,s=run_ledger(p,q,Policy(n=2,capital=100.,buy_blocks=False,sell_blocks=False))
    assert s['unaffordable_fee_orders']==0
    assert len(t[(t.event=='sell')&(t.exit_idx==2)])==2
    assert d.positions.iloc[2]==0 and d.cash.min()>=0
    _,old,old_s=run_ledger(p,q,Policy(n=2,capital=100.,buy_blocks=False,sell_blocks=False,sort_sell_cashflows=False))
    assert old_s['unaffordable_fee_orders']>=1

def test_opening_upper_and_one_price_are_distinct_execution_scenarios():
    p=market([10.,11.,11.,11.]).with_columns(pl.Series('high',[10.1,11.2,11.1,11.1]),pl.Series('low',[9.9,10.8,10.9,10.9]))
    _,narrow,n=run_ledger(p,signal(p),Policy(n=1,costfree=True,block_opening_limit=False))
    _,wide,w=run_ledger(p,signal(p),Policy(n=1,costfree=True,block_opening_limit=True))
    assert len(narrow[narrow.event=='buy'])==1 and n['blocked_buy']==0
    assert w['blocked_buy']==1 and len(wide[wide.event=='blocked_buy'])==1 and w['trades']==0


def test_single_h5_blocked_exit_retries_next_session_without_review():
    rows=[];pred=[]
    for i in range(10):
        for symbol in ['A','B','C']:
            op=9. if symbol=='A' and i>=6 else 10.
            rows.append(dict(date=dt.date(2023,1,1)+dt.timedelta(days=i),symbol=symbol,open=op,high=op if symbol=='A' and i==6 else op*1.01,low=op if symbol=='A' and i==6 else op*.99,close=op,factor=1.,prev_close=10. if i<=6 else op,vol20=.02,size_proxy=1e8,amount=1e8,suspect_action=False))
            pred.append(dict(date=dt.date(2023,1,1)+dt.timedelta(days=i),symbol=symbol,prediction=(3. if symbol=='A' else 1.) if i<5 else (0. if symbol=='A' else 2.)))
    p=pl.DataFrame(rows).sort(['symbol','date']);q=pl.DataFrame(pred)
    d,t,s=run_ledger(p,q,Policy(n=1,h=5,structure='single',buffer=True,costfree=True))
    sell=t[(t.event=='sell')&(t.symbol=='A')]
    assert len(sell)==1 and sell.exit_idx.iloc[0]==7
    assert s['blocked_sell']==1

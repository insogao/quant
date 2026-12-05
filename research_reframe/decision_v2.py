"""Auditable total-return-unit ledger with open/close NAV and explicit fee components.

v1 remains untouched. Cash arithmetic is float64; features remain float32.
"""
from dataclasses import dataclass
from pathlib import Path
import json,math
import numpy as np
import pandas as pd
import polars as pl
from .dataset import OUT,disk_check
from .decision import performance

COMPONENTS=['commission','minimum_premium','stamp','spread','impact']

@dataclass(frozen=True)
class Policy:
    n:int=50
    h:int=1
    structure:str='sleeves'   # sleeves=N per cohort; single=N total, every H sessions
    buffer:bool=False
    costfree:bool=False
    buy_blocks:bool=True
    sell_blocks:bool=True
    stale_days:int|None=None
    lots:bool=False
    capital:float=1e6
    adjust_limit_reference:bool=True
    limit_mode:str="price_band"
    sort_sell_cashflows:bool=True
    last_known_cost_fallback:bool=True
    block_opening_limit:bool=False


def prepare_market(panel):
    panel=panel.with_columns((pl.col('prev_close').cast(pl.Float64)*pl.col('factor').shift(1).over('symbol').cast(pl.Float64)/pl.col('factor').cast(pl.Float64)).alias('reference_close'))
    cols=['open','high','low','close','factor','vol20','size_proxy','amount','prev_close','reference_close','suspect_action']
    dates=panel['date'].unique().sort().to_list();symbols=panel['symbol'].unique().sort().to_list()
    dates=pd.DatetimeIndex(dates);sid={s:i for i,s in enumerate(symbols)};did={d.date():i for i,d in enumerate(dates)}
    di=np.array([did[d] for d in panel['date'].to_list()]);si=np.array([sid[s] for s in panel['symbol'].to_list()]);arrays={}
    for col in cols:
        dtype=np.float64 if col in ['open','high','low','close','factor','prev_close','reference_close'] else np.float32
        z=np.full((len(dates),len(symbols)),np.nan,dtype=dtype);z[di,si]=panel[col].to_numpy();arrays[col]=z
    return dates,sid,arrays


def at_limit(symbol,date,op,reference,up=True,mode='price_band'):
    if not np.isfinite(reference) or reference<=0:return False
    if mode=='direction_only':return op>reference if up else op<reference
    if 'XBSE' in symbol:rates=[.30]
    elif symbol.startswith(('688','689')) or (symbol.startswith(('300','301')) and pd.Timestamp(date)>=pd.Timestamp('2020-08-24')):rates=[.20]
    else:rates=[.05,.10]  # Historical ST unknown: conservative union, never fabricate ST membership.
    sign=1 if up else -1
    return any(abs(op-math.floor(reference*(1+sign*r)*100+.500000001)/100)<.0051 for r in rates)


def fees(value,sigma,amount,sell,date):
    value=float(abs(value))
    if value<=0:return dict.fromkeys(COMPONENTS,0.)
    commission=value*.0002
    rate=.0005 if pd.Timestamp(date)>=pd.Timestamp('2023-08-28') else .001
    return dict(commission=commission,minimum_premium=max(0.,5.-commission),stamp=value*rate if sell else 0.,spread=value*.0005,impact=value*min(.1,max(0.,float(sigma))*math.sqrt(value/max(float(amount),1.))))


def buy_value(budget,sigma,amount,costfree=False):
    budget=float(budget)
    if costfree:return max(0.,budget)
    if budget<=5:return 0.
    x=budget-5
    for _ in range(10):
        imp=min(.1,max(0.,float(sigma))*math.sqrt(max(x,0.)/max(float(amount),1.)))
        c=.0002 if x*.0002>=5 else 0.
        fixed=0. if c else 5.
        derivative=1+c+.0005+imp*(1.5 if imp<.1 else 1.)
        residual=x*(1+c+.0005+imp)+fixed-budget
        x=max(0.,x-residual/derivative)
    return max(0.,min(x,budget))


def run_ledger(panel,pred,policy=Policy(),prepared=None,record=True):
    dates,sid,a=prepared or prepare_market(panel);symbols=np.array(list(sid))
    signals={}
    for z in pred.filter(pl.col('prediction').is_finite()).partition_by('date'):
        order=z.sort(['prediction','symbol'],descending=[True,False])['symbol'].to_list()
        signals[pd.Timestamp(z['date'][0])]=[sid[s] for s in order]
    if not signals:return pd.DataFrame(),pd.DataFrame(),{}
    first=int(dates.get_indexer([min(signals)])[0]);ncohort=policy.h if policy.structure=='sleeves' else 1
    sleeves=[{'cash':float(policy.capital/ncohort),'pos':{}} for _ in range(ncohort)]
    last=np.zeros(len(sid),dtype=np.float64);last_sigma=np.full(len(sid),.02);last_amount=np.full(len(sid),1e7);seen=np.full(len(sid),-100000,dtype=int)
    rows=[];events=[];next_id=0;prev_nav=float(policy.capital)
    stats=dict(blocked_buy=0,blocked_sell=0,unaffordable_fee_orders=0,small_lot_buy_orders=0,buffer_retentions=0,stale_positions=0,stale_loss=0.,trades=0,capital_exhausted=False)
    stale_symbols=set();max_identity=0.
    for i in range(first,len(dates)):
        date=dates[i];prior=dates[i-1] if i>first else None
        ranking=signals.get(prior,[]);ranks={s:j+1 for j,s in enumerate(ranking)}
        daycost=dict.fromkeys(COMPONENTS,0.);turnover=0.;writeoff=0.;buys=sells=0;realized=[];open_values={}
        def px(symbol,col):
            raw=float(a[col][i,symbol]);factor=float(a['factor'][i,symbol])
            return raw*factor if np.isfinite(raw) and np.isfinite(factor) else float(last[symbol])
        open_before=sum(s['cash']+sum(p['qty']*px(k,'open') for k,p in s['pos'].items()) for s in sleeves)
        for k,sleeve in enumerate(sleeves):
            cash_before=float(sleeve['cash'])
            review=(policy.structure=='sleeves' and (i-first)%policy.h==k) or (policy.structure=='single' and i>first and (i-first-1)%policy.h==0 and bool(ranking))
            def cash_release(item):
                symbol,pos=item;op=float(a['open'][i,symbol])
                if not np.isfinite(op):return -float('inf')
                value=float(pos['qty'])*op*float(a['factor'][i,symbol])
                sigma=float(a['vol20'][i-1,symbol]) if i else pos['sigma'];amount=float(a['size_proxy'][i-1,symbol]) if i else pos['amount']
                sigma=sigma if np.isfinite(sigma) else (float(last_sigma[symbol]) if policy.last_known_cost_fallback else pos['sigma']);amount=amount if np.isfinite(amount) else (float(last_amount[symbol]) if policy.last_known_cost_fallback else pos['amount'])
                fee=0. if policy.costfree else sum(fees(value,sigma,amount,True,date).values())
                return value-fee
            inventory=[item for item in sleeve['pos'].items() if policy.structure=='sleeves' or review or item[1].get('pending_exit',False)]
            if policy.sort_sell_cashflows and not policy.costfree:inventory.sort(key=cash_release,reverse=True)
            for symbol,pos in inventory:
                if i<pos['due']:continue
                if policy.buffer and review and not pos.get('pending_exit',False) and ranks.get(symbol,10**9)<=2*policy.n:
                    pos['due']=i+policy.h;stats['buffer_retentions']+=1;continue
                pos['pending_exit']=True
                op=float(a['open'][i,symbol]);tradable=np.isfinite(op) and float(a['amount'][i,symbol])>0
                if not tradable:
                    if policy.stale_days is not None and i-int(seen[symbol])>=policy.stale_days:
                        loss=pos['qty']*float(last[symbol]);writeoff+=loss;stats['stale_loss']+=loss;stats['stale_positions']+=1;stale_symbols.add(int(symbol))
                        if record:events.append(dict(event='writeoff',date=date,symbol=str(symbols[symbol]),cohort=k,trade_id=pos['id'],entry_date=pos['entry_date'],signal_date=pos['signal_date'],entry_idx=pos['entry_idx'],exit_idx=i,planned_exit=pos['planned_exit'],entry_value=pos['value'],exit_value=0.,gross_return=-1.,gross_pnl=-pos['value'],cash_flow=0.,fee=0.,qty_adjusted=pos['qty'],entry_factor=pos['entry_factor'],exit_factor=np.nan,**dict.fromkeys(COMPONENTS,0.)))
                        del sleeve['pos'][symbol]
                    continue
                oneprice=float(a['high'][i,symbol])==float(a['low'][i,symbol])
                if policy.sell_blocks and ((oneprice and at_limit(str(symbols[symbol]),date,op,float(a['reference_close' if policy.adjust_limit_reference else 'prev_close'][i,symbol]),False,policy.limit_mode)) or a['suspect_action'][i,symbol]==1):stats['blocked_sell']+=1;continue
                value=float(pos['qty'])*op*float(a['factor'][i,symbol])
                sigma=float(a['vol20'][i-1,symbol]) if i else pos['sigma'];amount=float(a['size_proxy'][i-1,symbol]) if i else pos['amount']
                sigma=sigma if np.isfinite(sigma) else (float(last_sigma[symbol]) if policy.last_known_cost_fallback else pos['sigma']);amount=amount if np.isfinite(amount) else (float(last_amount[symbol]) if policy.last_known_cost_fallback else pos['amount'])
                cost=dict.fromkeys(COMPONENTS,0.) if policy.costfree else fees(value,sigma,amount,True,date);fee=sum(cost.values())
                if fee>value+sleeve['cash']:stats['unaffordable_fee_orders']+=1;continue
                sleeve['cash']=float(sleeve['cash']+value-fee);turnover+=value;sells+=1;stats['trades']+=1
                for key in COMPONENTS:daycost[key]+=cost[key]
                if record:events.append(dict(event='sell',date=date,symbol=str(symbols[symbol]),cohort=k,trade_id=pos['id'],entry_date=pos['entry_date'],signal_date=pos['signal_date'],entry_idx=pos['entry_idx'],exit_idx=i,planned_exit=pos['planned_exit'],entry_value=pos['value'],exit_value=value,gross_return=value/pos['value']-1,gross_pnl=value-pos['value'],cash_flow=value-fee,fee=fee,sigma=sigma,adv=amount,participation=value/max(amount,1.),qty_adjusted=pos['qty'],entry_factor=pos['entry_factor'],exit_factor=float(a['factor'][i,symbol]),**cost))
                del sleeve['pos'][symbol]
            if review and ranking:
                effective_n=min(policy.n,len(ranking));candidates=ranking[:effective_n]
                slots=max(0,effective_n-len(sleeve['pos'])) if policy.structure=='single' else effective_n
                budget=max(0.,float(sleeve['cash']));ticket=budget/max(slots,1)
                for symbol in candidates:
                    if symbol in sleeve['pos'] or (policy.structure=='single' and len(sleeve['pos'])>=policy.n):continue
                    op=float(a['open'][i,symbol]);factor=float(a['factor'][i,symbol])
                    if not np.isfinite(op) or not np.isfinite(factor) or float(a['amount'][i,symbol])<=0:continue
                    oneprice=float(a['high'][i,symbol])==float(a['low'][i,symbol])
                    upper=at_limit(str(symbols[symbol]),date,op,float(a['reference_close' if policy.adjust_limit_reference else 'prev_close'][i,symbol]),True,policy.limit_mode)
                    if policy.buy_blocks and (((oneprice or policy.block_opening_limit) and upper) or a['suspect_action'][i,symbol]==1):
                        stats['blocked_buy']+=1
                        if record:events.append(dict(event='blocked_buy',date=date,symbol=str(symbols[symbol]),cohort=k,trade_id=-1,entry_date=date,signal_date=prior,entry_idx=i,exit_idx=-1,planned_exit=i+policy.h,entry_value=0.,exit_value=np.nan,gross_return=np.nan,gross_pnl=np.nan,cash_flow=0.,fee=0.,qty_adjusted=0.,entry_factor=factor,exit_factor=np.nan,blocked_reason='one_price_upper' if oneprice and upper else ('opening_upper' if upper else 'suspect_action'),**dict.fromkeys(COMPONENTS,0.)))
                        continue
                    sigma=float(a['vol20'][i-1,symbol]);amount=float(a['size_proxy'][i-1,symbol])
                    sigma=sigma if np.isfinite(sigma) else .02;amount=amount if np.isfinite(amount) else 1e7
                    value=buy_value(min(ticket,float(sleeve['cash'])),sigma,amount,policy.costfree)
                    if policy.lots:
                        raw_qty=math.floor(value/op/100)*100
                        if str(symbols[symbol]).startswith(('688','689')) and raw_qty<200:raw_qty=0
                        value=float(raw_qty*op)
                        if raw_qty==0:stats['small_lot_buy_orders']+=1;continue
                    if value<=0:continue
                    cost=dict.fromkeys(COMPONENTS,0.) if policy.costfree else fees(value,sigma,amount,False,date);fee=sum(cost.values())
                    if value+fee>sleeve['cash']+1e-7:stats['unaffordable_fee_orders']+=1;continue
                    sleeve['cash']=max(0.,float(sleeve['cash']-value-fee));next_id+=1;turnover+=value;buys+=1;stats['trades']+=1
                    pos=dict(id=next_id,qty=float(value/(op*factor)),due=i+policy.h,planned_exit=i+policy.h,value=value,sigma=sigma,amount=amount,entry_date=date,signal_date=prior,entry_idx=i,entry_factor=factor)
                    sleeve['pos'][symbol]=pos
                    for key in COMPONENTS:daycost[key]+=cost[key]
                    if record:events.append(dict(event='buy',date=date,symbol=str(symbols[symbol]),cohort=k,trade_id=next_id,entry_date=date,signal_date=prior,entry_idx=i,exit_idx=-1,planned_exit=i+policy.h,entry_value=value,exit_value=np.nan,gross_return=np.nan,gross_pnl=np.nan,cash_flow=-value-fee,fee=fee,sigma=sigma,adv=amount,participation=value/max(amount,1.),qty_adjusted=pos['qty'],entry_factor=factor,exit_factor=np.nan,**cost))
        open_after=sum(s['cash']+sum(p['qty']*px(k,'open') for k,p in s['pos'].items()) for s in sleeves)
        fee=sum(daycost.values());identity=open_after-open_before+fee+writeoff;max_identity=max(max_identity,abs(identity))
        assert abs(identity)<max(1e-6,abs(open_before)*1e-10),(date,identity)
        valid_sigma=np.isfinite(a['vol20'][i]);valid_amount=np.isfinite(a['size_proxy'][i]);last_sigma[valid_sigma]=a['vol20'][i,valid_sigma];last_amount[valid_amount]=a['size_proxy'][i,valid_amount]
        rawclose=a['close'][i].astype(np.float64);factors=a['factor'][i].astype(np.float64);mark=rawclose*factors;good=np.isfinite(mark);last[good]=mark[good];seen[good]=i
        cash=sum(float(s['cash']) for s in sleeves);nav=cash+sum(p['qty']*float(last[k]) for s in sleeves for k,p in s['pos'].items())
        assert cash>=-1e-8 and nav>=-1e-8
        overnight=open_before-prev_nav;intraday=nav-open_after
        assert abs(nav-prev_nav-(overnight+intraday-fee-writeoff))<max(1e-6,abs(prev_nav)*1e-10)
        positions=sum(len(s['pos']) for s in sleeves);stale_value=sum(p['qty']*last[k] for s in sleeves for k,p in s['pos'].items() if i-seen[k]>=20)
        rows.append(dict(date=date,nav=nav,return_=nav/prev_nav-1 if prev_nav>0 else 0.,open_nav_before=open_before,open_nav_after=open_after,cash=cash,positions=positions,buys=buys,sells=sells,cost=fee,turnover_notional=turnover,writeoff=writeoff,overnight_pnl=overnight,intraday_pnl=intraday,gross_before_fees_return=(nav+fee)/prev_nav-1 if prev_nav>0 else 0.,identity_error=identity,stale_value=stale_value,**daycost));prev_nav=nav
        if i%50==0:disk_check()
    for k,sleeve in enumerate(sleeves):
        for symbol,pos in sleeve['pos'].items():
            value=pos['qty']*float(last[symbol])
            if record:events.append(dict(event='terminal',date=dates[-1],symbol=str(symbols[symbol]),cohort=k,trade_id=pos['id'],entry_date=pos['entry_date'],signal_date=pos['signal_date'],entry_idx=pos['entry_idx'],exit_idx=len(dates)-1,planned_exit=pos['planned_exit'],entry_value=pos['value'],exit_value=value,gross_return=value/pos['value']-1,gross_pnl=value-pos['value'],cash_flow=0.,fee=0.,qty_adjusted=pos['qty'],entry_factor=pos['entry_factor'],exit_factor=float(a['factor'][-1,symbol]),**dict.fromkeys(COMPONENTS,0.)))
    terminal_unpriced=sum(p['qty']*last[k] for s in sleeves for k,p in s['pos'].items() if not np.isfinite(a['close'][-1,k]))
    terminal_untradeable=sum(p['qty']*last[k] for s in sleeves for k,p in s['pos'].items() if not np.isfinite(a['amount'][-1,k]) or a['amount'][-1,k]<=0)
    stats.update(terminal_unpriced_value=float(terminal_unpriced),terminal_no_positive_trade_value=float(terminal_untradeable),max_cash_identity_error=max_identity,stale_symbols=len(stale_symbols),terminal_nav=float(prev_nav),terminal_cash=float(cash),terminal_unresolved_value=float(stale_value),final_positions=int(positions))
    trades=pd.DataFrame(events)
    if len(trades):
        trades['notional']=np.where(trades.event.eq('buy'),trades.entry_value,np.where(trades.event.eq('sell'),trades.exit_value,0.))
        buys_df=trades[trades.event.eq('buy')].set_index('trade_id');closed=trades[trades.event.isin(['sell','writeoff'])]
        stats.update(closed_trades=len(closed),mean_holding_sessions=float((closed.exit_idx-closed.entry_idx).mean()),max_holding_sessions=int((closed.exit_idx-closed.entry_idx).max()) if len(closed) else 0,mean_closed_gross_return=float(closed.gross_return.mean()),weighted_closed_gross_return=float(closed.gross_pnl.sum()/closed.entry_value.sum()) if closed.entry_value.sum()>0 else np.nan,average_order_cost=float(trades.loc[trades.event.isin(['buy','sell']),'fee'].mean()),weighted_order_cost_bps=float(trades.fee.sum()/trades.notional.sum()*10000) if trades.notional.sum()>0 else np.nan)
    if record and len(trades):
        asset_pnl=trades.loc[trades.event.isin(['sell','writeoff','terminal']),'gross_pnl'].sum()
        final_identity=prev_nav-(policy.capital+asset_pnl-trades.fee.sum())
        assert abs(final_identity)<max(1e-5,abs(prev_nav)*1e-9),final_identity
        stats['final_asset_pnl_identity_error']=float(final_identity)
    return pd.DataFrame(rows),trades,stats


def segment_summary(d,name):
    result=[]
    for seg,z in [('ALL',d),('S1',d[d.date<pd.Timestamp('2022-01-01')]),('S2',d[(d.date>=pd.Timestamp('2022-01-01'))&(d.date<pd.Timestamp('2024-01-01'))]),('S3',d[d.date>=pd.Timestamp('2024-01-01')])]:
        r=performance(z.return_);orders=int(z.buys.sum()+z.sells.sum()) if len(z) else 0
        state='no_oos' if not len(z) else ('active' if orders else ('no_trades_cash_only' if z.positions.max()==0 else 'no_trades_marked_holdings'))
        result.append(dict(strategy=name,segment=seg,**r,status=state,orders=orders,start_nav=float(z.nav.iloc[0]/(1+z.return_.iloc[0])) if len(z) and z.return_.iloc[0]>-1 else np.nan,end_nav=float(z.nav.iloc[-1]) if len(z) else np.nan,mean_cash_weight=float((z.cash/z.nav.replace(0,np.nan)).mean()) if len(z) else np.nan,total_cost=float(z.cost.sum()) if len(z) else 0.,writeoff=float(z.writeoff.sum()) if len(z) else 0.))
    return result

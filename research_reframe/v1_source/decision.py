"""Daily marked portfolios, T+1 stock settlement, overlapping cash sleeves."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from .dataset import OUT

def trade_cost(notional,sigma,amount,sell,date,commission=.0002,half_spread=.0005):
    fee=max(5.,abs(notional)*commission)
    impact=min(.1,max(0.,float(sigma)) * np.sqrt(abs(notional)/max(float(amount),1.)))
    stamp=(.0005 if pd.Timestamp(date)>=pd.Timestamp('2023-08-28') else .001) if sell else 0.
    return fee+abs(notional)*(half_spread+impact+stamp)

def performance(r):
    r=np.asarray(r,dtype=float);r=r[np.isfinite(r)];n=len(r)
    if not n:return {'days':0,'annual_return':np.nan,'max_drawdown':np.nan,'sharpe':np.nan,'cumulative':np.nan}
    nav=np.cumprod(1+r);peak=np.maximum.accumulate(np.r_[1.,nav])[1:]
    return dict(days=n,annual_return=nav[-1]**(252/n)-1,max_drawdown=np.min(nav/peak-1),sharpe=r.mean()/r.std(ddof=1)*np.sqrt(252) if r.std()>0 else np.nan,cumulative=nav[-1]-1)

def prepare_market(panel):
    cols=['open','high','low','close','factor','vol20','size_proxy','amount','prev_close','suspect_action']
    dates=panel['date'].unique().sort().to_list();symbols=panel['symbol'].unique().sort().to_list()
    dates=pd.DatetimeIndex(dates);sid={s:i for i,s in enumerate(symbols)};did={d.date():i for i,d in enumerate(dates)}
    di=np.array([did[d] for d in panel['date'].to_list()]);si=np.array([sid[s] for s in panel['symbol'].to_list()])
    arrays={}
    for col in cols:
        z=np.full((len(dates),len(symbols)),np.nan,dtype=np.float32);z[di,si]=panel[col].to_numpy();arrays[col]=z
    return dates,sid,arrays

def simulate(panel,pred,n,h,capital=1e6,prepared=None,costfree=False):
    dates,sid,a=prepared or prepare_market(panel)
    signals={}
    for z in pred.filter(pl.col('prediction').is_finite()).partition_by('date'):
        signals[pd.Timestamp(z['date'][0])]=[sid[s] for s in z.sort(['prediction','symbol'],descending=[True,False])['symbol'].to_list()]
    if not signals:return pd.DataFrame(),{}
    first=dates.get_indexer([min(signals)])[0];sleeves=[{'cash':capital/h,'pos':{}} for _ in range(h)]
    last=np.zeros(len(sid));seen=np.full(len(sid),first);rows=[];blocked_buy=blocked_sell=writeoffs=trades=unaffordable_fees=0;prev_nav=capital;bankrupt=False
    for i in range(first,len(dates)):
        date=dates[i];prior=dates[i-1] if i>first else None;daily_cost=0.;daily_turnover=0.
        mark=a['close'][i]*a['factor'][i];good=np.isfinite(mark);last[good]=mark[good];seen[good]=i
        for k,sleeve in enumerate(sleeves):
            for symbol,pos in list(sleeve['pos'].items()):
                if i<pos['due']:continue
                op=a['open'][i,symbol]
                if not np.isfinite(op) or a['amount'][i,symbol]<=0:
                    if i-seen[symbol]>=20:del sleeve['pos'][symbol];writeoffs+=1
                    continue
                if (a['high'][i,symbol]==a['low'][i,symbol] and op<a['prev_close'][i,symbol]) or a['suspect_action'][i,symbol]==1:
                    blocked_sell+=1;continue
                val=pos['qty']*op*a['factor'][i,symbol]
                fee=0. if costfree else trade_cost(val,pos['sigma'],pos['amount'],True,date)
                if fee>val+sleeve['cash']:
                    unaffordable_fees+=1;continue
                daily_cost+=fee;daily_turnover+=val;sleeve['cash']+=val-fee;del sleeve['pos'][symbol];trades+=1
            if prior is not None and (i-first)%h==k and prior in signals:
                candidates=signals[prior][:n]
                budget=max(0.,sleeve['cash']);ticket=budget/max(len(candidates) if n>100 else n,1)
                for symbol in candidates:
                    op=a['open'][i,symbol]
                    if not np.isfinite(op) or symbol in sleeve['pos']:continue
                    if a['high'][i,symbol]==a['low'][i,symbol] and op>a['prev_close'][i,symbol]:blocked_buy+=1;continue
                    if a['amount'][i,symbol]<=0 or a['suspect_action'][i,symbol]==1:continue
                    sigma=a['vol20'][i-1,symbol];sigma=sigma if np.isfinite(sigma) else .02
                    amount=a['size_proxy'][i-1,symbol];amount=amount if np.isfinite(amount) else 1e7
                    val=ticket if costfree else ticket/(1+.0002+.0005+min(.1,sigma*np.sqrt(ticket/max(amount,1))))-5
                    if val<=0:continue
                    fee=0. if costfree else trade_cost(val,sigma,amount,False,date)
                    if val+fee>sleeve['cash']:continue
                    daily_cost+=fee;daily_turnover+=val;sleeve['cash']-=val+fee;sleeve['pos'][symbol]={'qty':val/(op*a['factor'][i,symbol]),'due':i+h,'sigma':sigma,'amount':amount};trades+=1
        nav=sum(s['cash']+sum(p['qty']*last[symbol] for symbol,p in s['pos'].items()) for s in sleeves)
        if nav<=0:
            bankrupt=True;nav=0.
            for sleeve in sleeves:sleeve['cash']=0.;sleeve['pos'].clear()
        rows.append({'date':date,'net_return':nav/prev_nav-1 if prev_nav>0 else 0.,'nav':nav,'positions':sum(len(s['pos']) for s in sleeves),'cost':daily_cost,'cash':sum(s['cash'] for s in sleeves),'turnover':daily_turnover/prev_nav if prev_nav>0 else 0.,'cost_bps':daily_cost/prev_nav*10000 if prev_nav>0 else 0.});prev_nav=nav
    return pd.DataFrame(rows),dict(blocked_buy=blocked_buy,blocked_sell=blocked_sell,stale_writeoffs=writeoffs,trades=trades,capital_exhausted=bankrupt,unaffordable_fee_orders=unaffordable_fees)

def run(panel,pred_dir,report_dir=None,daily_path=None):
    report_dir=Path(report_dir or OUT/"reports");report_dir.mkdir(parents=True,exist_ok=True)
    daily_path=Path(daily_path or OUT/"data/strategy_daily.parquet")
    perf=[];daily=[];diagnostics={};prepared=prepare_market(panel)
    # Tradable equal-weight market benchmark: all stocks ranked equally, same costs and h.
    for h in [1,5]:
        for level in ['L0','L1','L2','L2raw','L3','EW','EW_GROSS']:
            if level in ['EW','EW_GROSS']:
                paths=list(Path(pred_dir).glob(f'*_L0_pooled_hold_resid{h}.parquet'))
                p=pl.concat([pl.read_parquet(f).select('date','symbol','prediction') for f in paths]).with_columns(pl.lit(0.).alias('prediction'))
                ns=[int(panel['symbol'].n_unique())]
            else:
                paths=list(Path(pred_dir).glob(f'*_{level}_pooled_hold_resid{h}.parquet'))
                if not paths:continue
                p=pl.concat([pl.read_parquet(f).select('date','symbol','prediction') for f in paths]);ns=[50,100]
            for n in ns:
                # EW divides capital by the current observed universe size.
                d,diag=simulate(panel,p,n,h,prepared=prepared,costfree=(level=='EW_GROSS'))
                assert d.cash.min()>=-1e-8 and d.nav.min()>=0 and d.net_return.min()>=-1
                name=f'{level}_N{n}_H{h}';diagnostics[name]=diag
                d['strategy']=name;daily.append(d)
                for seg,z in [('ALL',d),('S1',d[d.date<pd.Timestamp('2022-01-01')]),('S2',d[(d.date>=pd.Timestamp('2022-01-01'))&(d.date<pd.Timestamp('2024-01-01'))]),('S3',d[d.date>=pd.Timestamp('2024-01-01')])]:
                    stats=performance(z.net_return)
                    if len(z) and (z.nav==0).all() and (z.net_return==0).all():stats={**performance([]),'days':len(z)}
                    perf.append({'strategy':name,'segment':seg,**stats})
                print('DECISION',name,diag,flush=True)
    result=pd.DataFrame(perf);result.to_csv(report_dir/'returns.csv',index=False);pd.concat(daily).to_parquet(daily_path,index=False,compression='zstd');(report_dir/'execution_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    return result

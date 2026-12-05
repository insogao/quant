"""Exact v1 replay with observational hooks only; preserves v1 numeric operations."""
from pathlib import Path
import json,gc
import numpy as np
import pandas as pd
import polars as pl
from .dataset import OUT
from .decision_v2 import fees
from .reconcile_v2 import read_panel


def main():
    source=(OUT/'v1_source/decision.py').read_text();records=[];registry={};tick=0
    def audit(event,date,i,symbol,cohort,value,fee,sigma,amount,cash,prevnav,qty,prior):
        nonlocal tick
        key=(cohort,symbol);comp=fees(value,sigma,amount,event=='sell',date) if event in ['buy','sell','reject_fee'] else dict.fromkeys(['commission','minimum_premium','stamp','spread','impact'],0.)
        if event=='reject_fee':comp=fees(value,sigma,amount,True,date)
        pnl=ret=np.nan
        if event=='buy':tick+=1;registry[key]=(tick,float(value),date)
        elif event in ['sell','writeoff'] and key in registry:
            tid,entry,_=registry[key];pnl=(float(value) if event=='sell' else 0.)-entry;ret=pnl/entry
        tid,entry,entrydate=registry.get(key,(-1,np.nan,pd.NaT))
        records.append(dict(event=event,date=date,entry_date=entrydate,signal_date=prior,trade_id=tid,symbol_index=symbol,cohort=cohort,value=float(value),sigma=float(sigma),adv=float(amount),participation=float(value)/max(float(amount),1.),fee=float(fee),cash_before=float(cash),previous_nav=float(prevnav),qty=float(qty),entry_value=entry,gross_pnl=pnl,gross_return=ret,rounding_delta=float(fee)-sum(comp.values()),**comp))
        if event in ['sell','writeoff']:registry.pop(key,None)
    source=source.replace("if fee>val+sleeve['cash']:\n                    unaffordable_fees+=1;continue", "if fee>val+sleeve['cash']:\n                    audit('reject_fee',date,i,symbol,k,val,fee,pos['sigma'],pos['amount'],sleeve['cash'],prev_nav,pos['qty'],prior)\n                    unaffordable_fees+=1;continue")
    source=source.replace("daily_cost+=fee;daily_turnover+=val;sleeve['cash']+=val-fee;", "audit('sell',date,i,symbol,k,val,fee,pos['sigma'],pos['amount'],sleeve['cash'],prev_nav,pos['qty'],prior)\n                daily_cost+=fee;daily_turnover+=val;sleeve['cash']+=val-fee;")
    source=source.replace("daily_cost+=fee;daily_turnover+=val;sleeve['cash']-=val+fee;", "audit('buy',date,i,symbol,k,val,fee,sigma,amount,sleeve['cash'],prev_nav,val/(op*a['factor'][i,symbol]),prior)\n                    daily_cost+=fee;daily_turnover+=val;sleeve['cash']-=val+fee;")
    source=source.replace("if i-seen[symbol]>=20:del sleeve['pos'][symbol];writeoffs+=1", "if i-seen[symbol]>=20:\n                        audit('writeoff',date,i,symbol,k,pos['qty']*last[symbol],0.,pos['sigma'],pos['amount'],sleeve['cash'],prev_nav,pos['qty'],prior)\n                        del sleeve['pos'][symbol];writeoffs+=1")
    ns={'__name__':'research_reframe.v1_trace_runtime','__package__':'research_reframe','audit':audit};exec(compile(source,'v1_trace_runtime','exec'),ns)
    p=read_panel();prepared=ns['prepare_market'](p);summary=[];rejects=[]
    for model in ['L0','L1']:
        records.clear();registry.clear();tick=0;pred=pl.concat([pl.read_parquet(f) for f in sorted((OUT/'data/predictions').glob(f'*_{model}_pooled_hold_resid1.parquet'))])
        d,stats=ns['simulate'](p,pred,50,1,prepared=prepared,costfree=False);t=pd.DataFrame(records);t['model']=model;t.to_parquet(OUT/f'data/v2/ledgers/v1_exact_{model}_N50_H1.parquet',index=False,compression='zstd')
        charged=t[t.event.isin(['buy','sell'])];assert abs(charged.fee.sum()-d.cost.sum())<.1
        old=pd.read_csv(OUT/'reports/v1/returns.csv');expected=old[(old.strategy==f'{model}_N50_H1')&(old.segment=='ALL')].annual_return.iloc[0];actual=ns['performance'](d.net_return)['annual_return'];assert abs(actual-expected)<1e-10,(actual,expected)
        for seg,z in [('ALL',t),('S2',t[t.date<pd.Timestamp('2024-01-01')]),('S3',t[t.date>=pd.Timestamp('2024-01-01')])]:
            dd=d if seg=='ALL' else (d[d.date<pd.Timestamp('2024-01-01')] if seg=='S2' else d[d.date>=pd.Timestamp('2024-01-01')]);q=z[z.event.isin(['buy','sell'])];r=z[z.event=='reject_fee'];closed=z[z.event.isin(['sell','writeoff'])]
            summary.append(dict(model=model,segment=seg,**ns['performance'](dd.net_return),charged_fees=q.fee.sum(),fee_rounding=q.rounding_delta.sum(),**{key:q[key].sum() for key in ['commission','minimum_premium','stamp','spread','impact']},orders=len(q),active_order_days=int(q.date.nunique()),final_cash=float(dd.cash.iloc[-1]) if len(dd) and 'cash' in dd else None,mean_positions=float(dd.positions.mean()) if len(dd) else None,mean_order_fee=q.fee.mean(),mean_actual_order_notional=q.value.mean(),weighted_order_cost_bps=q.fee.sum()/q.value.sum()*1e4,mean_daily_cost_bps=dd.cost_bps.mean(),mean_closed_gross_return=closed.gross_return.mean(),writeoff_positions=int((z.event=='writeoff').sum()),writeoff_value=z.loc[z.event=='writeoff','value'].sum(),fee_rejections=len(r),first_rejection=str(r.date.min()) if len(r) else None,median_rejection_nav=r.previous_nav.median() if len(r) else None,median_rejection_notional=r.value.median() if len(r) else None,median_rejection_cash=r.cash_before.median() if len(r) else None))
        print('EXACT_V1',model,'annual',actual,'stats',stats,flush=True);gc.collect()
    pd.DataFrame(summary).to_csv(OUT/'reports/v2/v1_exact_cost_reconciliation.csv',index=False)
if __name__=='__main__':main()

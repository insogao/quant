"""P0: independent labels, execution bridges, per-asset and cash reconciliation."""
import json,gc,time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from .dataset import OUT,disk_check
from .decision_v2 import Policy,prepare_market,run_ledger,segment_summary,COMPONENTS
R=OUT/'reports/v2';D=OUT/'data/v2';R.mkdir(exist_ok=True);(D/'ledgers').mkdir(exist_ok=True)


def read_panel():
    cols=['date','symbol','day_id','open','high','low','close','factor','vol20','size_proxy','amount','prev_close','suspect_action','hold_resid1','hold_resid5']
    return pl.read_parquet(OUT/'data/panel.parquet',columns=cols)


def label_reference(panel,h):
    q=panel.select('date','symbol','day_id','open','factor',f'hold_resid{h}').sort(['symbol','date']).with_columns((pl.col('open').cast(pl.Float64)*pl.col('factor').cast(pl.Float64)).alias('ao'))
    q=q.with_columns(pl.when((pl.col('day_id').shift(-(h+1)).over('symbol')-pl.col('day_id')==h+1)&pl.col(f'hold_resid{h}').is_not_null()).then(pl.col('ao').shift(-(h+1)).over('symbol')/pl.col('ao').shift(-1).over('symbol')-1).alias('raw_label'))
    q=q.with_columns(pl.col('raw_label').mean().over('date').alias('forward_ew'))
    return q.select('date','symbol','day_id',pl.col(f'hold_resid{h}').alias('residual_label'),'raw_label','forward_ew')


def reconcile_trades(trades,ref,h):
    closed=trades[trades.event.eq('sell')].copy()
    if not len(closed):return {},pd.DataFrame()
    t=pl.from_pandas(closed).with_columns(pl.col('signal_date').cast(pl.Date))
    r=ref.rename({'date':'signal_date'});t=t.join(r,on=['signal_date','symbol'],how='left').to_pandas()
    t['on_schedule']=(t.exit_idx-t.entry_idx)==h
    good=t.on_schedule&t.raw_label.notna()
    t['label_plus_ew']=t.residual_label+t.forward_ew
    t['label_error']=t.gross_return-t.label_plus_ew
    t['raw_label_error']=t.gross_return-t.raw_label
    err=t.loc[good,'label_error'];assert err.abs().max()<2e-6 if len(err) else True
    summary=dict(scheduled_matched=int(good.sum()),closed=int(len(t)),delayed=int((~t.on_schedule).sum()),label_unavailable=int(t.raw_label.isna().sum()),max_label_error=float(err.abs().max()) if len(err) else np.nan,mean_label_return=float(t.loc[good,'label_plus_ew'].mean()),mean_actual_scheduled_return=float(t.loc[good,'gross_return'].mean()),mean_delayed_return=float(t.loc[~t.on_schedule,'gross_return'].mean()),mean_delayed_minus_planned=float((t.loc[~t.on_schedule,'gross_return']-t.loc[~t.on_schedule,'raw_label']).mean()))
    return summary,t


def describe_costs(d,t,stats,name):
    orders=t[t.event.isin(['buy','sell'])];closed=t[t.event.isin(['sell','writeoff'])].copy();buys=t[t.event.eq('buy')].set_index('trade_id')
    closed['roundtrip_fee']=closed.trade_id.map(buys.fee)+closed.fee
    comps={key:float(orders[key].sum()) for key in COMPONENTS}
    stats={k:v for k,v in stats.items() if k not in ['mean_closed_gross_return','weighted_closed_gross_return']}
    if 'participation' in orders:stats.update(median_participation=float(orders.participation.median()),p90_participation=float(orders.participation.quantile(.9)),median_sigma=float(orders.sigma.median()))
    return dict(strategy=name,**comps,total_fee=float(orders.fee.sum()),total_notional=float(orders.notional.sum()),average_order_fee=float(orders.fee.mean()),weighted_order_fee_bps=float(orders.fee.sum()/orders.notional.sum()*1e4),median_order_fee_bps=float((orders.fee/orders.notional*1e4).median()),mean_closed_gross_return=float(closed.gross_return.mean()),weighted_closed_gross_return=float(closed.gross_pnl.sum()/closed.entry_value.sum()),mean_roundtrip_fee_bps=float((closed.roundtrip_fee/closed.entry_value*1e4).mean()),weighted_roundtrip_fee_bps=float(closed.roundtrip_fee.sum()/closed.entry_value.sum()*1e4),mean_daily_cost_bps=float((d.cost/d.nav.shift(1,fill_value=1e6)*1e4).mean()),first_ticket=1e6/(50 if '_N50_' in name else 100)/(5 if '_H5_' in name else 1),**stats)


def main():
    panel=read_panel();prepared=prepare_market(panel);refs={h:label_reference(panel,h) for h in [1,5]};returns=[];costs=[];matched=[];daily=[];bridges=[]
    for level in ['L0','L1','L2','L2raw','L3']:
        for h in [1,5]:
            pred=pl.concat([pl.read_parquet(f) for f in sorted((OUT/'data/predictions').glob(f'*_{level}_pooled_hold_resid{h}.parquet'))])
            for n in [50,100]:
                for free in [True,False]:
                    name=f'{level}_N{n}_H{h}_'+('gross' if free else 'net')
                    p=Policy(n=n,h=h,costfree=free,stale_days=20,adjust_limit_reference=False,limit_mode="direction_only",sort_sell_cashflows=False,last_known_cost_fallback=False)
                    d,t,stats=run_ledger(panel,pred,p,prepared);d['strategy']=name
                    rr,detail=reconcile_trades(t,refs[h],h);matched.append(dict(strategy=name,**rr))
                    returns.extend(segment_summary(d,name));costs.append(describe_costs(d,t,stats,name));daily.append(d)
                    t.to_parquet(D/'ledgers'/f'{name}.parquet',index=False,compression='zstd')
                    if len(detail):detail.to_parquet(D/'ledgers'/f'{name}_label_match.parquet',index=False,compression='zstd')
                    print('P0',name,'identity',stats['max_cash_identity_error'],'match',rr.get('max_label_error'),flush=True);disk_check()
                    del t,detail;gc.collect()
            if h==1 and level in ['L0','L1','L3']:
                for tag,buy,sell,stale in [('no_limit_filters',False,False,None),('buy_filter',True,False,None),('buy_sell_filters',True,True,None)]:
                    name=f'{level}_N50_H1_{tag}';d,t,s=run_ledger(panel,pred,Policy(n=50,h=1,costfree=True,buy_blocks=buy,sell_blocks=sell,stale_days=stale,adjust_limit_reference=False,limit_mode="direction_only",sort_sell_cashflows=False,last_known_cost_fallback=False),prepared)
                    bridges.extend(segment_summary(d,name));rr,detail=reconcile_trades(t,refs[1],1);matched.append(dict(strategy=name,**rr));d['strategy']=name;daily.append(d)
                    if tag=='no_limit_filters':detail.to_parquet(D/'ledgers'/f'{name}_matched.parquet',index=False,compression='zstd')
                    print('BRIDGE',name,s,flush=True);disk_check()
    pd.DataFrame(returns).to_csv(R/'p0_returns.csv',index=False);pd.DataFrame(costs).to_csv(R/'p0_costs.csv',index=False);pd.DataFrame(matched).to_csv(R/'p0_label_reconciliation.csv',index=False);pd.DataFrame(bridges).to_csv(R/'p0_execution_bridge.csv',index=False);pd.concat(daily).to_parquet(D/'p0_daily.parquet',index=False,compression='zstd')
    print('P0_COMPLETE',flush=True)
if __name__=='__main__':main()

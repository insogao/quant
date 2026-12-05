"""H5 single-portfolio buffers; both execution and terminal-valuation scenarios."""
from dataclasses import asdict
import hashlib,json,gc
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from .dataset import OUT,disk_check
from .decision_v2 import Policy,prepare_market,run_ledger,segment_summary,COMPONENTS
from .reconcile_v2 import read_panel,describe_costs
R=OUT/'reports/v2';D=OUT/'data/v2'
MODELS=['Old_L0','Old_L1','Old_L2','Old_L2raw','Old_L3','RidgeRaw','RidgeRank','L2Return','L2Rank','L2rawRank','L3Rank','L2Lambda','L2rawLambda','L3Lambda','ExecRidgeRank','ExecL2Rank','ExecL2rawRank','ExecL3Rank']


def prediction_files(name,h):
    root,pattern=(OUT/'data/predictions',f'*_{name[4:]}_pooled_hold_resid{h}.parquet') if name.startswith('Old_') else (D/'predictions',f'*_{name}_hold_resid{h}.parquet')
    return sorted(root.glob(pattern))


def predictions(name,h):
    files=prediction_files(name,h);assert len(files)==5,(name,h,len(files));return pl.concat([pl.read_parquet(f) for f in files])


def order_label_summary(folder):
    frames=[]
    for file in sorted(folder.glob('*.parquet')):
        if file.stem.endswith('_daily'):continue
        q=pl.read_parquet(file,columns=['signal_date','symbol','event']).filter(pl.col('event').is_in(['buy','blocked_buy'])).with_columns(pl.col('signal_date').cast(pl.Date),pl.lit(file.stem).alias('strategy'),pl.lit(5 if '_H5_' in file.stem else 1).alias('h'))
        frames.append(q)
    q=pl.concat(frames)
    from .reconcile_v2 import label_reference
    panel=read_panel();ref=label_reference(panel,1).select(pl.col('date').alias('signal_date'),'symbol',pl.col('raw_label').alias('raw1')).join(label_reference(panel,5).select(pl.col('date').alias('signal_date'),'symbol',pl.col('raw_label').alias('raw5')),on=['signal_date','symbol'],how='left')
    q=q.join(ref,on=['signal_date','symbol'],how='left').with_columns(pl.when(pl.col('h')==1).then(pl.col('raw1')).otherwise(pl.col('raw5')).alias('planned_label'))
    q.group_by('strategy','event').agg(pl.len().alias('orders'),pl.col('planned_label').count().alias('known_labels'),pl.col('planned_label').mean().alias('label_mean')).sort('strategy','event').write_csv(R/'actual_buy_vs_blocked_labels.csv')


def main():
    panel=read_panel();prepared=prepare_market(panel);returns=[];costs=[];daily=[];folder=D/'portfolios';folder.mkdir(exist_ok=True)
    engine_hash=hashlib.sha256((OUT/'decision_v2.py').read_bytes()).hexdigest()
    for model in MODELS:
        for mode in ['H5_buffer','H1_diagnostic']:
            h=5 if mode=='H5_buffer' else 1;pred=predictions(model,h)
            source=[(str(f.name),f.stat().st_size,f.stat().st_mtime_ns) for f in prediction_files(model,h)]
            for fill in ['one_price','open_limit']:
                for n in ([20,50] if h==5 else [50]):
                    for stale in ([None,20] if h==5 else [None]):
                        for free in [True,False]:
                            disk_check();name=f'{model}_{mode}_{fill}_N{n}_'+('carry' if stale is None else 'stale20')+'_'+('gross' if free else 'net')
                            policy=Policy(n=n,h=h,structure='single' if h==5 else 'sleeves',buffer=h==5,costfree=free,stale_days=stale,lots=True,block_opening_limit=fill=='open_limit')
                            signature={'engine':engine_hash,'predictions':source,'policy':asdict(policy)};signature=json.loads(json.dumps(signature))
                            cached=folder/(name+'.json');ledger=folder/(name+'.parquet');dayfile=folder/(name+'_daily.parquet');stored=json.loads(cached.read_text()) if cached.exists() else {}
                            if stored.get('signature')==signature and ledger.exists() and dayfile.exists():stats=stored;d=pd.read_parquet(dayfile);t=pd.read_parquet(ledger)
                            else:
                                d,t,stats=run_ledger(panel,pred,policy,prepared);stats['signature']=signature
                                assert d.cash.min()>=-1e-7 and d.nav.min()>=0
                                t.to_parquet(ledger,index=False,compression='zstd');d.to_parquet(dayfile,index=False,compression='zstd');cached.write_text(json.dumps(stats,default=str,indent=2))
                            d['strategy']=name;daily.append(d);returns.extend(segment_summary(d,name))
                            cc=describe_costs(d,t,stats,name) if len(t) and (t.event=='buy').any() else {'strategy':name,**stats,**dict.fromkeys(COMPONENTS,0.),'total_fee':0.}
                            cc.update(first_ticket=1e6/n,initial_portfolio_holdings=n,review_sessions=h,buffer=h==5,lots=True,execution=fill,valuation='carry' if stale is None else 'stale20',cost_basis='gross' if free else 'net',model=model,n=n,one_way_daily_turnover=float((.5*d.turnover_notional/d.nav.shift(1,fill_value=1e6)).mean()),terminal_unresolved_fraction=stats['terminal_no_positive_trade_value']/max(stats['terminal_nav'],1e-30),terminal_unpriced_fraction=stats['terminal_unpriced_value']/max(stats['terminal_nav'],1e-30))
                            cc.pop('signature',None);costs.append(cc)
                            print('P2',name,'NAV',round(stats['terminal_nav'],2),'trades',stats['trades'],'unresolved',round(cc['terminal_unresolved_fraction'],4),flush=True);disk_check();del t;gc.collect()
    pred=predictions('Old_L0',5).with_columns(pl.lit(0.).alias('prediction'))
    for stale in [None,20]:
        name='MarketEW_H5_'+('carry' if stale is None else 'stale20');d,_,stats=run_ledger(panel,pred,Policy(n=panel['symbol'].n_unique(),h=5,structure='single',costfree=True,stale_days=stale,block_opening_limit=True),prepared,record=False);d['strategy']=name;daily.append(d);returns.extend(segment_summary(d,name));print('BENCHMARK',name,stats,flush=True)
    pd.DataFrame(returns).to_csv(R/'portfolio_returns.csv',index=False);pd.DataFrame(costs).to_csv(R/'portfolio_costs.csv',index=False);pd.concat(daily).to_parquet(D/'portfolio_daily.parquet',index=False,compression='zstd')
    del panel,prepared;gc.collect();order_label_summary(folder);print('P2_COMPLETE',flush=True)
if __name__=='__main__':main()

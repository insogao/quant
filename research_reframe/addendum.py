"""Frozen-prediction exposure/selection/ST diagnostics. All writes stay in research_reframe."""
from pathlib import Path
import json,time,gc,hashlib
import itertools
import numpy as np
import pandas as pd
import polars as pl
from scipy import stats
from scipy.cluster.hierarchy import linkage,cut_tree
from scipy.spatial.distance import squareform
from cb_research.methods_revision import expected_max_sharpe,dsr_probability
from cb_research.factor_statistics import cscv_pbo
from .dataset import OUT,disk_check
from .decision_v2 import Policy,prepare_market,run_ledger,segment_summary
from .portfolio_v2 import predictions
from .reconcile_v2 import describe_costs
D=OUT/'data/addendum';R=OUT/'reports/addendum';PORT=OUT/'data/v2/portfolios'
BASES=['L3Rank','L2rawRank'];LAGS=[6,20,60]


def name(model,val):return f'{model}_H5_buffer_open_limit_N50_{val}_net'


def periods(index):
    index=pd.DatetimeIndex(index)
    return [('ALL',np.ones(len(index),bool)),('S2',index<pd.Timestamp('2024-01-01')),('S3',index>=pd.Timestamp('2024-01-01'))]+[(str(y),index.year==y) for y in range(2022,2027)]


def ols_hac(y,x,lags=6):
    """OLS, Bartlett Newey-West sandwich, finite sample n/(n-k)."""
    y=np.asarray(y,float);x=np.asarray(x,float);x=np.column_stack([np.ones(len(y)),x]);good=np.isfinite(y)&np.isfinite(x).all(axis=1);y=y[good];x=x[good]
    n,k=x.shape
    if n<=k+2:raise ValueError('Insufficient regression dates')
    inv=np.linalg.pinv(x.T@x);beta=np.linalg.lstsq(x,y,rcond=None)[0];u=y-x@beta;xu=x*u[:,None];meat=xu.T@xu
    for lag in range(1,min(lags,n-1)+1):
        cov=xu[lag:].T@xu[:-lag];meat+=(1-lag/(lags+1))*(cov+cov.T)
    vc=inv@meat@inv*n/(n-k);se=np.sqrt(np.maximum(0,np.diag(vc)));t=np.divide(beta,se,out=np.full(k,np.nan),where=se>0)
    r2=1-(u@u)/max(np.sum((y-y.mean())**2),1e-30)
    return dict(beta=beta,se=se,t=t,n=n,r2=r2,condition=float(np.linalg.cond(x)),condition_standardized=float(np.linalg.cond(np.column_stack([np.ones(n),(x[:,1:]-x[:,1:].mean(axis=0))/np.maximum(x[:,1:].std(axis=0),1e-20)]))),residual=u)


def clusters_fast(returns):
    """Same all-k average-linkage/silhouette recipe as cb_research, vectorized."""
    if returns.isna().any().any():raise ValueError('Missing date alignment')
    n=returns.shape[1];corr=returns.corr().fillna(0).clip(-1,1).to_numpy(copy=True);np.fill_diagonal(corr,1);dist=np.sqrt(np.maximum(0,(1-corr)/2));np.fill_diagonal(dist,0)
    if n<3 or dist.max()<1e-7:
        labels=np.zeros(n,int) if n<2 or dist.max()<1e-7 else np.arange(n);sil=np.nan;search=[]
    else:
        tree=linkage(squareform(dist,checks=False),method='average');ks=np.arange(2,n);labs=cut_tree(tree,n_clusters=ks);best=None;search=[]
        for j,k in enumerate(ks):
            lab=labs[:,j];one=(lab[:,None]==np.arange(k)[None,:]).astype(float);sizes=one.sum(axis=0);sums=dist@one
            intra=sums[np.arange(n),lab]/np.maximum(sizes[lab]-1,1);means=sums/sizes;means[np.arange(n),lab]=np.inf;inter=means.min(axis=1)
            s=np.divide(inter-intra,np.maximum(inter,intra),out=np.zeros(n),where=np.maximum(inter,intra)>0);s[sizes[lab]==1]=0.;score=float(s.mean());search.append(dict(k=int(k),silhouette=score))
            if best is None or score>best[0]+1e-14:best=score,lab.copy()
        sil,labels=best
    cluster_returns=pd.DataFrame({int(k):returns.loc[:,labels==k].mean(axis=1) for k in np.unique(labels)})
    s=cluster_returns.mean()/cluster_returns.std(ddof=1);info=dict(N_selection=n,N_eff=len(s),silhouette=sil,cluster_daily_sharpe_variance=float(s.var(ddof=1)) if len(s)>1 else 0.,eigen_participation_N_eff=float(n*n/np.sum(corr*corr)))
    return pd.DataFrame({'strategy':returns.columns,'cluster':labels}),info,cluster_returns,pd.DataFrame(search)


def load_panel():
    cols=['date','symbol','day_id','open','high','low','close','factor','prev_close','vol20','size_proxy','amount','suspect_action','bars','ret5']
    return pl.read_parquet(OUT/'data/panel.parquet',columns=cols).sort(['symbol','date'])


def market_inputs(panel):
    dates=pd.DatetimeIndex(panel['date'].unique().sort().to_list());symbols=panel['symbol'].unique().sort().to_list();sid={s:i for i,s in enumerate(symbols)}
    di=panel['day_id'].to_numpy().astype(int);si=panel['symbol'].replace_strict(sid,return_dtype=pl.Int32).to_numpy();shape=(len(dates),len(symbols))
    marks=np.full(shape,np.nan);marks[di,si]=panel['close'].to_numpy().astype(float)*panel['factor'].to_numpy().astype(float)
    for i in range(1,len(dates)):
        bad=~np.isfinite(marks[i]);marks[i,bad]=marks[i-1,bad]
    arrays={}
    for col in ['size_proxy','ret5']:
        a=np.full(shape,np.nan,np.float32);a[di,si]=panel[col].to_numpy();arrays[col]=a
    eligible=np.zeros(shape,bool);eligible[di,si]=(panel['bars'].to_numpy()>=200)&(panel['amount'].to_numpy()>0)
    return dates,symbols,di,si,marks,arrays,eligible


def characteristic_factors(dates,marks,arrays,eligible):
    rows=[]
    for i in range(1,len(dates)):
        valid=eligible[i-1]&np.isfinite(marks[i-1])&(marks[i-1]>0);ids=np.flatnonzero(valid);ret=marks[i]/marks[i-1]-1
        row={'date':dates[i],'EW':float(np.mean(ret[ids])),'universe_n':len(ids)}
        v=ids[np.isfinite(arrays['size_proxy'][i-1,ids])];order=v[np.argsort(arrays['size_proxy'][i-1,v],kind='stable')];k=max(1,len(order)//5);row.update(micro=float(ret[order[:k]].mean()) if len(order) else np.nan,size_LS=float(ret[order[:k]].mean()-ret[order[-k:]].mean()) if len(order) else np.nan,micro_n=min(k,len(order)))
        v=ids[np.isfinite(arrays['ret5'][i-1,ids])];order=v[np.argsort(arrays['ret5'][i-1,v],kind='stable')];k=max(1,len(order)//5);row['reversal']=float(ret[order[:k]].mean()-ret[order[-k:]].mean()) if len(order) else np.nan;rows.append(row)
    return pd.DataFrame(rows).set_index('date')


def build_factors(dates,marks,arrays,eligible):
    f=characteristic_factors(dates,marks,arrays,eligible)
    index=pl.read_parquet(OUT.parent/'cb_quant_db/data/parquet/index_daily/source=pytdxdata/year=2018/month=08/part-0000.parquet').sort(['symbol','trading_date']).to_pandas()
    ix=index[index.symbol=='sh000852'].drop_duplicates('trading_date').set_index('trading_date').close.pct_change(fill_method=None);ix.index=pd.to_datetime(ix.index);f['CSI1000']=ix.reindex(f.index)
    # No CSI2000 in local index_daily; no substitute invented.
    f.to_parquet(D/'factors.parquet',compression='zstd');f.corr(numeric_only=True).to_csv(R/'factor_correlation.csv');disk_check();return f


def st_flags(panel,save=True):
    ref=pl.col('prev_close').cast(pl.Float64)*pl.col('factor').shift(1).over('symbol').cast(pl.Float64)/pl.col('factor').cast(pl.Float64)
    main=~(pl.col('symbol').str.contains('XBSE')|pl.col('symbol').str.starts_with('688')|pl.col('symbol').str.starts_with('689')|pl.col('symbol').str.starts_with('300')|pl.col('symbol').str.starts_with('301'))
    q=panel.select('date','symbol','open','high','low','close','amount','factor','prev_close').with_columns(ref.alias('reference'))
    up5=(pl.col('reference')*1.05*100+.500000001).floor()/100;dn5=(pl.col('reference')*.95*100+.500000001).floor()/100;up10=(pl.col('reference')*1.10*100+.500000001).floor()/100;dn10=(pl.col('reference')*.9*100+.500000001).floor()/100
    at5=((pl.col('close')-up5).abs()<.0051)|((pl.col('close')-dn5).abs()<.0051);at10=((pl.col('close')-up10).abs()<.0051)|((pl.col('close')-dn10).abs()<.0051)
    q=q.with_columns((main&(pl.col('amount')>0)&(pl.col('high')==pl.col('low'))&at5&~at10).fill_null(False).alias('event5'))
    q=q.with_columns(pl.col('event5').cum_max().over('symbol').alias('suspected_pit'),pl.col('event5').any().over('symbol').alias('suspected_hindsight'))
    z=q.select('date','symbol','event5','suspected_pit','suspected_hindsight')
    if save:z.write_parquet(D/'st_flags.parquet',compression='zstd');disk_check()
    return z


def exposure(factors):
    rows=[];crash=[];specs={'market':['EW'],'indices':['EW','CSI1000'],'micro':['EW','CSI1000','micro'],'reversal':['EW','CSI1000','micro','reversal'],'full':['EW','CSI1000','micro','reversal','size_LS']}
    for model in BASES:
        for val in ['carry','stale20']:
            nm=name(model,val);d=pd.read_parquet(PORT/(nm+'_daily.parquet')).set_index('date');z=d[['return_']].join(factors,how='left')
            for period,mask in periods(z.index):
                for spec,fs in specs.items():
                    for lag in LAGS:
                        fit=ols_hac(z.loc[mask,'return_'],z.loc[mask,fs],lag);row=dict(model=model,valuation=val,period=period,spec=spec,lags=lag,days=fit['n'],alpha_daily=fit['beta'][0],alpha_annual=fit['beta'][0]*252,alpha_hac_t=fit['t'][0],alpha_se_annual=fit['se'][0]*252,r2=fit['r2'],condition=fit['condition'],condition_standardized=fit['condition_standardized'])
                        for j,s in enumerate(fs,1):row['beta_'+s]=fit['beta'][j];row['t_'+s]=fit['t'][j]
                        row['explained_annual']=float(np.dot(fit['beta'][1:],z.loc[mask,fs].dropna().mean())*252);rows.append(row)
            a=d[(d.index>='2024-01-01')&(d.index<='2024-02-29')];equity=np.r_[1.,np.cumprod(1+a.return_.to_numpy())];dd=equity/np.maximum.accumulate(equity)-1
            q=equity.argmin();trough=int(np.argmin(dd));peak=int(np.argmax(equity[:trough+1]));crash.append(dict(strategy=nm,days=len(a),cumulative=equity[-1]-1,max_drawdown=float(dd.min()),peak='2023-12-29 baseline' if peak==0 else str(a.index[peak-1].date()),trough=str(a.index[trough-1].date()),worst_day=float(a.return_.min())))
    for val in ['carry','stale20']:
        a=pd.read_parquet(PORT/(name('L3Rank',val)+'_daily.parquet')).set_index('date').return_;b=pd.read_parquet(PORT/(name('L2rawRank',val)+'_daily.parquet')).set_index('date').return_;z=(a-b).rename('return_').to_frame().join(factors)
        for period,mask in periods(z.index):
            for spec,fs in specs.items():
                for lag in LAGS:
                    fit=ols_hac(z.loc[mask,'return_'],z.loc[mask,fs],lag);row=dict(model='L3_minus_L2raw',valuation=val,period=period,spec=spec,lags=lag,days=fit['n'],alpha_daily=fit['beta'][0],alpha_annual=fit['beta'][0]*252,alpha_hac_t=fit['t'][0],alpha_se_annual=fit['se'][0]*252,r2=fit['r2'],condition=fit['condition'],condition_standardized=fit['condition_standardized'])
                    for j,s in enumerate(fs,1):row['beta_'+s]=fit['beta'][j];row['t_'+s]=fit['t'][j]
                    row['explained_annual']=float(np.dot(fit['beta'][1:],z.loc[mask,fs].dropna().mean())*252);rows.append(row)
    for factor in ['EW','CSI1000','micro','reversal','size_LS']:
        a=factors.loc['2024-01-01':'2024-02-29',factor];eq=np.r_[1.,np.cumprod(1+a)];crash.append(dict(strategy=factor,days=len(a),cumulative=eq[-1]-1,max_drawdown=float((eq/np.maximum.accumulate(eq)-1).min()),worst_day=float(a.min())))
    pd.DataFrame(rows).to_csv(R/'exposure_regressions.csv',index=False);pd.DataFrame(crash).to_csv(R/'crash_jan_feb_2024.csv',index=False);print('EXPOSURE_COMPLETE',flush=True)


def multiple_testing():
    q=pd.read_parquet(OUT/'data/v2/portfolio_daily.parquet',columns=['date','strategy','return_','nav']);q=q[~q.strategy.str.startswith('MarketEW')];matrix=q.pivot(index='date',columns='strategy',values='return_').sort_index();assert matrix.shape[1]==360 and not matrix.isna().any().any()
    final=q.sort_values('date').groupby('strategy').nav.last();groups={'all360':matrix,'net180':matrix.loc[:,matrix.columns.str.endswith('_net')],'matched18':matrix.loc[:,matrix.columns.str.endswith('_H5_buffer_open_limit_N50_carry_net')]};rows=[];pbo_rows=[];infos={}
    for family,m in groups.items():
        disk_check();members,info,creturns,search=clusters_fast(m);members.to_csv(R/f'{family}_clusters.csv',index=False);search.to_csv(R/f'{family}_silhouette.csv',index=False);benchmark=expected_max_sharpe(info['N_eff'],info['cluster_daily_sharpe_variance']);winner=final.reindex(m.columns).idxmax();best_sr=(m.mean()/m.std()).idxmax();targets=list(dict.fromkeys([winner,best_sr,name('L3Rank','carry'),name('L3Rank','stale20'),name('L2rawRank','carry'),name('L2rawRank','stale20')]))
        for target in targets:
            if target not in m:continue
            prob,sr,sk,ku=dsr_probability(m[target],benchmark);row=dict(family=family,strategy=target,max_nav_winner=target==winner,max_sharpe_winner=target==best_sr,terminal_nav=float(final[target]),DSR_iid=prob,daily_sharpe=sr,skew=sk,kurtosis=ku,benchmark_daily_sharpe=benchmark,**info)
            for lag in [6,20,60]:
                fit=ols_hac(m[target],np.empty((len(m),0)),lag);iid_var=float(m[target].var(ddof=1)/len(m));time_n=min(float(len(m)),max(3.,len(m)*iid_var/fit['se'][0]**2));denom=np.sqrt(max(1-sk*sr+(ku-1)*sr*sr/4,1e-12));row[f'effective_time_n_{lag}']=time_n;row[f'DSR_time_sensitivity_{lag}']=float(stats.norm.cdf((sr-benchmark)*np.sqrt(time_n-1)/denom))
            rows.append(row)
        pb=cscv_pbo(m,blocks=8,embargo=6);pb.to_csv(R/f'{family}_pbo_splits.csv',index=False);pbo_rows.append(dict(family=family,strategies=len(m.columns),splits=len(pb),PBO=float(pb.overfit.mean()),median_oos_percentile=float(pb.oos_percentile.median()),median_selected_oos_sharpe=float(pb.out_sharpe.median()),most_frequent_winner=pb.winner.value_counts().index[0],most_frequent_wins=int(pb.winner.value_counts().iloc[0])))
        infos[family]=info;print('MULTIPLE',family,info,'PBO',pb.overfit.mean(),flush=True)
    pd.DataFrame(rows).to_csv(R/'dsr.csv',index=False);pd.DataFrame(pbo_rows).to_csv(R/'pbo.csv',index=False);(R/'cluster_info.json').write_text(json.dumps(infos,indent=2));disk_check()


def reconstruct_stock_pnl(events,daily,dates,symbols,marks,pit_flags=None):
    """Exact event-derived PnL attribution; missing quote mark policy matches ledger."""
    sid={s:i for i,s in enumerate(symbols)};pos=np.zeros(len(symbols));previous=np.zeros(len(symbols));rows=[];weights=[];contrib=[];monthly=[]
    bydate={pd.Timestamp(date):g for date,g in events[events.event.isin(['buy','sell','writeoff'])].groupby('date')};daily=daily.set_index('date');idx=dates.get_indexer(daily.index);prevnav=1e6
    total_gross=np.zeros(len(symbols));total_fee=np.zeros(len(symbols));total_weight=np.zeros(len(symbols));holding_days=np.zeros(len(symbols),int)
    for j,i in enumerate(idx):
        date=dates[i];prior_value=np.nan_to_num(pos*marks[i-1]) if i else previous.copy();buy=np.zeros(len(symbols));sell=np.zeros(len(symbols));fee=np.zeros(len(symbols));g=bydate.get(date)
        if g is not None:
            for e in g.itertuples():
                s=sid[e.symbol];fee[s]+=e.fee
                if e.event=='buy':pos[s]+=e.qty_adjusted;buy[s]+=e.entry_value
                elif e.event=='sell':pos[s]-=e.qty_adjusted;sell[s]+=e.exit_value
                elif e.event=='writeoff':pos[s]-=e.qty_adjusted
        assert pos.min()>-1e-6
        pos[np.abs(pos)<1e-10]=0;value=np.nan_to_num(pos*marks[i]);gross=value-prior_value-buy+sell;net=gross-fee;expected=daily.loc[date];error=float(net.sum()-(expected.nav-prevnav));assert abs(error)<1e-5,(date,error)
        w=value/expected.nav if expected.nav>0 else value*0;invested=w.sum();hh=float(np.sum((w/invested)**2)) if invested>0 else np.nan
        held=value>1e-8;flag=np.zeros(len(symbols),bool) if pit_flags is None else pit_flags[i];weights.append(dict(date=date,positions=int(held.sum()),cash_weight=float(expected.cash/expected.nav),largest_weight=float(w.max()),HHI=hh,effective_holdings=1/hh if hh>0 else np.nan,st_weight=float(w[flag].sum()),st_positions=int((held&flag).sum()),st_stockday_share=float((held&flag).sum()/max(held.sum(),1))))
        total_gross+=gross;total_fee+=fee;total_weight+=w;holding_days+=held
        contrib.append(dict(date=date,gross_return=float(gross.sum()/prevnav),fee_return=float(fee.sum()/prevnav),net_return=float(net.sum()/prevnav),identity_error=error))
        if date>=pd.Timestamp('2024-01-01') and date<=pd.Timestamp('2024-02-29'):monthly.append(pd.DataFrame({'symbol':symbols,'date':date,'net_pnl':net,'gross_pnl':gross,'fee':fee}).query('net_pnl != 0'))
        # Compact daily stock contributions only for actually held/traded stocks.
        nonzero=np.flatnonzero(held|(prior_value!=0)|(fee!=0));rows.append(pd.DataFrame({'date':date,'symbol':np.asarray(symbols)[nonzero],'net_pnl':net[nonzero],'gross_pnl':gross[nonzero],'fee':fee[nonzero],'weight':w[nonzero],'return_contribution':net[nonzero]/prevnav,'st_flag':flag[nonzero]}))
        prevnav=float(expected.nav)
    stocks=pd.DataFrame({'symbol':symbols,'gross_pnl':total_gross,'fee':total_fee,'net_pnl':total_gross-total_fee,'average_weight':total_weight/len(idx),'holding_days':holding_days});assert abs(stocks.net_pnl.sum()-(prevnav-1e6))<1e-5
    return stocks,pd.DataFrame(weights),pd.DataFrame(contrib),pd.concat(rows,ignore_index=True),pd.concat(monthly,ignore_index=True) if monthly else pd.DataFrame(columns=['symbol','date','net_pnl','gross_pnl','fee'])


def trade_head_attribution(model,val,events):
    buys=events[events.event=='buy'].copy();ends=events[events.event.isin(['sell','writeoff','terminal'])].copy();trades=buys[['trade_id','signal_date','symbol','entry_value','fee']].merge(ends[['trade_id','gross_pnl','fee','entry_idx','exit_idx']],on='trade_id',suffixes=('_entry','_exit'),validate='one_to_one');assert len(trades)==len(buys)
    p=predictions(model,5).sort(['date','prediction','symbol'],descending=[False,True,False]).with_columns(pl.int_range(1,pl.len()+1).over('date').alias('entry_rank')).select(pl.col('date').alias('signal_date'),'symbol','entry_rank')
    trades=pl.from_pandas(trades).with_columns(pl.col('signal_date').cast(pl.Date)).join(p,on=['signal_date','symbol'],how='left').to_pandas();assert trades.entry_rank.notna().all();trades['head']=pd.cut(trades.entry_rank,bins=[0,10,20,50],labels=['01-10','11-20','21-50']);trades['net_pnl']=trades.gross_pnl-trades.fee_entry-trades.fee_exit;trades['holding_sessions']=trades.exit_idx-trades.entry_idx
    z=trades.groupby('head',observed=True).agg(buys=('trade_id','size'),entry_notional=('entry_value','sum'),gross_pnl=('gross_pnl','sum'),net_pnl=('net_pnl','sum'),holding_sessions=('holding_sessions','mean'));z['model']=model;z['valuation']=val;return z.reset_index()


def attribution(dates,symbols,marks,pit_flags):
    stocks_all=[];summ=[];heads=[];crash=[];diffs=[];decomps=[]
    for val in ['carry','stale20']:
        pairs={}
        for model in BASES:
            nm=name(model,val);e=pd.read_parquet(PORT/(nm+'.parquet'));d=pd.read_parquet(PORT/(nm+'_daily.parquet'));stocks,w,contrib,sd,cr=reconstruct_stock_pnl(e,d,dates,symbols,marks,pit_flags);stocks['model']=model;stocks['valuation']=val;stocks_all.append(stocks);heads.append(trade_head_attribution(model,val,e));cr['model']=model;cr['valuation']=val;crash.append(cr)
            w['model']=model;w['valuation']=val;w.to_parquet(D/(nm+'_weights.parquet'),index=False,compression='zstd');sd.to_parquet(D/(nm+'_stock_daily.parquet'),index=False,compression='zstd');cost=json.loads((PORT/(nm+'.json')).read_text());summ.append(dict(model=model,valuation=val,mean_positions=w.positions.mean(),mean_cash_weight=w.cash_weight.mean(),mean_largest_weight=w.largest_weight.mean(),max_single_weight=w.largest_weight.max(),mean_HHI=w.HHI.mean(),mean_effective_holdings=w.effective_holdings.mean(),st_mean_NAV_share=w.st_weight.mean(),st_max_NAV_share=w.st_weight.max(),st_stockdays=int(w.st_positions.sum()),holding_stockdays=int(w.positions.sum()),unique_held=int((stocks.holding_days>0).sum()),unique_suspected_held=int(sd.loc[(sd.weight>0)&sd.st_flag,'symbol'].nunique()),closed_hold_sessions=cost['mean_holding_sessions'],blocked_buy=cost['blocked_buy'],stale_loss=cost['stale_loss']))
            pairs[model]=(d,contrib,stocks,sd);disk_check();print('ATTRIBUTION',nm,'identity',contrib.identity_error.abs().max(),flush=True)
        a,b=pairs['L3Rank'],pairs['L2rawRank'];daily=a[0].set_index('date');other=b[0].set_index('date');delta=daily.return_-other.return_
        for period,mask in periods(delta.index):
            for lag in LAGS:
                fit=ols_hac(delta[mask],np.empty((int(mask.sum()),0)),lag);diffs.append(dict(valuation=val,period=period,lags=lag,days=fit['n'],daily_delta=fit['beta'][0],annual_arithmetic_delta=fit['beta'][0]*252,hac_t=fit['t'][0],p_value=2*stats.norm.sf(abs(fit['t'][0]))))
        for label,j in [('L3Rank',0),('L2rawRank',1)]:
            z=pairs[label][0];prior=z.nav.shift(1,fill_value=1e6);decomps.append(dict(model=label,valuation=val,annual_mean_net=float(z.return_.mean()*252),annual_mean_market_pnl=float(((z.overnight_pnl+z.intraday_pnl)/prior).mean()*252),annual_cost_drag=float((z.cost/prior).mean()*252),annual_writeoff_drag=float((z.writeoff/prior).mean()*252),total_cost=float(z.cost.sum()),turnover_one_way=float((.5*z.turnover_notional/prior).mean())))
        u=a[2].set_index('symbol').add_prefix('L3_').join(b[2].set_index('symbol').add_prefix('raw_'));u['uplift_net_pnl']=u.L3_net_pnl-u.raw_net_pnl;u['uplift_initial_capital']=u.uplift_net_pnl/1e6;u.sort_values('uplift_net_pnl',ascending=False).to_csv(R/f'{val}_stock_contributions.csv');u.sort_values('uplift_net_pnl',ascending=False).head(20).to_csv(R/f'{val}_top20_uplift.csv')
        wa=a[3].pivot(index='date',columns='symbol',values='weight').fillna(0);wb=b[3].pivot(index='date',columns='symbol',values='weight').fillna(0);cols=wa.columns.union(wb.columns);wa=wa.reindex(columns=cols,fill_value=0);wb=wb.reindex(columns=cols,fill_value=0);overlap=np.minimum(wa,wb).sum(axis=1);pd.DataFrame({'date':wa.index,'weighted_overlap':overlap}).to_csv(R/f'{val}_holdings_overlap.csv',index=False)
    pd.concat(stocks_all).to_csv(R/'stock_contributions_all.csv',index=False);pd.DataFrame(summ).to_csv(R/'holding_concentration.csv',index=False);pd.concat(heads).to_csv(R/'entry_rank_contributions.csv',index=False);pd.concat(crash).groupby(['model','valuation','symbol']).agg(net_pnl=('net_pnl','sum'),gross_pnl=('gross_pnl','sum'),fee=('fee','sum')).reset_index().to_csv(R/'crash_stock_contributions.csv',index=False);pd.DataFrame(diffs).to_csv(R/'portfolio_paired_hac.csv',index=False);pd.DataFrame(decomps).to_csv(R/'portfolio_return_decomposition.csv',index=False);disk_check()


def sensitivity(panel,flags):
    prepared=prepare_market(panel);rows=[];costs=[]
    for mode in ['suspected_pit','suspected_hindsight']:
        p=predictions('L3Rank',5).join(flags.select('date','symbol',mode),on=['date','symbol'],how='left').filter(~pl.col(mode).fill_null(False)).select('date','symbol','prediction')
        for val in ['carry','stale20']:
            nm=f'L3Rank_H5_N50_STexclude_{mode}_{val}';disk_check();d,e,s=run_ledger(panel,p,Policy(n=50,h=5,structure='single',buffer=True,lots=True,block_opening_limit=True,stale_days=20 if val=='stale20' else None),prepared);d.to_parquet(D/(nm+'_daily.parquet'),index=False,compression='zstd');e.to_parquet(D/(nm+'.parquet'),index=False,compression='zstd');(D/(nm+'.json')).write_text(json.dumps(s,indent=2,default=str));rows.extend(segment_summary(d,nm));costs.append(describe_costs(d,e,s,nm));print('ST_SENSITIVITY',nm,s['terminal_nav'],flush=True);disk_check()
    pd.DataFrame(rows).to_csv(R/'st_exclusion_returns.csv',index=False);pd.DataFrame(costs).to_csv(R/'st_exclusion_costs.csv',index=False)


def main(stage='all'):
    started=time.perf_counter();disk_check();D.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
    if stage in ['all','factors','attribution','st']:
        panel=load_panel();dates,symbols,di,si,marks,arrays,eligible=market_inputs(panel)
        flags=st_flags(panel);pit=np.zeros(marks.shape,bool);pit[di,si]=flags['suspected_pit'].to_numpy()
        for i in range(1,len(dates)):pit[i]|=pit[i-1]  # Maintain PIT flag during missing quotes.
        if stage in ['all','factors']:f=build_factors(dates,marks,arrays,eligible);exposure(f)
        if stage in ['all','attribution']:attribution(dates,symbols,marks,pit)
        if stage in ['all','st']:sensitivity(panel,flags)
        summary=flags.group_by(pl.col('date').dt.year().alias('year')).agg(pl.col('event5').sum().alias('event5_stockdays'),pl.col('symbol').filter(pl.col('event5')).n_unique().alias('event5_symbols'),pl.col('symbol').filter(pl.col('suspected_pit')).n_unique().alias('suspected_PIT_symbols'));summary.write_csv(R/'st_proxy_counts.csv');del panel,marks,arrays,eligible,flags,pit;gc.collect()
    if stage in ['all','multiple']:multiple_testing()
    runtime={'stage':stage,'seconds':time.perf_counter()-started};(OUT/'research_log'/f'addendum_{stage}_runtime.json').write_text(json.dumps(runtime,indent=2));print('ADDENDUM_STAGE_COMPLETE',runtime,flush=True);disk_check()

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--stage',default='all',choices=['all','factors','attribution','st','multiple']);main(a.parse_args().stage)

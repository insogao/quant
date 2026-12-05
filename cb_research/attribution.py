"""Stage 2: lagged delta estimates, exact ledger reconciliation, style diagnostics.
No new investable signals. All attribution quantities are ex-post explanations.
"""
import hashlib, json, uuid
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from cb_research.config import ROOT, DATA, OUT, REPORTS, SEGMENTS, START, END
from cb_research.experiments import MAIN_CLEAN, codehash, metrics

COMPONENTS=['equity','premium','floor','cost','residual']
FACTORS={'low_price':('close',False),'small_cb':('size_proxy',False),
         'stock_momentum':('stock_momentum',True),'low_premium':('premium_pct',False),
         'high_parity':('conversion_value',True)}
PERIODS={**SEGMENTS,'2022H2_S2':('2022-08-01','2022-12-31'),
 '2023H1':('2023-01-01','2023-06-30'),'2023H2':('2023-07-01','2023-12-31'),
 '2022H2':('2022-07-01','2022-12-31'),'2023':('2023-01-01','2023-12-31')}


def bs_delta(parity, sigma, years, rate=.02):
    """Option delta N(d1); parity=100*S/K uses independently sourced parity.
    No inferred conversion price enters a signal; this is only a model diagnostic.
    """
    v=np.asarray(parity,dtype=float);s=np.asarray(sigma,dtype=float);t=np.asarray(years,dtype=float)
    valid=(v>0)&(s>0)&(t>0)&np.isfinite(v+s+t)
    out=np.full(v.shape,np.nan)
    out[valid]=ndtr((np.log(v[valid]/100)+(rate+.5*s[valid]**2)*t[valid])/(s[valid]*np.sqrt(t[valid])))
    return out


def rolling_beta(x,y,window=60,min_periods=40):
    # Both series masked on the same dates, preventing unmatched covariance/variance.
    ok=x.notna()&y.notna();x=x.where(ok);y=y.where(ok)
    return (x.rolling(window,min_periods=min_periods).cov(y)/x.rolling(window,min_periods=min_periods).var().replace(0,np.nan)).shift(1)


def bond_decomposition(panel, rate=.02):
    rows=[]
    for code,g in panel.sort_values(['bond_code','trading_date']).groupby('bond_code',sort=False):
        g=g.copy();price=g.close.where(g.has_quote);prev=price.shift(1)
        stock=g.stock_adjusted_close.where(~g.stock_halted)
        rs=stock.pct_change(fill_method=None);rc=price.pct_change(fill_method=None)
        # Exclude suspected limit/stale sessions from regression, retain their P&L.
        growth=str(g.underlying_code.iloc[0]).startswith(('300','301','688','689'))
        limit=np.where(g.trading_date.ge('2020-08-24')&growth,.195,.095)
        suspect=rs.abs().ge(limit)|rc.abs().ge(.195)|g.stock_halted|g.stock_halted.shift(1,fill_value=False)
        vol=rs.rolling(60,min_periods=60).std().shift(1)*np.sqrt(252)
        lagv=g.conversion_value.shift(1);lagyears=g.remaining_years.shift(1)
        delta=bs_delta(lagv,vol,lagyears,rate)
        beta=rolling_beta(rs.mask(suspect),rc.mask(suspect))
        elasticity=lagv/prev
        prem=(g.premium_pct-g.premium_pct.shift(1))/(100+g.premium_pct.shift(1))
        dfloor=(g.bond_floor_candidate-g.bond_floor_candidate.shift(1))/prev
        valid=prev.gt(0)&price.gt(0)&~g.valuation_inconsistent&~g.valuation_inconsistent.shift(1,fill_value=False)
        for method,d,e in [('bs',delta,delta*elasticity),('reg',beta/elasticity,beta)]:
            z=pd.DataFrame(dict(bond_code=code,date=g.trading_date,method=method,
                delta=d,elasticity=e,stock_return=rs,cb_return=rc,reg_limit_excluded=suspect,
                equity=(e*rs).where(valid),premium=prem.where(valid),
                floor=((1-np.clip(d,0,1))*dfloor).where(valid),
                delta_available=np.isfinite(e),floor_available=dfloor.notna(),premium_available=prem.notna()))
            z['residual']=z.cb_return-z[['equity','premium','floor']].fillna(0).sum(axis=1)
            rows.append(z)
    return pd.concat(rows,ignore_index=True)


def sleeve_returns(open_price,close_price,chosen,exit_mask=None):
    """Frictionless long sleeve. Previous-close ranks execute next open; missing
    orders retain cash, existing unquoted holdings freeze. No ex-post re-ranking.
    """
    mark=pd.DataFrame(close_price).ffill().fillna(0).to_numpy()
    q=np.zeros(mark.shape[1]);cash=1.;nav_prev=1.;returns=[]
    for i in range(len(mark)):
        quoted=np.isfinite(open_price[i])&(open_price[i]>0)
        ref=np.where(quoted,open_price[i],mark[max(i-1,0)])
        open_nav=cash+q@ref;frozen=(q>0)&~quoted
        budget=max(open_nav-q[frozen]@ref[frozen],0)
        target=np.zeros(len(q));ix=np.flatnonzero(chosen[i]);valid=ix[quoted[ix]]
        if len(ix):target[valid]=budget/len(ix)/open_price[i,valid]
        target[frozen]=q[frozen]
        cash=open_nav-target@ref;q=target
        if exit_mask is not None:
            ex=exit_mask[i]&(q>0);cash+=q[ex]@mark[i,ex];q[ex]=0
        nav=cash+q@mark[i];returns.append(nav/nav_prev-1 if nav_prev>0 else 0);nav_prev=nav
    return np.asarray(returns)


def style_factors(panel, bonds):
    """Five explanatory gross spreads, T ranks -> T+1 open; no return-based filtering."""
    x=panel.sort_values(['bond_code','trading_date']).copy()
    x['size_proxy']=x.remaining_balance_candidate.fillna(x.issue_scale)
    x['stock_momentum']=x.groupby('bond_code').stock_adjusted_close.pct_change(20,fill_method=None)
    x['eligible_lag']=x.groupby('bond_code').eligible_clean_bound.shift(1,fill_value=False)
    for name,(col,high) in FACTORS.items():x[name+'_signal']=x.groupby('bond_code')[col].shift(1)
    dates=pd.DatetimeIndex(sorted(x.trading_date.unique()));codes=sorted(x.bond_code.unique())
    code_index={c:i for i,c in enumerate(codes)};date_index={d:i for i,d in enumerate(dates)}
    def wide(col):return x.pivot(index='trading_date',columns='bond_code',values=col).reindex(index=dates,columns=codes).to_numpy(dtype=float,na_value=np.nan)
    opens=wide('open');closes=wide('close')
    exits=x.assign(exit_mask=x.effective_exit.notna()&x.trading_date.ge(x.effective_exit)).pivot(index='trading_date',columns='bond_code',values='exit_mask').reindex(index=dates,columns=codes).fillna(False).astype(bool).to_numpy()
    selections={name:[np.zeros(opens.shape,dtype=bool),np.zeros(opens.shape,dtype=bool)] for name in FACTORS}
    counts=np.zeros(len(dates),dtype=int)
    for date,g in x.groupby('trading_date'):
        i=date_index[date];counts[i]=int(g.eligible_lag.sum())
        for name,(_,high) in FACTORS.items():
            a=g[g.eligible_lag & g[name+'_signal'].notna()].sort_values([name+'_signal','bond_code'])
            if len(a)<20:continue
            n=max(len(a)//5,1);lo=[code_index[c] for c in a.iloc[:n].bond_code];hi=[code_index[c] for c in a.iloc[-n:].bond_code]
            selections[name][0][i,hi if high else lo]=True
            selections[name][1][i,lo if high else hi]=True
    result=pd.DataFrame({'date':dates,'n_available':counts})
    for name,(long,short) in selections.items():result[name]=sleeve_returns(opens,closes,long,exits)-sleeve_returns(opens,closes,short,exits)
    return result


def hac_regression(y,x,lags=5):
    z=pd.concat([y.rename('y'),x],axis=1).replace([np.inf,-np.inf],np.nan).dropna()
    names=['alpha',*x.columns]
    if len(z)<max(30,3*len(names)): return None
    yy=z.y.to_numpy();xx=np.column_stack([np.ones(len(z)),z[x.columns].to_numpy()])
    inv=np.linalg.pinv(xx.T@xx);coef=inv@xx.T@yy;u=yy-xx@coef
    xu=xx*u[:,None];meat=xu.T@xu
    for lag in range(1,min(lags,len(z)-1)+1):
        a=xu[lag:].T@xu[:-lag];meat+=(1-lag/(lags+1))*(a+a.T)
    cov=inv@meat@inv*len(z)/(len(z)-xx.shape[1]);se=np.sqrt(np.maximum(np.diag(cov),0))
    t=np.divide(coef,se,out=np.full_like(coef,np.nan),where=se>0)
    r2=1-(u@u)/np.sum((yy-yy.mean())**2) if np.var(yy)>0 else np.nan
    contribution=np.r_[coef[0]*252,coef[1:]*z[x.columns].mean().to_numpy()*252]
    total=yy.mean()*252
    return pd.DataFrame(dict(term=names,beta=coef,t=t,r2=r2,n=len(z),
        contribution_annual=contribution,total_excess_annual=total,
        contribution_signed_share=contribution/total if abs(total)>1e-10 else np.nan,
        contribution_absolute_share=np.abs(contribution)/np.abs(contribution).sum() if np.abs(contribution).sum()>0 else np.nan,
        condition_number=np.linalg.cond(xx),significant_5pct=np.abs(t)>1.96))


def ledger_attribution(panel,bonds,daily,trades,positions,method='bs',capital=1e6):
    """Exact monetary P&L per bond. Rebalance timing is explicit in residual.
    q_prev*(P_t-P_prev) + sum(dq*(P_t-base)) - execution costs.
    """
    dates=pd.DatetimeIndex(daily.date);codes=sorted(panel.bond_code.unique())
    mark=panel.pivot(index='trading_date',columns='bond_code',values='close').reindex(index=dates,columns=codes).ffill().fillna(0)
    pos=positions[positions.asset_type.eq('bond')].pivot(index='date',columns='bond_code',values='quantity').reindex(index=dates,columns=codes).fillna(0)
    qprev=pos.shift(1,fill_value=0);p_prev=mark.shift(1,fill_value=0)
    gross=qprev*(mark-p_prev);cost=pd.DataFrame(0.,index=dates,columns=codes)
    for tr in trades.itertuples():
        if tr.kind not in ['rebalance','exit']: raise ValueError('Noncash/stale settlement requires separate adapter')
        gross.loc[tr.date,tr.bond_code]+=tr.quantity_change*(mark.loc[tr.date,tr.bond_code]-tr.base_price)
        cost.loc[tr.date,tr.bond_code]+=tr.fee+tr.quantity*abs(tr.price-tr.base_price)
    prevnav=daily.set_index('date').nav.shift(1,fill_value=capital)
    base=qprev*p_prev
    z=bonds[bonds.method.eq(method)]
    components={}
    for col in ['equity','premium','floor']:
        a=z.pivot(index='date',columns='bond_code',values=col).reindex(index=dates,columns=codes).fillna(0)
        components[col]=base*a
    components['cost']=-cost
    components['residual']=gross-sum(components[c] for c in ['equity','premium','floor'])
    result=pd.DataFrame({'date':dates,'ret':daily.ret.to_numpy()})
    for col,a in components.items(): result[col]=a.sum(axis=1).to_numpy()/prevnav.to_numpy()
    result['reconciliation_error']=result[COMPONENTS].sum(axis=1)-result.ret
    if result.reconciliation_error.abs().max()>1e-9: raise AssertionError(f'Ledger reconciliation failed: {result.reconciliation_error.abs().max()}')
    result['frozen_weight']=daily.stale_value.to_numpy()/prevnav.to_numpy()
    result['frozen_long_weight']=daily.stale_value_long.to_numpy()/prevnav.to_numpy()
    for label,flag in [('equity_uncovered','delta_available'),('floor_uncovered','floor_available'),('premium_uncovered','premium_available')]:
        available=z.pivot(index='date',columns='bond_code',values=flag).reindex(index=dates,columns=codes).fillna(False).astype(bool)
        result[label]=base.where(~available,0).sum(axis=1).to_numpy()/prevnav.to_numpy()
    # Long-form rows only when held or traded. Contributions include net trading costs.
    active=(qprev.ne(0)|pos.ne(0)|cost.ne(0));i,j=np.where(active.to_numpy())
    details=pd.DataFrame({'date':dates[i],'bond_code':np.asarray(codes)[j],
       'net_contribution':((gross-cost).div(prevnav,axis=0)).to_numpy()[i,j],
       'gross_pnl':gross.to_numpy()[i,j],'cost_yuan':cost.to_numpy()[i,j],
       **{col:a.div(prevnav,axis=0).to_numpy()[i,j] for col,a in components.items()},
       'frozen':panel.pivot(index='trading_date',columns='bond_code',values='has_quote').reindex(index=dates,columns=codes).fillna(False).to_numpy()[i,j]==False})
    return result,details


def linked_summary(d,periods=PERIODS):
    rows=[]
    for segment,(start,end) in periods.items():
        z=d[d.date.between(start,end)]
        if z.empty: continue
        # Chronological NAV linking: c_t * product_{s<t}(1+r_s) adds to total return.
        w=(1+z.ret).cumprod().shift(1,fill_value=1)
        total=(1+z.ret).prod()-1
        row=dict(segment=segment,total_return=total,days=len(z))
        vals={col:float((z[col]*w).sum()) for col in COMPONENTS}
        denom=sum(abs(v) for v in vals.values())
        for col,val in vals.items():
            row[col]=val;row[col+'_signed_share']=val/total if abs(total)>1e-10 else np.nan
            row[col+'_absolute_share']=abs(val)/denom if denom>0 else np.nan
        row.update(mean_frozen=z.frozen_weight.mean(),max_frozen=z.frozen_weight.max(),max_frozen_long=z.frozen_long_weight.max(),
                   equity_uncovered=z.equity_uncovered.mean(),floor_uncovered=z.floor_uncovered.mean(),premium_uncovered=z.premium_uncovered.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def balance_audit(c):
    x=c.sql(f"SELECT ZCODE bond_code,cast(DATE AS DATE) date,USWAPTVOL,USWAPTRATE,SYFE FROM read_parquet('{DATA}/eastmoney_valuation/*.parquet',union_by_name=true)").df()
    t=pd.read_parquet(OUT/'terms.parquet');x=x.merge(t[['bond_code','bond_name','issue_scale']],on='bond_code',how='left')
    x['candidate_yi']=pd.to_numeric(x.SYFE,errors='coerce')/1e8
    x['ratio_expected_pct']=100*x.candidate_yi/x.issue_scale
    ok=x.USWAPTVOL.notna()&x.SYFE.notna()
    summary=dict(rows=len(x),nonnull=int(ok.sum()),identity_fraction=float((x.loc[ok,'SYFE']==100*x.loc[ok,'USWAPTVOL']).mean()),
        rate_rounding_match=float((x.loc[ok,'ratio_expected_pct']-x.loc[ok,'USWAPTRATE']).abs().le(.015).mean()),
        first_nonnull=str(x.loc[ok,'date'].min()),last_nonnull=str(x.loc[ok,'date'].max()),
        meaning='USWAPTVOL=unconverted face units (100 yuan); SYFE=unconverted face yuan; USWAPTRATE=remaining/issue percent; economic identities confirmed, publication timing unverified')
    x[ok].sort_values('date').groupby('bond_code').agg(first_date=('date','min'),last_date=('date','max'),first_balance=('candidate_yi','first'),last_balance=('candidate_yi','last'),issue_scale=('issue_scale','first'),bond_name=('bond_name','first')).to_csv(OUT/'balance_field_audit.csv')
    f=DATA/'exit_sources/jisilu_delisted_snapshot.parquet'
    if f.exists():
        snap=pd.read_parquet(f).rename(columns={'bond_id':'bond_code'})
        ends=x[ok].sort_values('date').groupby('bond_code').tail(1).merge(snap[['bond_code','curr_iss_amt','delist_notes','delist_dt']],on='bond_code',how='inner')
        ends['snapshot_remaining_yi']=pd.to_numeric(ends.curr_iss_amt,errors='coerce')
        ends['end_vs_snapshot_diff']=ends.candidate_yi-ends.snapshot_remaining_yi
        ends.to_csv(OUT/'balance_terminal_crosscheck.csv',index=False)
        summary['cross_source_terminal_rows']=len(ends)
        summary['terminal_within_001_yi']=float(ends.end_vs_snapshot_diff.abs().le(.01).mean())
    (OUT/'balance_field_audit.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False));return summary


def run_attribution():
    import duckdb,shutil
    from cb_research.audit import verify_inputs
    verify_inputs();p=pd.read_parquet(OUT/'panel.parquet')
    latest=json.loads((OUT/'latest_run.json').read_text());version=json.loads((OUT/'input_manifest.json').read_text())['version']
    if latest['input_version']!=version: raise RuntimeError('Run --stage backtest before attribution: data versions differ')
    source=OUT/'runs'/latest['batch']
    for filename,expected in json.loads((source/'derived_manifest.json').read_text()).items():
        if hashlib.sha256((OUT/filename).read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f'Derived input {filename} differs from the backtest batch; rerun backtest')
    batch=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_stage2_'+uuid.uuid4().hex[:6]
    dest=OUT/'runs'/batch;dest.mkdir(parents=True);log=ROOT/'research_log/attempts.jsonl'
    attempts=[]
    def record(name,params,fn):
        row=dict(attempt_id=batch+'_'+name,batch=batch,role='stage2_attribution_diagnostic',name=name,spec=params,input_version=version,code_sha256=codehash(),utc=datetime.now(timezone.utc).isoformat(),source_batch=latest['batch'],artifact_directory=str(dest.relative_to(ROOT)))
        def append(status,**kw):
            with log.open('a') as f:f.write(json.dumps(dict(row,status=status,**kw),default=str,ensure_ascii=False)+'\n')
        append('started');attempts.append(name)
        try:result=fn()
        except Exception as e:append('failed',error=repr(e));raise
        append('completed');return result
    audit=record('balance_field_audit',{},lambda:balance_audit(duckdb.connect()))
    bonds=record('delta_bs_reg',dict(window=60,min_reg_pairs=40,rate=.02),lambda:bond_decomposition(p))
    bonds.to_parquet(dest/'bond_attribution.parquet',index=False)
    factors=record('style_factor_construction',dict(factors=FACTORS,quantiles=5,lag=1),lambda:style_factors(p,bonds))
    factors.to_parquet(dest/'style_factors.parquet',index=False)
    summaries=[];regressions=[];s2details=[];perf=[];sens=[];daily_outputs={}
    for name,_ in MAIN_CLEAN:
        d=pd.read_parquet(source/(name+'.parquet'));tr=pd.read_parquet(source/(name+'_trades.parquet'));pos=pd.read_parquet(source/(name+'_positions.parquet'))
        for method in ['bs','reg']:
            a,detail=record(name+'_'+method,dict(strategy=name,delta=method),lambda:ledger_attribution(p,bonds,d,tr,pos,method))
            a.to_parquet(dest/(name+'_'+method+'_attribution.parquet'),index=False)
            summary=linked_summary(a);summary['strategy']=name;summary['method']=method;summaries.append(summary)
            if method=='bs':
                daily_outputs[name]=a
                zz=detail[detail.date.between(*SEGMENTS['S2'])].copy()
                aa=a[a.date.between(*SEGMENTS['S2'])].set_index('date');w=(1+aa.ret).cumprod().shift(1,fill_value=1)
                zz['linked_contribution']=zz.net_contribution*zz.date.map(w)
                for col in COMPONENTS:zz[col+'_linked']=zz[col]*zz.date.map(w)
                zz['strategy']=name;s2details.append(zz)
        for segment,(start,end) in PERIODS.items(): perf.append(dict(strategy=name,segment=segment,**metrics(d[d.date.between(start,end)])))
        for suffix in ['__stress_absmedian','__impact_k0.5','__impact_k2','__stale_presumed20','__stale_writeoff']:
            f=source/(name+suffix+'.parquet')
            if not f.exists():continue
            dd=pd.read_parquet(f)
            for segment,(start,end) in SEGMENTS.items(): sens.append(dict(strategy=name,variant=suffix,segment=segment,**metrics(dd[dd.date.between(start,end)])))
    eq=pd.read_parquet(source/'equal_weekly_clean.parquet').set_index('date').ret
    fac=factors.set_index('date')[list(FACTORS)]
    for name,_ in MAIN_CLEAN[1:]:
        y=pd.read_parquet(source/(name+'.parquet')).set_index('date').ret-eq
        for segment,(start,end) in SEGMENTS.items():
            z=record(name+'_style_'+segment,dict(strategy=name,segment=segment,HAC_lags=5),lambda:hac_regression(y.loc[start:end],fac.loc[start:end]))
            if z is not None:z['strategy']=name;z['segment']=segment;regressions.append(z)
    summary=pd.concat(summaries,ignore_index=True);summary.to_csv(dest/'attribution_summary.csv',index=False)
    regs=pd.concat(regressions,ignore_index=True);regs.to_csv(dest/'style_regressions.csv',index=False)
    pd.DataFrame(perf).to_csv(dest/'metrics.csv',index=False);pd.DataFrame(sens).to_csv(dest/'sensitivity.csv',index=False)
    details=pd.concat(s2details,ignore_index=True);details.to_parquet(dest/'s2_bond_contributions.parquet',index=False)
    losses=details.groupby(['strategy','bond_code']).agg(linked_contribution=('linked_contribution','sum'),gross_pnl=('gross_pnl','sum'),cost_yuan=('cost_yuan','sum'),frozen_days=('frozen','sum'),**{col:(col+'_linked','sum') for col in COMPONENTS}).reset_index()
    meta=p.sort_values('trading_date').groupby('bond_code').last()[['bond_name','effective_exit','exit_method']].reset_index()
    losses=losses.merge(meta,on='bond_code',how='left')
    f=DATA/'exit_sources/verified_exit_facts.csv'
    if f.exists():
        facts=pd.read_csv(f,dtype={'bond_code':str});factstr=facts.groupby('bond_code').apply(lambda g:'; '.join(g.fact_type+'='+g.fact_value),include_groups=False).rename('verified_facts')
        losses=losses.merge(factstr,on='bond_code',how='left')
    f=DATA/'exit_sources/neeq/code_mapping_evidence.csv'
    if f.exists():
        maps=pd.read_csv(f,dtype=str).rename(columns={'exchange_bond_code':'bond_code'})
        losses=losses.merge(maps[['bond_code','neeq_bond_code','neeq_start_date']],on='bond_code',how='left')
    f=DATA/'exit_sources/jisilu_delisted_snapshot.parquet'
    if f.exists():
        snap=pd.read_parquet(f).rename(columns={'bond_id':'bond_code','delist_notes':'exit_type_candidate','delist_dt':'delist_date_candidate'})
        losses=losses.merge(snap[['bond_code','exit_type_candidate','delist_date_candidate']].drop_duplicates('bond_code'),on='bond_code',how='left')
    else:
        losses['exit_type_candidate']=np.nan;losses['delist_date_candidate']=np.nan
    losses['status_caution']='exit_method is a candidate numeric code; no verified default label'
    losses.sort_values('linked_contribution').to_csv(dest/'s2_losses_all.csv',index=False)
    dloss=losses[losses.strategy.str.startswith('dl')]
    top=dloss.groupby('bond_code').agg(mean_contribution=('linked_contribution',lambda z:z.sum()/4),strategies=('strategy','nunique'),frozen_days=('frozen_days','max')).sort_values('mean_contribution').head(20).reset_index().merge(meta,on='bond_code',how='left')
    top=top.merge(losses.drop_duplicates('bond_code')[['bond_code','verified_facts','neeq_bond_code','neeq_start_date','exit_type_candidate','delist_date_candidate']],on='bond_code',how='left')
    top.to_csv(dest/'s2_top20.csv',index=False)
    pertop=losses.sort_values('linked_contribution').groupby('strategy').head(20);pertop.to_csv(dest/'s2_top20_by_strategy.csv',index=False)
    # Interest rate sensitivity changes only the attribution model, never trading.
    rates=[]
    for rate in [0.,.04]:
        b=record('bs_rate_'+str(rate),dict(rate=rate),lambda:bond_decomposition(p,rate))
        for name,_ in MAIN_CLEAN:
            d=pd.read_parquet(source/(name+'.parquet'));tr=pd.read_parquet(source/(name+'_trades.parquet'));pos=pd.read_parquet(source/(name+'_positions.parquet'))
            a,_=ledger_attribution(p,b,d,tr,pos,'bs');z=linked_summary(a,SEGMENTS);z['strategy']=name;z['rate']=rate;rates.append(z)
    pd.concat(rates,ignore_index=True).to_csv(dest/'rate_sensitivity.csv',index=False)
    delta=bonds.groupby(['method',pd.cut(bonds.date,pd.to_datetime(['2019-12-31','2022-07-31','2023-12-31','2026-09-30']),labels=['S1','S2','S3'])],observed=True).agg(delta_mean=('delta','mean'),delta_median=('delta','median'),elasticity_mean=('elasticity','mean'),available=('delta','count'),outside_01=('delta',lambda z:((z.dropna()<0)|(z.dropna()>1)).mean())).reset_index().rename(columns={'date':'segment'})
    delta.to_csv(dest/'delta_diagnostics.csv',index=False)
    info=dict(batch=batch,panel_sha256=hashlib.sha256((OUT/'panel.parquet').read_bytes()).hexdigest(),input_version=version,source_batch=latest['batch'],code_sha256=codehash(),attempts=len(attempts),max_reconciliation_error=max(v.reconciliation_error.abs().max() for v in daily_outputs.values()))
    (dest/'metadata.json').write_text(json.dumps(info,indent=2));shutil.copy2(OUT/'input_manifest.json',dest/'input_manifest.json')
    from cb_research.attribution_report import write_report
    write_report(dest,p,summary,regs,top,audit,info,delta)
    archive=dest/'reports';archive.mkdir()
    for report in REPORTS.glob('*.md'):shutil.copy2(report,archive/report.name)
    for filename in ['balance_field_audit.csv','balance_field_audit.json','balance_terminal_crosscheck.csv','optional_sources.json']:
        f=OUT/filename
        if f.exists():shutil.copy2(f,dest/filename)
    for f in ROOT.rglob('*.py'):
        if 'output' in f.relative_to(ROOT).parts or '.venv' in f.parts:continue
        to=dest/'source'/f.relative_to(ROOT);to.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,to)
    hashes={str(f.relative_to(dest)):hashlib.sha256(f.read_bytes()).hexdigest() for f in dest.rglob('*') if f.is_file()}
    (dest/'artifact_manifest.json').write_text(json.dumps(hashes,indent=2));verify_inputs()
    (OUT/'latest_attribution.json').write_text(json.dumps(info,indent=2))
    print('STAGE2 COMPLETE',json.dumps(info),flush=True)
    return info

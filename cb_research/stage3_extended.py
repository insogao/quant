"""Complete Stage 3 only: new DL / A in DL / B / bounded D / synthesis."""
import hashlib
import json
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
import duckdb
import numpy as np
import pandas as pd
from cb_research.config import ROOT, OUT, DATA
from cb_research.engine.core import Market, Spec
from cb_research.experiments import Registry, calibrate, metrics
from cb_research.costs import calibrate_costs
from cb_research.factors import features
from cb_research.revision_signals import light_credit
from cb_research.extended_signals import B_SIGNALS, attach_stock_signals, new_double_low, pool_signals, gap_signals
from cb_research.extended_analysis import b_diagnostics, gap_returns, d_diagnostics, incremental_metrics, gap_intraday, partial_diagnostics
from cb_research.factor_statistics import PERIODS, cscv_pbo
from cb_research.methods_revision import revised_dsr, expected_max_sharpe, dsr_probability, correlation_clusters, trial_census
from cb_research.stage3_revision import read_log, selection_matrix
from cb_research.sector_launch import load_stocks
from cb_research.stage3 import RISK_CODES, bond_pnl, tail_summary


def custom_execute(reg, spec, fn, role='stage3_gap_intraday'):
    row=dict(attempt_id=reg.batch+'_'+spec.name,batch=reg.batch,spec=asdict(spec),role=role,
             input_version=reg.version,derived_sha256=reg.derived,code_sha256=reg.code_hash,
             utc=datetime.now(timezone.utc).isoformat())
    reg.append(dict(row,status='started'))
    try:d,tr,pos=fn()
    except Exception as e:reg.append(dict(row,status='failed',error=repr(e)));raise
    dest=reg.dir/(spec.name+'.parquet');d.to_parquet(dest,index=False)
    tr.to_parquet(reg.dir/(spec.name+'_trades.parquet'),index=False)
    pos.to_parquet(reg.dir/(spec.name+'_positions.parquet'),index=False)
    reg.result[spec.name]=(d,tr,pos)
    for segment,(start,end) in PERIODS.items():reg.summary.append(dict(strategy=spec.name,segment=segment,**metrics(d[d.date.between(start,end)])))
    reg.append(dict(row,status='completed',metrics=metrics(d),artifact=str(dest.relative_to(ROOT)),artifact_sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    print(spec.name,metrics(d),flush=True)


def run_extended():
    from cb_research.audit import verify_inputs
    verify_inputs()
    revinfo=json.loads((OUT/'latest_revision.json').read_text());factorinfo=json.loads((OUT/'latest_stage3.json').read_text())
    baseinfo=json.loads((OUT/'latest_run.json').read_text());version=json.loads((OUT/'input_manifest.json').read_text())['version']
    if revinfo['source_batch']!=baseinfo['batch'] or revinfo['factor_batch']!=factorinfo['batch'] or revinfo['input_version']!=version:
        raise RuntimeError('Run matching base, A/C and revision before extended')
    rev=OUT/'runs'/revinfo['batch'];factor=OUT/'runs'/factorinfo['batch'];base=OUT/'runs'/baseinfo['batch']
    for name,expected in json.loads((rev/'derived_manifest.json').read_text()).items():
        if hashlib.sha256((OUT/name).read_bytes()).hexdigest()!=expected:raise RuntimeError('Derived mismatch '+name)
    p=pd.read_parquet(OUT/'panel.parquet');terms=pd.read_parquet(OUT/'terms.parquet');idx=pd.read_parquet(OUT/'index.parquet');v=pd.read_parquet(OUT/'vwap15.parquet')
    dates=pd.DatetimeIndex(idx.trading_date);codes=np.array(sorted(p.bond_code.unique()))
    slip,_=calibrate(p,dates,codes,v);costs,_=calibrate_costs(p,dates,codes,v)
    p=light_credit(features(p,dates));fp=pd.read_parquet(factor/'factor_panel.parquet')[['bond_code','trading_date','factor_a_main']]
    p=p.merge(fp,on=['bond_code','trading_date'],how='left',validate='1:1')
    c=duckdb.connect();source=c.sql(f"SELECT ZCODE bond_code,cast(DATE as date) trading_date,PUREBONDOR pure_premium_source,coalesce(FCLOSE,SWAPVALUE*(1+SWAPOR/100)) source_price,PUREBONDVALUE source_floor FROM read_parquet('{DATA}/eastmoney_valuation/*.parquet',union_by_name=true)").df();c.close()
    p=p.merge(source,on=['bond_code','trading_date'],how='left',validate='1:1')
    p=new_double_low(p);p=attach_stock_signals(p,load_stocks(dates),dates)
    for n in [20,50]:p=pool_signals(p,n,'factor_a_main',f'ap{n}')
    for col in B_SIGNALS:p=pool_signals(p,50,col,col)
    p=gap_signals(p,dates)
    p=gap_returns(p,dates,v)
    m=Market(p,dates,terms,v,slip,costs);reg=Registry(m);dest=reg.dir;before=read_log()
    def wide(col):return p.pivot(index='trading_date',columns='bond_code',values=col).reindex(index=dates,columns=codes).to_numpy(float)
    for col in ['ndl_rank','ndl_sum','ndl_common_dl','d_score','d_up_score',*[f'ap{n}_pool' for n in [20,50]],*[x+'_pool' for x in B_SIGNALS]]:m.signals[col]=wide(col)
    m.weight_multipliers={col:wide(col) for col in ['credit_half',*[f'ap{n}_tilt' for n in [20,50]],*[x+'_filter' for x in B_SIGNALS]]}
    ndlnames=[];anames=[];bnames=[];dnames=[];families={}
    # Two definitions, both prior; retain all versions rather than selecting a winner.
    for col in ['ndl_rank','ndl_sum']:
        for defense in ['', '_half']:
            names=[]
            for n in [20,50]:
                for freq in ['weekly','monthly']:
                    name=f'{col}{n}_{freq}{defense}';ndlnames.append(name);names.append(name)
                    reg.execute(Spec(name,kind='factor',n=n,frequency=freq,signal_column=col,
                        weight_column='credit_half' if defense else ''),record=True,role='stage3_new_dl')
            families[col+defense+'_top_frequency']=names
    # Availability control: conventional DL on the same source-observed universe.
    for n in [20,50]:
        for freq in ['weekly','monthly']:
            reg.execute(Spec(f'ndl_common_dl{n}_{freq}',kind='factor',n=n,frequency=freq,signal_column='ndl_common_dl'),role='stage3_new_dl_sensitivity')
    for mode in ['pool','tilt']:
        names=[]
        for n in [20,50]:
            for freq in ['weekly','monthly']:
                name=f'ap_{mode}{n}_{freq}';anames.append(name);names.append(name)
                kw=dict(kind='factor',signal_column=f'ap{n}_pool') if mode=='pool' else dict(weight_column=f'ap{n}_tilt')
                reg.execute(Spec(name,n=n,frequency=freq,**kw),record=True,role='stage3_a_in_pool')
        families['A_'+mode+'_top_frequency']=names
    for col in B_SIGNALS:
        for mode in ['pool','filter']:
            name=col+'_'+mode+'50_monthly';bnames.append(name)
            kw=dict(kind='factor',signal_column=col+'_pool') if mode=='pool' else dict(weight_column=col+'_filter')
            reg.execute(Spec(name,n=50,frequency='monthly',**kw),role='stage3_b_stock_mapping')
    # Open T information is stored at close T, then the ordinary engine executes
    # T+1. Override the T-close pool with conservative prior-close eligibility.
    old_eligible=m.eligible_bound.copy();m.eligible_bound=wide('d_eligible').astype(bool)
    for col in ['d_score','d_up_score']:
        names=[]
        for n in [20,50]:
            name=f'{col}_nextopen{n}';dnames.append(name);names.append(name)
            reg.execute(Spec(name,kind='factor',n=n,frequency='daily',signal_column=col),record=True,role='stage3_d_nextopen')
        families[col+'_nextopen_top']=names
    m.eligible_bound=old_eligible
    for n in [20,50]:
        name=f'd_vwap_intraday{n}';dnames.append(name)
        spec=Spec(name,kind='gap_intraday',n=n,frequency='daily',signal_column='d_score')
        custom_execute(reg,spec,lambda spec=spec:gap_intraday(m,p,v,spec))
    families['D_vwap_top']=[f'd_vwap_intraday{n}' for n in [20,50]]
    # Friction and fill stresses are nuisance checks, not alpha selection trials.
    for tag,stress in [('gross',dict(commission_bps=0,spread_mult=0,impact_k=0)),
                       ('cost10',dict(commission_bps=10)),('spread3',dict(spread_mult=3))]:
        m.eligible_bound=wide('d_eligible').astype(bool)
        reg.execute(Spec('d_score_nextopen50_'+tag,kind='factor',n=50,frequency='daily',signal_column='d_score',**stress),role='stage3_d_sensitivity')
        m.eligible_bound=old_eligible
        spec=Spec('d_vwap_intraday50_'+tag,kind='gap_intraday',n=50,frequency='daily',signal_column='d_score',**stress)
        custom_execute(reg,spec,lambda spec=spec:gap_intraday(m,p,v,spec),role='stage3_d_sensitivity')
    # Execution/quality sensitivities do not count as fresh strategy selections.
    sensitivity=[]
    for name,col,kw in [('ndl_rank50_monthly','ndl_rank',{}),('ap_pool50_monthly','ap50_pool',{}),
                         ('b_mom20_pool50_monthly','b_mom20_pool',{})]:
        for tag,stress in [('cost10',dict(commission_bps=10)),('spread3',dict(spread_mult=3)),('inclusive',dict(clean=False))]:
            usecol=col
            if tag=='inclusive':
                inclusive=p.assign(eligible_clean_bound=p.eligible_inclusive)
                if col=='ndl_rank':inclusive=new_double_low(inclusive)
                elif col=='ap50_pool':inclusive=pool_signals(inclusive,50,'factor_a_main','ap50')
                else:inclusive=pool_signals(inclusive,50,'b_mom20','b_mom20')
                usecol=col+'_inclusive'
                m.signals[usecol]=inclusive.pivot(index='trading_date',columns='bond_code',values=col).reindex(index=dates,columns=codes).to_numpy(float)
            s=Spec(name+'_'+tag,kind='factor',n=50,frequency='monthly',signal_column=usecol,**kw,**stress)
            reg.execute(s,role='stage3_extended_sensitivity');sensitivity.append(s.name)
    # Source publication lag is not proof of PIT; explicitly labelled sensitivity.
    p['ndl_rank_lag1']=np.nan
    for _,g in p.groupby('bond_code'):
        lag=g.set_index('trading_date').pure_premium_source.reindex(dates).shift(1)
        p.loc[g.index,'ndl_rank_lag1']=lag.reindex(g.trading_date).to_numpy()
    valid=p.eligible_clean_bound & p.ndl_rank_lag1.gt(-100)
    a=p.loc[valid];p.loc[valid,'ndl_rank_lag1']=a.groupby('trading_date').ndl_rank_lag1.rank(pct=True)+a.groupby('trading_date').premium_pct.rank(pct=True)
    p.loc[~valid,'ndl_rank_lag1']=np.nan;m.signals['ndl_rank_lag1']=wide('ndl_rank_lag1')
    reg.execute(Spec('ndl_rank50_monthly_lag1',kind='factor',n=50,frequency='monthly',signal_column='ndl_rank_lag1'),role='stage3_extended_sensitivity')
    # Preserve archived reference paths, and all revision metrics for the summary.
    perf=pd.concat([pd.read_csv(rev/'metrics.csv'),pd.DataFrame(reg.summary)],ignore_index=True).drop_duplicates(['strategy','segment'],keep='last')
    perf.to_csv(dest/'metrics.csv',index=False)
    results={name:d for name,(d,_,_) in reg.result.items()}
    reference_names=['index000832','equal_weekly_clean','dl50_monthly_clean',*[f'dl{n}_{f}_clean' for n in [20,50] for f in ['weekly','monthly']],
                     'c_half_dl50_monthly','a50_monthly_main','median_dl50_price_fixed_cash0']
    for name in dict.fromkeys(reference_names):
        origin=next((path for path in [rev,factor,base] if (path/(name+'.parquet')).exists()),None)
        if origin is None:raise FileNotFoundError(name)
        shutil.copy2(origin/(name+'.parquet'),dest/(name+'.parquet'));results[name]=pd.read_parquet(origin/(name+'.parquet'))
    increments=incremental_metrics(results,ndlnames+anames+bnames+dnames)
    increments.to_csv(dest/'incremental_metrics.csv',index=False)
    tails=[];exposures=[];contrib=[]
    for name in ndlnames+[f'dl{n}_{f}_clean' for n in [20,50] for f in ['weekly','monthly']]+['c_half_dl50_monthly']:
        if name in reg.result:d,tr,pos=reg.result[name]
        else:
            origin=base if name.startswith('dl') else rev
            d=results[name];tr=pd.read_parquet(origin/(name+'_trades.parquet'));pos=pd.read_parquet(origin/(name+'_positions.parquet'))
        detail=bond_pnl(m,d,tr,pos);tail,ct=tail_summary(d,detail,terms);tail['strategy']=name;tails.append(tail)
        ct=ct[ct.bond_code.isin(RISK_CODES)].copy();ct['strategy']=name;contrib.append(ct)
        pos=pos[pos.bond_code.isin(RISK_CODES)].merge(d[['date','nav']],on='date');pos['weight']=pos.value/pos.nav
        for seg,(start,end) in PERIODS.items():
            z=pos[pos.date.between(start,end)]
            for code in RISK_CODES:
                a=z[z.bond_code.eq(code)]
                exposures.append(dict(strategy=name,segment=seg,bond_code=code,credit_name=RISK_CODES[code],
                    held_days=a.date.nunique(),max_weight=a.weight.max() if len(a) else 0.,
                    mean_calendar_weight=a.weight.sum()/d.date.between(start,end).sum()))
    pd.concat(tails).to_csv(dest/'credit_tail.csv',index=False);pd.DataFrame(exposures).to_csv(dest/'new_dl_credit_exposure.csv',index=False)
    pd.concat(contrib).to_csv(dest/'new_dl_credit_contributions.csv',index=False)
    # All diagnostics have operation records, never selection counts.
    def diagnostic(name,fn):
        row=dict(attempt_id=reg.batch+'_'+name,batch=reg.batch,role='stage3_extended_diagnostic',name=name,spec=dict(prior=True),input_version=version,code_sha256=reg.code_hash)
        reg.append(dict(row,status='started'))
        try:out=fn()
        except Exception as error:reg.append(dict(row,status='failed',error=repr(error)));raise
        reg.append(dict(row,status='completed'));return out
    for prefix,fn in [('b',lambda:b_diagnostics(p,dates)),('d',lambda:d_diagnostics(p))]:
        for suffix,frame in zip(['ic','quintiles','daily'],diagnostic(prefix+'_diagnostics',fn)):
            frame.to_csv(dest/(prefix+'_'+suffix+'.csv'),index=False)
    for family in ['B','D']:
        part,partdaily=diagnostic(family.lower()+'_partial',lambda family=family:partial_diagnostics(p,dates,family))
        part.to_csv(dest/(family.lower()+'_partial_ic.csv'),index=False);partdaily.to_csv(dest/(family.lower()+'_partial_daily.csv'),index=False)
    coverage=[]
    for seg,(start,end) in PERIODS.items():
        a=p[p.trading_date.between(start,end)];e=a[a.eligible_clean_bound]
        sourcecalc=(e.source_price/e.source_floor-1)*100
        later=a[a.trading_date.ge('2024-07-01') & a.d_eligible]
        obs=later.d_vwap_observed.notna()
        coverage.append(dict(segment=seg,bond_days=len(a),eligible_days=len(e),pure_coverage=e.pure_premium_source.notna().mean(),
            pure_identity_max_error=(e.pure_premium_source-sourcecalc).abs().max(),pure_repriced_difference_median=(e.pure_premium_source-(e.close/e.source_floor-1)*100).abs().median(),
            b_coverage=e.b_mom20.notna().mean(),b_vol_coverage=e.b_vol60.notna().mean(),d_signal_days=int(a.d_eligible.sum()),
            d_vwap_observed=int(obs.sum()),d_vwap_eligible=len(later),d_vwap_coverage=obs.mean(),
            d_no_close_given_signal=int((a.d_eligible & a.close.isna()).sum())))
    pd.DataFrame(coverage).to_csv(dest/'extended_coverage.csv',index=False)
    yearly=[]
    for year,g in p[p.trading_date.ge('2024-07-01') & p.d_eligible].groupby(p.trading_date.dt.year):
        yearly.append(dict(year=int(year),open_signal_bond_days=len(g),vwap_observed=int(g.d_vwap_observed.notna().sum()),vwap_coverage=g.d_vwap_observed.notna().mean()))
    pd.DataFrame(yearly).to_csv(dest/'d_vwap_year.csv',index=False)
    p[['bond_code','trading_date','pure_premium_source','ndl_rank','ndl_sum','factor_a_main',*B_SIGNALS,'b_delta','b_elasticity','s_gap',
       'd_gap_b','d_u','d_eligible','d_premium_lag','d_parity_lag','d_delta_lag']].to_parquet(dest/'extended_factor_panel.parquet',index=False)
    # Explicit family PBO, never pool unrelated economic hypotheses.
    pbos=[]
    for family,names in families.items():
        # VWAP D is evaluated solely in its valid research era, not 4.5y zero-padding.
        r=pd.DataFrame({name:results[name].set_index('date').ret for name in names})
        if family=='D_vwap_top':r=r.loc['2024-07-01':]
        splits=cscv_pbo(r);splits.to_csv(dest/(family+'_pbo_splits.csv'),index=False)
        pbos.append(dict(family=family,candidates=';'.join(names),candidates_n=len(names),PBO=splits.overfit.mean() if len(splits) else np.nan,splits=len(splits)))
    pd.concat([pd.read_csv(rev/'revised_pbo.csv'),pd.DataFrame(pbos)],ignore_index=True).to_csv(dest/'revised_pbo.csv',index=False)
    audit,matrix=selection_matrix(read_log());audit.to_csv(dest/'attempt_census.csv',index=False);matrix.to_parquet(dest/'selection_returns.parquet')
    # Recompute the current correction for all prior selection paths as well.
    for name in matrix:
        if name not in results:
            results[name]=pd.DataFrame({'date':matrix.index,'ret':matrix[name].to_numpy()})
    dsr,clusters,ci,cr=revised_dsr(results,matrix,read_log())
    # Opening-window D has a shorter supported history: do not inflate its DSR
    # sample length with unavailable pre-2024-07 cash days.
    for name in [f'd_vwap_intraday{n}' for n in [20,50]]:
        z=results[name];row=dsr.strategy.eq(name);threshold=dsr.loc[row,'benchmark_daily_sharpe'].iloc[0]
        dsr.loc[row,'DSR_effective_iid']=dsr_probability(z.loc[z.date.ge('2024-07-01'),'ret'],threshold)[0]
    dsr.to_csv(dest/'revised_dsr.csv',index=False);clusters.to_csv(dest/'selection_clusters.csv',index=False);cr.to_parquet(dest/'cluster_returns.parquet')
    cluster_sensitivity=[]
    scenarios={'full_calendar':matrix,'common_2024_07':matrix.loc['2024-07-01':],
               'exclude_sparse_D_vwap':matrix[[name for name in matrix if not name.startswith('d_vwap_intraday')]]}
    major=['dl50_monthly_clean','ndl_rank50_monthly','ap_tilt50_monthly','b_vol60_pool50_monthly']
    for sample,returns in scenarios.items():
        mem,diag,_=correlation_clusters(returns)
        threshold=expected_max_sharpe(diag['N_eff'],diag['cluster_daily_sharpe_variance'])
        mem.to_csv(dest/('clusters_'+sample+'.csv'),index=False)
        for name in major:
            rr=results[name].set_index('date').ret.reindex(returns.index)
            cluster_sensitivity.append(dict(sample=sample,strategy=name,**diag,days=len(returns),
                                           DSR_iid=dsr_probability(rr,threshold)[0]))
    pd.DataFrame(cluster_sensitivity).to_csv(dest/'extended_cluster_sensitivity.csv',index=False)
    extra_n=revinfo.get('sector_unmapped_definitions',3)
    conserv=[]
    threshold=expected_max_sharpe(ci['N_eff']+extra_n,ci['cluster_daily_sharpe_variance'])
    for name,d in results.items():
        rr=d.loc[d.date.ge('2024-07-01'),'ret'] if name.startswith('d_vwap_intraday') else d.ret
        conserv.append(dict(strategy=name,N_eff_plus_unmapped=ci['N_eff']+extra_n,DSR_iid=dsr_probability(rr,threshold)[0]))
    pd.DataFrame(conserv).to_csv(dest/'dsr_unmapped_sensitivity.csv',index=False)
    # Also give supported-era portfolio metrics; ALL/S1/S2 cash padding is
    # retained for common-calendar comparison only, not advertised as evidence.
    pd.DataFrame([dict(strategy=name,sample='2024-07 onward',**metrics(results[name][results[name].date.ge('2024-07-01')]))
                  for name in dnames]).to_csv(dest/'d_supported_era_metrics.csv',index=False)
    info=dict(batch=reg.batch,stage='stage3_extended',source_batch=baseinfo['batch'],factor_batch=factorinfo['batch'],revision_batch=revinfo['batch'],
        input_version=version,panel_sha256=reg.derived['panel.parquet'],code_sha256=reg.code_hash,**ci,
        selection_added=ci['N_selection']-revinfo['N_selection'],new_unique_selections_this_execution=ci['N_selection']-len(trial_census(before)[1]),sector_unmapped_definitions=extra_n,
        previous_N_eff=revinfo['N_eff'],cluster_sizes={str(k):int(v) for k,v in clusters.groupby('cluster').size().items()},
        new_started=sum(x.get('status')=='started' for x in read_log())-sum(x.get('status')=='started' for x in before),
        stopped_at='Stage3 complete; Stage4 not implemented')
    (dest/'metadata.json').write_text(json.dumps(info,indent=2));shutil.copy2(OUT/'input_manifest.json',dest/'input_manifest.json')
    from cb_research.extended_reports import write_extended_reports
    write_extended_reports(dest,info,perf,ndlnames,anames,bnames,dnames)
    verify_inputs()
    hashes={str(f.relative_to(dest)):hashlib.sha256(f.read_bytes()).hexdigest() for f in dest.rglob('*') if f.is_file()}
    (dest/'artifact_manifest.json').write_text(json.dumps(hashes,indent=2));(OUT/'latest_extended.json').write_text(json.dumps(info,indent=2))
    print('EXTENDED COMPLETE',json.dumps(info),flush=True);return info

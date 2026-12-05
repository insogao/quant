"""Stage 1 only. Every run is registered BEFORE execution; completed outputs persist.
No parameters are selected to maximize returns. Diagnostic leaks are never investable.
"""
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,uuid,platform,sys
import numpy as np
import pandas as pd
from scipy import stats
from cb_research.config import *
from cb_research.engine.core import Market,Spec,run
from cb_research.costs import calibrate_costs


def metrics(d):
    r=d.ret.to_numpy();n=len(r)
    if not n:return {}
    wealth=np.r_[1,np.cumprod(1+r)]
    vol=np.std(r,ddof=1)*np.sqrt(252)
    return dict(annual_return=wealth[-1]**(252/n)-1,volatility=vol,sharpe=np.mean(r)*252/vol if vol>1e-12 else 0,
        max_drawdown=float(np.min(wealth/np.maximum.accumulate(wealth)-1)),turnover=d.turnover.sum()*252/n,
        unfilled_ratio=d.unfilled.sum()/d.requested.sum() if d.requested.sum()>0 else 0,
        total_return=wealth[-1]-1,days=n,cost=d.cost.sum(),fallback_ratio=d.open_fallback_orders.sum()/d.executed_orders.sum() if d.executed_orders.sum() else 0,
        exit_pnl=d.exit_pnl.sum(),max_stale_weight=(d.stale_value/d.nav).max(),
        mean_stale_weight=(d.stale_value/d.nav).mean(),cost_drag=(d.cost/d.nav.shift(1).fillna(d.nav.iloc[0])).sum()*252/n,
        **{'unfilled_'+k+'_ratio':(d['unfilled_'+k].sum()/d.requested.sum() if d.requested.sum()>0 else 0) for k in ['no_quote','zero_capacity','capacity','cash','closed','position','sell_side','buy_side'] if 'unfilled_'+k in d})

def codehash():
    h=hashlib.sha256()
    for p in sorted(ROOT.rglob('*.py')):
        if '.venv' not in p.parts and '__pycache__' not in p.parts and 'output' not in p.relative_to(ROOT).parts:h.update(str(p.relative_to(ROOT)).encode());h.update(p.read_bytes())
    return h.hexdigest()

def calibrate(p,dates,codes,v):
    x=p[['bond_code','trading_date','open','amount_model']].merge(v[v.valid_vwap][['bond_code','trading_date','vwap15']],on=['bond_code','trading_date'])
    x['abs_difference_bps']=(x.vwap15/x.open-1).abs()*1e4
    x['signed_difference_bps']=(x.vwap15/x.open-1)*1e4
    x['bin']=pd.cut(x.amount_model,[0,1e7,5e7,np.inf],labels=['<1000万','1000-5000万','>=5000万'])
    summary=x.groupby('bin',observed=False).agg(n=('abs_difference_bps','size'),median_abs_bps=('abs_difference_bps','median'),p90_abs_bps=('abs_difference_bps',lambda a:a.quantile(.9)),median_signed_bps=('signed_difference_bps','median'))
    summary.to_csv(OUT/'slippage_calibration.csv')
    # Ex-post requested calibration: explicit execution nuisance assumption; no alpha tuning.
    # Signal-day liquidity determines bin, never tomorrow's liquidity.
    bins=p[['trading_date','bond_code','amount_model']].pivot(index='trading_date',columns='bond_code',values='amount_model').reindex(index=dates,columns=codes).shift(1)
    a=bins.to_numpy();slip=np.full(a.shape,10/1e4)
    for label,mask in [('<1000万',a<1e7),('1000-5000万',(a>=1e7)&(a<5e7)),('>=5000万',a>=5e7)]:
        val=summary.loc[label,'median_abs_bps'];slip[mask]=max(float(val),1)/1e4 if np.isfinite(val) else 10/1e4
    return slip,summary

class Registry:
    def __init__(self,market):
        self.market=market;self.result={};self.summary=[]
        self.version=json.loads((OUT/'input_manifest.json').read_text())['version'];self.code_hash=codehash()
        self.batch=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:6]
        self.dir=OUT/'runs'/self.batch;self.dir.mkdir(parents=True)
        self.log=ROOT/'research_log'/'attempts.jsonl'
        import shutil
        for src in ROOT.rglob('*.py'):
            if '.venv' in src.parts or 'output' in src.relative_to(ROOT).parts:continue
            dest=self.dir/'source'/src.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
        derived={}
        for name in ['panel.parquet','terms.parquet','index.parquet','vwap15.parquet']:
            derived[name]=hashlib.sha256((OUT/name).read_bytes()).hexdigest()
        self.derived=derived
        (self.dir/'derived_manifest.json').write_text(json.dumps(derived,indent=2))
    def append(self,row):
        with self.log.open('a') as f:f.write(json.dumps(row,default=str,ensure_ascii=False)+'\n')
    def execute(self,s,record=False,role='baseline'):
        ident=self.batch+'_'+s.name
        base=dict(attempt_id=ident,batch=self.batch,spec=asdict(s),role=role,input_version=self.version,derived_sha256=self.derived,code_sha256=self.code_hash,utc=datetime.now(timezone.utc).isoformat())
        self.append(dict(base,status='started'))
        try:d,tr,pos=run(self.market,s,record=record)
        except Exception as e:self.append(dict(base,status='failed',error=repr(e)));raise
        dest=self.dir/(s.name+'.parquet');d.to_parquet(dest,index=False)
        if record:tr.to_parquet(self.dir/(s.name+'_trades.parquet'),index=False);pos.to_parquet(self.dir/(s.name+'_positions.parquet'),index=False)
        for seg,(start,end) in {'ALL':(START,END),**SEGMENTS}.items():
            mm=metrics(d[d.date.between(start,end)]);self.summary.append(dict(strategy=s.name,segment=seg,**mm))
        from cb_research.methods_revision import attempt_category, selection_key
        completed=dict(base,status='completed',metrics=metrics(d),artifact=str(dest.relative_to(ROOT)),artifact_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
        completed['attempt_category']=attempt_category(completed)
        completed['selection_key']=selection_key(completed) if completed['attempt_category']=='strategy_selection' else None
        self.append(completed)
        self.result[s.name]=(d,tr,pos)
        print(s.name,metrics(d),flush=True)
        return d,tr,pos

# Original engine (pre-revision-01) and isolation variants. 'orig' reproduces batch 20261127T110927_80d1f0.
ORIG=dict(cost_model='abs_median',buy_scaling='code_order',size_on_tradable=False,stale_rule='mark')
NEWCOST_ORIGEXEC=dict(cost_model='spread',buy_scaling='code_order',size_on_tradable=False,stale_rule='mark')
STRESS=dict(cost_model='abs_median')
MAIN_CLEAN=[('equal_weekly_clean',dict(kind='equal')),('dl20_weekly_clean',dict(n=20)),('dl20_monthly_clean',dict(n=20,frequency='monthly')),
            ('dl50_weekly_clean',dict(n=50)),('dl50_monthly_clean',dict(n=50,frequency='monthly'))]

def experiments():
    p=pd.read_parquet(OUT/'panel.parquet');t=pd.read_parquet(OUT/'terms.parquet');idx=pd.read_parquet(OUT/'index.parquet');v=pd.read_parquet(OUT/'vwap15.parquet')
    dates=pd.DatetimeIndex(idx.trading_date);codes=np.array(sorted(p.bond_code.unique()))
    slip,cal=calibrate(p,dates,codes,v);costs,cost_table=calibrate_costs(p,dates,codes,v)
    m=Market(p,dates,t,v,slip,costs);reg=Registry(m)
    for clean in [True,False]:
        suffix='clean' if clean else 'inclusive'
        reg.execute(Spec('equal_weekly_'+suffix,kind='equal',frequency='weekly',clean=clean),record=clean)
        for n in [20,50]:
            for f in ['weekly','monthly']:
                reg.execute(Spec(f'dl{n}_{f}_{suffix}',n=n,frequency=f,clean=clean),record=clean)
    # Cost, liquidity assumptions and forced-redemption switch: fixed, predeclared sensitivity grid.
    for bps in [0,10,30]:
        reg.execute(Spec(f'dl20_weekly_cost{bps}',commission_bps=bps,extra_slip_bps=0))
    for capital in [100_000_000]:
        reg.execute(Spec('dl20_weekly_capital100m',capital=capital))
    reg.execute(Spec('dl20_weekly_observed_amount',amount_mode='observed'))
    reg.execute(Spec('equal_weekly_observed_amount',kind='equal',amount_mode='observed'))
    reg.execute(Spec('dl20_weekly_exclude_announced',exclude_announced=True))
    reg.execute(Spec('dl20_weekly_hold_redemption',exit_policy='hold_redemption'))
    reg.execute(Spec('equal_weekly_gross',kind='equal',commission_bps=0,impact_k=0,spread_mult=0),role='random_control')
    for seed in range(20):
        reg.execute(Spec(f'random50_seed{seed}',kind='random',n=50,seed=seed),role='random_control')
    reg.execute(Spec('timing_diagnostic_normal',kind='diagnostic_winner',frequency='daily'),role='noninvestable_timing_test')
    reg.execute(Spec('timing_diagnostic_future',kind='diagnostic_winner',frequency='daily',timing='advanced'),role='noninvestable_timing_test')
    reg.execute(Spec('dl20_weekly_advanced',timing='advanced'),role='noninvestable_timing_test')
    # Revision 01: predeclared comparison grid (no parameter is chosen by return).
    for tag,over in [('orig',ORIG),('newcost_origexec',NEWCOST_ORIGEXEC),('stress_absmedian',STRESS)]:
        for name,kw in MAIN_CLEAN:reg.execute(Spec(f'{name}__{tag}',**kw,**over),role='revision_comparison')
        for seed in range(20):reg.execute(Spec(f'random50_seed{seed}__{tag}',kind='random',n=50,seed=seed,**over),role='revision_comparison')
    for name,kw in MAIN_CLEAN:
        reg.execute(Spec(f'{name}__carry5',**kw,carry_days=5),role='revision_carry')
        reg.execute(Spec(f'{name}__stale_presumed20',**kw,stale_rule='presumed_exit'),role='revision_stale',record=True)
        reg.execute(Spec(f'{name}__stale_presumed60',**kw,stale_rule='presumed_exit',stale_days=60),role='revision_stale')
        reg.execute(Spec(f'{name}__stale_haircut20',**kw,stale_rule='haircut_exit',stale_haircut=0.2),role='revision_stale')
        reg.execute(Spec(f'{name}__stale_writeoff',**kw,stale_rule='haircut_exit',stale_haircut=1.0),role='revision_stale')
    for name,kw in [MAIN_CLEAN[0],MAIN_CLEAN[1]]:
        for k in [0.5,2.0,5.0]:reg.execute(Spec(f'{name}__impact_k{k:g}',**kw,impact_k=k),role='revision_cost_sensitivity')
        reg.execute(Spec(f'{name}__spread_x3',**kw,spread_mult=3.0),role='revision_cost_sensitivity')
    for k in [0.5,2.0,5.0]:reg.execute(Spec(f'dl20_weekly_capital100m__impact_k{k:g}',capital=100_000_000,impact_k=k),role='revision_cost_sensitivity')
    # Index returns at actual close; first return zero to match initial cash date.
    ind=pd.DataFrame(dict(date=dates,ret=idx.close.pct_change().fillna(0),turnover=0,requested=0,filled=0,unfilled=0,cost=0,open_fallback_orders=0,executed_orders=0,exit_pnl=0,stale_value=0,nav=idx.close/idx.close.iloc[0]))
    ind.to_parquet(reg.dir/'index000832.parquet',index=False);reg.result['index000832']=(ind,pd.DataFrame(),pd.DataFrame())
    for seg,(start,end) in {'ALL':(START,END),**SEGMENTS}.items():reg.summary.append(dict(strategy='index000832',segment=seg,**metrics(ind[ind.date.between(start,end)])))
    summary=pd.DataFrame(reg.summary);summary.to_csv(OUT/'metrics.csv',index=False)
    summary.to_csv(reg.dir/'metrics.csv',index=False)
    (OUT/'latest_run.json').write_text(json.dumps(dict(batch=reg.batch,attempts=len(reg.result)-1,input_version=reg.version,code_sha256=reg.code_hash,python=sys.version,platform=platform.platform()),indent=2))
    from cb_research.reporting import reports
    reports(p,t,idx,v,reg,summary,cost_table)
    from cb_research.revision import revision_report
    revision_report(p,t,idx,v,reg,summary,cal,cost_table)

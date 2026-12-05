"""Pure computations shared by historical confirmation and discovery replay."""
import os
for k in ('POLARS_MAX_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k] = '1'
import ast
import datetime as dt
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research_reframe'
CUTOFF = dt.date(2026,10,1)
CU = .05922377109527588
INTRADAY = ['bars','open30','close30','morning','afternoon','min_skew','rv','down_share','pv_corr','open_volume_share','close_volume_share','mdd','mup']

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def stats(values):
    x=np.asarray(values,float); x=x[np.isfinite(x)]; n=len(x)
    if n<3: return dict(days=n,mean=None,t=None,p=1.,ci_low=None,ci_high=None)
    u=x-x.mean(); v=u@u/n
    for k in range(1,min(6,n-1)+1): v+=2*(1-k/7)*(u[k:]@u[:-k]/n)
    se=np.sqrt(max(v,1e-20)/n); t=float(x.mean()/se)
    return dict(days=n,mean=float(x.mean()),t=t,p=float(norm.sf(t)),ci_low=float(x.mean()-1.959963984540054*se),ci_high=float(x.mean()+1.959963984540054*se))

def holm(p):
    order=np.argsort(p); out=np.ones(len(p)); prev=0.
    for i,j in enumerate(order): prev=max(prev,(len(p)-i)*p[j]); out[j]=min(1.,prev)
    return out

def net(pin,pout,si,ai,so,ao):
    def fee(v,p,s,a):
        s=np.where(np.isfinite(s),s,.02); a=np.where(np.isfinite(a)&(a>0),a,1e7)
        return np.maximum(5.,v*.0001)+v*np.maximum(.0001,.0005/p)+v*np.minimum(.1,np.maximum(s,0)*np.sqrt(v/a))
    gross=pout/pin-1; vs=20000*(1+gross)
    return (vs-fee(vs,pout,so,ao))/(20000+fee(20000,pin,si,ai))-1

def trades(x,h):
    q=x.copy(); ok=~((pd.to_datetime(q.date)>=pd.Timestamp('2022-08-01')) & (q.close>=np.round(q.prev_close*1.2,3)-.0005))
    q=q.loc[ok].copy()
    q['net']=net(q.close.to_numpy(float),q[f'close{h}'].to_numpy(float),q.sig.to_numpy(float),q.adv.to_numpy(float),q[f'sig{h}'].to_numpy(float),q[f'adv{h}'].to_numpy(float))
    return q

def daily(t): return t.loc[np.isfinite(t.net)].groupby('date').net.mean().sort_index()

def s1_select(x,discovery=False):
    mask=(x.sret>=.7*x.rate-1e-9)&(x.sret<.9*x.rate-1e-9)&~x.sealed_up
    if discovery:
        keys=set(zip(x.loc[x.sealed_up,'date'],x.loc[x.sealed_up,'board']))
        mask &= np.array([k in keys for k in zip(x.date,x.board)])
    return trades(x.loc[mask],1)

def s5_events(x,panel):
    """Execute the frozen S5a signal/peer block verbatim, without its I/O or tests.

    The AST boundary stops before the nested trades function. Matrix ordering,
    float32 arithmetic, monthly top20 and historical sigma match discovery.
    """
    q=panel.select('date','symbol',((pl.col('ret1')-pl.col('market_ret')).cast(pl.Float32)).alias('e'))
    dates=q['date'].unique().sort().to_list(); syms=q['symbol'].unique().sort().to_list()
    di={d:i for i,d in enumerate(dates)}; si={s:i for i,s in enumerate(syms)}
    M=np.full((len(dates),len(syms)),np.nan,np.float32)
    M[np.array([di[d] for d in q['date'].to_list()]),np.array([si[s] for s in q['symbol'].to_list()])]=q['e'].to_numpy()
    tree=ast.parse((OUT/'s5/s5a_daily.py').read_text(encoding='utf8'))
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    begin=next(i for i,n in enumerate(main.body) if isinstance(n,ast.Assign) and any(isinstance(z,ast.Name) and z.id=='xp' for z in n.targets))
    end=next(i for i,n in enumerate(main.body) if isinstance(n,ast.FunctionDef) and n.name=='trades')
    ns=dict(np=np,pd=pd,pl=pl,x=x,M=M,dates=dates,syms=syms,di=di,si=si)
    exec(compile(ast.Module(body=main.body[begin:end],type_ignores=[]),'frozen_s5_signal','exec'),ns)
    return ns['ev']

def stock_days(p,historical=False):
    p=p.sort(['symbol','date']); code=pl.col('symbol').str.slice(0,3)
    p=p.with_columns(pl.when(code.is_in(['688','689'])).then(pl.lit('STAR')).when(code.is_in(['300','301'])).then(pl.lit('CN')).otherwise(pl.lit('MAIN')).alias('board'),
        (pl.col('prev_close').cast(pl.Float64)*pl.col('factor').shift(1).over('symbol').cast(pl.Float64)/pl.col('factor').cast(pl.Float64)).alias('ref'),pl.col('date').cum_count().over('symbol').alias('age'),pl.col('date').min().over('symbol').alias('fd'))
    p=p.with_columns(pl.when((pl.col('board')=='STAR')|((pl.col('board')=='CN')&(pl.col('date')>=dt.date(2020,8,24)))).then(.2).otherwise(.1).alias('rate'))
    p=p.with_columns(((pl.col('ref')*(1+pl.col('rate'))*100+.500000001).floor()/100).alias('U'),((pl.col('ref')*(1-pl.col('rate'))*100+.500000001).floor()/100).alias('Dn'))
    quality=pl.col('amount')>0
    if not historical: quality=quality & (pl.col('bars')>=200)
    if historical: quality=quality & ~((pl.col('board')=='STAR')&(pl.col('age')<=5))
    p=p.with_columns((quality&~pl.col('suspect_action')&pl.col('ref').is_not_null()&((pl.col('fd')==dt.date(2020,1,2))|(pl.col('age')>=5))).alias('s_elig'),(pl.col('close').cast(pl.Float64)/pl.col('ref')-1).alias('sret'),((pl.col('close').cast(pl.Float64)-pl.col('U')).abs()<.0051).alias('sealed_up'))
    return p.select('symbol','date','board','rate','ref','U','Dn','close','sret','sealed_up','s_elig').rename({'symbol':'stock','close':'stock_close'})

def audit_models():
    rows=[]
    for path in sorted((OUT/'models_v2').glob('*hold_resid5.npz')):
        features=np.load(path,allow_pickle=False)['features'].tolist()
        missing=[c for c in features if c in INTRADAY or c.startswith('rv_')]
        row=dict(path=str(path.relative_to(ROOT)),sha256=digest(path),features=features,missing_intraday=missing,daily_only=not missing)
        booster=path.with_suffix('.txt')
        if booster.exists(): row.update(booster=str(booster.relative_to(ROOT)),booster_sha256=digest(booster))
        rows.append(row)
    if any(r['daily_only'] for r in rows): raise RuntimeError('New daily-only model found: requires a new frozen protocol before use')
    return rows

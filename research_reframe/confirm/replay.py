"""Discovery-only replay. Never opens historical QDC or sealed sources."""
import sys, json, gc
from pathlib import Path
from .core import *

def compare(rows,name,observed,expected,mean_key='daily_mean',trade_mean=None):
    for metric,key in [('mean',mean_key),('t','hac_t')]:
        value=observed['mean' if metric=='mean' else 't']; reference=float(expected[key])
        assert np.isclose(value,reference,rtol=1e-8,atol=1e-10),(name,metric,value,reference)
        rows.append(dict(rule=name,metric=metric,actual=value,reference=reference,error=value-reference))
    if trade_mean is not None:
        reference=float(expected['mean']); assert np.isclose(trade_mean,reference,rtol=1e-8,atol=1e-10)
        rows.append(dict(rule=name,metric='trade_mean',actual=trade_mean,reference=reference,error=trade_mean-reference))

def cb_replay():
    sys.path.insert(0,str(OUT/'s1')); import s1_daily
    x=pl.read_parquet(OUT/'data/s1/bond_stock_days.parquet').filter(pl.col('date')<CUTOFF)
    rows=[]; original=pd.read_csv(OUT/'data/s1/h1_tests.csv')
    t=s1_select(x.to_pandas(),discovery=True)
    for reg in ['ALL','pre','post']:
        z=t if reg=='ALL' else t[(pd.to_datetime(t.date)<pd.Timestamp('2022-08-01'))==(reg=='pre')]
        ref=original[(original['set']=='control')&(original.regime==reg)&(original['exit']=='T+1close')&(original.cost=='net')].iloc[0]
        compare(rows,'S1-L '+reg,stats(daily(z)),ref,trade_mean=float(z.net.mean()))
    del t
    b,_,_=s1_daily.bond_panel(); b=b.sort(['symbol','date'])
    b=b.with_columns([pl.col(c).shift(-3).over('symbol').alias(c+'3') for c in ['close','sig','adv']])
    x=x.join(b.select('symbol','date','close3','sig3','adv3'),on=['symbol','date'],how='left'); del b; gc.collect()
    panel=pl.scan_parquet(OUT/'data/panel.parquet').filter(pl.col('date')<CUTOFF).select('date','symbol','ret1','market_ret').collect()
    ev=s5_events(x,panel); e=trades(ev,3)
    ref=pd.read_csv(OUT/'data/s5/s5a_tests.csv'); pair=pd.read_csv(OUT/'data/s5/s5a_pairs.csv')
    for group in ['event','systematic','idiosyncratic']:
        z=e if group=='event' else e[e['split']==group]
        r=ref[(ref['set']==group)&(ref.regime=='ALL')&(ref.h==3)].iloc[0]
        compare(rows,'S5 '+group,stats(daily(z)),r,trade_mean=float(z.net.mean()))
    sy=daily(e[e['split']=='systematic']); idi=daily(e[e['split']=='idiosyncratic'])
    r=pair[(pair.comparison=='systematic_minus_idiosyncratic')&(pair.regime=='ALL')&(pair.h==3)].iloc[0]
    compare(rows,'S5 systematic - idiosyncratic',stats((sy-idi).dropna()),r,'mean')
    return rows

def s4_replay():
    sys.path.insert(0,str(OUT/'s4')); import s4o_overlay as old
    from research_reframe.decision_v2 import prepare_market,Policy
    u=old.u_events(); ref_u=pl.read_parquet(OUT/'data/s4o/u_events.parquet')
    assert len(u.join(ref_u,on=['symbol','date'],how='anti'))==0 and len(u)==len(ref_u)
    cols=['date','symbol','day_id','open','high','low','close','factor','vol20','size_proxy','amount','prev_close','suspect_action']
    mkt=pl.scan_parquet(OUT/'data/panel.parquet').filter((pl.col('date')<CUTOFF)&(pl.col('date')>=dt.date(2021,11,1))).select(cols).collect()
    pred=pl.concat([pl.read_parquet(f).filter(pl.col('date')<CUTOFF) for f in sorted((OUT/'data/p0/l3_predictions').glob('*_L3Rank_hold_resid5.parquet'))])
    prepared=prepare_market(mkt); _,sid,_=prepared
    did=dict(mkt.select('date','day_id').unique().iter_rows()); ud={}
    for symbol,date,day_id in u.select('symbol','date','day_id').iter_rows():
        if symbol in sid: ud.setdefault(day_id,set()).add(sid[symbol])
    block={pd.Timestamp(d):set().union(*(ud.get(i,set()) for i in range(did[d]-19,did[d]+1))) for d in pred['date'].unique().to_list()}
    engine=old.engine(); results={}
    for name,blocks in [('control',{}),('K20',block)]:
        engine.BLOCK=blocks
        d,_,_=engine.run_ledger(mkt,pred,Policy(n=50,h=5,structure='single',buffer=True,costfree=False,stale_days=None,lots=True,block_opening_limit=True),prepared,record=False)
        results[name]=d.set_index('date').return_
    ref=pd.read_csv(OUT/'data/s4o/tests.csv'); r=ref[(ref.K==20)&(ref.valuation=='carry')].iloc[0]
    rows=[]; compare(rows,'S4-O K20 carry',stats((results['K20']-results['control']).dropna()),r,'mean_daily_excess')
    return rows

def main():
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('part',choices=['cb','s4']); p.add_argument('--output',required=True); a=p.parse_args()
    from research_reframe.p0.common import watchdog,peak_gib
    watchdog(limit=3.7*2**30)
    rows=cb_replay() if a.part=='cb' else s4_replay()
    with Path(a.output).open('x',encoding='utf8') as f: json.dump(dict(rows=rows,peak_gib=peak_gib()),f,indent=2)
    print(json.dumps(rows,indent=2))

if __name__=='__main__': main()

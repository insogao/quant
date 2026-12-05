"""Optional local adapters. Candidates retain provenance and never become verified facts.
New sources are read only, hashed by build.freeze, and absent sources leave explicit flags.
"""
import json
import numpy as np
import pandas as pd
from cb_research.config import DATA, OUT

OPTIONAL_PATTERNS = ['eastmoney_valuation/*.parquet', 'stock_adjustment_factors/*.parquet',
 'parquet/stock_daily/**/*.parquet', 'exit_sources/verified_exit_facts.csv',
 'exit_sources/jisilu_delisted_snapshot.parquet', 'exit_sources/neeq/*.parquet', 'exit_sources/neeq/code_mapping_evidence.csv',
 'exit_sources/eastmoney_daily/*.parquet', 'research_inputs/*.parquet',
 'parquet/industry_membership/**/*.parquet']


def enrich_terms(terms):
    f = DATA/'exit_sources/verified_exit_facts.csv'
    if not f.exists(): return terms
    facts = pd.read_csv(f, dtype={'bond_code': str})
    # Retrospective collection is allowed only for independently evidenced facts whose
    # disclosure preceded the last session. Other fields are diagnostic, not settlement.
    last = facts[facts.fact_type.eq('last_trading_date')].copy()
    last['last_trading_date'] = pd.to_datetime(last.fact_value, errors='coerce')
    last['last_trading_known_by'] = pd.to_datetime(last.known_by_date, errors='coerce')
    last = last[last.last_trading_known_by.le(last.last_trading_date)]
    terms = terms.merge(last[['bond_code','last_trading_date','last_trading_known_by']].drop_duplicates('bond_code'), on='bond_code', how='left')
    # Only a known endpoint can extend a missing/incorrect terms endpoint.
    terms['effective_exit'] = terms.last_trading_date.fillna(terms.effective_exit)
    return terms


def optional_daily(c):
    frames=[]
    for f in sorted((DATA/'exit_sources/neeq').glob('*.parquet')):
        x=pd.read_parquet(f)
        if not {'code','date','open','close','high','low','amount_yuan'}.issubset(x): continue
        x=x.rename(columns={'code':'bond_code','date':'trading_date','amount_yuan':'amount'})
        x['bond_code']=x.bond_code.astype(str);x['trading_date']=pd.to_datetime(x.trading_date)
        # volume_raw units unverified: use observed yuan amount, no volume-derived capacity.
        for col in ['open','high','low','close','amount']: x[col]=pd.to_numeric(x[col],errors='coerce')
        x['volume']=np.nan;x['source']='neeq_observed_separate_code';frames.append(x)
    f=DATA/'research_inputs/bond_daily.parquet'
    if f.exists(): frames.append(pd.read_parquet(f))
    return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()


def enrich_panel(p,c):
    files=list((DATA/'eastmoney_valuation').glob('*.parquet'))
    if files:
        v=c.sql(f"SELECT ZCODE bond_code,cast(DATE as date) trading_date, PUREBONDVALUE bond_floor_candidate, USWAPTVOL, USWAPTRATE, SYFE, SWAPPRICE source_conversion_price FROM read_parquet('{DATA}/eastmoney_valuation/*.parquet',union_by_name=true)").df()
        v['remaining_balance_candidate']=pd.to_numeric(v.SYFE,errors='coerce')/1e8
        v['balance_identity_ok']=(pd.to_numeric(v.SYFE,errors='coerce')-100*pd.to_numeric(v.USWAPTVOL,errors='coerce')).abs().lt(.01)
        v.loc[~v.balance_identity_ok,'remaining_balance_candidate']=np.nan
        p=p.merge(v,on=['bond_code','trading_date'],how='left',validate='1:1')
    else:
        for col in ['bond_floor_candidate','remaining_balance_candidate','source_conversion_price']: p[col]=np.nan
    p['bond_floor_source']='eastmoney_postcomputed_unverified_curve'
    p['balance_source_candidate']=p.remaining_balance_candidate.notna()
    # Only true point-in-time balance history with explicit publication dates is investable.
    f=DATA/'research_inputs/balance_history.parquet'
    if f.exists():
        h=pd.read_parquet(f);h['known_by_date']=pd.to_datetime(h.known_by_date).astype('datetime64[ns]')
        p['trading_date']=p.trading_date.astype('datetime64[ns]')
        for code,g in h.groupby('bond_code'):
            ix=p.index[p.bond_code.eq(code)];left=p.loc[ix,['trading_date']].sort_values('trading_date')
            z=pd.merge_asof(left,g.sort_values('known_by_date'),left_on='trading_date',right_on='known_by_date',direction='backward')
            p.loc[left.index,'remaining_balance']=z.remaining_balance.to_numpy()
    p['balance_unknown']=p.remaining_balance.isna()
    # Corporate action factors are backward/as-of joins; never use implied conversion price.
    p['trading_date']=p.trading_date.astype('datetime64[ns]')
    p['stock_adjustment_factor']=np.nan
    f=DATA/'stock_adjustment_factors/all.parquet'
    if f.exists():
        factors=pd.read_parquet(f);factors['underlying_code']=factors.symbol.str[:6];factors['d']=pd.to_datetime(factors.d).astype('datetime64[ns]')
        for code,ix in p.groupby('underlying_code').groups.items():
            g=factors[factors.underlying_code.eq(code)].sort_values('d').drop_duplicates('d',keep='last')
            if g.empty: continue
            left=p.loc[ix,['trading_date']].sort_values('trading_date')
            z=pd.merge_asof(left,g[['d','hfq_factor']],left_on='trading_date',right_on='d',direction='backward')
            p.loc[left.index,'stock_adjustment_factor']=z.hfq_factor.to_numpy()
    p['stock_adjusted_close']=p.stock_close*p.stock_adjustment_factor
    p['adjusted_stock_missing']=p.stock_adjusted_close.isna()
    # Explicit local amount supplement contract: bond_code,trading_date,amount_yuan.
    amount_files=list((DATA/'exit_sources/eastmoney_daily').glob('*.parquet'))+list((DATA/'research_inputs').glob('amount*.parquet'))
    p['amount_supplement_used']=False
    for f in amount_files:
        x=pd.read_parquet(f)
        if not {'bond_code','trading_date','amount_yuan'}.issubset(x): continue
        x=x[['bond_code','trading_date','amount_yuan']].copy();x['trading_date']=pd.to_datetime(x.trading_date)
        p=p.merge(x,on=['bond_code','trading_date'],how='left',validate='1:1')
        use=p.amount.isna()&p.amount_yuan.notna();p.loc[use,'amount']=p.loc[use,'amount_yuan'];p.loc[use,'amount_supplement_used']=True
        p=p.drop(columns='amount_yuan')
    (OUT/'optional_sources.json').write_text(json.dumps(dict(valuation_files=len(files),balance_candidate_rows=int(p.balance_source_candidate.sum()),verified_balance_rows=int(p.remaining_balance.notna().sum()),adjusted_stock_rows=int(p.stock_adjusted_close.notna().sum()),amount_supplement_rows=int(p.amount_supplement_used.sum())),indent=2))
    return p

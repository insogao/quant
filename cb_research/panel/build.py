"""Read-only input ingestion. Keep every expected bond/day, including missing quotes.
Snapshot rating and issue scale are descriptive ONLY. No candidate events or inferred
conversion prices are used as signals. Manifest hashes only files actually read.
"""
import hashlib, json
from datetime import datetime, timezone
import duckdb
import numpy as np
import pandas as pd
from cb_research.config import *
from cb_research.panel.enrich import OPTIONAL_PATTERNS, enrich_terms, enrich_panel, optional_daily

def freeze():
    patterns = ['parquet/bond_daily/**/*.parquet','parquet/bond_terms/**/*.parquet',
                'parquet/instrument_master/**/*.parquet','parquet/bond_events/**/*.parquet',
                'parquet/bond_balance_history/**/*.parquet','parquet/bond_minute/**/*.parquet',
                'supplement/1m/*.parquet','underlying_daily_from_1m/*.parquet',
                'valuation_audit.parquet','zz_convertible_index_000832.parquet']
    patterns += OPTIONAL_PATTERNS + ['parquet/bond_ticks/**/*.parquet']
    files = sorted({p for pat in patterns for p in DATA.glob(pat)})
    rows=[]
    for p in files:
        h=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(4*1024**2),b''): h.update(chunk)
        rows.append(dict(path=str(p.relative_to(DATA)),bytes=p.stat().st_size,sha256=h.hexdigest()))
    version=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    result=dict(version=version,created_at=datetime.now(timezone.utc).isoformat(),files=rows)
    (OUT/'input_manifest.json').write_text(json.dumps(result,indent=2))
    return result

def trading_age(calendar, trading_dates, listing_dates):
    cal=pd.DatetimeIndex(calendar)
    age=np.searchsorted(cal.values,pd.to_datetime(trading_dates).values)-np.searchsorted(cal.values,pd.to_datetime(listing_dates).values)
    return age

def build():
    OUT.mkdir(exist_ok=True); manifest=freeze();c=duckdb.connect(); c.execute('SET threads=4')
    def table(t):return f"read_parquet('{DATA}/parquet/{t}/**/*.parquet',union_by_name=true)"
    terms=c.sql(f'''SELECT bond_code,bond_name,listing_date,delisting_date,maturity_date,
       issue_date,issue_scale,rating,exit_method,conversion_start,conversion_end
       FROM {table('bond_terms')} WHERE bond_code IS NOT NULL''').df().drop_duplicates('bond_code')
    master=c.sql(f"SELECT code bond_code,underlying_code FROM {table('instrument_master')} WHERE code IS NOT NULL").df().drop_duplicates('bond_code')
    terms=terms.merge(master,on='bond_code',how='left')
    daily=c.sql(f'''SELECT substr(symbol,3) bond_code,trading_date,open,high,low,close,volume,amount,source
        FROM {table('bond_daily')} WHERE adjust='NONE' AND trading_date BETWEEN '{START}' AND '{END}'
        QUALIFY row_number() OVER (PARTITION BY symbol,trading_date ORDER BY
        CASE WHEN source='pytdxdata' THEN 0 ELSE 1 END,collected_at DESC)=1''').df()
    extra=optional_daily(c)
    if not extra.empty:
        extra=extra[extra.trading_date.between(START,END)]
        daily=pd.concat([daily,extra],ignore_index=True).drop_duplicates(['bond_code','trading_date'],keep='first')
    all_last=c.sql(f"SELECT substr(symbol,3) bond_code,max(trading_date) all_last FROM {table('bond_daily')} WHERE adjust='NONE' GROUP BY 1").df()
    terms=terms.merge(all_last,on='bond_code',how='left')
    window_last=daily.groupby('bond_code').trading_date.max().rename('window_last')
    terms=terms.merge(window_last,on='bond_code',how='left')
    # DELIST_DATE is retrospective, unreliable. A later recorded quote contradicts it.
    terms['exit_date_conflict']=terms.delisting_date.notna() & (terms.all_last>terms.delisting_date)
    terms['effective_exit']=terms.delisting_date.mask(terms.exit_date_conflict)
    terms['inferred_maturity_endpoint']=terms.effective_exit.isna() & (terms.maturity_date<=pd.Timestamp(END))
    terms.loc[terms.inferred_maturity_endpoint,'effective_exit']=terms.loc[terms.inferred_maturity_endpoint,'maturity_date']
    terms=enrich_terms(terms)
    idx=c.sql(f"SELECT cast(date AS DATE) trading_date,close FROM read_parquet('{DATA}/zz_convertible_index_000832.parquet') WHERE date BETWEEN '{START}' AND '{END}' ORDER BY 1").df()
    dates=pd.DatetimeIndex(idx.trading_date)
    full_calendar=c.sql(f"SELECT cast(date AS DATE) d FROM read_parquet('{DATA}/zz_convertible_index_000832.parquet') WHERE date<='{END}' ORDER BY 1").df().d
    skeleton=[]
    for t in terms.itertuples():
        if pd.isna(t.listing_date):continue
        ds=dates[(dates>=t.listing_date)&(dates<= (t.effective_exit if pd.notna(t.effective_exit) else pd.Timestamp(END)))]
        skeleton.append(pd.DataFrame({'bond_code':t.bond_code,'trading_date':ds}))
    p=pd.concat(skeleton,ignore_index=True).merge(daily,on=['bond_code','trading_date'],how='outer',validate='1:1')
    terms['last_tradable_endpoint']=terms.window_last.where(terms.effective_exit.notna() & (terms.effective_exit<=pd.Timestamp(END)))
    p=p.merge(terms,on='bond_code',how='left',validate='m:1')
    v=c.sql(f"SELECT bond_code,trading_date,conversion_value,premium_pct,reported_price_value_agrees FROM read_parquet('{DATA}/valuation_audit.parquet') WHERE trading_date BETWEEN '{START}' AND '{END}'").df()
    p=p.merge(v,on=['bond_code','trading_date'],how='left',validate='1:1')
    stock=c.sql(f"SELECT substr(symbol,1,6) underlying_code,trading_date,close stock_close,volume stock_volume FROM read_parquet('{DATA}/underlying_daily_from_1m/*.parquet')").df()
    p=p.merge(stock,on=['underlying_code','trading_date'],how='left',validate='m:1')
    p['premium_recomputed_pct']=(p.close/p.conversion_value-1)*100
    p['valuation_inconsistent']=p.reported_price_value_agrees.eq(False).fillna(False)
    p['premium_inconsistent']=(p.premium_recomputed_pct-p.premium_pct).abs()>0.1
    p['missing_stock_price']=p.stock_close.isna()
    p['stock_halted']=p.stock_volume.eq(0) & p.stock_close.notna()
    daynum=trading_age(full_calendar,p.trading_date,p.listing_date.fillna(pd.Timestamp(END)))
    p['first_5_days']=(daynum>=0)&(daynum<5)&p.listing_date.notna()
    p['remaining_years']=(p.maturity_date-p.trading_date).dt.days/365.25
    p['in_conversion_period']=((p.trading_date>=p.conversion_start)&(p.trading_date<=p.conversion_end)).astype('boolean').where(p.conversion_start.notna()&p.conversion_end.notna())
    # Unavailable historical fields remain null; snapshots must not be backfilled.
    for col in ['remaining_balance','rating_asof','redemption_progress','reset_progress','sellback_progress','redemption_announced_asof']:
        p[col]=np.nan
    p=enrich_panel(p,c)
    p['rating_unknown']=True
    p['amount_missing']=p.amount.isna()
    p['amount_capacity_lower_bound']=p.volume*10*p.low
    p['amount_model']=p.amount.fillna(p.amount_capacity_lower_bound)
    p['low_turnover']=p.amount.isna() | (p.amount<LOW_TURNOVER)
    p['low_turnover_bound']=p.amount_model.isna() | (p.amount_model<LOW_TURNOVER)
    p['exit_status']=np.where(p.effective_exit.notna() & (p.trading_date>=p.effective_exit),'exit_endpoint','live_or_unknown')
    flags=['valuation_inconsistent','premium_inconsistent','missing_stock_price','first_5_days','low_turnover','stock_halted']
    p['quality_bad']=p[flags].any(axis=1)
    p['has_quote']=p.close.gt(0)&p.open.gt(0)
    p['valid_premium']=p.premium_pct.notna()&p.conversion_value.gt(0)&np.isfinite(p.premium_pct)
    p['eligible_inclusive']=p.has_quote&p.valid_premium&(p.exit_status!='exit_endpoint')
    p['eligible_clean']=p.eligible_inclusive&~p.quality_bad
    p['quality_bad_bound']=p[[x for x in flags if x!='low_turnover']].any(axis=1)|p.low_turnover_bound
    p['eligible_clean_bound']=p.eligible_inclusive&~p.quality_bad_bound
    p['double_low']=p.close+p.premium_pct # source is percentage points, NOT a fraction
    p.sort_values(['trading_date','bond_code']).to_parquet(OUT/'panel.parquet',index=False)
    terms.to_parquet(OUT/'terms.parquet',index=False);idx.to_parquet(OUT/'index.parquet',index=False)
    minute(c,table)
    print('panel',len(p),'quotes',int(p.has_quote.sum()),'version',manifest['version'],flush=True)
    return p,terms,idx

def minute(c,table):
    base=c.sql(f"SELECT substr(symbol,3) bond_code,datetime,open,high,low,close,volume,amount,0 priority FROM {table('bond_minute')} WHERE period='1m'").df()
    extra=c.sql(f'''SELECT code bond_code,make_timestamp(year,month,day,hour,minute,0) datetime,
        open,high,low,close,vol volume,amount,1 priority FROM read_parquet('{DATA}/supplement/1m/*.parquet',union_by_name=true)''').df()
    m=pd.concat([base,extra]).sort_values('priority').drop_duplicates(['bond_code','datetime'])
    m=m[(m.datetime>=pd.Timestamp('2024-07-01'))&(m.datetime<pd.Timestamp(END)+pd.Timedelta(days=1))]
    minute_of_day=m.datetime.dt.hour*60+m.datetime.dt.minute
    m=m[(minute_of_day>570)&(minute_of_day<=585)].copy() # end-labelled 09:31..09:45; excludes auction
    m['trading_date']=m.datetime.dt.normalize()
    m['unit_ratio']=m.amount/(m.volume*10*m.close)
    m['unit_ok']=m.unit_ratio.between(0.8,1.2)|m.volume.eq(0)
    g=m.groupby(['bond_code','trading_date']).agg(rows=('datetime','size'),volume=('volume','sum'),amount=('amount','sum'),unit_ok=('unit_ok','all'),low=('low','min'),high=('high','max')).reset_index()
    g['vwap15']=g.amount/(g.volume*10)
    g['valid_vwap']=(g.rows==15)&g.unit_ok&g.volume.gt(0)&(g.vwap15>=g.low*0.999)&(g.vwap15<=g.high*1.001)
    g.to_parquet(OUT/'vwap15.parquet',index=False)

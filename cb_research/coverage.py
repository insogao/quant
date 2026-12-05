import json
import numpy as np
import pandas as pd
from cb_research.config import *

def coverage(p,t,idx):
    expected=p.listing_date.notna()&(p.trading_date>=p.listing_date)&(p.effective_exit.isna()|(p.trading_date<=p.effective_exit))
    x=p[expected].copy();x['month']=x.trading_date.dt.to_period('M').astype(str)
    monthly=x.groupby('month').agg(expected_bond_days=('bond_code','size'),quote_bond_days=('has_quote','sum'),premium_bond_days=('valid_premium','sum'),clean_bond_days=('eligible_clean','sum'))
    monthly['quote_coverage']=monthly.quote_bond_days/monthly.expected_bond_days
    monthly['premium_coverage']=monthly.premium_bond_days/monthly.expected_bond_days
    # Month-end cross-section is distinguishable from any-day-in-month availability.
    ends=idx.groupby(idx.trading_date.dt.to_period('M')).trading_date.max()
    snap=x[x.trading_date.isin(ends)].groupby('month').agg(live_count=('bond_code','nunique'),with_quote=('has_quote','sum'),with_premium=('valid_premium','sum'))
    monthly=monthly.join(snap);monthly.to_csv(OUT/'coverage_monthly.csv')
    exits=[]; dates=pd.DatetimeIndex(idx.trading_date)
    for row in t.itertuples():
        if pd.isna(row.effective_exit) or row.effective_exit<pd.Timestamp(START) or row.effective_exit>pd.Timestamp(END):continue
        # Last 60 MARKET sessions, not last 60 observed rows.
        end=row.last_tradable_endpoint if pd.notna(row.last_tradable_endpoint) else row.effective_exit
        ds=dates[(dates<=end)&(dates>=row.listing_date)] if pd.notna(row.listing_date) else dates[:0]
        ds=ds[-60:];z=p[(p.bond_code==row.bond_code)&p.trading_date.isin(ds)]
        prices=z.sort_values('trading_date').close.dropna()
        legal_ds=dates[(dates<=row.effective_exit)&(dates>=row.listing_date)][-60:] if pd.notna(row.listing_date) else dates[:0]
        legal_z=p[(p.bond_code==row.bond_code)&p.trading_date.isin(legal_ds)]
        gap=int(((dates>end)&(dates<=row.effective_exit)).sum()) if pd.notna(row.last_tradable_endpoint) else None
        exits.append(dict(bond_code=row.bond_code,bond_name=row.bond_name,exit_reason_raw=row.exit_method if pd.notna(row.exit_method) else 'unknown',exit_date=row.effective_exit,last_tradable_endpoint=end,last_quote_gap_sessions=gap,legal60_expected=len(legal_ds),legal60_quotes=int(legal_z.has_quote.sum()),legal60_premiums=int((legal_z.has_quote&legal_z.valid_premium).sum()),legal60_complete=len(legal_ds)==60 and legal_z.has_quote.sum()==60 and (legal_z.has_quote&legal_z.valid_premium).sum()==60,expected=len(ds),quotes=int(z.has_quote.sum()),premiums=int((z.valid_premium&z.has_quote).sum()),complete=len(ds)==60 and z.has_quote.sum()==60 and (z.valid_premium&z.has_quote).sum()==60,last_observed_price=prices.iloc[-1] if len(prices) else np.nan))
    ex=pd.DataFrame(exits);ex.to_csv(OUT/'exit_last60.csv',index=False)
    groups=[]
    x['price_group']=pd.cut(x.close,[0,90,110,130,np.inf],labels=['<90','90-110','110-130','>=130']).astype(str)
    x.loc[x.close.isna(),'price_group']='unknown_missing_quote'
    x['issue_scale_group']=pd.cut(x.issue_scale,[0,3,10,np.inf],labels=['<=3亿','3-10亿','>10亿']).astype(str)
    x['rating_group']=x.rating.fillna('unknown')
    for col in ['price_group','issue_scale_group','rating_group']:
        z=x.groupby(col,dropna=False).agg(bond_days=('bond_code','size'),quote_days=('has_quote','sum'),premium_days=('valid_premium','sum'))
        z['quote_rate']=z.quote_days/z.bond_days;z['premium_rate']=z.premium_days/z.bond_days;z.insert(0,'dimension',col);z.index.name='group';groups.append(z.reset_index())
    pd.concat(groups).to_csv(OUT/'coverage_groups.csv',index=False)
    maps=t[t.underlying_code.str.startswith('400',na=False)|t.bond_code.str.startswith('404',na=False)]
    maps.to_csv(OUT/'mapping_gaps.csv',index=False)
    stats=dict(panel_rows=len(p),expected_days=len(x),quote_days=int(x.has_quote.sum()),premium_days=int((x.valid_premium&x.has_quote).sum()),missing_quote_days=int((~x.has_quote).sum()),exit_count=len(ex),complete_exit60=int(ex.complete.sum()),contradictory_exit_dates=int(t.exit_date_conflict.sum()),missing_listing_dates=int(t.listing_date.isna().sum()),quality_counts={k:int(p[k].sum()) for k in ['valuation_inconsistent','premium_inconsistent','missing_stock_price','first_5_days','low_turnover','stock_halted']})
    (OUT/'coverage_summary.json').write_text(json.dumps(stats,indent=2));print(stats,flush=True)
    return stats

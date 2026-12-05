"""Daily-only historical adapter; called exclusively by the once-only runner.

Per-symbol shards bound memory. No minute observations are imputed.
"""
import json, gc
from .core import *

def validate_files(source):
    paths=[source/f'{y}.parquet' for y in range(2011,2020)]
    for path in paths:
        if not path.is_file(): raise ValueError(f'Missing annual daily file: {path}')
        schema=pl.read_parquet_schema(path)
        if not set(['ts','symbol','open','high','low','close','volume','amount','source'])<=set(schema): raise ValueError(f'Bad QDC schema: {path}')
    return paths

def raw_scan(paths):
    return pl.scan_parquet(paths).filter(~((pl.col('symbol').str.starts_with('200')&pl.col('symbol').str.ends_with('XSHE'))|(pl.col('symbol').str.starts_with('900')&pl.col('symbol').str.ends_with('XSHG')))).with_columns(pl.from_epoch('ts',time_unit='ms').dt.replace_time_zone('UTC').dt.convert_time_zone('Asia/Shanghai').dt.date().alias('date'))

def build_panel(source,dest,factors):
    from research_reframe.dataset import add_features
    paths=validate_files(source); q=raw_scan(paths)
    audit=q.select(pl.len().alias('rows'),pl.col('date').min().alias('first'),pl.col('date').max().alias('last'),pl.struct('symbol','date').is_duplicated().sum().alias('duplicates'),((pl.col('open')<=0)|(pl.col('close')<=0)|(pl.col('low')<=0)|(pl.col('high')<pl.col('low'))|(pl.col('amount')<0)|pl.any_horizontal([pl.col(c).is_null()|~pl.col(c).is_finite() for c in ['open','high','low','close','amount','volume']])).sum().alias('bad')).collect(engine='streaming').to_dicts()[0]
    if audit['first']<dt.date(2011,1,1) or audit['last']>dt.date(2019,12,31) or audit['duplicates'] or audit['bad']: raise ValueError(f'Invalid daily data: {audit}')
    audit['daily_coverage']=q.group_by('date').agg(pl.len().alias('observed_symbols'),(pl.col('amount')<=0).sum().alias('zero_amount')).sort('date').collect(engine='streaming').to_dicts()
    cal=q.select('date').unique().sort('date').collect(); cal=cal.with_row_index('day_id')
    for y in range(2011,2020):
        if len(cal.filter(pl.col('date').dt.year()==y))<200: raise ValueError(f'Incomplete year {y}')
    syms=q.select('symbol').unique().sort('symbol').collect()['symbol'].to_list()
    if any(s.endswith('XBSE') for s in syms): raise ValueError('Historical input contains Beijing exchange symbols')
    # STAR actually opened July 2019: retain its 2019 rows under 20% rules.
    dest.mkdir(); rawdest=dest/'features'; rawdest.mkdir(); final=dest/'panel'; final.mkdir()
    for i in range(0,len(syms),96):
        d=q.filter(pl.col('symbol').is_in(syms[i:i+96])).select('date','symbol','open','high','low','close','volume','amount').collect(engine='streaming')
        d=d.with_columns([pl.lit(None,pl.Float32).alias(c) for c in INTRADAY])
        d=add_features(d,factors,include_filters=False).join(cal,on='date').sort(['symbol','date'])
        for h in [1,5]:
            valid=(pl.col('day_id').shift(-(h+1)).over('symbol')-pl.col('day_id')==h+1)&~pl.any_horizontal([pl.col('suspect_action').shift(-k).over('symbol').fill_null(True) for k in range(1,h+2)])
            d=d.with_columns(pl.when(valid).then(pl.col('open').shift(-(h+1)).over('symbol')*pl.col('factor').shift(-(h+1)).over('symbol')/(pl.col('open').shift(-1).over('symbol')*pl.col('factor').shift(-1).over('symbol'))-1).alias(f'hold_exec{h}'))
        keep=['symbol','date','day_id','open','high','low','close','volume','amount','prev_close','factor','factor_known','suspect_action','ret1','ret5','ret20','vol5','vol20','size_proxy','hold_exec1','hold_exec5']+INTRADAY
        d.select(keep).with_columns(pl.col(pl.Float64).cast(pl.Float32)).write_parquet(rawdest/f'{i:05d}.parquet',compression='zstd')
        del d; gc.collect()
    market=pl.scan_parquet(rawdest/'*.parquet').group_by('date').agg(pl.col('ret1').mean().alias('market_ret'),pl.col('ret1').median().alias('market_median'),pl.col('hold_exec1').mean().alias('hm1'),pl.col('hold_exec5').mean().alias('hm5')).collect()
    for path in sorted(rawdest.glob('*.parquet')):
        d=pl.read_parquet(path).join(market,on='date').sort(['symbol','date'])
        d=d.with_columns((pl.col('hold_exec1')-pl.col('hm1')).alias('hold_resid1'),(pl.col('hold_exec5')-pl.col('hm5')).alias('hold_resid5'),(pl.col('ret1')-pl.col('market_median')).alias('shock_excess'),pl.col('amount').cast(pl.Float64).rolling_mean(20,min_samples=10).shift(1).over('symbol').alias('adv_stock'),pl.col('vol20').shift(1).over('symbol').alias('vol20_lag'),pl.col('ret20').shift(1).over('symbol').alias('ret20_lag'),pl.lit(True).alias('intraday_missing'))
        d=d.with_columns(((pl.col('shock_excess')>=CU)&~pl.col('suspect_action')&(pl.col('adv_stock')>0)&pl.col('vol20_lag').is_not_null()&pl.col('ret20_lag').is_not_null()).alias('U_daily_available'))
        d.drop('hm1','hm5').write_parquet(final/path.name,compression='zstd')
    audit['missing_factor_rows']=pl.scan_parquet(final/'*.parquet').select((~pl.col('factor_known')).sum()).collect().item()
    return final,audit

def bond_stock(panel_path):
    """S1 cost/eligibility with pre-2020 data only and explicit right censoring."""
    import duckdb
    cb=ROOT/'cb_quant_db/data'; con=duckdb.connect(config={'memory_limit':'512MB','threads':1,'max_temp_directory_size':'256MB'})
    b=con.sql(f"select symbol,trading_date::DATE date,open,high,low,close,volume from read_parquet('{cb.as_posix()}/parquet/bond_daily/**/*.parquet',hive_partitioning=1,union_by_name=1) where trading_date < date '2020-01-01'").pl()
    m=con.sql(f"select symbol,underlying_code from read_parquet('{cb.as_posix()}/parquet/instrument_master/source=eastmoney/**/*.parquet')").pl()
    val=con.sql(f"select bond_code code,trading_date::DATE date,conversion_value from read_parquet('{cb.as_posix()}/valuation_audit.parquet') where trading_date < date '2020-01-01'").pl(); con.close()
    b=b.with_columns(pl.col('symbol').str.slice(2).alias('code')).join(val,on=['code','date'],how='left')
    m=m.with_columns(pl.when(pl.col('underlying_code').str.starts_with('6')).then(pl.col('underlying_code')+'.XSHG').when(pl.col('underlying_code').str.slice(0,1).is_in(['0','3'])).then(pl.col('underlying_code')+'.XSHE').otherwise(None).alias('stock'))
    b=b.join(m.select('symbol','stock'),on='symbol').sort(['symbol','date'])
    if b.select(pl.struct('symbol','date').is_duplicated().sum()).item(): raise ValueError('Duplicate CB rows or mappings')
    b=b.with_columns(pl.col('date').cum_count().over('symbol').alias('age'),pl.len().over('symbol').alias('n'),pl.col('date').max().over('symbol').alias('last'),(pl.col('close')/pl.col('close').shift(1).over('symbol')-1).alias('r'),(pl.col('volume')*10*pl.col('close')).alias('notional'),pl.col('close').shift(1).over('symbol').alias('prev_close'))
    b=b.with_columns(pl.col('r').rolling_std(20,min_samples=10).shift(1).over('symbol').alias('sig'),pl.col('notional').rolling_mean(20,min_samples=10).shift(1).over('symbol').alias('adv'))
    for h in [1,3]: b=b.with_columns([pl.col(c).shift(-h).over('symbol').alias(c+str(h)) for c in ['close','sig','adv']])
    # An observation ending near sample end is censored, not a known delisting.
    b=b.filter((pl.col('age')>=5)&~((pl.col('last')<dt.date(2019,12,1))&(pl.col('age')>pl.col('n')-30))&(pl.col('volume')>0)&(pl.col('close')>0))
    p=pl.scan_parquet(panel_path/'*.parquet').filter(pl.col('symbol').is_in(b['stock'].drop_nulls().unique())).select('symbol','date','open','high','low','close','amount','prev_close','factor','suspect_action').collect()
    s=stock_days(p,historical=True)
    x=b.join(s,on=['stock','date']).filter(pl.col('s_elig')&(pl.col('date')>=dt.date(2011,1,1)))
    z=x.filter(pl.col('conversion_value')>0).sort(['symbol','date']).with_columns((pl.col('conversion_value').log().diff().over('symbol')-pl.col('stock_close').cast(pl.Float64).log().diff().over('symbol')).abs().alias('dd'))
    bad=z.filter(pl.col('dd').is_not_null()).group_by('symbol').agg((pl.col('dd')<.005).mean().alias('consistent')).filter(pl.col('consistent')<.9)['symbol']
    x=x.filter(~pl.col('symbol').is_in(bad))
    if len(x)==0: raise ValueError('No eligible mapped CB observations')
    return x

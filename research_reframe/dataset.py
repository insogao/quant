"""Causal daily aggregation. All source files remain read-only."""
from pathlib import Path
import gc, json, shutil, time, calendar
import numpy as np
import polars as pl
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'research_reframe'
KEY=['symbol','date']
CLASSIC=['ret1','ret5','ret20','vol5','vol20','range','intraday','overnight','open30','close30','morning','afternoon','min_skew','down_share','pv_corr','open_volume_share','close_volume_share','amount_ratio','volume_ratio','close_location']
SCALES=[2,4,8,16,32,64]
FILTERS=[f'{s}_{kind}{k}' for s in ['ret1','log_amount','rv'] for k in SCALES for kind in ['ema','diff','z']]
TARGETS=['hold_resid1','hold_resid5','resid1','resid5','close_resid1','close_resid5','future_vol5','next_mdd','next_mup','reversal']

def disk_check():
    free=shutil.disk_usage(ROOT).free/2**30
    if free<2: raise RuntimeError(f'Free disk {free:.2f} GiB < 2 GiB; stopped')
    return free

def aggregate_minutes(x):
    """Input may be unsorted; bar timestamps are interval ends in Shanghai time."""
    x=x.filter((pl.col('open')>0)&(pl.col('low')>0)&(pl.col('volume')>=0)).unique(['symbol','ts']).sort(['symbol','ts'])
    x=x.with_columns(pl.from_epoch('ts',time_unit='ms').dt.replace_time_zone('UTC').dt.convert_time_zone('Asia/Shanghai').alias('dt'))
    x=x.with_columns(pl.col('dt').dt.date().alias('date'),(pl.col('dt').dt.hour().cast(pl.Int32)*60+pl.col('dt').dt.minute().cast(pl.Int32)).alias('minute'))
    x=x.filter(pl.col('minute').is_between(570,900))
    x=x.with_columns((pl.col('close')/pl.col('close').shift(1).over(KEY)-1).fill_null(pl.col('close')/pl.col('open')-1).alias('mr'),pl.col('high').cum_max().over(KEY).alias('peak'))
    return x.group_by(KEY).agg(
        pl.col('open').first(),pl.col('high').max(),pl.col('low').min(),pl.col('close').last(),pl.col('volume').sum(),pl.col('amount').sum(),pl.len().alias('bars'),
        (pl.col('close').filter(pl.col('minute')<=600).last()/pl.col('open').first()-1).alias('open30'),
        (pl.col('close').last()/pl.col('close').filter(pl.col('minute')<=870).last()-1).alias('close30'),
        (pl.col('close').filter(pl.col('minute')<=690).last()/pl.col('open').first()-1).alias('morning'),
        (pl.col('close').last()/pl.col('open').filter(pl.col('minute')>780).first()-1).alias('afternoon'),
        pl.col('mr').skew().alias('min_skew'),pl.col('mr').pow(2).sum().sqrt().alias('rv'),
        (pl.col('mr').filter(pl.col('mr')<0).pow(2).sum()/pl.col('mr').pow(2).sum()).alias('down_share'),
        pl.corr('mr','volume').alias('pv_corr'),
        (pl.col('volume').filter(pl.col('minute')<=600).sum()/pl.col('volume').sum()).alias('open_volume_share'),
        (pl.col('volume').filter(pl.col('minute')>870).sum()/pl.col('volume').sum()).alias('close_volume_share'),
        (pl.col('low')/pl.col('peak')-1).min().alias('mdd'),
        (pl.col('high').max()/pl.col('open').first()-1).alias('mup'),
    ).sort(KEY)

def build_daily(start='2020-01',end='2026-09',dest=None,source_dir=None):
    dest=Path(dest or OUT/'data/daily');dest.mkdir(parents=True,exist_ok=True)
    timings=[]
    for year in range(int(start[:4]),int(end[:4])+1):
        for month in range(1,13):
            ym=f'{year}-{month:02d}'
            if not start<=ym<=end:continue
            out=dest/f'{ym}.parquet'
            if out.exists():continue
            source=(Path(source_dir) if source_dir is not None else ROOT)/(f'{year}.parquet' if year<2026 else f'{ym}.parquet')
            if not source.exists():continue
            disk_check();t=time.perf_counter()
            a=np.datetime64(f'{ym}-01T00:00')-np.timedelta64(8,'h'); ny,nm=(year+1,1) if month==12 else (year,month+1)
            b=np.datetime64(f'{ny}-{nm:02d}-01T00:00')-np.timedelta64(8,'h')
            lo=int(a.astype('datetime64[ms]').astype('int64'));hi=int(b.astype('datetime64[ms]').astype('int64'))
            x=pl.scan_parquet(source).select('ts','symbol','open','high','low','close','volume','amount').filter(pl.col('ts').is_between(lo,hi,closed='left')).collect(engine='streaming')
            n=len(x);day=aggregate_minutes(x);del x;gc.collect()
            day=day.with_columns(pl.col(pl.Float64).cast(pl.Float32));day.write_parquet(out,compression='zstd')
            sec=time.perf_counter()-t;timings.append({'month':ym,'minute_rows':n,'daily_rows':len(day),'seconds':sec,'free_gib':disk_check()})
            with (OUT/'research_log/aggregation.jsonl').open('a') as f:f.write(json.dumps(timings[-1])+'\n')
            print(f'AGG {ym}: {n:,} minutes -> {len(day):,} days, {sec:.1f}s',flush=True)
    return dest

def add_features(d, factor_path=None,include_filters=True):
    d=d.sort(KEY).with_columns(pl.col('close').shift(1).over('symbol').alias('prev_close'))
    if factor_path is not None and Path(factor_path).exists():
        f=pl.read_parquet(factor_path).rename({'d':'date'}).select('symbol','date','hfq_factor').sort(KEY)
        d=d.join_asof(f,on='date',by='symbol',strategy='backward',check_sortedness=False)
    else:d=d.with_columns(pl.lit(None,dtype=pl.Float64).alias('hfq_factor'))
    d=d.with_columns(pl.col('hfq_factor').is_not_null().alias('factor_known'),pl.col('hfq_factor').fill_null(1).alias('factor'))
    d=d.with_columns((pl.col('factor')/pl.col('factor').shift(1).over('symbol')).fill_null(1).alias('factor_ratio'),(pl.col('open')/pl.col('prev_close')-1).alias('raw_gap'))
    d=d.with_columns(pl.col('raw_gap').median().over('date').alias('market_gap'))
    # Broad threshold also catches reorganizations; never retroactively repair inferred actions.
    limit=pl.when(pl.col('symbol').str.contains('XBSE')).then(.30).when(pl.col('symbol').str.starts_with('688')|((pl.col('symbol').str.starts_with('300')|pl.col('symbol').str.starts_with('301'))&(pl.col('date')>=pl.date(2020,8,24)))).then(.20).otherwise(.10)
    d=d.with_columns(((pl.col('raw_gap').abs()>limit+.015)|((pl.col('raw_gap')-pl.col('market_gap')).abs()>.075)).fill_null(False).alias('gap_flag'),(pl.col('factor_ratio')-1).abs().gt(1e-6).alias('actual_action'))
    d=d.with_columns((pl.col('gap_flag')&~pl.col('factor_known')).alias('suspect_action'))
    d=d.with_columns(pl.when(~pl.col('suspect_action')).then(pl.col('close')/pl.col('prev_close')*pl.col('factor_ratio')-1).alias('ret1'),pl.when(~pl.col('suspect_action')).then(pl.col('open')/pl.col('prev_close')*pl.col('factor_ratio')-1).alias('overnight'),
        (pl.col('close')/pl.col('open')-1).alias('intraday'),(pl.col('high')/pl.col('low')-1).alias('range'),
        ((pl.col('close')-pl.col('low'))/(pl.col('high')-pl.col('low'))).alias('close_location'),pl.col('amount').log1p().alias('log_amount'))
    for n in [5,20]:
        d=d.with_columns(((pl.col('ret1')+1).log().rolling_sum(n,min_samples=n).over('symbol').exp()-1).alias(f'ret{n}'),pl.col('ret1').rolling_std(n,min_samples=n).over('symbol').alias(f'vol{n}'))
    d=d.with_columns(pl.col('amount').rolling_mean(20,min_samples=10).over('symbol').alias('size_proxy'),pl.col('volume').rolling_mean(20,min_samples=10).over('symbol').alias('volume20'))
    d=d.with_columns((pl.col('amount')/pl.col('size_proxy')-1).alias('amount_ratio'),(pl.col('volume')/pl.col('volume20')-1).alias('volume_ratio'))
    if include_filters:d=add_filters(d)
    d=d.with_columns((pl.col('size_proxy').rank()/pl.len()).over('date').alias('size_rank'))
    d=d.with_columns(pl.when(pl.col('size_rank')<=1/3).then(0).when(pl.col('size_rank')<=2/3).then(1).otherwise(2).alias('size_group'))
    return d

def add_filters(d):
    d=d.sort(KEY)
    for s in ['ret1','log_amount','rv']:
        for n in SCALES:
            mean=pl.col(s).rolling_mean(n,min_samples=n).over('symbol');std=pl.col(s).rolling_std(n,min_samples=n).over('symbol')
            ema=pl.col(s).ewm_mean(span=n,adjust=False,min_samples=n,ignore_nulls=False).over('symbol')
            fast=pl.col(s).ewm_mean(span=max(1,n//2),adjust=False,min_samples=n,ignore_nulls=False).over('symbol')
            d=d.with_columns(ema.alias(f'{s}_ema{n}'),(fast-ema).alias(f'{s}_diff{n}'),((pl.col(s)-mean)/(std+1e-8)).alias(f'{s}_z{n}'))
    return d.with_columns([pl.col(c).cast(pl.Float32) for c in FILTERS])

def add_labels(d):
    dates=d['date'].unique().sort().to_list();ids=pl.DataFrame({'date':dates,'day_id':range(len(dates))})
    d=d.join(ids,on='date').sort(KEY)
    # Require contiguous market sessions; no labels over halts, terminal missingness or suspected actions.
    d=d.with_columns((pl.col('open')*pl.col('factor')).alias('adj_open'),(pl.col('close')*pl.col('factor')).alias('adj_close'))
    for h in [1,5]:
        next_open=pl.col('adj_open').shift(-1).over('symbol');exit_close=pl.col('adj_close').shift(-h).over('symbol')
        contiguous=(pl.col('day_id').shift(-h).over('symbol')-pl.col('day_id')==h)
        bad=pl.any_horizontal([pl.col('suspect_action').shift(-k).over('symbol').fill_null(True) for k in range(1,h+1)])
        valid=contiguous&~bad
        d=d.with_columns(pl.when(valid).then(exit_close/next_open-1).alias(f'exec{h}'),pl.when(valid).then(exit_close/pl.col('adj_close')-1).alias(f'close_exec{h}'))
        for prefix in ['', 'close_']:
            d=d.with_columns((pl.col(f'{prefix}exec{h}')-pl.col(f'{prefix}exec{h}').mean().over('date')).alias(f'{prefix}resid{h}'))
    d=d.with_columns(pl.when(pl.col('exec5').is_not_null()).then(pl.sum_horizontal([pl.col('ret1').shift(-k).over('symbol').pow(2) for k in range(1,6)]).sqrt()).alias('future_vol5'),
        pl.when(pl.col('exec1').is_not_null()).then(pl.col('mdd').shift(-1).over('symbol')).alias('next_mdd'),pl.when(pl.col('exec1').is_not_null()).then(pl.col('mup').shift(-1).over('symbol')).alias('next_mup'))
    for h in [1,5]:
        valid=(pl.col('day_id').shift(-(h+1)).over('symbol')-pl.col('day_id')==h+1)&~pl.any_horizontal([pl.col('suspect_action').shift(-k).over('symbol').fill_null(True) for k in range(1,h+2)])
        d=d.with_columns(pl.when(valid).then(pl.col('adj_open').shift(-(h+1)).over('symbol')/pl.col('adj_open').shift(-1).over('symbol')-1).alias(f'hold_exec{h}'))
        d=d.with_columns((pl.col(f'hold_exec{h}')-pl.col(f'hold_exec{h}').mean().over('date')).alias(f'hold_resid{h}'))
    d=d.with_columns(pl.when(pl.col('exec1').is_not_null()).then((pl.col('intraday')*pl.col('exec1')<0).cast(pl.Float32)).alias('reversal'))
    # Timestamp endpoints are retained for purging tests and audit.
    d=d.with_columns(pl.col('day_id').alias('feature_end'),(pl.col('day_id')+6).alias('label_end'))
    market=d.group_by('date').agg(pl.col('ret1').mean().alias('market_ret'),pl.col('amount').sum().alias('market_amount')).sort('date')
    market=market.with_columns(pl.col('market_ret').rolling_std(20,min_samples=10).alias('market_vol'))
    d=d.join(market,on='date',maintain_order='left').with_columns(pl.col(pl.Float64).cast(pl.Float32))
    return d

def panel(start='2020-01',end='2026-09',dest=None):
    path=OUT/'data/panel.parquet' if dest is None else Path(dest)
    daily=build_daily(start,end)
    d=pl.read_parquet(sorted(daily.glob('*.parquet')))
    d=d.filter(~((pl.col('symbol').str.starts_with('200')&pl.col('symbol').str.ends_with('XSHE'))|(pl.col('symbol').str.starts_with('900')&pl.col('symbol').str.ends_with('XSHG'))))
    d=d.filter(pl.col('date').is_between(np.datetime64(start+'-01'),np.datetime64(end+'-'+str(calendar.monthrange(int(end[:4]),int(end[-2:]))[1]))))
    d=add_labels(add_features(d,ROOT/'cb_quant_db/data/stock_adjustment_factors/all.parquet',include_filters=False))
    redundant=['hfq_factor','factor_ratio','raw_gap','market_gap','volume20','size_rank','adj_open','adj_close','feature_end','exec1','exec5','close_exec1','close_exec5','hold_exec1','hold_exec5']
    d=d.drop([c for c in redundant if c in d.columns])
    disk_check()
    import pyarrow as pa,pyarrow.parquet as pq
    arrow=d.to_arrow();floats=[f.name for f in arrow.schema if pa.types.is_floating(f.type)]
    pq.write_table(arrow,path,compression='zstd',compression_level=7,use_dictionary=['symbol','date','size_group','day_id','label_end'],use_byte_stream_split=floats)
    disk_check();return d

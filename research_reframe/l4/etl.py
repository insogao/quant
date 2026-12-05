# REBUILD/ARCHIVED PRECISION AUDIT ONLY: requires the deleted FP32 store; not used by Stage F.
"""Bounded monthly ETL; sources and panel targets are never modified/read."""
import argparse
import calendar
import gc
import json
import time
import duckdb
import numpy as np
import polars as pl
from .common import ROOT, OUT, DATA, VERSION, budget, sha256, write_json

CHANNELS = ['log_open','log_high','log_low','log_close','relative_amount','relative_volume','record_valid','positive_volume']

def contexts():
    cols = ['symbol','date','day_id','open','high','low','close','amount','volume','bars']
    p = pl.read_parquet(OUT/'data/panel.parquet',columns=cols).sort(['symbol','date']).with_row_index('row')
    f = pl.read_parquet(ROOT/'复权因子/all.parquet').rename({'d':'date'}).sort(['symbol','date'])
    p = p.join_asof(f,on='date',by='symbol',strategy='backward',check_sortedness=False)
    p = p.with_columns(
        pl.col('day_id').diff().over('symbol').eq(1).alias('contiguous'),
        (pl.col('close').cast(pl.Float64).shift(1).over('symbol') * pl.col('hfq_factor').shift(1).over('symbol') / pl.col('hfq_factor')).alias('reference'),
        pl.col('amount').cast(pl.Float64).shift(1).rolling_mean(20,min_samples=20).over('symbol').alias('adv'),
        pl.col('volume').cast(pl.Float64).shift(1).rolling_mean(20,min_samples=20).over('symbol').alias('advvol'),
        (pl.col('hfq_factor') != pl.col('hfq_factor').shift(1).over('symbol')).fill_null(False).alias('action'))
    return p.with_columns(pl.when(pl.col('contiguous')).then(pl.col('reference')).otherwise(None).alias('reference'))

def minute_slot(minute):
    minute = np.asarray(minute)
    slot = np.full(minute.shape,-1,np.int16)
    slot[minute==570]=0
    am=(minute>=571)&(minute<=690); pm=(minute>=781)&(minute<=900)
    slot[am]=minute[am]-570; slot[pm]=minute[pm]-660
    # slot 0 = auction; 1..240 continuous. Auction occupies only first of 15 slots.
    return np.where(slot==0,0,np.where(slot>0,slot+14,-1))

def encode(values, ref, adv, advvol):
    """Vectorized float64 feature function. Per-channel masks never interpolate."""
    n=len(values); x=np.zeros((n,8),np.float64); mask=np.zeros((n,6),bool)
    physical=np.isfinite(values).all(1)&(values[:,:4]>0).all(1)&(values[:,4:]>=0).all(1)
    physical &= (values[:,1]>=np.maximum(values[:,0],values[:,3])) & (values[:,2]<=np.minimum(values[:,0],values[:,3]))
    for j in range(4):
        ok=physical&np.isfinite(ref)&(ref>0); mask[:,j]=ok
        x[ok,j]=np.log(values[ok,j]/ref[ok])
    for j,denom,col in [(4,adv,5),(5,advvol,4)]:
        ok=physical&np.isfinite(denom)&(denom>0); mask[:,j]=ok
        x[ok,j]=np.log1p(values[ok,col]/(denom[ok]/240))
    x[:,6]=mask.all(1); x[:,7]=physical&(values[:,4]>0)
    packed=np.sum(mask.astype(np.uint8)<<np.arange(6,dtype=np.uint8),axis=1,dtype=np.uint8)
    return x,packed

def run(dest=DATA/'store', months=None,resume=False):
    dest=__import__('pathlib').Path(dest); dest.mkdir(parents=True,exist_ok=True)
    p=contexts(); assert len(p)==8071541
    if months:
        p=p.filter(pl.col('date').dt.strftime('%Y-%m').is_in(months)).drop('row').with_row_index('row')
    n=len(p)
    token_path=dest/'tokens.f32'; mask_path=dest/'masks.u8'
    budget(0 if resume else n*(17*120*4+255))
    # Exclusive creation; no partial-store resume without a manifest audit.
    for path,size in [(token_path,n*17*120*4),(mask_path,n*255)]:
        if resume: assert path.stat().st_size==size
        else:
            with path.open('xb') as f: f.truncate(size)
    xmap=np.memmap(token_path,'float32','r+',shape=(n,17,15,8)); mmap=np.memmap(mask_path,'uint8','r+',shape=(n,17,15))
    index=p.select('row','symbol','date','day_id','reference','adv','advvol','action')
    if resume: assert pl.read_parquet(dest/'index.parquet').equals(index)
    else: index.write_parquet(dest/'index.parquet')
    con=duckdb.connect(); con.execute("SET memory_limit='3GB'"); con.execute('SET threads=4')
    spill=dest/'spill'; spill.mkdir(exist_ok=True); con.execute(f"SET temp_directory='{spill.as_posix()}'")
    audit=[]; input_hash={}; selected=months or sorted(p['date'].dt.strftime('%Y-%m').unique().to_list())
    for ym in selected:
        t=time.perf_counter(); budget(); y,m=map(int,ym.split('-'))
        source=ROOT/(f'{y}.parquet' if y<2026 else f'{ym}.parquet')
        if str(source) not in input_hash: input_hash[str(source)]=sha256(source)
        if resume and (dest/f'audit_{ym}.json').exists():
            audit.append(json.loads((dest/f'audit_{ym}.json').read_text())); continue
        lo=int((np.datetime64(ym+'-01','ms')-np.timedelta64(8,'h')).astype('int64'))
        ny,nm=(y+1,1) if m==12 else (y,m+1)
        hi=int((np.datetime64(f'{ny}-{nm:02d}-01','ms')-np.timedelta64(8,'h')).astype('int64'))
        # One calendar month only; never collect a year. Narrow projection, bounded DuckDB sort/spill.
        raw=pl.from_arrow(con.sql(f"SELECT symbol,ts,open,high,low,close,volume,amount FROM read_parquet('{source.as_posix()}') WHERE ts>=? AND ts<? AND NOT (symbol LIKE '200%.XSHE' OR symbol LIKE '900%.XSHG') ORDER BY symbol,ts",params=[lo,hi]).to_arrow_table())
        assert not raw.select(pl.struct('symbol','ts').is_duplicated().any()).item(), 'Duplicate minute: stop'
        raw=raw.with_columns(pl.from_epoch('ts',time_unit='ms').dt.offset_by('8h').alias('dt'))
        raw=raw.with_columns(pl.col('dt').dt.date().alias('date'),(pl.col('dt').dt.hour().cast(pl.Int32)*60+pl.col('dt').dt.minute()).alias('minute'))
        meta=p.filter(pl.col('date').dt.strftime('%Y-%m')==ym)
        raw=raw.join(meta.select('symbol','date','row','reference','adv','advvol'),on=['symbol','date'],how='inner',maintain_order='left')
        slot=minute_slot(raw['minute'].to_numpy()); assert np.all(slot>=0),'Unexpected minute'
        rows=raw['row'].to_numpy().astype(np.int64); vals=raw.select('open','high','low','close','volume','amount').to_numpy()
        features,mask=encode(vals,raw['reference'].to_numpy(),raw['adv'].to_numpy(),raw['advvol'].to_numpy())
        cast=features.astype(np.float32); err=float(np.max(np.abs(features-cast)))
        # Scatter individual observed bars, leaving unobserved positions at zero + invalid mask.
        xmap[rows,slot//15,slot%15]=cast; mmap[rows,slot//15,slot%15]=mask
        good=(vals[:,0]>0)&(vals[:,2]>0)&(vals[:,4]>=0)
        check=raw.filter(pl.Series(good)).group_by('row').agg(pl.col('open').first(),pl.col('high').max(),pl.col('low').min(),pl.col('close').last(),pl.col('amount').sum().alias('amount64'),pl.len().alias('bars_raw')).join(meta,on='row',suffix='_panel')
        errors={c:float(check.select(((pl.col(c)-pl.col(c+'_panel')).abs()/pl.col(c+'_panel').abs()).max()).item()) for c in ['open','high','low','close']}
        amount_error=float(check.select(((pl.col('amount64')-pl.col('amount')).abs()/pl.col('amount').abs().clip(1,None)).max()).item())
        assert max(errors.values())<1e-6 and amount_error<1e-6
        assert len(check)==len(meta) and check.select((pl.col('bars_raw')==pl.col('bars')).all()).item()
        xmap.flush(); mmap.flush()
        rec=dict(month=ym,stock_days=len(meta),minute_rows=len(raw),float32_max_abs=err,price_relative_error=errors,amount64_vs_panel32_relative=amount_error,seconds=time.perf_counter()-t,**budget())
        audit.append(rec); write_json(dest/f'audit_{ym}.json',rec); print(json.dumps(rec),flush=True)
        del raw,features,cast,mask,vals,rows,check; gc.collect()
        # Unmap each completed month so file-backed pages cannot accumulate in RSS.
        xmap._mmap.close(); mmap._mmap.close()
        xmap=np.memmap(token_path,'float32','r+',shape=(n,17,15,8)); mmap=np.memmap(mask_path,'uint8','r+',shape=(n,17,15))
    con.close()
    write_json(dest/'manifest.json',dict(version=VERSION,complete=len(selected)==81,rows=n,shape=[n,17,120],dtype='<f4',mask='uint8 bit 0..5 per numeric channel; padding invalid',channels=CHANNELS,sorting='symbol,date',inputs={**input_hash,str(OUT/'data/panel.parquet'):sha256(OUT/'data/panel.parquet'),str(ROOT/'复权因子/all.parquet'):sha256(ROOT/'复权因子/all.parquet')},index_sha256=sha256(dest/'index.parquet'),audit=audit))

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--dest',default=str(DATA/'store')); a.add_argument('--months',nargs='*'); a.add_argument('--resume',action='store_true'); z=a.parse_args(); run(z.dest,z.months,z.resume)

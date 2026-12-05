# REBUILD/ARCHIVED PRECISION AUDIT ONLY: requires the deleted FP32 store; not used by Stage F.
"""Single-scan Arrow batches, resuming the stock-major ETL store safely."""
import gc
import json
import time
from pathlib import Path
import duckdb
import numpy as np
import polars as pl
import pyarrow as pa
from .etl import contexts,minute_slot,encode,CHANNELS
from .common import ROOT,OUT,DATA,VERSION,budget,sha256,write_json

def coalesced(reader,target=1000000):
    batches=[]; count=0
    for batch in reader:
        batches.append(batch); count+=batch.num_rows
        if count>=target:
            yield pa.Table.from_batches(batches)
            batches=[]; count=0
    if batches: yield pa.Table.from_batches(batches)

def main():
    dest=DATA/'store'; p=contexts(); n=len(p)
    assert n==8071541 and pl.read_parquet(dest/'index.parquet').equals(p.select('row','symbol','date','day_id','reference','adv','advvol','action'))
    assert not (dest/'manifest.json').exists()
    con=duckdb.connect(); con.execute("SET memory_limit='3GB'"); con.execute('SET threads=4')
    con.execute(f"SET temp_directory='{(dest/'spill').as_posix()}'")
    symbols=p['symbol'].unique().sort().to_list(); symbol_map={s:i for i,s in enumerate(symbols)}
    sid=p['symbol'].replace_strict(symbol_map,return_dtype=pl.Int32).to_numpy()
    dense=np.full((len(symbols),1636),-1,np.int32); dense[sid,p['day_id'].to_numpy()]=p['row'].to_numpy()
    dates=p.select('date','day_id').unique().sort('date'); ordinal=dates['date'].cast(pl.Int32).to_numpy(); first_date=int(ordinal.min())
    date_map=np.full(int(ordinal.max())-first_date+1,-1,np.int32); date_map[ordinal-first_date]=dates['day_id'].to_numpy()
    refs=p['reference'].to_numpy(); advs=p['adv'].to_numpy(); advvols=p['advvol'].to_numpy()
    def maps():
        return (np.memmap(dest/'tokens.f32',dtype='float32',mode='r+',shape=(n,17,15,8)),np.memmap(dest/'masks.u8',dtype='uint8',mode='r+',shape=(n,17,15)))
    xmap,mmap=maps(); hashes={}; all_audit=[]
    for year in range(2020,2027):
        sources=[ROOT/f'{year}.parquet'] if year<2026 else [ROOT/f'2026-{m:02d}.parquet' for m in range(1,10)]
        for source in sources:
            hashes[str(source)]=sha256(source)
            fingerprint=dest/f'input_{source.stem}.json'
            if fingerprint.exists(): assert json.loads(fingerprint.read_text())['sha256']==hashes[str(source)]
            else: write_json(fingerprint,dict(sha256=hashes[str(source)]))
            months=[f'{year}-{m:02d}' for m in range(1,13)] if year<2026 else [source.stem]
            months=[ym for ym in months if ym<='2026-09']
            pending=[ym for ym in months if not (dest/f'audit_{ym}.json').exists()]
            if not pending:
                all_audit.extend(json.loads((dest/f'audit_{ym}.json').read_text()) for ym in months); continue
            start=time.perf_counter()
            meta=p.filter(pl.col('date').dt.strftime('%Y-%m').is_in(pending)); count=len(meta)
            lookup=np.full(n,-1,np.int32); lookup[meta['row'].to_numpy()]=np.arange(count,dtype=np.int32)
            seen=np.zeros((count,32),np.uint8); amin=np.full(count,np.iinfo(np.int64).max,np.int64); amax=np.full(count,-1,np.int64)
            op=np.zeros(count); hi=np.full(count,-np.inf); low=np.full(count,np.inf); close=np.zeros(count); amount=np.zeros(count); bars=np.zeros(count,np.int64)
            errors_by_month={ym:0. for ym in pending}; rowcounts={ym:0 for ym in pending}
            lo=int((np.datetime64(min(pending)+'-01','ms')-np.timedelta64(8,'h')).astype('int64'))
            reader=con.sql(f"SELECT symbol,ts,open,high,low,close,volume,amount FROM read_parquet('{source.as_posix()}') WHERE ts>=? AND NOT(symbol LIKE '200%.XSHE' OR symbol LIKE '900%.XSHG')",params=[lo]).to_arrow_reader(batch_size=1000000)
            for batch_no,arrow in enumerate(coalesced(reader)):
                raw=pl.from_arrow(arrow)
                raw=raw.with_columns(pl.from_epoch('ts',time_unit='ms').dt.offset_by('8h').alias('dt'))
                raw=raw.with_columns(pl.col('dt').dt.date().alias('date'),(pl.col('dt').dt.hour().cast(pl.Int32)*60+pl.col('dt').dt.minute()).alias('minute'))
                raw_sid=raw['symbol'].replace_strict(symbol_map,default=-1,return_dtype=pl.Int32).to_numpy()
                date_offset=raw['date'].cast(pl.Int32).to_numpy()-first_date
                raw_day=date_map[date_offset.clip(0,len(date_map)-1)]
                rows=dense[raw_sid.clip(0),raw_day.clip(0)]
                keep=(raw_sid>=0)&(raw_day>=0)&(rows>=0)&(date_offset>=0)&(date_offset<len(date_map))
                keep &= lookup[rows.clip(0)]>=0
                raw=raw.filter(pl.Series(keep)); rows=rows[keep].astype(np.int64)
                if not len(raw): continue
                local=lookup[rows]; slot=minute_slot(raw['minute'].to_numpy())
                assert (slot>=0).all()
                assert len(np.unique(rows*255+slot))==len(rows),'Duplicate minute within batch'
                bit=(1<<(slot%8)).astype(np.uint8)
                assert not np.any(seen[local,slot//8]&bit),'Duplicate minute across batches'
                np.bitwise_or.at(seen,(local,slot//8),bit)
                vals=raw.select('open','high','low','close','volume','amount').to_numpy()
                features,mask=encode(vals,refs[rows],advs[rows],advvols[rows])
                cast=features.astype(np.float32)
                # All timestamps in this batch carry contemporaneous source-month tags.
                ym=raw['date'].dt.strftime('%Y-%m').to_numpy()
                diff=np.max(np.abs(features-cast),axis=1)
                for month in np.unique(ym):
                    selected=ym==month; errors_by_month[month]=max(errors_by_month[month],float(diff[selected].max())); rowcounts[month]+=int(selected.sum())
                xmap[rows,slot//15,slot%15]=cast; mmap[rows,slot//15,slot%15]=mask
                good=(vals[:,0]>0)&(vals[:,2]>0)&(vals[:,4]>=0)
                r=local[good]; v=vals[good]; ts=raw['ts'].to_numpy()[good]
                np.minimum.at(amin,r,ts); np.maximum.at(amax,r,ts)
                first=ts==amin[r]; last=ts==amax[r]; op[r[first]]=v[first,0]; close[r[last]]=v[last,3]
                np.maximum.at(hi,r,v[:,1]); np.minimum.at(low,r,v[:,2]); np.add.at(amount,r,v[:,5]); np.add.at(bars,r,1)
                if batch_no%100==0:
                    xmap.flush(); mmap.flush(); xmap._mmap.close(); mmap._mmap.close(); xmap,mmap=maps()
                    print('STREAM',source.name,batch_no,raw['date'].min(),raw['date'].max(),budget(),flush=True)
                del raw,features,cast,mask,vals,rows,local,ym,diff,v,r,ts
                if batch_no%100==0: gc.collect()
            xmap.flush(); mmap.flush(); del reader
            assert np.array_equal(bars,meta['bars'].to_numpy())
            for month in months:
                audit_path=dest/f'audit_{month}.json'
                if audit_path.exists(): all_audit.append(json.loads(audit_path.read_text())); continue
                selected=meta['date'].dt.strftime('%Y-%m').to_numpy()==month
                errs={name:float(np.max(np.abs(value[selected]-meta[name].to_numpy()[selected])/np.abs(meta[name].to_numpy()[selected]))) for name,value in [('open',op),('high',hi),('low',low),('close',close)]}
                ae=float(np.max(np.abs(amount[selected]-meta['amount'].to_numpy()[selected])/np.maximum(np.abs(meta['amount'].to_numpy()[selected]),1)))
                assert max(errs.values())<1e-6 and ae<1e-6
                rec=dict(month=month,stock_days=int(selected.sum()),minute_rows=rowcounts[month],float32_max_abs=errors_by_month[month],price_relative_error=errs,amount64_vs_panel32_relative=ae,seconds=(time.perf_counter()-start)/len(pending),engine='single_scan_arrow_1M_rows',**budget())
                write_json(audit_path,rec); all_audit.append(rec); print(json.dumps(rec),flush=True)
            del meta,lookup,seen,amin,amax,op,hi,low,close,amount,bars; gc.collect()
            xmap._mmap.close(); mmap._mmap.close(); xmap,mmap=maps()
    con.close()
    assert len(all_audit)==81 and sum(x['stock_days'] for x in all_audit)==n
    write_json(dest/'manifest.json',dict(version=VERSION,complete=True,rows=n,shape=[n,17,120],dtype='<f4',mask='uint8 bits0..5 valid numeric channels; padding invalid',channels=CHANNELS,sorting='symbol,date',inputs={**hashes,str(OUT/'data/panel.parquet'):sha256(OUT/'data/panel.parquet'),str(ROOT/'复权因子/all.parquet'):sha256(ROOT/'复权因子/all.parquet')},index_sha256=sha256(dest/'index.parquet'),audit=all_audit))

if __name__=='__main__': main()

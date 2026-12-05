from pathlib import Path
import duckdb,time
root=Path('/Users/jiangao/work/quant'); out=root/'research_reframe/audit_daily';out.mkdir(exist_ok=True)
c=duckdb.connect();c.execute("SET memory_limit='2GB'; SET threads=3; SET preserve_insertion_order=false; SET temp_directory='/Users/jiangao/work/quant/research_reframe/audit_daily/tmp'; SET max_temp_directory_size='2GB'")
for path in sorted(root.glob('20*.parquet')):
 target=out/path.name
 if target.exists(): continue
 t=time.time()
 q=f"""COPY (WITH base AS (
 SELECT symbol, ts, CAST(to_timestamp(ts/1000.0) AT TIME ZONE 'Asia/Shanghai' AS DATE) d,
 ((ts // 60000 + 480) % 1440)::INTEGER m, volume, amount
 FROM read_parquet('{path}')
 ), slots AS (SELECT *, CASE WHEN m BETWEEN 570 AND 690 THEN m-570 WHEN m BETWEEN 781 AND 900 THEN m-660 END slot FROM base)
 SELECT symbol,d,count(*) n, count(*) FILTER (WHERE slot IS NULL OR ts%60000 != 0) invalid_time,
 bit_count(bitstring_agg(CASE WHEN ts%60000=0 THEN slot END,0,240)) unique_slots,
 count(*) FILTER(WHERE volume>0) positive_volume_bars, count(*) FILTER(WHERE volume IS NULL) null_volume,
 count(*) FILTER(WHERE amount IS NULL) null_amount, min(ts) first_ts,max(ts) last_ts
 FROM slots GROUP BY symbol,d) TO '{target}' (FORMAT PARQUET, COMPRESSION ZSTD)"""
 try: c.execute(q); print(path.name,'ok',round(time.time()-t,1),flush=True)
 except Exception as e: print(path.name,'ERROR',str(e),flush=True);raise

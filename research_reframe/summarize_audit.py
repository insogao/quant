import duckdb,json
from pathlib import Path
c=duckdb.connect(); c.execute("set threads=3; set memory_limit='1200MB'")
base='/Users/jiangao/work/quant/'
c.execute(f"create view a as select * from read_parquet('{base}research_reframe/audit_daily/*.parquet') where symbol not like '200%.XSHE' and symbol not like '900%.XSHG'")
c.execute(f"create view f as select * from read_parquet('{base}cb_quant_db/data/stock_adjustment_factors/all.parquet')")
c.execute(f"create view cal as select cast(date as date) d, row_number() over(order by date) n from read_parquet('{base}cb_quant_db/data/zz_convertible_index_000832.parquet') where date between '2020-01-01' and '2026-09-30'")
c.execute("create temp table sy as select year(d) yr,symbol,min(d) first_d,max(d) last_d,count(*) day_count from a group by 1,2")
queries={
'year':'''select year(d) yr,count(distinct symbol) symbols,min(d) first,max(d) last,count(*) day_count,sum(n) bars,sum(case when unique_slots<241 then 1 else 0 end) incomplete_days,sum(241-coalesce(unique_slots,0)) missing_slots,sum(invalid_time) invalid_rows,sum(n-invalid_time-coalesce(unique_slots,0)) duplicate_valid_slots,sum(case when positive_volume_bars=0 then 1 else 0 end) zero_volume_days,sum(null_amount) null_amount from a group by 1 order by 1''',
'gap':'''select yr,sum(c2.n-c1.n+1-s.day_count) absent_days,count(*) filter(where c2.n-c1.n+1>s.day_count) symbols_affected from sy s join cal c1 on s.first_d=c1.d join cal c2 on s.last_d=c2.d group by yr order by yr''',
'samples':'''select symbol,min(d) first,max(d) last,count(*) day_count,sum(n) bars from a where symbol in ('600297.XSHG','002002.XSHE','002503.XSHE','600518.XSHG','600401.XSHG') group by symbol order by symbol''',
'factor':'''with x as (select symbol,min(d) min_d,count(*) n from f group by 1), y as (select symbol,min(d) first_d,max(d) last_d,count(*) day_count from a group by 1) select count(*) observed_symbols,count(*) filter(where x.symbol is not null) matched_symbols,count(*) filter(where x.symbol is null) unmatched_symbols,sum(y.day_count) day_count,sum(y.day_count) filter(where x.min_d<=y.first_d) days_symbols_with_baseline, count(*) filter(where x.min_d<=y.first_d) symbols_with_baseline from y left join x using(symbol)''',
'factor_unmatched':'''select distinct a.symbol from a anti join f using(symbol) order by 1''',
'factor_samples':'''select symbol,min(d) first,max(d) last,count(*) n from f where symbol in ('600297.XSHG','002002.XSHE','002503.XSHE','600518.XSHG','600401.XSHG') group by 1''',
'factor_summary':'''select count(*) n,count(distinct symbol) symbols,min(d) first,max(d) last,count(*) filter(where hfq_factor<=0 or hfq_factor is null) invalid from f''',
'index':f'''select symbol,count(*) n,min(trading_date) first,max(trading_date) last from read_parquet('{base}cb_quant_db/data/parquet/index_daily/source=pytdxdata/**/*.parquet',hive_partitioning=false) where trading_date between date '2020-01-02' and date '2026-09-30' group by symbol order by symbol''',
'calendar':'''select count(*) n,min(d) first,max(d) last from cal''',
'industry':f'''select count(*) n,count(distinct symbol) symbols,min(snapshot_date) first,max(snapshot_date) last,count(*) filter(where industry_sw is not null) sw_nonnull from read_parquet('{base}cb_quant_db/data/parquet/industry_membership/source=pytdxdata/**/*.parquet',hive_partitioning=false)'''
}
out={}
for name,q in queries.items():
 print(name,flush=True); cur=c.execute(q); out[name]={'columns':[d[0] for d in cur.description],'rows':cur.fetchall()}
Path(base+'research_reframe/audit_summary.json').write_text(json.dumps(out,default=str,ensure_ascii=False,indent=2))

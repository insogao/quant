import pandas as pd
import pyarrow.parquet as pq
import duckdb

con = duckdb.connect(":memory:")
con.execute("SET threads=2; SET memory_limit='1.5GB';")

print("=== PANEL SUMMARY ===")
q = """
SELECT
  CASE
    WHEN symbol LIKE '60%.XSHG' THEN 'SH_MAIN'
    WHEN symbol LIKE '688%.XSHG' THEN 'STAR'
    WHEN symbol LIKE '689%.XSHG' THEN 'CDR'
    WHEN symbol LIKE '00%.XSHE' THEN 'SZ_MAIN'
    WHEN symbol LIKE '30%.XSHE' THEN 'CHINEXT'
    WHEN symbol LIKE '%.XBSE' OR symbol LIKE '%.BJ' OR symbol LIKE '43%' OR symbol LIKE '83%' OR symbol LIKE '87%' OR symbol LIKE '920%' THEN 'BSE'
    ELSE 'OTHER'
  END AS board,
  count(DISTINCT symbol) AS n_syms,
  count(*) AS n_rows,
  min(date) AS min_dt,
  max(date) AS max_dt
FROM read_parquet('D:/quant/research_reframe/data/panel.parquet')
GROUP BY 1 ORDER BY 2 DESC
"""
print(con.execute(q).df().to_string())

print("\n=== OTHER / BSE SYMBOL EXAMPLES ===")
print(con.execute("""
SELECT DISTINCT symbol FROM read_parquet('D:/quant/research_reframe/data/panel.parquet')
WHERE NOT (symbol LIKE '60%.XSHG' OR symbol LIKE '688%.XSHG' OR symbol LIKE '00%.XSHE' OR symbol LIKE '30%.XSHE')
ORDER BY 1 LIMIT 30
""").df().to_string())

print("\n=== STOCKS WITH LARGE GAPS (CANDIDATE SUSPENSIONS) ===")
print(con.execute("""
WITH s AS (
  SELECT symbol, min(date) AS d0, max(date) AS d1, count(*) AS n_days,
         sum(CASE WHEN volume <= 0 OR volume IS NULL THEN 1 ELSE 0 END) AS zero_vol_days
  FROM read_parquet('D:/quant/research_reframe/data/panel.parquet')
  GROUP BY symbol
),
cal AS (
  SELECT date, row_number() OVER (ORDER BY date) AS rn
  FROM (SELECT DISTINCT date FROM read_parquet('D:/quant/research_reframe/data/panel.parquet'))
)
SELECT s.symbol, s.d0, s.d1, s.n_days, (c1.rn - c0.rn + 1) AS span_days,
       (c1.rn - c0.rn + 1 - s.n_days) AS missing_days, s.zero_vol_days
FROM s
JOIN cal c0 ON s.d0 = c0.date
JOIN cal c1 ON s.d1 = c1.date
WHERE (c1.rn - c0.rn + 1 - s.n_days) >= 15 OR s.zero_vol_days >= 15
ORDER BY missing_days DESC, zero_vol_days DESC
LIMIT 25
""").df().to_string())

print("\n=== CANDIDATE DELISTED STOCKS BY LAST YEAR ===")
print(con.execute("""
SELECT extract(year FROM max_dt) AS last_yr, count(*) AS n_syms,
       string_agg(symbol, ', ' ORDER BY symbol)[:120] AS examples
FROM (
  SELECT symbol, max(date) AS max_dt
  FROM read_parquet('D:/quant/research_reframe/data/panel.parquet')
  GROUP BY symbol
)
WHERE max_dt < DATE '2026-09-01'
GROUP BY 1 ORDER BY 1
""").df().to_string())

print("\n=== JISILU 746 DELISTED CB BREAKDOWN ===")
j = pd.read_parquet(r"D:\quant\cb_quant_db\data\exit_sources\jisilu_delisted_snapshot.parquet")
j["delist_year"] = pd.to_datetime(j["delist_dt"], errors="coerce").dt.year
j["exchange"] = j["bond_id"].astype(str).map(lambda x: "SH" if x.startswith(("11", "10", "13")) else ("SZ" if x.startswith("12") else "OTHER"))
print("By delist_year x exchange:")
print(pd.crosstab(j["delist_year"].fillna(-1).astype(int), j["exchange"]))
print("\nBy delist_notes top 20:")
print(j["delist_notes"].fillna("NULL").value_counts().head(20))

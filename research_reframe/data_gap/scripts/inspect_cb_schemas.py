import duckdb
from pathlib import Path
import pyarrow.parquet as pq

con = duckdb.connect(":memory:")
con.execute("SET threads=2; SET memory_limit='1GB';")

for name, glob_pat in [
    ("bond_daily", r"D:\quant\cb_quant_db\data\parquet\bond_daily"),
    ("bond_minute", r"D:\quant\cb_quant_db\data\parquet\bond_minute"),
    ("bond_terms", r"D:\quant\cb_quant_db\data\parquet\bond_terms"),
    ("sup_1m", r"D:\quant\cb_quant_db\data\supplement\1m"),
    ("sup_5m", r"D:\quant\cb_quant_db\data\supplement\5m"),
]:
    files = [p for p in Path(glob_pat).rglob("*.parquet") if "_skeleton" not in str(p)]
    print(f"=== {name}: {len(files)} files ===")
    if files:
        sample = files[-1]
        print("  sample file:", sample)
        print("  schema:", pq.read_schema(sample).names)
        df = con.execute(f"SELECT * FROM read_parquet('{str(sample).replace(chr(92), '/')}') LIMIT 2").df()
        print(df.to_string())

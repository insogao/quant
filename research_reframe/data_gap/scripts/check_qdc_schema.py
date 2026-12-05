import pyarrow.parquet as pq
import duckdb

print(pq.read_schema(r"D:\quant\2020.parquet"))
con = duckdb.connect(":memory:")
con.execute("SET threads=2; SET memory_limit='1GB';")
print(con.execute("SELECT * FROM read_parquet('D:/quant/2020.parquet') LIMIT 5").df().to_string())

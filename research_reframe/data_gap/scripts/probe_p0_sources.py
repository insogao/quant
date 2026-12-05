import duckdb
import httpx
import urllib.request
from pathlib import Path

print("=== 1. Test DuckDB remote httpfs ATTACH on ashare_pit.duckdb ===")
try:
    url = "https://github.com/noblechang/a-share-data/releases/download/FREE_DATA_v0/ashare_pit.duckdb"
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        final_url = r.geturl()
        print("FINAL URL:", final_url[:120], "LEN:", r.headers.get("Content-Length"), "RANGES:", r.headers.get("Accept-Ranges"))
    con = duckdb.connect(":memory:")
    con.execute("SET threads=2; SET memory_limit='1GB';")
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute(f"ATTACH '{final_url}' AS pit (READ_ONLY);")
    tables = con.execute("SELECT table_name FROM information_schema.tables WHERE table_catalog='pit'").fetchall()
    print("TABLES:", tables)
    for (t,) in tables:
        cnt = con.execute(f"SELECT count(*) FROM pit.{t}").fetchone()[0]
        cols = con.execute(f"DESCRIBE pit.{t}").fetchall()
        print(f"  {t}: {cnt} rows, cols={[c[0] for c in cols]}")
except Exception as e:
    print("DUCKDB REMOTE ATTACH ERR:", type(e).__name__, e)

print("\n=== 2. Test Shenwan XLS direct GET (no proxy) ===")
pem = Path(r"D:\quant\research_reframe\data_gap\third_party\CNEquity\src\cnequity\datasets\industry_members\geotrust_g2_tls_cn_rsa4096.pem")
ctx = httpx.create_ssl_context()
ctx.load_verify_locations(cafile=str(pem))
sw_url = "https://www.swsresearch.com/swindex/pdf/SwClass2021/StockClassifyUse_stock.xls"
try:
    with httpx.Client(timeout=30.0, follow_redirects=True, verify=ctx, trust_env=False) as c:
        with c.stream("GET", sw_url, headers={"User-Agent": "Mozilla/5.0"}) as r:
            print("SW XLS GET (trust_env=False):", r.status_code, r.headers.get("content-length"), r.headers.get("content-type"))
            if r.status_code == 200:
                data = r.read()
                print("Downloaded bytes:", len(data))
                out_dir = Path(r"D:\quant\research_reframe\data_gap\samples")
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "StockClassifyUse_stock.xls").write_bytes(data)
except Exception as e:
    print("SW XLS ERR:", type(e).__name__, e)

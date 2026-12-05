import duckdb
import baostock as bs

con = duckdb.connect(":memory:")
con.execute("SET threads=2; SET memory_limit='1GB';")

# Check specific candidate stocks in panel.parquet
candidates = [
    # SH Main (5)
    "600519.XSHG", "600036.XSHG", "601318.XSHG", "600900.XSHG", "601988.XSHG",
    # SZ Main (4)
    "000001.XSHE", "000002.XSHE", "000858.XSHE", "002594.XSHE",
    # ChiNext (4, incl 301xxx newer IPO)
    "300750.XSHE", "300059.XSHE", "300015.XSHE", "301269.XSHE",
    # STAR (4, incl newer IPO)
    "688981.XSHG", "688111.XSHG", "688008.XSHG", "688256.XSHG",
    # BSE (3)
    "920000.XBSE", "920001.XBSE", "920002.XBSE",
    # Delisted across years 2020-2025 (5)
    "300104.XSHE", "002450.XSHE", "000585.XSHE", "002503.XSHE", "600297.XSHG",
    # Historically ST (3)
    "600518.XSHG", "000004.XSHE", "002002.XSHE",
    # Long suspended (2)
    "000670.XSHE", "000792.XSHE",
]
print("Total candidates:", len(candidates))
syms_sql = ",".join(f"'{s}'" for s in candidates)
df = con.execute(f"""
SELECT symbol, min(date) AS d0, max(date) AS d1, count(*) AS n_days,
       sum(CASE WHEN volume <= 0 OR volume IS NULL THEN 1 ELSE 0 END) AS zero_vol
FROM read_parquet('D:/quant/research_reframe/data/panel.parquet')
WHERE symbol IN ({syms_sql}) AND date < DATE '2026-10-01'
GROUP BY symbol ORDER BY symbol
""").df()
print(df.to_string())
missing = set(candidates) - set(df["symbol"])
print("Missing from panel:", missing)

# Quick BaoStock probe on 3 symbols: 600297 (delisted), 600518 (ST), 920000 (BSE) + query_all_stock
lg = bs.login()
print("\nBaoStock login:", lg.error_code, lg.error_msg)
for code in ["sh.600297", "sh.600518", "bj.920000", "sh.600519"]:
    rs = bs.query_stock_basic(code=code)
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    print("stock_basic", code, rs.error_code, rows)
    rs2 = bs.query_history_k_data_plus(code, "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,isST", start_date="2020-01-02", end_date="2020-01-10", frequency="d", adjustflag="3")
    r2 = []
    while rs2.error_code == "0" and rs2.next():
        r2.append(rs2.get_row_data())
    print("  k_data 2020-01:", rs2.error_code, len(r2), r2[:2])

# Test query_all_stock(day) historical code_name for 600518 on 2020-06-01 vs 2025-06-03
for d in ["2020-06-01", "2025-06-03"]:
    rs = bs.query_all_stock(day=d)
    found = {}
    bj_cnt = 0
    total = 0
    while rs.error_code == "0" and rs.next():
        row = rs.get_row_data()
        total += 1
        if row[0].startswith("bj."):
            bj_cnt += 1
        if row[0] in ("sh.600518", "sh.600297", "sz.000792", "sz.000004"):
            found[row[0]] = row
    print(f"query_all_stock({d}): total={total}, bj_cnt={bj_cnt}, sample={found}")
bs.logout()

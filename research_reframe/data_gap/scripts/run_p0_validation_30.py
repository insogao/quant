import csv
import json
import math
import time
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import baostock as bs
import duckdb
import httpx
import numpy as np
import pandas as pd

OUT_DIR = Path(r"D:\quant\research_reframe\data_gap\samples")
RES_DIR = OUT_DIR / "p0_validation_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

CUTOFF = "2026-10-01"

ROSTER = [
    # SH Main (5)
    ("600519.XSHG", "sh.600519", "SH_MAIN", "贵州茅台", "active"),
    ("600036.XSHG", "sh.600036", "SH_MAIN", "招商银行", "active"),
    ("601318.XSHG", "sh.601318", "SH_MAIN", "中国平安", "active"),
    ("600900.XSHG", "sh.600900", "SH_MAIN", "长江电力", "active"),
    ("601988.XSHG", "sh.601988", "SH_MAIN", "中国银行", "active"),
    # SZ Main (4)
    ("000001.XSHE", "sz.000001", "SZ_MAIN", "平安银行", "active"),
    ("000002.XSHE", "sz.000002", "SZ_MAIN", "万科A", "active"),
    ("000858.XSHE", "sz.000858", "SZ_MAIN", "五粮液", "active"),
    ("002594.XSHE", "sz.002594", "SZ_MAIN", "比亚迪", "active"),
    # ChiNext (4)
    ("300750.XSHE", "sz.300750", "CHINEXT", "宁德时代", "active"),
    ("300059.XSHE", "sz.300059", "CHINEXT", "东方财富", "active"),
    ("300015.XSHE", "sz.300015", "CHINEXT", "爱尔眼科", "active"),
    ("301269.XSHE", "sz.301269", "CHINEXT", "华大九天", "ipo_2022"),
    # STAR (4)
    ("688981.XSHG", "sh.688981", "STAR", "中芯国际", "ipo_2020"),
    ("688111.XSHG", "sh.688111", "STAR", "金山办公", "active"),
    ("688008.XSHG", "sh.688008", "STAR", "澜起科技", "active"),
    ("688256.XSHG", "sh.688256", "STAR", "寒武纪", "ipo_2020"),
    # BSE (3)
    ("920000.XBSE", "bj.920000", "BSE", "安徽凤凰(北交)", "bse_2020"),
    ("920001.XBSE", "bj.920001", "BSE", "纬达光电(北交)", "bse_2022"),
    ("920002.XBSE", "bj.920002", "BSE", "万达轴承(北交)", "bse_2024"),
    # Delisted (5)
    ("300104.XSHE", "sz.300104", "DELISTED_CHINEXT", "乐视退", "delisted_2020"),
    ("002450.XSHE", "sz.002450", "DELISTED_SZ_MAIN", "康得退", "delisted_2021"),
    ("000585.XSHE", "sz.000585", "DELISTED_SZ_MAIN", "东电退", "delisted_2022"),
    ("002503.XSHE", "sz.002503", "DELISTED_SZ_MAIN", "搜于特", "delisted_2023"),
    ("600297.XSHG", "sh.600297", "DELISTED_SH_MAIN", "广汇汽车", "delisted_2024"),
    # Historically ST (3)
    ("600518.XSHG", "sh.600518", "HIST_ST_SH_MAIN", "康美药业(曾ST)", "st_recovered"),
    ("000004.XSHE", "sz.000004", "HIST_ST_SZ_MAIN", "国华退(曾ST)", "st_delisted_2026"),
    ("002002.XSHE", "sz.002002", "HIST_ST_SZ_MAIN", "鸿达兴业(曾ST)", "st_delisted_2024"),
    # Long Suspended (2)
    ("000670.XSHE", "sz.000670", "LONG_SUSP_SZ_MAIN", "盈方微(长停牌)", "long_suspended"),
    ("000792.XSHE", "sz.000792", "LONG_SUSP_ST_SZ_MAIN", "盐湖股份(长停+ST)", "long_suspended_st"),
]

roster_df = pd.DataFrame(ROSTER, columns=["symbol", "bs_code", "stratum", "name_hint", "tag"])
roster_df.to_csv(OUT_DIR / "p0_sample30_roster.csv", index=False, encoding="utf-8-sig")
SYMBOLS = [r[0] for r in ROSTER]
BS_TO_SYM = {r[1]: r[0] for r in ROSTER}
SYM_TO_STRATUM = {r[0]: r[2] for r in ROSTER}

# 1. Load panel.parquet + trading calendar (< 2026-10-01)
print("[1/6] Loading panel.parquet and trading calendar...")
con = duckdb.connect(":memory:")
con.execute("SET threads=2; SET memory_limit='1.5GB';")
syms_sql = ",".join(f"'{s}'" for s in SYMBOLS)
panel_df = con.execute(f"""
    SELECT symbol, CAST(date AS VARCHAR) AS date, open, high, low, close, volume, amount, bars, prev_close, factor
    FROM read_parquet('D:/quant/research_reframe/data/panel.parquet')
    WHERE symbol IN ({syms_sql}) AND date < DATE '{CUTOFF}'
    ORDER BY symbol, date
""").df()
cal_dates = con.execute(f"""
    SELECT DISTINCT CAST(date AS VARCHAR) AS date
    FROM read_parquet('D:/quant/research_reframe/data/panel.parquet')
    WHERE date < DATE '{CUTOFF}'
    ORDER BY 1
""").df()["date"].tolist()
assert all(d < CUTOFF for d in cal_dates), "Holdout leak!"
assert all(d < CUTOFF for d in panel_df["date"]), "Holdout leak!"
print(f"  panel rows={len(panel_df)}, cal_dates={len(cal_dates)} ({cal_dates[0]}..{cal_dates[-1]})")

# 2. Aggregate QDC 1-minute files directly for the 30 stocks (streaming file by file)
print("[2/6] Aggregating QDC 1-minute parquets for 30 stocks...")
qdc_files = [
    f"D:/quant/{y}.parquet" for y in range(2020, 2026)
] + [
    f"D:/quant/2026-{m:02d}.parquet" for m in range(1, 10)
]
qdc_parts = []
for f in qdc_files:
    part = con.execute(f"""
        WITH m AS (
            SELECT
                symbol,
                strftime(epoch_ms(ts) + INTERVAL 8 HOUR, '%Y-%m-%d') AS date,
                ts, open, high, low, close, volume, amount
            FROM read_parquet('{f}')
            WHERE symbol IN ({syms_sql})
        )
        SELECT
            symbol, date,
            arg_min(open, ts) AS open,
            max(high) AS high,
            min(low) AS low,
            arg_max(close, ts) AS close,
            sum(volume) AS volume,
            sum(amount) AS amount,
            count(*) AS bars
        FROM m
        WHERE date < '{CUTOFF}'
        GROUP BY symbol, date
    """).df()
    qdc_parts.append(part)
qdc_df = pd.concat(qdc_parts, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
qdc_df.to_parquet(OUT_DIR / "qdc_agg30.parquet", index=False)
print(f"  qdc_agg30 rows={len(qdc_df)}")

# 3. Fetch BaoStock for all 30 stocks (year by year to avoid hangs)
print("[3/6] Fetching BaoStock data for 30 stocks...")
lg = bs.login()
print("  BaoStock login:", lg.error_code, lg.error_msg)

bs_basic_rows = []
bs_k_rows = []
bs_ind_rows = []
bs_adj_rows = []
bs_share_rows = []

K_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,isST,peTTM,pbMRQ,psTTM"
YEAR_SLICES = [
    ("2020-01-01", "2020-12-31"),
    ("2021-01-01", "2021-12-31"),
    ("2022-01-01", "2022-12-31"),
    ("2023-01-01", "2023-12-31"),
    ("2024-01-01", "2024-12-31"),
    ("2025-01-01", "2025-12-31"),
    ("2026-01-01", "2026-09-30"),
]

def relogin():
    try:
        bs.logout()
    except Exception:
        pass
    time.sleep(0.5)
    bs.login()

for sym, bs_code, stratum, name_hint, tag in ROSTER:
    # stock_basic
    rs = bs.query_stock_basic(code=bs_code)
    got_basic = False
    while rs.error_code == "0" and rs.next():
        bs_basic_rows.append([sym] + rs.get_row_data())
        got_basic = True
    if not got_basic:
        bs_basic_rows.append([sym, bs_code, "", "", "", "", ""])

    if bs_code.startswith("bj."):
        # Already verified bj.* returns 10004011; record cleanly and skip
        continue

    # industry
    rs_ind = bs.query_stock_industry(code=bs_code)
    while rs_ind.error_code == "0" and rs_ind.next():
        bs_ind_rows.append([sym] + rs_ind.get_row_data())

    # adjust factor
    rs_adj = bs.query_adjust_factor(code=bs_code, start_date="2020-01-01", end_date="2026-09-30")
    while rs_adj.error_code == "0" and rs_adj.next():
        bs_adj_rows.append([sym] + rs_adj.get_row_data())

    # profit_data Q4 (for totalShare / liqaShare)
    for yr in range(2019, 2026):
        rs_p = bs.query_profit_data(code=bs_code, year=yr, quarter=4)
        if rs_p.error_code == "0":
            flds = rs_p.fields
            while rs_p.next():
                d = dict(zip(flds, rs_p.get_row_data()))
                bs_share_rows.append({
                    "symbol": sym,
                    "bs_code": bs_code,
                    "year": yr,
                    "pubDate": d.get("pubDate"),
                    "statDate": d.get("statDate"),
                    "totalShare": d.get("totalShare"),
                    "liqaShare": d.get("liqaShare"),
                })

    # daily k-data sliced by year
    sym_cnt = 0
    for s_dt, e_dt in YEAR_SLICES:
        for attempt in range(2):
            rs_k = bs.query_history_k_data_plus(
                bs_code, K_FIELDS, start_date=s_dt, end_date=e_dt, frequency="d", adjustflag="3"
            )
            if rs_k.error_code == "0":
                while rs_k.next():
                    row = rs_k.get_row_data()
                    if row and row[0] < CUTOFF:
                        bs_k_rows.append([sym] + row)
                        sym_cnt += 1
                break
            else:
                relogin()
    print(f"  BaoStock {sym} ({stratum}): {sym_cnt} daily rows")

bs.logout()

bs_basic_df = pd.DataFrame(bs_basic_rows, columns=["symbol", "code", "code_name", "ipoDate", "outDate", "type", "status"])
bs_basic_df.to_csv(OUT_DIR / "baostock_basic30.csv", index=False, encoding="utf-8-sig")

bs_k_cols = ["symbol"] + K_FIELDS.split(",")
bs_k_df = pd.DataFrame(bs_k_rows, columns=bs_k_cols)
for col in ["open", "high", "low", "close", "preclose", "volume", "amount", "turn", "pctChg", "peTTM", "pbMRQ", "psTTM"]:
    bs_k_df[col] = pd.to_numeric(bs_k_df[col], errors="coerce")
bs_k_df.to_parquet(OUT_DIR / "baostock_sample30.parquet", index=False)

bs_ind_df = pd.DataFrame(bs_ind_rows, columns=["symbol", "updateDate", "code", "code_name", "industry", "industryClassification"])
bs_ind_df.to_csv(OUT_DIR / "baostock_industry30.csv", index=False, encoding="utf-8-sig")

bs_adj_df = pd.DataFrame(bs_adj_rows, columns=["symbol", "code", "dividOperateDate", "foreAdjustFactor", "backAdjustFactor", "adjustFactor"])
bs_adj_df.to_csv(OUT_DIR / "baostock_adj30.csv", index=False, encoding="utf-8-sig")

bs_share_df = pd.DataFrame(bs_share_rows)
bs_share_df.to_csv(OUT_DIR / "baostock_shares30.csv", index=False, encoding="utf-8-sig")
print(f"  BaoStock totals: daily={len(bs_k_df)}, ind={len(bs_ind_df)}, adj={len(bs_adj_df)}, shares={len(bs_share_df)}")

# 4. EastMoney RPT_F10_EH_EQUITY (share_structure) for 30 stocks (stop on 403/block!)
print("[4/6] Fetching EastMoney RPT_F10_EH_EQUITY share_structure for 30 stocks...")
em_share_rows = []
em_status = "ok"
em_url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
with httpx.Client(timeout=20.0, trust_env=False, headers={"User-Agent": "Mozilla/5.0"}) as client:
    secucodes = []
    for sym, _, _, _, _ in ROSTER:
        c, ex = sym.split(".")
        suf = "SH" if ex == "XSHG" else ("SZ" if ex == "XSHE" else "BJ")
        secucodes.append((sym, f"{c}.{suf}"))
    for sym, sc in secucodes:
        try:
            r = client.get(em_url, params={
                "reportName": "RPT_F10_EH_EQUITY",
                "columns": "SECUCODE,END_DATE,TOTAL_SHARES,LIMITED_SHARES,UNLIMITED_SHARES,LISTED_A_SHARES,FREELIQCI_SHARES,CHANGE_REASON,NOTICE_DATE",
                "filter": f'(SECUCODE="{sc}")(END_DATE<=\'2026-09-30\')',
                "pageNumber": 1,
                "pageSize": 200,
                "sortColumns": "END_DATE",
                "sortTypes": "1",
            })
            if r.status_code in (403, 429):
                em_status = f"stopped_http_{r.status_code}"
                print(f"  Stopping EastMoney on HTTP {r.status_code}")
                break
            js = r.json()
            data = (js.get("result") or {}).get("data") or []
            for item in data:
                item["symbol"] = sym
                em_share_rows.append(item)
            time.sleep(0.15)
        except Exception as e:
            print(f"  EastMoney {sym} err: {e}")
            em_status = f"error_{type(e).__name__}"
            break

em_share_df = pd.DataFrame(em_share_rows)
em_share_df.to_csv(OUT_DIR / "eastmoney_share_structure30.csv", index=False, encoding="utf-8-sig")
print(f"  EastMoney share_structure: status={em_status}, rows={len(em_share_df)}, unique_syms={em_share_df['symbol'].nunique() if len(em_share_df) else 0}")

# 5. Secondary check for BSE daily bars via EastMoney push2his (only 3 BSE stocks + 2 SH/SZ sanity checks, stop on 403)
print("[5/6] Probing EastMoney push2his for 3 BSE stocks + 2 SH/SZ sanity stocks...")
bse_probe_rows = []
bse_probe_status = "ok"
with httpx.Client(timeout=20.0, trust_env=False, headers={"User-Agent": "Mozilla/5.0"}) as client:
    for sym, secid in [
        ("920000.XBSE", "0.920000"),
        ("920001.XBSE", "0.920001"),
        ("920002.XBSE", "0.920002"),
        ("600297.XSHG", "1.600297"),
        ("600519.XSHG", "1.600519"),
    ]:
        try:
            r = client.get("https://push2his.eastmoney.com/api/qt/stock/kline/get", params={
                "secid": secid,
                "fields1": "f1,f2,f3,f4,f5,f6",
                "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
                "klt": 101,
                "fqt": 0,
                "beg": "20200101",
                "end": "20260930",
            })
            if r.status_code in (403, 429):
                bse_probe_status = f"stopped_http_{r.status_code}"
                print(f"  Stopping push2his on HTTP {r.status_code}")
                break
            js = r.json()
            klines = (js.get("data") or {}).get("klines") or []
            print(f"  push2his {sym} ({secid}): {len(klines)} rows")
            for k in klines:
                parts = k.split(",")
                if len(parts) >= 7 and parts[0] < CUTOFF:
                    bse_probe_rows.append({
                        "symbol": sym,
                        "date": parts[0],
                        "open": float(parts[1]),
                        "close": float(parts[2]),
                        "high": float(parts[3]),
                        "low": float(parts[4]),
                        "volume": float(parts[5]) * 100.0,  # 手 -> 股
                        "amount": float(parts[6]),
                    })
            time.sleep(0.2)
        except Exception as e:
            print(f"  push2his {sym} err: {e}")
            bse_probe_status = f"error_{type(e).__name__}"
            break

em_k_df = pd.DataFrame(bse_probe_rows)
if len(em_k_df):
    em_k_df.to_parquet(OUT_DIR / "eastmoney_bse_probe.parquet", index=False)

# 6. Shenwan historical industry check for 30 stocks
print("[6/6] Extracting Shenwan historical industry for 30 stocks...")
sw_df = pd.read_excel(OUT_DIR / "StockClassifyUse_stock.xls", dtype=str)
sw_df["code6"] = sw_df["股票代码"].astype(str).str.zfill(6)
sw_df["in_date"] = pd.to_datetime(sw_df["计入日期"], errors="coerce").dt.strftime("%Y-%m-%d")
sw_df = sw_df[sw_df["in_date"] < CUTOFF].copy()
code_map = {s.split(".")[0]: s for s in SYMBOLS}
sw30 = sw_df[sw_df["code6"].isin(code_map)].copy()
sw30["symbol"] = sw30["code6"].map(code_map)
sw30.to_csv(OUT_DIR / "sw_industry30.csv", index=False, encoding="utf-8-sig")
print(f"  Shenwan 30-stock coverage: {sw30['symbol'].nunique()}/30 symbols, {len(sw30)} interval rows")

print("\nData collection complete! Starting reconciliation analysis...")

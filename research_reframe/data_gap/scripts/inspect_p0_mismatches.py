import pandas as pd
import numpy as np
from pathlib import Path

OUT_DIR = Path(r"D:\quant\research_reframe\data_gap\samples")
RES_DIR = OUT_DIR / "p0_validation_results"

print("=== 1. ST SUMMARY BY SYMBOL ===")
st = pd.read_csv(RES_DIR / "st_summary_by_symbol.csv")
print(st[st["st_days"] > 0].to_string())

print("\n=== 2. ALL 10 PRICE LIMIT EXCEPTIONS ===")
exc = pd.read_csv(RES_DIR / "price_limit_rule_exceptions.csv")
print(exc[["symbol", "date", "open", "high", "low", "close", "preclose", "pctChg", "isST_int", "rule_pct", "limit_up", "limit_down", "exc_category"]].to_string())

print("\n=== 3. BAOSTOCK vs PANEL OHLC MISMATCHES (>0.01 CNY) ===")
bp = pd.read_csv(RES_DIR / "mismatches_baostock_vs_panel.csv")
price_mis = bp[
    ((bp["open_panel"] - bp["open_bs"]).abs() > 0.011) |
    ((bp["high_panel"] - bp["high_bs"]).abs() > 0.011) |
    ((bp["low_panel"] - bp["low_bs"]).abs() > 0.011) |
    ((bp["close_panel"] - bp["close_bs"]).abs() > 0.011)
]
print(f"Price mismatch rows (>0.01 CNY): {len(price_mis)}")
print(price_mis.head(20).to_string())
print("\nClose mismatch rows (>0.01 CNY):")
print(bp[(bp["close_panel"] - bp["close_bs"]).abs() > 0.011].to_string())
print("\nVolume >1% mismatch rows:", len(bp[(bp["volume_panel"] - bp["volume_bs"]).abs() / bp["volume_bs"].clip(lower=1) > 0.01]))
print(bp[(bp["volume_panel"] - bp["volume_bs"]).abs() / bp["volume_bs"].clip(lower=1) > 0.01].head(10).to_string())

print("\n=== 4. EASTMONEY BSE vs PANEL MISMATCH BREAKDOWN BY SYMBOL ===")
ep = pd.read_csv(RES_DIR / "mismatches_eastmoney_vs_panel.csv")
print(ep["symbol"].value_counts())
print(ep.head(10).to_string())

print("\n=== 5. BAOSTOCK-ONLY ADJ FACTOR EVENTS (8 events) ===")
adj = pd.read_csv(RES_DIR / "adj_factor_reconciliation.csv")
print(adj[adj["_merge"] != "both"][["symbol", "eff_date", "dividOperateDate", "hfq_factor", "backAdjustFactor", "_merge"]].to_string())

print("\n=== 6. BAOSTOCK INDUSTRY MISSING STOCKS ===")
bi = pd.read_csv(OUT_DIR / "baostock_industry30.csv")
print(bi[bi["industry"].isna() | (bi["industry"].astype(str).str.strip() == "")].to_string())

print("\n=== 7. MARKET CAP CHECK: LISTED_A_SHARES vs UNLIMITED_SHARES ===")
em_s = pd.read_csv(OUT_DIR / "eastmoney_share_structure30.csv")
em_s["end_dt"] = pd.to_datetime(em_s["END_DATE"], errors="coerce")
em_s["LISTED_A_SHARES"] = pd.to_numeric(em_s["LISTED_A_SHARES"], errors="coerce")
em_s["UNLIMITED_SHARES"] = pd.to_numeric(em_s["UNLIMITED_SHARES"], errors="coerce")
em_s = em_s.dropna(subset=["end_dt"]).sort_values("end_dt")

bs_k = pd.read_parquet(OUT_DIR / "baostock_sample30.parquet")
bs_mv = bs_k[(bs_k["tradestatus"].astype(str) == "1") & (bs_k["turn"] > 0) & (bs_k["volume"] > 0) & (bs_k["close"] > 0)].copy()
bs_mv["bs_float_shares"] = bs_mv["volume"] / (bs_mv["turn"] / 100.0)
bs_mv["dt"] = pd.to_datetime(bs_mv["date"])
bs_mv = bs_mv.sort_values("dt")
m = pd.merge_asof(bs_mv, em_s[["symbol", "end_dt", "LISTED_A_SHARES", "UNLIMITED_SHARES"]], left_on="dt", right_on="end_dt", by="symbol", direction="backward")
v = m[m["LISTED_A_SHARES"].notna() & (m["LISTED_A_SHARES"] > 0)].copy()
v["rel_a"] = (v["bs_float_shares"] - v["LISTED_A_SHARES"]).abs() / v["LISTED_A_SHARES"]
v["rel_u"] = (v["bs_float_shares"] - v["UNLIMITED_SHARES"]).abs() / v["UNLIMITED_SHARES"]
print("Match vs LISTED_A_SHARES: <=1%:", round(float((v["rel_a"] <= 0.01).mean()), 6), "<=5%:", round(float((v["rel_a"] <= 0.05).mean()), 6), "median_rel:", round(float(v["rel_a"].median()), 6))
print("Match vs UNLIMITED_SHARES: <=1%:", round(float((v["rel_u"] <= 0.01).mean()), 6), "<=5%:", round(float((v["rel_u"] <= 0.05).mean()), 6))
print("Symbols with >5% mismatch even on LISTED_A_SHARES:")
bad = v[v["rel_a"] > 0.05].groupby("symbol")["rel_a"].agg(["count", "median"])
print(bad.to_string())

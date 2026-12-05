import pandas as pd
import duckdb
from pathlib import Path

OUT_DIR = Path(r"D:\quant\research_reframe\data_gap\samples")
OUT_DIR.mkdir(parents=True, exist_ok=True)

j = pd.read_parquet(r"D:\quant\cb_quant_db\data\exit_sources\jisilu_delisted_snapshot.parquet")
j["bond_id"] = j["bond_id"].astype(str).str.strip()
j["delist_dt_parsed"] = pd.to_datetime(j["delist_dt"], errors="coerce")
j["delist_year"] = j["delist_dt_parsed"].dt.year
j["exchange"] = j["bond_id"].map(lambda x: "SH" if x.startswith(("11", "10")) else ("SZ" if x.startswith("12") else "EB_OR_OTHER"))
j["notes"] = j["delist_notes"].fillna("").astype(str)

# Filter strictly to study window delistings (2020-01-01 to 2026-09-30)
win = j[(j["delist_dt_parsed"] >= "2020-01-01") & (j["delist_dt_parsed"] < "2026-10-01") & (j["exchange"].isin(["SH", "SZ"]))].copy()
print("Study-window delisted CBs (2020-01-01..2026-09-30):", len(win))

# Inspect all abnormal delistings in window
abnormal_mask = ~win["notes"].isin(["强赎", "到期"])
abn = win[abnormal_mask].sort_values("delist_dt")
print("\n=== ALL ABNORMAL DELISTINGS IN WINDOW ===")
print(abn[["bond_id", "bond_nm", "stock_id", "stock_nm", "exchange", "delist_dt", "notes", "orig_iss_amt", "curr_iss_amt"]].to_string())

# Also check key named bonds from DATA_REQUESTS
key_ids = ["123015", "128100", "128085", "110072", "123099", "128012", "128114", "123029"]
print("\n=== KEY NAMED BONDS FROM DATA_REQUESTS ===")
print(j[j["bond_id"].isin(key_ids)][["bond_id", "bond_nm", "stock_id", "exchange", "delist_dt", "notes", "orig_iss_amt", "curr_iss_amt"]].to_string())

# Construct stratified 40-bond sample:
# Stratum A: Abnormal / default / delisted-with-stock / restructuring / low-scale-forced (10 bonds)
# Stratum B: Forced redemption (强赎), balanced across 2020-2026 and SH/SZ (14 bonds: 2 per year, 1 SH + 1 SZ)
# Stratum C: Maturity (到期), balanced across 2020-2026 and SH/SZ (10 bonds)
# Stratum D: Low liquidity / small issue scale (< 2.5e8 or curr_iss_amt < 0.3e8, non-abnormal) across 2020-2026 (6 bonds)
selected_rows = []
used = set()

def pick(df_sub, stratum_label, n):
    sub = df_sub[~df_sub["bond_id"].isin(used)].sort_values(["delist_dt", "bond_id"])
    if len(sub) == 0:
        return
    # Deterministic evenly spaced pick
    if len(sub) <= n:
        chosen = sub
    else:
        idxs = [int(round(i * (len(sub) - 1) / (n - 1))) if n > 1 else len(sub) // 2 for i in range(n)]
        chosen = sub.iloc[idxs]
    for _, row in chosen.iterrows():
        r = row.to_dict()
        r["sample_stratum"] = stratum_label
        selected_rows.append(r)
        used.add(row["bond_id"])

# Stratum A: Priority abnormal + DATA_REQUESTS named tail bonds (up to 10)
priority_abn = ["128012", "123015", "128100", "128114", "128085", "110072", "123099", "123029"]
for bid in priority_abn:
    sub = win[win["bond_id"] == bid]
    if len(sub) == 1:
        r = sub.iloc[0].to_dict()
        r["sample_stratum"] = "abnormal_or_key_tail"
        selected_rows.append(r)
        used.add(bid)
# Add 2 more abnormal delistings (e.g. 低于3千万 / 低于2千万 / 破产清算 / 到期未兑付)
pick(abn[abn["exchange"] == "SH"], "abnormal_or_key_tail", 1)
pick(abn[abn["exchange"] == "SZ"], "abnormal_or_key_tail", 1)

# Stratum B: Forced redemption (强赎), 2 per year (1 SH + 1 SZ) across 2020..2026 = 14 bonds
for yr in range(2020, 2027):
    for ex in ["SH", "SZ"]:
        pick(win[(win["notes"] == "强赎") & (win["delist_year"] == yr) & (win["exchange"] == ex)], "forced_redemption", 1)

# Stratum C: Maturity (到期), 10 bonds across 2020..2026 and SH/SZ
mat_targets = [
    (2020, "SH"), (2020, "SZ"),
    (2021, "SH"), (2022, "SZ"),
    (2023, "SH"), (2023, "SZ"),
    (2024, "SH"), (2024, "SZ"),
    (2025, "SH"), (2026, "SZ"),
]
for yr, ex in mat_targets:
    sub = win[(win["notes"] == "到期") & (win["delist_year"] == yr) & (win["exchange"] == ex)]
    if len(sub) == 0:
        sub = win[(win["notes"] == "到期") & (win["delist_year"] == yr)]
    pick(sub, "maturity", 1)

# Stratum D: Low liquidity / small issue scale (< 3.0 亿元 orig_iss_amt, lowest curr_iss_amt), fill to 40
need = 40 - len(selected_rows)
low_liq = win[(~win["bond_id"].isin(used)) & (pd.to_numeric(win["orig_iss_amt"], errors="coerce") <= 3.0)].sort_values(["orig_iss_amt", "delist_dt"])
for yr in [2020, 2021, 2022, 2023, 2024, 2025]:
    if len(selected_rows) >= 40:
        break
    pick(low_liq[low_liq["delist_year"] == yr], "low_liquidity_small_scale", 1)
if len(selected_rows) < 40:
    pick(low_liq, "low_liquidity_small_scale", 40 - len(selected_rows))

s40 = pd.DataFrame(selected_rows)[
    ["bond_id", "bond_nm", "exchange", "stock_id", "stock_nm", "issue_dt", "delist_dt", "maturity_dt", "delist_year", "notes", "orig_iss_amt", "curr_iss_amt", "sample_stratum"]
].sort_values(["sample_stratum", "delist_dt", "bond_id"]).reset_index(drop=True)

# Check local cb_quant_db coverage for these 40 bonds
con = duckdb.connect(":memory:")
con.execute("SET threads=2; SET memory_limit='1GB';")
bids = set(s40["bond_id"])

# Check bond_daily, bond_minute, supplement/1m, supplement/5m
def scan_codes(glob_path, col="bond_code"):
    try:
        df = con.execute(f"SELECT DISTINCT CAST({col} AS VARCHAR) AS c FROM read_parquet('{glob_path}')").df()
        return set(df["c"].str.replace(".SH", "", regex=False).str.replace(".SZ", "", regex=False).str.replace(".XSHG", "", regex=False).str.replace(".XSHE", "", regex=False))
    except Exception as e:
        print(f"  scan {glob_path} err: {e}")
        return set()

# Check filenames in supplement/1m and supplement/5m
sup1m = {p.stem.split(".")[0] for p in Path(r"D:\quant\cb_quant_db\data\supplement\1m").glob("*.parquet")}
sup5m = {p.stem.split(".")[0] for p in Path(r"D:\quant\cb_quant_db\data\supplement\5m").glob("*.parquet")}
bd_files = list(Path(r"D:\quant\cb_quant_db\data\parquet\bond_daily").rglob("*.parquet"))
bm_files = list(Path(r"D:\quant\cb_quant_db\data\parquet\bond_minute").rglob("*.parquet"))
bt_files = list(Path(r"D:\quant\cb_quant_db\data\parquet\bond_ticks").rglob("*.parquet"))
print(f"\nLocal cb_quant_db files: bond_daily={len(bd_files)}, bond_minute={len(bm_files)}, bond_ticks={len(bt_files)}, sup1m={len(sup1m)}, sup5m={len(sup5m)}")

# Check exact presence in bond_daily & bond_minute
import re
def extract6(series):
    out = set()
    for v in series.dropna().astype(str):
        m = re.search(r"(\d{6})", v)
        if m:
            out.add(m.group(1))
    return out

bd_present = set()
if bd_files:
    real_bd = [str(p).replace("\\", "/") for p in bd_files if "_skeleton" not in str(p)]
    if real_bd:
        df_bd = con.execute("SELECT DISTINCT symbol FROM read_parquet($1, union_by_name=True)", [real_bd]).df()
        bd_present = extract6(df_bd["symbol"])
bm_present = set()
if bm_files:
    real_bm = [str(p).replace("\\", "/") for p in bm_files if "_skeleton" not in str(p)]
    if real_bm:
        df_bm = con.execute("SELECT DISTINCT symbol FROM read_parquet($1, union_by_name=True)", [real_bm]).df()
        bm_present = extract6(df_bm["symbol"])
sup1m = extract6(pd.Series([p.stem for p in Path(r"D:\quant\cb_quant_db\data\supplement\1m").glob("*.parquet")]))
sup5m = extract6(pd.Series([p.stem for p in Path(r"D:\quant\cb_quant_db\data\supplement\5m").glob("*.parquet")]))

s40["local_bond_daily"] = s40["bond_id"].isin(bd_present)
s40["local_bond_1m"] = s40["bond_id"].isin(bm_present | sup1m)
s40["local_bond_5m"] = s40["bond_id"].isin(sup5m)

s40.to_csv(OUT_DIR / "p1_delisted_cb_sample40.csv", index=False, encoding="utf-8-sig")
print("\n=== 40-BOND STRATIFIED SAMPLE SUMMARY ===")
print("Total:", len(s40))
print("By stratum:\n", s40["sample_stratum"].value_counts())
print("By year:\n", s40["delist_year"].value_counts().sort_index())
print("By exchange:\n", s40["exchange"].value_counts())
print("Local coverage: daily=", s40["local_bond_daily"].sum(), "/40, 1m=", s40["local_bond_1m"].sum(), "/40, 5m=", s40["local_bond_5m"].sum(), "/40")
print("\nFull 40-bond table:")
print(s40[["bond_id", "bond_nm", "exchange", "stock_id", "delist_dt", "notes", "orig_iss_amt", "sample_stratum", "local_bond_daily", "local_bond_1m", "local_bond_5m"]].to_string())

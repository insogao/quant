"""Cross-check the I075 sample: coverage, announcement dates vs cninfo, restatement/overwrite flags."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(r"D:\quant\research_reframe\data\fund_sample")
OUT = D / "check"
OUT.mkdir(exist_ok=True)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
res: dict = {}

# ---------------- load
bsp = pd.read_parquet(D / "bs_profit.parquet")
bsg = pd.read_parquet(D / "bs_growth.parquet")
bsc = pd.read_parquet(D / "bs_cash.parquet")
bsf = pd.read_parquet(D / "bs_forecast.parquet")
bse = pd.read_parquet(D / "bs_express.parquet")
cpd = pd.read_parquet(D / "em_cpd.parquet")
inc = pd.read_parquet(D / "em_f10_income.parquet")
bal = pd.read_parquet(D / "em_f10_balance.parquet")
cf = pd.read_parquet(D / "em_f10_cashflow.parquet")
yg = pd.read_parquet(D / "em_yjyg.parquet")
kb = pd.read_parquet(D / "em_yjkb.parquet")
cn = pd.read_parquet(D / "cninfo_ann.parquet")

bsp["code"] = bsp["code"].str[3:]
for x in (bsp, bsg, bsc):
    x["statDate"] = pd.to_datetime(x["statDate"])
    x["pubDate"] = pd.to_datetime(x["pubDate"])
cpd = cpd[cpd["SECURITY_TYPE_CODE"].isin(["058001001", "058001008"])].copy()
cpd["rd"] = pd.to_datetime(cpd["REPORTDATE"])
cpd["nd"] = pd.to_datetime(cpd["NOTICE_DATE"])
cpd["ud"] = pd.to_datetime(cpd["UPDATE_DATE"])
for x in (inc, bal, cf):
    x["code"] = x["SECUCODE"].str[:6]
    x["rd"] = pd.to_datetime(x["REPORT_DATE"])
    x["nd"] = pd.to_datetime(x["NOTICE_DATE"])
    x["ud"] = pd.to_datetime(x["UPDATE_DATE"])

# ---------------- coverage (rows per code over 12 periods)
cov = pd.DataFrame({
    "bs_profit": bsp.groupby("code").size(),
    "em_cpd": cpd.drop_duplicates(["SECURITY_CODE", "rd"]).groupby("SECURITY_CODE").size(),
    "em_income": inc.groupby("code").size(),
    "em_balance": bal.groupby("code").size(),
    "em_cashflow": cf.groupby("code").size(),
}).fillna(0).astype(int)
cov.to_csv(OUT / "coverage.csv", encoding="utf-8-sig")
res["coverage"] = cov.to_dict(orient="index")
print(cov.to_string())

# ---------------- cninfo ground truth: first periodic report per (code, period)
PER_PAT = [
    (r"(\d{4})年年度报告", 4), (r"(\d{4})年年报", 4), (r"(\d{4})年半年度报告", 2), (r"(\d{4})年中期报告", 2),
    (r"(\d{4})年第一季度报告", 1), (r"(\d{4})年一季度报告", 1), (r"(\d{4})年第三季度报告", 3), (r"(\d{4})年三季度报告", 3),
]
QE = {1: "-03-31", 2: "-06-30", 3: "-09-30", 4: "-12-31"}


def parse_period(title: str):
    t = re.sub(r"<[^>]+>", "", title or "")
    if any(k in t for k in ("摘要", "英文", "English", "提示性", "取消")):
        return None, t
    for pat, q in PER_PAT:
        m = re.search(pat, t)
        if m:
            return pd.Timestamp(m.group(1) + QE[q]), t
    return None, t


cn["title_clean"] = cn["title"].map(lambda t: re.sub(r"<[^>]+>", "", t or ""))
per = cn[cn["category"].isin(["年报", "半年报", "一季报", "三季报"])].copy()
per[["rd", "title_clean"]] = per["title"].apply(lambda t: pd.Series(parse_period(t)))
per = per.dropna(subset=["rd"])
per["is_revision"] = per["title_clean"].str.contains("更正|修订|更新|补充")
per["ann_date"] = pd.to_datetime(per["ann_date"])
first = per[~per["is_revision"]].groupby(["code", "rd"])["ann_date"].min().rename("cn_first")
revs = per[per["is_revision"]].groupby(["code", "rd"]).agg(cn_rev_first=("ann_date", "min"), n_rev=("ann_date", "size"),
                                                             rev_titles=("title_clean", lambda s: " | ".join(s)[:200]))
gt = pd.concat([first, revs], axis=1).reset_index()
gt = gt[(gt["rd"] >= "2019-03-31") & (gt["rd"] <= "2021-12-31")]

# ---------------- date comparison
bd = bsp[["code", "statDate", "pubDate"]].rename(columns={"statDate": "rd", "pubDate": "bs_pub"})
ed = cpd.drop_duplicates(["SECURITY_CODE", "rd"])[["SECURITY_CODE", "rd", "nd", "ud", "EITIME"]].rename(
    columns={"SECURITY_CODE": "code", "nd": "em_notice", "ud": "em_update"})
fd = inc[["code", "rd", "nd", "ud"]].rename(columns={"nd": "em_f10_notice", "ud": "em_f10_update"})
m = gt.merge(bd, on=["code", "rd"], how="outer").merge(ed, on=["code", "rd"], how="outer").merge(fd, on=["code", "rd"], how="outer")
for c in ("bs_pub", "em_notice", "em_f10_notice"):
    m[f"{c}_minus_cn"] = (m[c] - m["cn_first"]).dt.days
m.to_csv(OUT / "date_compare.csv", index=False, encoding="utf-8-sig")
dc = {}
for c in ("bs_pub", "em_notice", "em_f10_notice"):
    x = m[f"{c}_minus_cn"].dropna()
    dc[c] = {"n": int(len(x)), "exact": int((x == 0).sum()), "earlier_than_cn": int((x < 0).sum()),
             "later_than_cn": int((x > 0).sum()), "max_abs_days": int(x.abs().max()) if len(x) else None}
res["date_vs_cninfo"] = dc
print(json.dumps(dc, indent=1))
print(m[(m["bs_pub_minus_cn"].fillna(0) != 0) | (m["em_notice_minus_cn"].fillna(0) != 0) | (m["em_f10_notice_minus_cn"].fillna(0) != 0)]
      [["code", "rd", "cn_first", "bs_pub", "em_notice", "em_f10_notice", "cn_rev_first", "rev_titles"]].to_string())

# ---------------- overwrite evidence (EM): UPDATE_DATE vs NOTICE_DATE, and restated values
inc["upd_lag_days"] = (inc["ud"] - inc["nd"]).dt.days
res["em_income_update_lag_days"] = inc["upd_lag_days"].describe().round(1).to_dict()
res["em_income_update_after_1y_pct"] = round(float((inc["upd_lag_days"] > 365).mean() * 100), 1)
res["em_update_dates_ge_2025"] = int((inc["ud"] >= "2025-01-01").sum())
res["em_update_dates_ge_2026_10"] = int((inc["ud"] >= "2026-10-01").sum())

# Value agreement: BaoStock (first-published) vs EM F10 (latest) - total net profit and revenue proxy
bsp["np"] = pd.to_numeric(bsp["netProfit"], errors="coerce")
bsp["rev_proxy"] = bsp["np"] / pd.to_numeric(bsp["npMargin"], errors="coerce")
v = bsp[["code", "statDate", "np", "rev_proxy", "pubDate"]].rename(columns={"statDate": "rd"}).merge(
    inc[["code", "rd", "NETPROFIT", "TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "PARENT_NETPROFIT", "ud", "nd"]], on=["code", "rd"], how="inner")
v["np_rel"] = v["np"] / v["NETPROFIT"] - 1
v["rev_rel_total"] = v["rev_proxy"] / v["TOTAL_OPERATE_INCOME"] - 1
v["rev_rel_op"] = v["rev_proxy"] / v["OPERATE_INCOME"] - 1
v.to_csv(OUT / "value_compare_bs_vs_em.csv", index=False, encoding="utf-8-sig")
res["np_match_within_0.1pct"] = f"{int((v['np_rel'].abs() < 1e-3).sum())}/{len(v)}"
mism = v[v["np_rel"].abs() >= 1e-3]
res["np_mismatches"] = mism[["code", "rd", "np", "NETPROFIT", "np_rel", "nd", "ud"]].astype(str).to_dict(orient="records")
print("NP match", res["np_match_within_0.1pct"]); print(mism[["code", "rd", "np", "NETPROFIT", "np_rel", "nd", "ud"]].to_string())

# ---------------- forecasts / express: dates vs cninfo, versions
yg["nd"] = pd.to_datetime(yg["NOTICE_DATE"]); yg["rd"] = pd.to_datetime(yg["REPORT_DATE"])
res["em_yjyg_rows"] = int(len(yg)); res["em_yjyg_is_latest"] = yg["IS_LATEST"].value_counts().to_dict()
ygv = yg.groupby(["SECURITY_CODE", "rd"])["nd"].nunique()
res["em_yjyg_periods_with_multiple_notice_dates"] = int((ygv > 1).sum())
bsf["rd"] = pd.to_datetime(bsf["profitForcastExpStatDate"]); bsf["pd"] = pd.to_datetime(bsf["profitForcastExpPubDate"])
bsf["code"] = bsf["code"].str[3:]
res["bs_forecast_rows"] = int(len(bsf))
fc = cn[cn["category"] == "业绩预告"].copy(); fc["ann_date"] = pd.to_datetime(fc["ann_date"])
cnf = set(zip(fc["code"], fc["ann_date"]))
for name, df, dcol, ccol in (("em_yjyg", yg, "nd", "SECURITY_CODE"), ("bs_forecast", bsf, "pd", "code")):
    keys = df[[ccol, dcol]].drop_duplicates()
    hit = sum((c, d) in cnf for c, d in zip(keys[ccol], keys[dcol]))
    near = sum(any((c, d + pd.Timedelta(days=k)) in cnf for k in (-1, 1)) for c, d in zip(keys[ccol], keys[dcol]))
    res[f"{name}_dates_in_cninfo_forecast_list"] = f"{hit}/{len(keys)} exact, {near} within ±1d"
kb["nd"] = pd.to_datetime(kb["NOTICE_DATE"]); bse["pd"] = pd.to_datetime(bse["performanceExpPubDate"])
res["em_yjkb_rows"] = int(len(kb)); res["bs_express_rows"] = int(len(bse))
# forecasts by BSE / delisted
res["em_yjyg_codes"] = sorted(yg["SECURITY_CODE"].unique().tolist())
res["bs_forecast_codes"] = sorted(bsf["code"].unique().tolist())
# deducted NP availability in EM F10
res["em_deduct_np_nonnull_pct"] = round(float(inc["DEDUCT_PARENT_NETPROFIT"].notna().mean() * 100), 1)
res["em_cfo_nonnull_pct"] = round(float(cf["NETCASH_OPERATE"].notna().mean() * 100), 1) if "NETCASH_OPERATE" in cf else None
tcols = [c for c in bal.columns if c in ("TOTAL_EQUITY", "TOTAL_PARENT_EQUITY", "SHARE_CAPITAL")]
res["em_balance_cols_nonnull_pct"] = {c: round(float(bal[c].notna().mean() * 100), 1) for c in tcols}
(OUT / "check_summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k not in ("coverage", "np_mismatches")}, indent=1, ensure_ascii=False, default=str))

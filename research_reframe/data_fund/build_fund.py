"""Assemble the I075 point-in-time fundamentals tables from the raw caches.

Tables (one parquet per partition):
  announcements  symbol, exchange, period, type, ann_date, ann_time, source, title, is_revision, is_summary, ann_id
  fin_first      BaoStock first-published values (one row per symbol x period), ann_date = pubDate
  fin_latest     Eastmoney F10 latest values + may_be_restated flags
  forecasts      every forecast / express revision (BaoStock), parsed ranges
Partitions:  data/fund/research/<t>.parquet  (ann_date <= 2024-12-31)
             data/fund/local_only_year=2025-2026/<t>.parquet  (2025-01-01..2026-09-30; never mirrored)
Schema is source-tagged (column `source`) so a Tushare-sourced table can be appended later.
Run with --partial to build from whatever is cached so far (for checks).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fund_common import ANN_END, OUT, OUT_LOCAL, OUT_RESEARCH, RAW, RESEARCH_END, ROOT, assert_not_sealed, log, save_parquet

NAME = "build"


def exch_of(sym: str) -> str:
    return "BSE" if sym.startswith(("920", "43", "83", "87", "88")) else ("SSE" if sym.startswith(("6", "9")) else "SZSE")


def board_of(sym: str) -> str:
    if sym.startswith(("920", "43", "83", "87", "88")):
        return "BSE"
    if sym.startswith("688") or sym.startswith("689"):
        return "STAR"
    if sym.startswith(("300", "301")):
        return "ChiNext"
    return "Main"


def read_dir(d: Path) -> pd.DataFrame:
    fs = sorted(d.glob("*.parquet"))
    frames = []
    for f in fs:
        x = pd.read_parquet(f)
        if len(x):
            x["_file"] = f.stem
            frames.append(x)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ------------------------------------------------------------------ announcements (cninfo)
PERIOD_PATS = [
    (r"(\d{4})\s*年?\s*(?:年度报告|年报)", "annual", "12-31"),
    (r"(\d{4})\s*年?\s*(?:半年度报告|中期报告|半年报)", "semi", "06-30"),
    (r"(\d{4})\s*年?\s*(?:第一季度报告|一季度报告|第一季度季度报告|一季报)", "q1", "03-31"),
    (r"(\d{4})\s*年?\s*(?:第三季度报告|三季度报告|第三季度季度报告|三季报)", "q3", "09-30"),
]
TAG_TYPE = {"ndbg": "annual", "bndbg": "semi", "yjdbg": "q1", "sjdbg": "q3", "yjyg": "forecast", "kb": "express", "bcgz": "correction",
            "kjcc": "correction", "zstz": "correction", "gz": "correction",
            "zdcz": "restructure", "jk": "restructure", "fxgm": "restructure"}


def parse_period(title: str, tag: str):
    t = re.sub(r"<[^>]+>", "", title or "")
    if tag in ("yjyg", "kb"):
        m = re.search(r"(\d{4})\s*年?\s*(?:度|年度)?\s*(第一季度|一季度|半年度|上半年|中期|1-6月|前三季度|第三季度|1-9月|三季度|年度|全年)?", t)
        if not m:
            return None
        y, w = m.group(1), m.group(2) or "年度"
        mm = {"第一季度": "03-31", "一季度": "03-31", "半年度": "06-30", "上半年": "06-30", "中期": "06-30", "1-6月": "06-30",
              "前三季度": "09-30", "第三季度": "09-30", "1-9月": "09-30", "三季度": "09-30"}.get(w, "12-31")
        return pd.Timestamp(f"{y}-{mm}")
    for pat, _typ, md in PERIOD_PATS:
        m = re.search(pat, t)
        if m:
            return pd.Timestamp(f"{m.group(1)}-{md}")
    return None


def build_announcements() -> pd.DataFrame:
    frames = []
    for tag, typ in TAG_TYPE.items():
        d = read_dir(RAW / "cninfo" / tag)
        if d.empty:
            continue
        d["tag"] = tag
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    a = pd.concat(frames, ignore_index=True).drop_duplicates(["announcementId", "tag"])
    a["title_clean"] = a["title"].astype(str).str.replace(r"<[^>]+>", "", regex=True)
    if "kb" in a["tag"].values:  # keyword search returns other docs containing 快报; keep 业绩快报 titles only
        a = a[(a["tag"] != "kb") | a["title_clean"].str.contains("业绩快报|快报")]
    kw = a["tag"].isin(["kjcc", "zstz", "gz"])
    a = a[~kw | a["title_clean"].str.contains(CORR_PAT)]
    rk = a["tag"].isin(["zdcz", "jk", "fxgm"])
    a = a[~rk | a["title_clean"].str.contains(RESTR_PAT)]
    a = pd.concat([a[~rk], a[rk].drop_duplicates("announcementId")], ignore_index=True)
    # the same announcement can arrive via several correction tags: keep one
    corr = a["tag"].isin(["bcgz", "kjcc", "zstz", "gz"])
    a = pd.concat([a[~corr], a[corr].drop_duplicates("announcementId")], ignore_index=True)
    a["period"] = [parse_period(t, g) for t, g in zip(a["title_clean"], a["tag"])]
    a["type"] = a["tag"].map(TAG_TYPE)
    if "bcgz" in a["tag"].values:  # corrections: infer which report type they amend
        for pat, typ, _ in PERIOD_PATS:
            m = (a["tag"] == "bcgz") & a["title_clean"].str.contains(pat)
            a.loc[m, "corrects_type"] = typ
    a["is_summary"] = a["title_clean"].str.contains("摘要|英文|English|提示性公告")
    a["is_revision"] = a["title_clean"].str.contains("更正|修订|修正|补充|更新后|更新版|取消") | (a["tag"] == "bcgz")
    a["symbol"] = a["secCode"].astype(str)
    out = pd.DataFrame({
        "symbol": a["symbol"], "exchange": a["symbol"].map(exch_of), "period": pd.to_datetime(a["period"]),
        "type": a["type"], "corrects_type": a.get("corrects_type"), "ann_date": a["ann_ts"].dt.normalize(),
        "ann_time": a["ann_ts"], "source": "cninfo", "title": a["title_clean"], "is_revision": a["is_revision"],
        "is_summary": a["is_summary"], "ann_id": a["announcementId"].astype(str), "sec_name": a["secName"],
    })
    return out.sort_values(["symbol", "ann_time"]).reset_index(drop=True)


CORR_PAT = "更正|会计差错|追溯调整|追溯重述|重述|修订"
RESTR_PAT = "重大资产重组|借壳|重组上市|发行股份购买资产|发行股份及支付现金购买资产"
DONE_PAT = "实施情况|实施完毕|实施完成|实施结果|实施报告书|过户完成|完成过户|过户的公告|过户手续|新增股份上市|新增股份变动|发行结果"
NOT_DONE_PAT = "预案|草案|终止|进展|停牌|问询|反馈|延期|摘要|独立财务顾问|法律意见|核查意见|英文"


def build_restructure_events(ann: pd.DataFrame) -> pd.DataFrame:
    """Completion of major restructurings / backdoor listings / share-issuance acquisitions (cninfo).
    Notices of one symbol within 180 days are one event; completion_date = earliest completion notice."""
    if ann.empty or "restructure" not in set(ann["type"]):
        return pd.DataFrame(columns=["symbol", "completion_date", "ann_date", "title", "ann_id", "is_backdoor", "source"])
    r = ann[(ann["type"] == "restructure") & ann["title"].str.contains(DONE_PAT) & ~ann["title"].str.contains(NOT_DONE_PAT)].copy()
    r = r.sort_values(["symbol", "ann_date"])
    r["gap"] = r.groupby("symbol")["ann_date"].diff().dt.days
    r["event_no"] = (r["gap"].isna() | (r["gap"] > 180)).groupby(r["symbol"]).cumsum()
    ev = r.groupby(["symbol", "event_no"]).agg(completion_date=("ann_date", "min"), title=("title", "first"),
                                                ann_id=("ann_id", "first"), n_notices=("ann_id", "size"),
                                                is_backdoor=("title", lambda t: bool(t.str.contains("借壳|重组上市").any()))).reset_index()
    ev["ann_date"] = ev["completion_date"]
    ev["source"] = "cninfo"
    return ev.drop(columns=["event_no"])


_CAL = None


def next_trading_day(d: pd.Series) -> pd.Series:
    """Next SSE trading day strictly after d (Sina 510050 calendar; business days beyond its end)."""
    global _CAL
    if _CAL is None:
        cal = pd.to_datetime(pd.read_parquet(ROOT / "holdout" / "data" / "etf" / "_raw" / "lists" / "calendar_sina_sh510050.parquet")["date"])
        _CAL = np.sort(cal.values)
    d = pd.to_datetime(d)
    idx = np.searchsorted(_CAL, d.values, side="right")
    out = pd.Series(pd.NaT, index=d.index, dtype="datetime64[ns]")
    inside = (idx < len(_CAL)) & d.notna().values
    out[inside] = _CAL[idx[inside]]
    rest = ~inside & d.notna().values
    out[rest] = (d[rest] + pd.offsets.BDay(1)).values
    return out


def build_restatements(ann: pd.DataFrame, periods: pd.DataFrame) -> pd.DataFrame:
    """Independent restatement evidence from cninfo (for ALL symbols).

    Sources: correction notices (补充更正 category + keyword hits 会计差错/追溯调整/更正) and revised periodic
    reports (titles with 更正/修订 in the periodic categories). Mapping to (symbol, period):
      - explicit: the title names a report period -> that period
      - inferred_prior_3y: no period in the title (e.g. 前期会计差错更正及追溯调整) -> every period of that symbol
        ending in the 3 years before the notice and already announced before it
    `corr_ann_date` = notice date; the flag is only knowable from then on.
    """
    if ann.empty:
        return pd.DataFrame()
    c = ann[((ann["type"] == "correction") | (ann["type"].isin(["annual", "semi", "q1", "q3"]) & ann["is_revision"]))
            & ann["title"].str.contains(CORR_PAT) & ~ann["is_summary"]].copy()
    c["period_from_title"] = [parse_period(t, "ndbg") for t in c["title"]]
    exp = c[c["period_from_title"].notna()][["symbol", "period_from_title", "ann_date", "title", "ann_id"]].rename(
        columns={"period_from_title": "period", "ann_date": "corr_ann_date"})
    exp["scope"] = "explicit"
    inf = c[c["period_from_title"].isna() & c["title"].str.contains("会计差错|追溯")]
    rows = []
    if len(inf) and len(periods):
        pp = periods[["symbol", "period", "ann_date"]].dropna()
        mg = inf[["symbol", "ann_date", "title", "ann_id"]].rename(columns={"ann_date": "corr_ann_date"}).merge(pp, on="symbol")
        mg = mg[(mg["ann_date"] < mg["corr_ann_date"]) & (mg["period"] >= mg["corr_ann_date"] - pd.DateOffset(years=3))]
        mg["scope"] = "inferred_prior_3y"
        rows.append(mg.drop(columns=["ann_date"]))
    out = pd.concat([exp] + rows, ignore_index=True)
    out["period"] = pd.to_datetime(out["period"])
    out = out.sort_values("corr_ann_date").drop_duplicates(["symbol", "period", "ann_id"])
    out["ann_date"] = out["corr_ann_date"]  # partition key: the notice date
    out["source"] = "cninfo"
    return out.reset_index(drop=True)


def first_periodic(ann: pd.DataFrame) -> pd.DataFrame:
    """Earliest non-revision, non-summary periodic report per (symbol, period)."""
    p = ann[ann["type"].isin(["annual", "semi", "q1", "q3"]) & ~ann["is_revision"] & ~ann["is_summary"] & ann["period"].notna()]
    # the report type must match the period's quarter (guards against mis-parsed titles)
    qmap = {"annual": 12, "semi": 6, "q1": 3, "q3": 9}
    p = p[p["period"].dt.month == p["type"].map(qmap)]
    return p.groupby(["symbol", "period"], as_index=False).agg(cn_ann_date=("ann_date", "min"), cn_ann_time=("ann_time", "min"))


# ------------------------------------------------------------------ fin_first (BaoStock)
NUMERIC_BS = ["roeAvg", "npMargin", "gpMargin", "netProfit", "epsTTM", "MBRevenue", "totalShare", "liqaShare",
              "YOYEquity", "YOYAsset", "YOYNI", "YOYEPSBasic", "YOYPNI",
              "CAToAsset", "NCAToAsset", "tangibleAssetToAsset", "ebitToInterest", "CFOToOR", "CFOToNP", "CFOToGr",
              "currentRatio", "quickRatio", "cashRatio", "YOYLiability", "liabilityToAsset", "assetToEquity"]


def build_fin_first() -> pd.DataFrame:
    base = None
    for t in ("profit", "growth", "cash", "balance"):
        d = read_dir(RAW / "bs" / "data" / t)
        if d.empty:
            continue
        d = d.drop(columns=["_file"]).drop_duplicates(["code", "statDate"], keep="first")
        base = d if base is None else base.merge(d, on=["code", "statDate"], how="outer", suffixes=("", f"_{t}"))
        pc = f"pubDate_{t}"
        if pc in base.columns:
            base["pubDate"] = base["pubDate"].fillna(base[pc])
            base["pub_date_conflict"] = base.get("pub_date_conflict", False) | (base[pc].notna() & (base[pc] != base["pubDate"]))
            base = base.drop(columns=[pc])
    if base is None:
        return pd.DataFrame()
    for c in NUMERIC_BS:
        if c in base.columns:
            base[c] = pd.to_numeric(base[c], errors="coerce")
    out = pd.DataFrame({"symbol": base["code"].str[3:], "period": pd.to_datetime(base["statDate"]),
                        "ann_date": pd.to_datetime(base["pubDate"]), "source": "baostock"})
    for c in NUMERIC_BS:
        if c in base.columns:
            out[c] = base[c].values
    out["revenue_proxy"] = out["netProfit"] / out["npMargin"].replace(0, np.nan)
    out["ocf_proxy"] = out["CFOToNP"] * out["netProfit"] if "CFOToNP" in out else np.nan
    out["pub_date_conflict"] = base.get("pub_date_conflict", False)
    out["exchange"] = out["symbol"].map(exch_of)
    out["board"] = out["symbol"].map(board_of)
    return out.sort_values(["symbol", "period"]).reset_index(drop=True)


# ------------------------------------------------------------------ fin_latest (Eastmoney)
EM_KEEP = {
    "income": ["TOTAL_OPERATE_INCOME", "TOTAL_OPERATE_INCOME_YOY", "OPERATE_INCOME", "OPERATE_INCOME_YOY", "NETPROFIT",
               "NETPROFIT_YOY", "PARENT_NETPROFIT", "PARENT_NETPROFIT_YOY", "DEDUCT_PARENT_NETPROFIT",
               "DEDUCT_PARENT_NETPROFIT_YOY", "BASIC_EPS", "OPINION_TYPE"],
    "balance": ["TOTAL_EQUITY", "TOTAL_PARENT_EQUITY", "SHARE_CAPITAL", "TOTAL_ASSETS", "TOTAL_LIABILITIES"],
    "cashflow": ["NETCASH_OPERATE", "NETCASH_OPERATE_YOY"],
}


def build_fin_latest(fin_first: pd.DataFrame, restate: pd.DataFrame | None = None) -> pd.DataFrame:
    parts = {}
    variants = {}
    for f in (RAW / "em" / "done").glob("*.json"):
        variants[f.stem] = json.loads(f.read_text(encoding="utf-8")).get("variant")
    for kind, keep in EM_KEEP.items():
        d = read_dir(RAW / "em" / kind)
        if d.empty:
            continue
        cols = ["SECUCODE", "REPORT_DATE", "NOTICE_DATE", "UPDATE_DATE"] + [c for c in keep if c in d.columns]
        d = d[cols].drop_duplicates(["SECUCODE", "REPORT_DATE"], keep="first")
        parts[kind] = d.rename(columns={"NOTICE_DATE": f"notice_{kind}", "UPDATE_DATE": f"update_{kind}"})
    if "income" not in parts:
        return pd.DataFrame()
    m = parts["income"]
    for kind in ("balance", "cashflow"):
        if kind in parts:
            m = m.merge(parts[kind], on=["SECUCODE", "REPORT_DATE"], how="outer")
    m["symbol"] = m["SECUCODE"].str[:6]
    m["period"] = pd.to_datetime(m["REPORT_DATE"])
    nd = pd.concat([pd.to_datetime(m[c]) for c in m.columns if c.startswith("notice_")], axis=1)
    ud = pd.concat([pd.to_datetime(m[c]) for c in m.columns if c.startswith("update_")], axis=1)
    m["ann_date"] = nd.min(axis=1)
    m["update_date"] = ud.max(axis=1)
    m["notice_dates_differ"] = nd.nunique(axis=1) > 1
    m["upd_lag_days"] = (m["update_date"] - m["ann_date"]).dt.days
    m["variant"] = m["SECUCODE"].map(variants)
    # disagreement with BaoStock first-published total net profit
    ff = fin_first[["symbol", "period", "netProfit", "ann_date"]].rename(columns={"netProfit": "bs_netprofit", "ann_date": "bs_ann_date"})
    m = m.merge(ff, on=["symbol", "period"], how="left")
    rel = (m["NETPROFIT"] / m["bs_netprofit"] - 1).abs()
    m["bs_np_rel_diff"] = rel
    m["disagrees_with_first"] = (rel > 1e-3) & m["bs_netprofit"].notna() & m["NETPROFIT"].notna()
    m["em_updated_gt30d"] = m["upd_lag_days"] > 30  # stored only; NOT used for filtering (architect 2026-12-09)
    if restate is not None and len(restate):
        r = restate.groupby(["symbol", "period"]).agg(restated_cninfo_from=("corr_ann_date", "min"),
                                                     restated_cninfo_scope=("scope", lambda x: ",".join(sorted(set(x)))),
                                                     n_cninfo_corrections=("ann_id", "nunique")).reset_index()
        m = m.merge(r, on=["symbol", "period"], how="left")
    else:
        m["restated_cninfo_from"] = pd.NaT
        m["restated_cninfo_scope"] = None
        m["n_cninfo_corrections"] = 0
    m["restated_cninfo"] = m["restated_cninfo_from"].notna()  # knowable only from restated_cninfo_from onward
    m["may_be_restated"] = m["disagrees_with_first"] | m["restated_cninfo"]
    m["ann_date_vs_bs_days"] = (m["ann_date"] - m["bs_ann_date"]).dt.days
    m["source"] = "eastmoney"
    m["exchange"] = m["symbol"].map(exch_of)
    m["board"] = m["symbol"].map(board_of)
    drop = [c for c in m.columns if c.startswith(("notice_", "update_")) and c != "update_date"] + ["REPORT_DATE"]
    return m.drop(columns=drop).sort_values(["symbol", "period"]).reset_index(drop=True)


# ------------------------------------------------------------------ forecasts (BaoStock)
def _amounts(txt: str):
    """Parse '...净利润盈利:4,050,000万元左右' / '亏损:135,000万元至165,000万元' -> (low, high) in yuan."""
    t = (txt or "").replace(",", "").replace("，", "")
    sign = -1 if "亏损" in t else 1
    nums = re.findall(r"(-?\d+(?:\.\d+)?)\s*(万元|亿元|元)", t)
    if not nums:
        return np.nan, np.nan
    mult = {"万元": 1e4, "亿元": 1e8, "元": 1.0}
    vals = [sign * float(n) * mult[u] for n, u in nums[:2]]
    return min(vals), max(vals)


def build_forecasts() -> pd.DataFrame:
    f = read_dir(RAW / "bs" / "data" / "forecast")
    e = read_dir(RAW / "bs" / "data" / "express")
    frames = []
    if len(f):
        lo_hi = [_amounts(x) for x in f["profitForcastAbstract"]]
        frames.append(pd.DataFrame({
            "symbol": f["code"].str[3:], "period": pd.to_datetime(f["profitForcastExpStatDate"]),
            "ann_date": pd.to_datetime(f["profitForcastExpPubDate"]), "kind": "forecast", "source": "baostock",
            "forecast_type": f["profitForcastType"], "abstract": f["profitForcastAbstract"],
            "chg_pct_up": pd.to_numeric(f["profitForcastChgPctUp"], errors="coerce"),
            "chg_pct_down": pd.to_numeric(f["profitForcastChgPctDwn"], errors="coerce"),
            "np_parent_low": [x[0] for x in lo_hi], "np_parent_high": [x[1] for x in lo_hi],
        }))
    if len(e):
        g = pd.DataFrame({
            "symbol": e["code"].str[3:], "period": pd.to_datetime(e["performanceExpStatDate"]),
            "ann_date": pd.to_datetime(e["performanceExpPubDate"]), "kind": "express", "source": "baostock",
            "update_date": pd.to_datetime(e["performanceExpUpdateDate"], errors="coerce")})
        for c in ("performanceExpressTotalAsset", "performanceExpressNetAsset", "performanceExpressEPSChgPct",
                  "performanceExpressROEWa", "performanceExpressEPSDiluted", "performanceExpressGRYOY", "performanceExpressOPYOY"):
            g[c.replace("performanceExpress", "exp_")] = pd.to_numeric(e[c], errors="coerce")
        frames.append(g)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True).drop_duplicates()
    out["revision_no"] = out.sort_values("ann_date").groupby(["symbol", "period", "kind"]).cumcount()
    out["exchange"] = out["symbol"].map(exch_of)
    return out.sort_values(["symbol", "period", "kind", "ann_date"]).reset_index(drop=True)


# ------------------------------------------------------------------ write + audit
def write_partitions(name: str, df: pd.DataFrame) -> dict:
    if df.empty:
        return {}
    df = df[df["ann_date"].notna()].copy()
    assert_not_sealed(df, ["ann_date", "ann_time"], name)
    res = df[df["ann_date"] <= pd.Timestamp(RESEARCH_END)]
    loc = df[(df["ann_date"] > pd.Timestamp(RESEARCH_END)) & (df["ann_date"] <= pd.Timestamp(ANN_END))]
    save_parquet(res, OUT_RESEARCH / f"{name}.parquet", date_cols=["ann_date"], what=name)
    save_parquet(loc, OUT_LOCAL / f"{name}.parquet", date_cols=["ann_date"], what=name)
    return {"research_rows": len(res), "local_rows": len(loc)}


def _em_periods() -> pd.DataFrame:
    d = read_dir(RAW / "em" / "income")
    if d.empty:
        return pd.DataFrame(columns=["symbol", "period", "ann_date"])
    return pd.DataFrame({"symbol": d["SECUCODE"].str[:6], "period": pd.to_datetime(d["REPORT_DATE"]),
                         "ann_date": pd.to_datetime(d["NOTICE_DATE"])})


def main():
    ann = build_announcements()
    fp = first_periodic(ann) if len(ann) else pd.DataFrame(columns=["symbol", "period", "cn_ann_date", "cn_ann_time"])
    ff = build_fin_first()
    if len(ff):
        ff = ff.merge(fp, on=["symbol", "period"], how="left")
        ff["bs_pub_date"] = ff["ann_date"]
        ff["bs_vs_cn_days"] = (ff["bs_pub_date"] - ff["cn_ann_date"]).dt.days
        # date rule: cninfo first publication where it exists, else the BaoStock pubDate
        ff["ann_date"] = ff["cn_ann_date"].fillna(ff["bs_pub_date"])
        ff["ann_date_source"] = np.where(ff["cn_ann_date"].notna(), "cninfo", "baostock")
    periods = pd.concat([ff[["symbol", "period", "ann_date"]] if len(ff) else pd.DataFrame(),
                         _em_periods()], ignore_index=True).drop_duplicates(["symbol", "period"])
    rst = build_restatements(ann, periods)
    fl = build_fin_latest(ff, rst)
    if len(fl):
        fl = fl.merge(fp, on=["symbol", "period"], how="left")
        fl["em_notice_date"] = fl["ann_date"]
        fl["em_vs_cn_days"] = (fl["em_notice_date"] - fl["cn_ann_date"]).dt.days
        # date rule (architect 2026-12-09): cninfo date wherever it exists (never an earlier EM date);
        # otherwise EM NOTICE_DATE + 1 trading day
        fl["ann_date"] = fl["cn_ann_date"].fillna(next_trading_day(fl["em_notice_date"]))
        fl["ann_date_source"] = np.where(fl["cn_ann_date"].notna(), "cninfo", "eastmoney+1td")
    ev = build_restructure_events(ann)
    if len(fl):
        last_done = ev.groupby("symbol")["completion_date"].max().rename("restructure_last_completion")
        fl = fl.merge(last_done, left_on="symbol", right_index=True, how="left")
        covered = set(zip(ff["symbol"], ff["period"])) if len(ff) else set()
        has_first = pd.Series([(s_, p_) in covered for s_, p_ in zip(fl["symbol"], fl["period"])], index=fl.index)
        fl["has_fin_first"] = has_first
        fl["restructure_contaminated"] = (fl["period"] < fl["restructure_last_completion"]) & ~has_first  # full mask (diagnostics)
        # next completion strictly after the period end (supports the windowed mask applied in fund_data.load_fund)
        if len(ev):
            e2 = ev[["symbol", "completion_date"]].sort_values("completion_date").rename(columns={"completion_date": "restructure_next_completion"})
            tmp = fl[["symbol", "period"]].reset_index().sort_values("period")
            tmp["_p"] = tmp["period"] + pd.Timedelta(days=1)  # strictly after the period end
            nx = pd.merge_asof(tmp, e2.assign(_k=e2["restructure_next_completion"]).sort_values("_k"), left_on="_p", right_on="_k",
                               by="symbol", direction="forward").set_index("index")
            fl["restructure_next_completion"] = nx["restructure_next_completion"].reindex(fl.index)
        else:
            fl["restructure_next_completion"] = pd.NaT
        fl["restructure_years_to_completion"] = (fl["restructure_next_completion"] - fl["period"]).dt.days / 365.25
    fc = build_forecasts()
    summary = {}
    for name, df in (("announcements", ann), ("fin_first", ff), ("fin_latest", fl), ("forecasts", fc),
                     ("restatements", rst), ("restructure_events", ev)):
        summary[name] = write_partitions(name, df)
        log(NAME, f"{name}: {summary[name]}")
    (OUT / "build_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Build the point-in-time `capital` table (QMT CAPITALSTRUCTURE) and its QC.

Columns: symbol, change_date (m_timetag), ann_date (m_anntime), available_date = max(change_date, ann_date),
         total_shares, float_shares (circulating A), free_float_shares, restricted_shares, source='qmt'.
Partition key = available_date (the first day the row is knowable):
   research  <= 2024-12-31  -> data/fund/research/capital.parquet
   local     2025-01-01..2026-09-30 -> data/fund/local_only_year=2025-2026/capital.parquet
   sealed    >= 2026-10-01  -> holdout/data/fund/sealed/capital.parquet
QC (research only): change vs announcement date relation; 20-stock cross-check vs Eastmoney SHARE_CAPITAL.
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from fund_common import OUT, OUT_LOCAL, OUT_RESEARCH, RAW, ROOT, log

NAME = "build_capital"
SEALED_DIR = ROOT / "holdout" / "data" / "fund" / "sealed"


def ms_to_date(s: pd.Series) -> pd.Series:
    return (pd.to_datetime(pd.to_numeric(s, errors="coerce"), unit="ms", utc=True)
            .dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize())


def build() -> pd.DataFrame:
    fs = sorted((RAW / "qmt_capital" / "rows").glob("*.parquet"))
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    out = pd.DataFrame({
        "symbol": d["secucode"].str[:6], "secucode": d["secucode"],
        "change_date": ms_to_date(d["m_timetag"]), "ann_date": ms_to_date(d["m_anntime"]),
        "total_shares": pd.to_numeric(d["total_capital"], errors="coerce"),
        "float_shares": pd.to_numeric(d["circulating_capital"], errors="coerce"),
        "free_float_shares": pd.to_numeric(d["free_float_capital"], errors="coerce"),
        "restricted_shares": pd.to_numeric(d["restrict_circulating_capital"], errors="coerce"),
    })
    out["available_date"] = out[["change_date", "ann_date"]].max(axis=1)
    out["ann_after_change_days"] = (out["ann_date"] - out["change_date"]).dt.days
    out["is_quarter_end_row"] = out["change_date"].dt.is_quarter_end
    out["source"] = "qmt"
    out = out.dropna(subset=["change_date"]).sort_values(["symbol", "change_date", "ann_date"])
    out = out.drop_duplicates(["secucode", "change_date", "ann_date", "total_shares", "float_shares", "free_float_shares"])
    return out.reset_index(drop=True)


def write(cap: pd.DataFrame) -> dict:
    a = cap["available_date"]
    res = cap[a <= pd.Timestamp("2024-12-31")]
    loc = cap[(a > pd.Timestamp("2024-12-31")) & (a <= pd.Timestamp("2026-09-30"))]
    sea = cap[a >= pd.Timestamp("2026-10-01")]
    assert res["available_date"].max() <= pd.Timestamp("2024-12-31")
    assert loc.empty or loc["available_date"].max() <= pd.Timestamp("2026-09-30")
    for df, p in ((res, OUT_RESEARCH / "capital.parquet"), (loc, OUT_LOCAL / "capital.parquet"), (sea, SEALED_DIR / "capital.parquet")):
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p, index=False)
    return {"research_rows": len(res), "local_rows": len(loc), "sealed_rows": len(sea),
            "symbols": int(cap["symbol"].nunique())}


def qc(cap: pd.DataFrame) -> dict:
    r = cap[cap["available_date"] <= pd.Timestamp("2024-12-31")]
    q = {}
    lag = r["ann_after_change_days"]
    q["rows_research"] = len(r)
    q["symbols_research"] = int(r["symbol"].nunique())
    q["first_change_date"] = str(r["change_date"].min().date())
    q["ann_eq_change_pct"] = round(float((lag == 0).mean() * 100), 1)
    q["ann_before_change_pct"] = round(float((lag < 0).mean() * 100), 1)
    q["ann_after_change_pct"] = round(float((lag > 0).mean() * 100), 1)
    q["ann_after_change_days_p50_p90_p99"] = [float(lag[lag > 0].quantile(x)) for x in (0.5, 0.9, 0.99)] if (lag > 0).any() else None
    qe = r["is_quarter_end_row"]
    q["quarter_end_rows_pct"] = round(float(qe.mean() * 100), 1)
    q["quarter_end_rows_with_ann_eq_change_pct"] = round(float(((lag == 0) & qe).sum() / max(qe.sum(), 1) * 100), 1)
    q["non_quarter_end_ann_after_change_pct"] = round(float((lag[~qe] > 0).mean() * 100), 1)
    # does a quarter-end snapshot row change any share count vs the previous row? (if yes, ann==change is suspicious)
    rr = r.sort_values(["symbol", "change_date"]).copy()
    prev = rr.groupby("symbol")[["total_shares", "float_shares"]].shift()
    chg = (rr["total_shares"] != prev["total_shares"]) | (rr["float_shares"] != prev["float_shares"])
    m = rr["is_quarter_end_row"] & (rr["ann_after_change_days"] == 0) & prev["total_shares"].notna()
    q["quarter_end_ann_eq_change_rows_that_change_counts_pct"] = round(float(chg[m].mean() * 100), 2) if m.any() else None
    # cross-check vs Eastmoney SHARE_CAPITAL on 20 stocks (period-end shares)
    fl = pd.read_parquet(OUT_RESEARCH / "fin_latest.parquet", columns=["symbol", "period", "SHARE_CAPITAL"])
    rng = np.random.default_rng(7)
    syms = [s for s in ["600519", "000001", "600518", "300750", "688981", "000725", "600823", "000961", "300330", "920047"]
            if s in set(r["symbol"])]
    pool = sorted(set(r["symbol"]) & set(fl["symbol"]) - set(syms))
    syms += list(rng.choice(pool, size=20 - len(syms), replace=False))
    rows = []
    for s in syms:
        c = r[r["symbol"] == s].sort_values("change_date")
        e = fl[(fl["symbol"] == s) & fl["SHARE_CAPITAL"].notna()].sort_values("period")
        if c.empty or e.empty:
            continue
        mg = pd.merge_asof(e, c[["change_date", "total_shares"]], left_on="period", right_on="change_date", direction="backward")
        mg["rel"] = (mg["total_shares"] / mg["SHARE_CAPITAL"] - 1).abs()
        comp = mg["total_shares"].notna()  # periods before the first QMT row (pre-IPO / NEEQ era) are not comparable
        rows.append({"symbol": s, "periods": len(mg), "comparable": int(comp.sum()), "match_0.1pct": int((mg["rel"] < 1e-3).sum()),
                     "match_1pct": int((mg["rel"] < 1e-2).sum()), "max_rel_diff": float(mg.loc[comp, "rel"].max()) if comp.any() else None})
    xc = pd.DataFrame(rows)
    (OUT / "qc").mkdir(exist_ok=True)
    xc.to_csv(OUT / "qc" / "capital_vs_em_20.csv", index=False)
    q["em_crosscheck"] = {"stocks": len(xc), "periods": int(xc["periods"].sum()), "comparable": int(xc["comparable"].sum()),
                          "match_pct": round(float(xc["match_0.1pct"].sum() / xc["comparable"].sum() * 100), 2),
                          "match_1pct_pct": round(float(xc["match_1pct"].sum() / xc["comparable"].sum() * 100), 2),
                          "worst": xc.sort_values("max_rel_diff", ascending=False).head(3)[["symbol", "max_rel_diff"]].to_dict(orient="records")}
    return q


def main():
    cap = build()
    res = write(cap)
    q = qc(cap)
    (OUT / "qc" / "capital_qc.json").write_text(json.dumps({"partitions": res, **q}, indent=1, default=str), encoding="utf-8")
    log(NAME, json.dumps({"partitions": res, **q}, default=str))


if __name__ == "__main__":
    main()

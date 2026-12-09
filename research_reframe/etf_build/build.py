"""Build the partitioned ETF dataset + QC from the raw cache written by download.py.

Outputs
    research_reframe/data/etf/instruments.parquet
    research_reframe/data/etf/{research,test}/{daily,shares,events}.parquet
    research_reframe/holdout/data/etf/sealed/{daily,shares,events}.parquet
    research_reframe/data/etf/qc/*.csv|json      (statistics on the research partition only;
                                                   test/sealed: row counts, coverage, schema)
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\quant\research_reframe")
RAW = ROOT / "holdout" / "data" / "etf" / "_raw"
OUT = ROOT / "data" / "etf"
SEALED_OUT = ROOT / "holdout" / "data" / "etf" / "sealed"
QC = OUT / "qc"
RESEARCH_END = pd.Timestamp("2024-12-31")
TEST_END = pd.Timestamp("2026-09-30")
CROSS = ["510300", "510500", "159915", "518880", "511010"]


def period_of(d: pd.Series) -> pd.Series:
    return np.where(d <= RESEARCH_END, "research", np.where(d <= TEST_END, "test", "sealed"))


def exchange_of(code: str) -> str:
    return "SZSE" if code.startswith("1") else "SSE"


# ------------------------------------------------------------------ shares
def build_shares() -> pd.DataFrame:
    frames = []
    for f in sorted((RAW / "sse_share").glob("*.parquet")):
        d = pd.read_parquet(f)
        if len(d):
            frames.append(pd.DataFrame({
                "date": pd.to_datetime(d["统计日期"]), "code": d["基金代码"].astype(str).str.zfill(6),
                "shares": pd.to_numeric(d["基金份额"], errors="coerce"),  # akshare: SSE 万份 * 10000 -> 份
                "name_src": d["基金简称"], "sse_etf_type": d["ETF类型"], "source": "sse",
            }))
    for f in sorted((RAW / "szse_share").glob("*.parquet")):
        d = pd.read_parquet(f)
        if len(d):
            frames.append(pd.DataFrame({
                "date": pd.to_datetime(d["日期"]), "code": d["基金代码"].astype(str).str.zfill(6),
                "shares": pd.to_numeric(d["基金份额"], errors="coerce"), "name_src": d["基金简称"],
                "sse_etf_type": pd.NA, "source": "szse",
            }))
    s = pd.concat(frames, ignore_index=True)
    s["name_src"] = s["name_src"].astype("string")
    s["sse_etf_type"] = s["sse_etf_type"].astype("string")
    # SZSE 3-month windows are disjoint, but the last window is refetched: drop exact dups
    s = s.drop_duplicates(["code", "date", "shares"])
    return s.sort_values(["code", "date"]).reset_index(drop=True)


# ------------------------------------------------------------------ daily + events
def read_sina(code: str) -> pd.DataFrame:
    p = RAW / "sina_hist" / f"{code}.parquet"
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_parquet(p)
    if d.empty:
        return d
    d = d.rename(columns={"postVol": "post_volume", "postAmt": "post_amount"})
    d["date"] = pd.to_datetime(d["date"])
    for c in ("open", "high", "low", "close", "volume", "amount", "post_volume", "post_amount"):
        if c not in d.columns:
            d[c] = np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["code"] = code
    return d[["date", "code", "open", "high", "low", "close", "volume", "amount", "post_volume", "post_amount"]]


def read_factor(code: str) -> tuple[pd.DataFrame, str]:
    p = RAW / "sina_factor" / f"{code}.parquet"
    if not p.exists():
        return pd.DataFrame(), "missing"
    f = pd.read_parquet(p)
    if "http404" in f.columns or f.empty:
        return pd.DataFrame(), "none"
    f = f.rename(columns={"d": "date"})
    f["date"] = pd.to_datetime(f["date"])
    f = f[f["date"] > pd.Timestamp("1901-01-01")]
    for c in ("f", "s", "u"):
        f[c] = pd.to_numeric(f[c], errors="coerce")
    return f.sort_values("date").reset_index(drop=True), "ok"


def build_events(code: str, px: pd.DataFrame) -> pd.DataFrame:
    """Sina hfq.js rows: d=date, s=cumulative share multiplier (current shares per original
    share), u=cumulative cash distributed per CURRENT share (verified on 510500 2024-05-17 vs
    Tencent hfq: du=0.087 = 1.58% of 5.51 prior close). Per event:
        split_ratio k = s_t / s_{t-1} (new shares per old share); cash_div_per_share = u_t - u_{t-1}.
    Sina sometimes dates a split one bar early (510500: 2022-08-26 vs actual 2022-08-29), so each
    split is re-aligned to the bar within [d, d+5 bars] whose raw close jump best matches 1/k."""
    f, status = read_factor(code)
    if status != "ok":
        return pd.DataFrame()
    s_prev = f["s"].shift(1).fillna(1.0)
    u_prev = f["u"].shift(1).fillna(0.0)
    ev = pd.DataFrame({
        "code": code, "sina_date": f["date"], "ex_date": f["date"],
        "split_ratio": f["s"] / s_prev,
        "cash_div_per_share": f["u"] - u_prev,
        "sina_s": f["s"], "sina_u": f["u"],
    })
    ev = ev[(ev["split_ratio"].sub(1).abs() > 1e-9) | (ev["cash_div_per_share"].abs() > 1e-9)].reset_index(drop=True)
    ev["split_realigned"] = False
    if len(px) > 1:
        dates = px["date"].values
        lr = np.log(px["close"].values[1:] / px["close"].values[:-1])
        for j, e in ev.iterrows():
            k = e["split_ratio"]
            if abs(k - 1) < 1e-6:
                continue
            i0 = int(np.searchsorted(dates, np.datetime64(e["ex_date"])))
            cand = [i for i in range(max(i0, 1), min(i0 + 6, len(px)))]
            if not cand:
                continue
            best = min(cand, key=lambda i: abs(lr[i - 1] + np.log(k)))
            if best != i0:
                ev.at[j, "ex_date"] = pd.Timestamp(dates[best])
                ev.at[j, "split_realigned"] = True
    return ev


def adj_factor(px: pd.DataFrame, ev: pd.DataFrame) -> pd.Series:
    """Back-adjusted (hfq) multiplicative factor, =1 at listing; point-in-time safe.
    On ex-date t with prior close P, split k and cash D per pre-split share:
    theoretical ex price X = (P - D) / k and f_t = f_{t-1} * P / X."""
    fac = pd.Series(1.0, index=px.index)
    if ev is None or ev.empty or px.empty:
        return fac
    dates = px["date"].values
    close = px["close"].values
    step = np.ones(len(px))
    for _, e in ev.iterrows():
        i = np.searchsorted(dates, np.datetime64(e["ex_date"]))
        if i <= 0 or i >= len(px):
            continue  # event before first / after last bar: nothing to adjust inside the window
        P = close[i - 1]
        k = e["split_ratio"]
        X = (P - e["cash_div_per_share"]) / k
        if np.isfinite(P) and np.isfinite(X) and X > 0:
            step[i] *= P / X
    return pd.Series(np.cumprod(step), index=px.index)


def build_nav(daily: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for f in sorted((RAW / "em_nav").glob("*.parquet")):
        d = pd.read_parquet(f)
        if d.empty:
            continue
        frames.append(pd.DataFrame({
            "date": pd.to_datetime(d["FSRQ"]), "code": f.stem,
            "nav": pd.to_numeric(d["DWJZ"], errors="coerce"), "acc_nav": pd.to_numeric(d["LJJZ"], errors="coerce"),
            "nav_chg_pct": pd.to_numeric(d["JZZZL"], errors="coerce"),
            "subscribe_status": d.get("SGZT"), "redeem_status": d.get("SHZT"), "distribution_note": d.get("FHSP"),
        }))
    if not frames:
        return pd.DataFrame(columns=["date", "code", "nav", "acc_nav", "nav_chg_pct", "premium"])
    nav = pd.concat(frames, ignore_index=True).drop_duplicates(["code", "date"], keep="first")
    for c in ("subscribe_status", "redeem_status", "distribution_note"):
        nav[c] = nav[c].astype("string")
    nav = nav.merge(daily[["code", "date", "close"]], on=["code", "date"], how="left")
    nav["premium"] = nav["close"] / nav["nav"] - 1  # NaN where no same-day bar (no fill)
    return nav.drop(columns=["close"]).sort_values(["code", "date"]).reset_index(drop=True)


# ------------------------------------------------------------------ instruments
HK_US_WORDS = r"港|恒生|H股|恒指|纳指|纳斯达克|标普|日经|德国|法国|美国|中概|海外|亚太|东南亚|沙特|巴西|韩国|全球|越南|欧洲|东京|道琼斯|英国|印度|新加坡|中韩|中日|互联网.*QDII|QDII|MSCI美国|美债|美元"
BROAD_WORDS = r"300|500|1000|2000|A50|A100|A500|上证50|180|上证|深证|深成|创业板|科创50|科创100|科创200|科创板|双创|沪深|中证800|中证全指|综指|中小100|中小板|创50|创业板50|新三板|北证|MSCI中国A|MSCIA股|富时中国A|中证100|中创|深100|超大|治理|央视50|大盘|中盘|小盘|微盘"
SMART_WORDS = r"红利|低波|价值|成长|质量|基本面|等权|现金流|股息|高股息|动量|优选|ESG|龙头"
MONEY_NAMES = r"货币|添益|日利|财富宝|天天金|日日鑫|添利|快线|现金|保证金|增益|理财"
COMMOD_WORDS = r"黄金|金ETF|上海金|白银|有色金属期货|豆粕|能源化工|商品|原油|期货"


def infer_category(name: str, index: str, emtype: str) -> str:
    text = f"{name or ''} {index or ''}"
    em = emtype or ""
    if re.search(MONEY_NAMES, name or "") or em.startswith("货币"):
        return "money_market"
    if "债" in text or "固收" in em or em.startswith("债券"):
        return "bond"
    if re.search(COMMOD_WORDS, text):
        return "gold_commodity"
    if em.startswith("QDII") or "海外" in em or re.search(HK_US_WORDS, text):
        return "cross_border_qdii"
    if re.search(SMART_WORDS, text):
        return "dividend_smart_beta"
    if re.search(BROAD_WORDS, name or "") or re.fullmatch(r".*(沪深300|中证500|中证1000|上证50|中证A500|中证A50|中证2000|创业板指|科创50|上证180|深证100|深证成指|中证100|中证800).*", index or ""):
        return "broad_index"
    return "industry_sector_theme"


T0_CATEGORIES = {"bond", "gold_commodity", "cross_border_qdii", "money_market"}


def parse_overview(code: str) -> dict:
    p = RAW / "em_overview" / f"{code}.parquet"
    if not p.exists():
        return {}
    d = pd.read_parquet(p)
    if d.empty:
        return {}
    r = d.iloc[0].to_dict()

    def pct(x):
        m = re.search(r"([0-9.]+)%", str(x or ""))
        return float(m.group(1)) / 100 if m else np.nan

    def date_cn(x):
        m = re.search(r"(\d{4})年(\d{2})月(\d{2})日", str(x or ""))
        return pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}") if m else pd.NaT

    return {
        "full_name": r.get("基金全称"), "em_fund_type": r.get("基金类型"),
        "inception_date": date_cn(r.get("成立日期/规模")), "manager": r.get("基金管理人"),
        "custodian": r.get("基金托管人"), "mgmt_fee": pct(r.get("管理费率")),
        "custody_fee": pct(r.get("托管费率")), "benchmark": r.get("业绩比较基准"),
        "tracking_index": r.get("跟踪标的"),
    }


def main() -> None:
    QC.mkdir(parents=True, exist_ok=True)
    cal = pd.to_datetime(pd.read_parquet(RAW / "lists" / "calendar_sina_sh510050.parquet")["date"]).sort_values().reset_index(drop=True)
    last_cal = cal.max()
    codes = pd.read_parquet(RAW / "lists" / "candidate_codes.parquet")["code"].tolist()

    # ---- shares
    shares = build_shares()
    # ---- daily + events
    dailies, events, fac_status = [], [], {}
    for c in codes:
        px = read_sina(c)
        f_status = read_factor(c)[1]
        fac_status[c] = f_status
        if px.empty:
            continue
        px = px.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
        ev = build_events(c, px)
        px["adj_factor"] = adj_factor(px, ev).values
        dailies.append(px)
        if not ev.empty:
            events.append(ev)
    daily = pd.concat(dailies, ignore_index=True)
    ev_all = pd.concat(events, ignore_index=True) if events else pd.DataFrame(
        columns=["code", "ex_date", "split_ratio", "cash_div_per_share", "sina_s", "sina_u"])
    # turnover from same-day shares (no forward fill: missing stays missing)
    daily = daily.merge(shares[["code", "date", "shares"]], on=["code", "date"], how="left")
    daily["turnover"] = daily["volume"] / daily["shares"]
    daily = daily.drop(columns=["shares"])

    # ---- NAV (Eastmoney lsjz, ~50 liquid ETFs); premium uses same-day raw close (both known after close)
    nav = build_nav(daily)

    # ---- instruments
    sina_list = pd.read_parquet(RAW / "lists" / "sina_etf_list.parquet")
    sina_now = dict(zip(sina_list["代码"].str[-6:], sina_list["名称"]))
    szse = pd.read_parquet(RAW / "lists" / "szse_etf_list.parquet")
    szse["code"] = szse["基金代码"].astype(str).str.zfill(6)
    szse_map = szse.set_index("code")
    em = pd.read_parquet(RAW / "lists" / "em_fund_names.parquet").set_index("基金代码")
    last_share_name = shares.sort_values("date").groupby("code")["name_src"].last()
    sse_type = shares[shares.source == "sse"].groupby("code")["sse_etf_type"].last()
    span = daily.groupby("code")["date"].agg(["min", "max", "count"])
    sh_span = shares.groupby("code")["date"].agg(["min", "max"])
    latest_sse = shares[shares.source == "sse"]["date"].max()
    latest_szse = shares[shares.source == "szse"]["date"].max()
    rows = []
    for c in codes:
        ov = parse_overview(c)
        name = sina_now.get(c) or (szse_map.loc[c, "基金简称"] if c in szse_map.index else None) \
            or last_share_name.get(c) or (em.loc[c, "基金简称"] if c in em.index else None)
        emtype = ov.get("em_fund_type") or (em.loc[c, "基金类型"] if c in em.index else None)
        first = span.loc[c, "min"] if c in span.index else pd.NaT
        last = span.loc[c, "max"] if c in span.index else pd.NaT
        list_date, list_src = pd.NaT, None
        if c in szse_map.index and pd.notna(szse_map.loc[c, "上市日期"]):
            list_date, list_src = pd.Timestamp(szse_map.loc[c, "上市日期"]), "szse_official"
        elif pd.notna(first):
            list_date, list_src = first, "first_sina_bar"
        in_current = (c in sina_now) or (c in szse_map.index) or (
            c in sh_span.index and sh_span.loc[c, "max"] >= (latest_sse if exchange_of(c) == "SSE" else latest_szse))
        delisted = (not in_current) and pd.notna(last) and last < last_cal - pd.Timedelta(days=10)
        cat = infer_category(str(name or ""), str(ov.get("tracking_index") or ""), str(emtype or ""))
        rows.append({
            "code": c, "name": name, "exchange": exchange_of(c), "list_date": list_date, "list_date_source": list_src,
            "first_trade_date": first, "last_trade_date": last, "n_bars": int(span.loc[c, "count"]) if c in span.index else 0,
            "delist_date": (last + pd.Timedelta(days=1)) if delisted else pd.NaT,
            "delist_date_source": "last_sina_bar+1d (proxy)" if delisted else None,
            "is_delisted": bool(delisted), "in_current_lists": bool(in_current),
            "tracking_index": ov.get("tracking_index"), "benchmark": ov.get("benchmark"),
            "em_fund_type": emtype, "sse_etf_type": sse_type.get(c), "inception_date": ov.get("inception_date", pd.NaT),
            "manager": ov.get("manager"), "custodian": ov.get("custodian"),
            "mgmt_fee": ov.get("mgmt_fee", np.nan), "custody_fee": ov.get("custody_fee", np.nan),
            "category": cat, "t0_eligible": cat in T0_CATEGORIES,
            "share_hist_start": sh_span.loc[c, "min"] if c in sh_span.index else pd.NaT,
            "share_hist_end": sh_span.loc[c, "max"] if c in sh_span.index else pd.NaT,
            "sina_factor_status": fac_status.get(c),
        })
    inst = pd.DataFrame(rows)
    for col in inst.columns:
        if inst[col].dtype == object:
            inst[col] = inst[col].astype("string")
    inst.to_parquet(OUT / "instruments.parquet", index=False)

    # ---- partition + write
    meta = {"built_at": dt.datetime.now().isoformat(timespec="seconds"), "tables": {}}
    for name, df, dcol in (("daily", daily, "date"), ("shares", shares, "date"), ("events", ev_all, "ex_date"), ("nav", nav, "date")):
        df = df.copy()
        df[dcol] = pd.to_datetime(df[dcol])
        per = period_of(df[dcol])
        meta["tables"][name] = {}
        for p in ("research", "test", "sealed"):
            part = df[per == p].sort_values(["code", dcol]).reset_index(drop=True)
            path = (SEALED_OUT if p == "sealed" else OUT / p) / f"{name}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            part.to_parquet(path, index=False)
            meta["tables"][name][p] = {
                "rows": int(len(part)), "codes": int(part["code"].nunique()),
                "min_date": str(part[dcol].min().date()) if len(part) else None,
                "max_date": str(part[dcol].max().date()) if len(part) else None,
                "dup_keys": int(part.duplicated(["code", dcol]).sum()),
                "schema": {k: str(v) for k, v in part.dtypes.items()},
                "path": str(path),
            }
    (QC / "partition_summary.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {p: (v[p]["rows"], v[p]["codes"], v[p]["min_date"], v[p]["max_date"]) for p in v} for k, v in meta["tables"].items()}, indent=1))
    run_qc(cal)


# ------------------------------------------------------------------ QC (research partition only)
def run_qc(cal: pd.Series) -> None:
    d = pd.read_parquet(OUT / "research" / "daily.parquet")
    s = pd.read_parquet(OUT / "research" / "shares.parquet")
    ev = pd.read_parquet(OUT / "research" / "events.parquet")
    inst = pd.read_parquet(OUT / "instruments.parquet")
    cal_r = cal[cal <= RESEARCH_END].reset_index(drop=True)
    cal_idx = pd.Series(np.arange(len(cal_r)), index=cal_r)
    out: dict = {}
    out["daily_dup_keys"] = int(d.duplicated(["code", "date"]).sum())
    bad = d[(d[["open", "high", "low", "close"]] <= 0).any(axis=1)]
    bad.to_csv(QC / "research_nonpositive_prices.csv", index=False, encoding="utf-8-sig")
    out["nonpositive_price_rows"] = int(len(bad))
    out["nonpositive_price_codes"] = int(bad["code"].nunique())
    hl = d[(d["high"] < d["low"]) | (d["close"] > d["high"] * 1.0001) | (d["close"] < d["low"] * 0.9999)]
    out["ohlc_inconsistent_rows"] = int(len(hl))
    out["zero_volume_rows"] = int((d["volume"] == 0).sum())
    out["off_calendar_rows"] = int((~d["date"].isin(cal_r)).sum())
    # gaps > 10 trading days inside each code's span
    gaps = []
    for c, g in d.groupby("code"):
        idx = cal_idx.reindex(g["date"]).values
        idx = idx[~np.isnan(idx)]
        if len(idx) < 2:
            continue
        dif = np.diff(idx)
        for j in np.where(dif > 10)[0]:
            gaps.append({"code": c, "from": g["date"].iloc[j].date(), "to": g["date"].iloc[j + 1].date(), "trading_days_missing": int(dif[j] - 1)})
    gaps = pd.DataFrame(gaps)
    gaps.to_csv(QC / "research_gaps_gt10.csv", index=False, encoding="utf-8-sig")
    out["gaps_gt10_count"] = int(len(gaps))
    out["gaps_gt10_codes"] = int(gaps["code"].nunique()) if len(gaps) else 0
    # shares: dups, non-positive, jumps (flag only)
    out["shares_dup_keys"] = int(s.duplicated(["code", "date"]).sum())
    out["shares_nonpositive"] = int((s["shares"] <= 0).sum())
    s = s.sort_values(["code", "date"]).copy()
    s["prev"] = s.groupby("code")["shares"].shift()
    s["ratio"] = s["shares"] / s["prev"]
    jumps = s[(s["ratio"] > 2) | (s["ratio"] < 0.5)]
    jumps.to_csv(QC / "research_share_jumps.csv", index=False, encoding="utf-8-sig")
    out["share_jumps_gt2x_or_lt0.5x"] = int(len(jumps))
    out["share_jumps_codes"] = int(jumps["code"].nunique())
    # split events should coincide with share jumps
    sp = ev[(ev["split_ratio"] - 1).abs() > 1e-6]
    out["split_events"] = int(len(sp))
    out["dividend_events"] = int((ev["cash_div_per_share"] > 0).sum())
    # dividend consistency: raw open on ex-date vs theoretical ex price; adj return continuity
    chk = []
    dd = d.set_index(["code", "date"]).sort_index()
    for _, e in ev.iterrows():
        try:
            sub = dd.loc[e["code"]]
        except KeyError:
            continue
        i = sub.index.searchsorted(e["ex_date"])
        if i <= 0 or i >= len(sub):
            continue
        P = sub["close"].iloc[i - 1]
        k = e["split_ratio"]
        X = (P - e["cash_div_per_share"]) / k
        raw_ret = sub["close"].iloc[i] / P - 1
        adj_ret = (sub["close"].iloc[i] * sub["adj_factor"].iloc[i]) / (P * sub["adj_factor"].iloc[i - 1]) - 1
        chk.append({"code": e["code"], "ex_date": e["ex_date"].date(), "bar_date": sub.index[i].date(),
                    "prev_close": P, "split_ratio": k, "cash_div": e["cash_div_per_share"], "theo_ex": X,
                    "open": sub["open"].iloc[i], "open_vs_theo": sub["open"].iloc[i] / X - 1,
                    "raw_ret": raw_ret, "adj_ret": adj_ret})
    chk = pd.DataFrame(chk)
    chk.to_csv(QC / "research_event_consistency.csv", index=False, encoding="utf-8-sig")
    if len(chk):
        out["event_checks"] = int(len(chk))
        out["event_open_vs_theo_abs_gt_5pct"] = int((chk["open_vs_theo"].abs() > 0.05).sum())
        out["event_adj_ret_abs_gt_10pct"] = int((chk["adj_ret"].abs() > 0.10).sum())
        out["event_raw_ret_abs_gt_10pct"] = int((chk["raw_ret"].abs() > 0.10).sum())
    # big unexplained raw moves (possible unrecorded splits): |adj daily ret| > 30% not a listing day
    d = d.sort_values(["code", "date"])
    d["adj_close"] = d["close"] * d["adj_factor"]
    d["adj_ret"] = d.groupby("code")["adj_close"].pct_change()
    big = d[d["adj_ret"].abs() > 0.3][["code", "date", "close", "adj_factor", "adj_ret"]]
    big.to_csv(QC / "research_adj_moves_gt30pct.csv", index=False, encoding="utf-8-sig")
    out["adj_daily_moves_gt30pct"] = int(len(big))
    out["adj_daily_moves_gt30pct_codes"] = int(big["code"].nunique())
    # cross-check vs Tencent (research dates only)
    xc = []
    for c in CROSS:
        a = d[d["code"] == c][["date", "close", "volume", "amount", "adj_factor"]]
        try:
            t = pd.read_parquet(RAW / "tx_hist" / f"{c}_raw.parquet")
            th = pd.read_parquet(RAW / "tx_hist" / f"{c}_hfq.parquet")
        except FileNotFoundError:
            continue
        for x in (t, th):
            x["date"] = pd.to_datetime(x["date"])
        t = t[t["date"] <= RESEARCH_END]
        m = a.merge(t[["date", "close", "volume", "amount"]], on="date", suffixes=("", "_tx"), how="outer", indicator=True)
        both = m[m["_merge"] == "both"]
        m2 = a.merge(th[["date", "close"]].rename(columns={"close": "hfq_tx"}), on="date")
        m2["r_ours"] = (m2["close"] * m2["adj_factor"]).pct_change()
        m2["r_tx"] = m2["hfq_tx"].pct_change()
        diff = (m2["r_ours"] - m2["r_tx"]).abs()
        xc.append({
            "code": c, "sina_rows": int((m["_merge"] != "right_only").sum()), "tx_rows": int((m["_merge"] != "left_only").sum()),
            "only_sina": int((m["_merge"] == "left_only").sum()), "only_tx": int((m["_merge"] == "right_only").sum()),
            "close_exact_match_pct": round(float((both["close"].round(3) == both["close_tx"].round(3)).mean() * 100), 3),
            "volume_rel_diff_gt1pct": int(((both["volume"] / both["volume_tx"] - 1).abs() > 0.01).sum()),
            "amount_rel_diff_gt1pct": int(((both["amount"] / both["amount_tx"] - 1).abs() > 0.01).sum()),
            # Tencent hfq is rounded to 0.001, so allow 3/price of rounding noise
            "hfq_ret_absdiff_gt_0.5pct_days": int((diff > 0.005).sum()),
            "hfq_ret_absdiff_max": float(diff.max()),
        })
    xc = pd.DataFrame(xc)
    xc.to_csv(QC / "research_crosscheck_tencent.csv", index=False, encoding="utf-8-sig")
    out["crosscheck"] = xc.to_dict(orient="records")
    # turnover sanity (research): share unit check
    t = d.merge(s[["code", "date", "shares"]], on=["code", "date"], how="inner")
    t["to"] = t["volume"] / t["shares"]
    out["turnover_median_by_major"] = {c: float(t.loc[t.code == c, "to"].median()) for c in CROSS if (t.code == c).any()}
    # NAV (research): coverage + premium outliers
    nv_path = OUT / "research" / "nav.parquet"
    if nv_path.exists():
        nv = pd.read_parquet(nv_path)
        out["nav_codes"] = int(nv["code"].nunique())
        out["nav_rows"] = int(len(nv))
        out["nav_dup_keys"] = int(nv.duplicated(["code", "date"]).sum())
        out["nav_nonpositive"] = int((nv["nav"] <= 0).sum())
        out["nav_premium_available_pct"] = round(float(nv["premium"].notna().mean() * 100), 2)
        big = nv[nv["premium"].abs() > 0.05]
        big.to_csv(QC / "research_nav_premium_abs_gt5pct.csv", index=False, encoding="utf-8-sig")
        out["nav_premium_abs_gt5pct_rows"] = int(len(big))
        out["nav_premium_abs_gt5pct_codes"] = int(big["code"].nunique())
    # instrument master (as of research end)
    ir = inst[inst["list_date"].fillna(inst["first_trade_date"]) <= RESEARCH_END]
    out["instruments_total"] = int(len(inst))
    out["instruments_listed_by_2024"] = int(len(ir))
    out["instruments_delisted_total"] = int(inst["is_delisted"].sum())
    out["category_counts_all"] = inst["category"].value_counts().to_dict()
    out["no_price_history"] = inst.loc[inst["n_bars"] == 0, "code"].tolist()
    (QC / "qc_research.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("crosscheck", "no_price_history")}, indent=1, ensure_ascii=False, default=str))
    print(xc.to_string())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "qc":
        run_qc(pd.to_datetime(pd.read_parquet(RAW / "lists" / "calendar_sina_sh510050.parquet")["date"]).sort_values().reset_index(drop=True))
    else:
        main()

"""Reconcile P0 30-stock stratified sample across local panel, QDC 1m, BaoStock, EastMoney, Shenwan, and Price-Limit Rule Engine."""

from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUT_DIR = Path(r"D:\quant\research_reframe\data_gap\samples")
RES_DIR = OUT_DIR / "p0_validation_results"
RES_DIR.mkdir(parents=True, exist_ok=True)
CUTOFF = "2026-10-01"


def round_fen(val: float) -> float:
    if pd.isna(val) or not np.isfinite(val):
        return np.nan
    return float(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def rule_limit_pct(symbol: str, trade_date: str, is_st: int) -> float:
    code, ex = symbol.split(".")
    if ex == "XBSE":
        return 0.30
    if code.startswith("688") or code.startswith("689"):
        return 0.20
    if code.startswith("300") or code.startswith("301"):
        if trade_date >= "2020-08-24":
            return 0.20  # ChiNext registration reform: ST also 20%
        return 0.05 if is_st == 1 else 0.10
    # SH/SZ Main board
    return 0.05 if is_st == 1 else 0.10


def main() -> None:
    roster = pd.read_csv(OUT_DIR / "p0_sample30_roster.csv")
    symbols = roster["symbol"].tolist()
    sym_stratum = dict(zip(roster["symbol"], roster["stratum"]))
    syms_sql = ",".join(f"'{s}'" for s in symbols)

    con = duckdb.connect(":memory:")
    con.execute("SET threads=2; SET memory_limit='1.5GB';")

    panel = con.execute(f"""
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
    cal_idx = {d: i for i, d in enumerate(cal_dates)}

    qdc = pd.read_parquet(OUT_DIR / "qdc_agg30.parquet")
    bs_k = pd.read_parquet(OUT_DIR / "baostock_sample30.parquet")
    bs_basic = pd.read_csv(OUT_DIR / "baostock_basic30.csv")
    bs_ind = pd.read_csv(OUT_DIR / "baostock_industry30.csv")
    bs_adj = pd.read_csv(OUT_DIR / "baostock_adj30.csv")
    bs_shares = pd.read_csv(OUT_DIR / "baostock_shares30.csv")
    sw30 = pd.read_csv(OUT_DIR / "sw_industry30.csv")
    em_shares = pd.read_csv(OUT_DIR / "eastmoney_share_structure30.csv") if (OUT_DIR / "eastmoney_share_structure30.csv").exists() else pd.DataFrame()
    em_k = pd.read_parquet(OUT_DIR / "eastmoney_bse_probe.parquet") if (OUT_DIR / "eastmoney_bse_probe.parquet").exists() else pd.DataFrame()

    # Assert strict holdout barrier on all loaded sources
    for name, df, col in [
        ("panel", panel, "date"),
        ("qdc", qdc, "date"),
        ("bs_k", bs_k, "date"),
    ]:
        assert (df[col] < CUTOFF).all(), f"Holdout leak in {name}"

    summary = {"sample_size": len(roster), "holdout_cutoff": CUTOFF}

    # =========================================================================
    # 1. PANEL vs QDC 1m AGGREGATED DAILY
    # =========================================================================
    m_pq = panel.merge(qdc, on=["symbol", "date"], suffixes=("_panel", "_qdc"), how="outer", indicator=True)
    pq_both = m_pq[m_pq["_merge"] == "both"].copy()
    pq_stats = {
        "panel_rows": int(len(panel)),
        "qdc_rows": int(len(qdc)),
        "overlap_rows": int(len(pq_both)),
        "panel_only_rows": int((m_pq["_merge"] == "left_only").sum()),
        "qdc_only_rows": int((m_pq["_merge"] == "right_only").sum()),
    }
    pq_mis_mask = pd.Series(False, index=pq_both.index)
    for col, tol in [("open", 1e-3), ("high", 1e-3), ("low", 1e-3), ("close", 1e-3)]:
        diff = (pq_both[f"{col}_panel"] - pq_both[f"{col}_qdc"]).abs()
        ok = diff <= tol
        pq_stats[f"{col}_match_rate_1e3"] = round(float(ok.mean()), 6)
        pq_stats[f"{col}_max_abs_diff"] = round(float(diff.max()), 6)
        pq_mis_mask |= ~ok
    for col, rel_tol in [("volume", 1e-4), ("amount", 1e-4)]:
        a = pq_both[f"{col}_panel"].fillna(0.0)
        b = pq_both[f"{col}_qdc"].fillna(0.0)
        rel = (a - b).abs() / np.maximum(b.abs(), 1.0)
        ok = ((a == 0) & (b == 0)) | (rel <= rel_tol)
        pq_stats[f"{col}_match_rate_1e4"] = round(float(ok.mean()), 6)
        pq_mis_mask |= ~ok
    pq_mis = pq_both[pq_mis_mask]
    pq_mis.to_csv(RES_DIR / "mismatches_panel_vs_qdc.csv", index=False, encoding="utf-8-sig")
    pq_stats["total_mismatch_rows"] = int(len(pq_mis))
    summary["panel_vs_qdc"] = pq_stats

    # =========================================================================
    # 2. BAOSTOCK vs PANEL (and vs QDC) — UNADJUSTED OHLCV + AMOUNT
    # =========================================================================
    bs_k["tradestatus_str"] = bs_k["tradestatus"].astype(str).str.strip()
    bs_k["isST_int"] = pd.to_numeric(bs_k["isST"], errors="coerce").fillna(-1).astype(int)

    # Non-BSE subset (27 stocks)
    panel_shsz = panel[~panel["symbol"].str.endswith(".XBSE")].copy()
    m_bp = panel_shsz.merge(bs_k, on=["symbol", "date"], suffixes=("_panel", "_bs"), how="outer", indicator=True)
    bp_both = m_bp[m_bp["_merge"] == "both"].copy()
    bp_traded = bp_both[(bp_both["tradestatus_str"] == "1") & (bp_both["volume_panel"] > 0)].copy()

    bp_stats = {
        "shsz_symbols_in_sample": 27,
        "bse_symbols_in_sample": 3,
        "baostock_bse_coverage": "0/3 (0.0%, error 10004011)",
        "panel_shsz_rows": int(len(panel_shsz)),
        "baostock_rows": int(len(bs_k)),
        "overlap_all_rows": int(len(bp_both)),
        "overlap_traded_rows": int(len(bp_traded)),
        "panel_only_rows": int((m_bp["_merge"] == "left_only").sum()),
        "baostock_only_rows": int((m_bp["_merge"] == "right_only").sum()),
    }
    bp_mis_mask = pd.Series(False, index=bp_traded.index)
    for col in ["open", "high", "low", "close"]:
        diff = (bp_traded[f"{col}_panel"] - bp_traded[f"{col}_bs"]).abs()
        ok_001 = diff <= 0.011  # 1 fen tolerance
        ok_005 = diff <= 0.05
        bp_stats[f"{col}_match_rate_0.01cny"] = round(float(ok_001.mean()), 6)
        bp_stats[f"{col}_mismatch_cnt_0.01cny"] = int((~ok_001).sum())
        bp_stats[f"{col}_match_rate_0.05cny"] = round(float(ok_005.mean()), 6)
        bp_stats[f"{col}_max_abs_diff"] = round(float(diff.max()), 6)
        bp_mis_mask |= ~ok_001

    for col in ["volume", "amount"]:
        a = bp_traded[f"{col}_panel"]
        b = bp_traded[f"{col}_bs"]
        rel = (a - b).abs() / np.maximum(b.abs(), 1.0)
        ok_01pct = rel <= 0.001
        ok_1pct = rel <= 0.01
        bp_stats[f"{col}_match_rate_0.1pct"] = round(float(ok_01pct.mean()), 6)
        bp_stats[f"{col}_mismatch_cnt_0.1pct"] = int((~ok_01pct).sum())
        bp_stats[f"{col}_match_rate_1pct"] = round(float(ok_1pct.mean()), 6)
        bp_stats[f"{col}_mismatch_cnt_1pct"] = int((~ok_1pct).sum())
        bp_stats[f"{col}_median_rel_diff"] = round(float(rel.median()), 8)
        bp_mis_mask |= ~ok_1pct

    bp_mis = bp_traded[bp_mis_mask][[
        "symbol", "date", "open_panel", "open_bs", "high_panel", "high_bs",
        "low_panel", "low_bs", "close_panel", "close_bs",
        "volume_panel", "volume_bs", "amount_panel", "amount_bs", "isST_int", "tradestatus_str"
    ]].copy()
    bp_mis.to_csv(RES_DIR / "mismatches_baostock_vs_panel.csv", index=False, encoding="utf-8-sig")
    bp_stats["total_any_field_mismatch_rows"] = int(len(bp_mis))
    summary["baostock_vs_panel"] = bp_stats

    # =========================================================================
    # 3. EASTMONEY push2his vs PANEL (3 BSE + 2 SH/SZ)
    # =========================================================================
    if len(em_k):
        m_ep = panel[panel["symbol"].isin(em_k["symbol"].unique())].merge(
            em_k, on=["symbol", "date"], suffixes=("_panel", "_em"), how="inner"
        )
        m_ep = m_ep[m_ep["volume_panel"] > 0].copy()
        ep_stats = {"symbols_tested": sorted(em_k["symbol"].unique().tolist()), "overlap_traded_rows": int(len(m_ep))}
        ep_mis_mask = pd.Series(False, index=m_ep.index)
        for col in ["open", "high", "low", "close"]:
            diff = (m_ep[f"{col}_panel"] - m_ep[f"{col}_em"]).abs()
            ok = diff <= 0.011
            ep_stats[f"{col}_match_rate_0.01cny"] = round(float(ok.mean()), 6)
            ep_stats[f"{col}_mismatch_cnt_0.01cny"] = int((~ok).sum())
            ep_mis_mask |= ~ok
        for col in ["volume", "amount"]:
            rel = (m_ep[f"{col}_panel"] - m_ep[f"{col}_em"]).abs() / np.maximum(m_ep[f"{col}_em"].abs(), 1.0)
            ok = rel <= 0.01
            ep_stats[f"{col}_match_rate_1pct"] = round(float(ok.mean()), 6)
            ep_stats[f"{col}_mismatch_cnt_1pct"] = int((~ok).sum())
            ep_mis_mask |= ~ok
        m_ep[ep_mis_mask].to_csv(RES_DIR / "mismatches_eastmoney_vs_panel.csv", index=False, encoding="utf-8-sig")
        summary["eastmoney_bse_vs_panel"] = ep_stats

    # =========================================================================
    # 4. SUSPENSION RECONCILIATION
    # =========================================================================
    # Part A: In-span missing dates in panel.parquet (between each stock's first & last panel date)
    missing_rows = []
    bs_lookup = bs_k.set_index(["symbol", "date"])[["tradestatus_str", "volume", "close", "isST_int"]].to_dict("index")
    for sym, grp in panel.groupby("symbol"):
        d0, d1 = grp["date"].min(), grp["date"].max()
        obs_set = set(grp["date"])
        i0, i1 = cal_idx[d0], cal_idx[d1]
        for dt in cal_dates[i0:i1 + 1]:
            if dt not in obs_set:
                info = bs_lookup.get((sym, dt))
                missing_rows.append({
                    "symbol": sym,
                    "stratum": sym_stratum[sym],
                    "is_bse": sym.endswith(".XBSE"),
                    "date": dt,
                    "in_baostock": info is not None,
                    "bs_tradestatus": info["tradestatus_str"] if info else "absent",
                    "bs_volume": info["volume"] if info else np.nan,
                    "bs_isST": info["isST_int"] if info else np.nan,
                })
    miss_df = pd.DataFrame(missing_rows)
    miss_df.to_csv(RES_DIR / "suspension_panel_missing_days.csv", index=False, encoding="utf-8-sig")

    # Part B: Zero-volume days PRESENT in panel.parquet (SH/SZ) vs BaoStock tradestatus
    zv = panel_shsz[(panel_shsz["volume"] <= 0) | (panel_shsz["volume"].isna())].copy()
    zv = zv.merge(bs_k[["symbol", "date", "tradestatus_str", "volume", "isST_int"]], on=["symbol", "date"], how="left", suffixes=("_panel", "_bs"))
    zv["tradestatus_str"] = zv["tradestatus_str"].fillna("absent")
    zv.to_csv(RES_DIR / "suspension_panel_zero_vol_days.csv", index=False, encoding="utf-8-sig")

    miss_shsz = miss_df[~miss_df["is_bse"]] if len(miss_df) else miss_df
    miss_bse = miss_df[miss_df["is_bse"]] if len(miss_df) else miss_df
    susp_stats = {
        "panel_in_span_missing_total": int(len(miss_df)),
        "panel_in_span_missing_shsz": int(len(miss_shsz)),
        "shsz_missing_marked_suspended_in_bs": int((miss_shsz["bs_tradestatus"] == "0").sum()) if len(miss_shsz) else 0,
        "shsz_missing_marked_traded_in_bs": int((miss_shsz["bs_tradestatus"] == "1").sum()) if len(miss_shsz) else 0,
        "shsz_missing_absent_in_bs": int((miss_shsz["bs_tradestatus"] == "absent").sum()) if len(miss_shsz) else 0,
        "shsz_missing_suspension_confirm_rate": round(float((miss_shsz["bs_tradestatus"] == "0").mean()), 6) if len(miss_shsz) else None,
        "panel_in_span_missing_bse": int(len(miss_bse)),
        "panel_shsz_zero_vol_rows": int(len(zv)),
        "zero_vol_marked_suspended_in_bs": int((zv["tradestatus_str"] == "0").sum()),
        "zero_vol_marked_traded_in_bs": int((zv["tradestatus_str"] == "1").sum()),
        "zero_vol_absent_in_bs": int((zv["tradestatus_str"] == "absent").sum()),
        "zero_vol_suspension_confirm_rate": round(float((zv["tradestatus_str"] == "0").mean()), 6) if len(zv) else None,
    }
    # Also check BaoStock-only dates (e.g., post-last-panel-date suspended days before delisting!)
    bs_only = m_bp[m_bp["_merge"] == "right_only"][["symbol", "date", "tradestatus_str", "volume_bs", "close_bs", "isST_int"]]
    bs_only.to_csv(RES_DIR / "baostock_only_days.csv", index=False, encoding="utf-8-sig")
    susp_stats["baostock_only_total"] = int(len(bs_only))
    susp_stats["baostock_only_suspended"] = int((bs_only["tradestatus_str"] == "0").sum())
    susp_stats["baostock_only_traded"] = int((bs_only["tradestatus_str"] == "1").sum())
    summary["suspension_reconciliation"] = susp_stats

    # =========================================================================
    # 5. ST & PRICE-LIMIT RULE ENGINE RECONCILIATION
    # =========================================================================
    bs_basic_map = bs_basic.set_index("symbol")["ipoDate"].to_dict()
    bs_out_map = bs_basic.set_index("symbol")["outDate"].to_dict()

    # ST per-symbol summary
    st_summary = []
    for sym in symbols:
        if sym.endswith(".XBSE"):
            continue
        sub = bs_k[bs_k["symbol"] == sym].sort_values("date")
        st_days = sub[sub["isST_int"] == 1]
        traded_st = st_days[st_days["tradestatus_str"] == "1"]
        # Check Main Board ST days where |pctChg| > 5.5%
        is_main = not (sym.startswith(("300", "301", "688", "689")))
        over55 = traded_st[traded_st["pctChg"].abs() > 5.5] if is_main else pd.DataFrame()
        st_summary.append({
            "symbol": sym,
            "stratum": sym_stratum[sym],
            "ipoDate": bs_basic_map.get(sym, ""),
            "outDate": bs_out_map.get(sym, ""),
            "total_bs_days": int(len(sub)),
            "st_days": int(len(st_days)),
            "st_first": st_days["date"].min() if len(st_days) else "",
            "st_last": st_days["date"].max() if len(st_days) else "",
            "main_st_over_5.5pct_days": int(len(over55)),
        })
    st_sum_df = pd.DataFrame(st_summary)
    st_sum_df.to_csv(RES_DIR / "st_summary_by_symbol.csv", index=False, encoding="utf-8-sig")

    # Rule-based price limits on all BaoStock traded days
    pl_df = bs_k[bs_k["tradestatus_str"] == "1"].copy()
    pl_df["ipoDate"] = pl_df["symbol"].map(bs_basic_map).fillna("")
    pl_df["outDate"] = pl_df["symbol"].map(bs_out_map).fillna("")
    # Track trading day rank from ipoDate for IPO first 5 days detection
    pl_df = pl_df.sort_values(["symbol", "date"]).reset_index(drop=True)
    pl_df["obs_rank"] = pl_df.groupby("symbol").cumcount() + 1

    pcts = [rule_limit_pct(s, d, st) for s, d, st in zip(pl_df["symbol"], pl_df["date"], pl_df["isST_int"])]
    pl_df["rule_pct"] = pcts
    pl_df["limit_up"] = [round_fen(pc * (1.0 + p)) for pc, p in zip(pl_df["preclose"], pl_df["rule_pct"])]
    pl_df["limit_down"] = [round_fen(pc * (1.0 - p)) for pc, p in zip(pl_df["preclose"], pl_df["rule_pct"])]
    pl_df["high_exceed"] = pl_df["high"] > (pl_df["limit_up"] + 0.005)
    pl_df["low_exceed"] = pl_df["low"] < (pl_df["limit_down"] - 0.005)
    pl_df["any_exceed"] = pl_df["high_exceed"] | pl_df["low_exceed"]

    # Classify exception days
    def classify_exc(row):
        if row["ipoDate"] and row["date"] >= row["ipoDate"] and row["obs_rank"] <= 5 and row["ipoDate"] >= "2020-01-01":
            return "ipo_first_5_days"
        if row["symbol"] == "000792.XSHE" and row["date"] == "2021-08-10":
            return "resumption_after_restructuring"
        if row["symbol"] == "000670.XSHE" and row["date"] == "2022-08-22":
            return "resumption_after_long_suspension"
        if row["outDate"] and row["date"] <= row["outDate"] and (pd.to_datetime(row["outDate"]) - pd.to_datetime(row["date"])).days <= 45:
            return "delisting_consolidation_or_final_phase"
        if row["isST_int"] == 1 and abs(row["pctChg"]) > 5.5 and abs(row["pctChg"]) <= 10.5:
            return "st_flag_vs_10pct_boundary_mismatch"
        return "other_special_or_preclose_diff"

    exc = pl_df[pl_df["any_exceed"]].copy()
    if len(exc):
        exc["exc_category"] = exc.apply(classify_exc, axis=1)
    exc.to_csv(RES_DIR / "price_limit_rule_exceptions.csv", index=False, encoding="utf-8-sig")

    pl_stats = {
        "evaluated_traded_rows_shsz": int(len(pl_df)),
        "within_rule_bounds_rows": int((~pl_df["any_exceed"]).sum()),
        "within_rule_bounds_rate": round(float((~pl_df["any_exceed"]).mean()), 6),
        "exception_rows": int(len(exc)),
        "exception_breakdown": exc["exc_category"].value_counts().to_dict() if len(exc) else {},
    }
    summary["price_limit_rule_engine"] = pl_stats

    # =========================================================================
    # 6. ADJUSTMENT FACTOR RECONCILIATION (BaoStock vs local all.parquet)
    # =========================================================================
    loc_all = con.execute(f"""
        SELECT symbol, CAST(d AS VARCHAR) AS eff_date, hfq_factor
        FROM read_parquet('D:/quant/cb_quant_db/data/stock_adjustment_factors/all.parquet')
        WHERE symbol IN ({syms_sql}) AND d < DATE '{CUTOFF}'
        ORDER BY symbol, eff_date
    """).df()
    loc_all["prev_hfq"] = loc_all.groupby("symbol")["hfq_factor"].shift(1)
    loc_all["loc_step_ratio"] = loc_all["hfq_factor"] / loc_all["prev_hfq"]
    loc_win = loc_all[loc_all["eff_date"] >= "2020-01-01"].copy()

    bs_adj_clean = bs_adj[bs_adj["dividOperateDate"] < CUTOFF].copy()
    bs_adj_clean["backAdjustFactor"] = pd.to_numeric(bs_adj_clean["backAdjustFactor"], errors="coerce")
    bs_adj_clean = bs_adj_clean.sort_values(["symbol", "dividOperateDate"])
    bs_adj_clean["bs_prev_back"] = bs_adj_clean.groupby("symbol")["backAdjustFactor"].shift(1)
    bs_adj_clean["bs_step_ratio"] = bs_adj_clean["backAdjustFactor"] / bs_adj_clean["bs_prev_back"]
    m_adj = loc_win.merge(
        bs_adj_clean, left_on=["symbol", "eff_date"], right_on=["symbol", "dividOperateDate"], how="outer", indicator=True
    )
    m_adj.to_csv(RES_DIR / "adj_factor_reconciliation.csv", index=False, encoding="utf-8-sig")
    adj_both = m_adj[(m_adj["_merge"] == "both") & m_adj["bs_step_ratio"].notna() & m_adj["loc_step_ratio"].notna()]
    adj_diff = (adj_both["loc_step_ratio"] - adj_both["bs_step_ratio"]).abs()
    summary["adj_factor_reconciliation"] = {
        "local_events_2020_2026": int(len(loc_win[~loc_win["symbol"].str.endswith(".XBSE")])),
        "baostock_events_2020_2026": int(len(bs_adj_clean)),
        "exact_date_matched_events": int((m_adj["_merge"] == "both").sum()),
        "local_only_events_shsz": int(((m_adj["_merge"] == "left_only") & (~m_adj["symbol"].str.endswith(".XBSE"))).sum()),
        "baostock_only_events": int((m_adj["_merge"] == "right_only").sum()),
        "step_ratio_compared": int(len(adj_both)),
        "step_ratio_match_within_1e3": round(float((adj_diff <= 1e-3).mean()), 6) if len(adj_both) else None,
        "step_ratio_match_within_1e2": round(float((adj_diff <= 1e-2).mean()), 6) if len(adj_both) else None,
    }

    # =========================================================================
    # 7. HISTORICAL MARKET CAP / SHARES (BaoStock turn-implied vs EastMoney RPT_F10_EH_EQUITY)
    # =========================================================================
    mcap_stats = {"eastmoney_share_rows": int(len(em_shares)), "eastmoney_unique_symbols": int(em_shares["symbol"].nunique()) if len(em_shares) else 0}
    if len(em_shares):
        em_s = em_shares.copy()
        em_s["end_dt"] = pd.to_datetime(em_s["END_DATE"], errors="coerce")
        em_s["UNLIMITED_SHARES"] = pd.to_numeric(em_s["UNLIMITED_SHARES"], errors="coerce")
        em_s["TOTAL_SHARES"] = pd.to_numeric(em_s["TOTAL_SHARES"], errors="coerce")
        em_s = em_s.dropna(subset=["end_dt"]).sort_values("end_dt")

        bs_mv = bs_k[(bs_k["tradestatus_str"] == "1") & (bs_k["turn"] > 0) & (bs_k["volume"] > 0) & (bs_k["close"] > 0)].copy()
        bs_mv["bs_float_shares"] = bs_mv["volume"] / (bs_mv["turn"] / 100.0)
        bs_mv["bs_float_mv"] = bs_mv["close"] * bs_mv["bs_float_shares"]
        bs_mv["dt"] = pd.to_datetime(bs_mv["date"])
        bs_mv = bs_mv.sort_values("dt")

        merged_mv = pd.merge_asof(
            bs_mv,
            em_s[["symbol", "end_dt", "UNLIMITED_SHARES", "TOTAL_SHARES", "NOTICE_DATE"]],
            left_on="dt",
            right_on="end_dt",
            by="symbol",
            direction="backward",
        )
        valid_mv = merged_mv[merged_mv["UNLIMITED_SHARES"].notna() & (merged_mv["UNLIMITED_SHARES"] > 0)].copy()
        valid_mv["em_float_mv"] = valid_mv["close"] * valid_mv["UNLIMITED_SHARES"]
        valid_mv["rel_diff_float_mv"] = (valid_mv["bs_float_mv"] - valid_mv["em_float_mv"]).abs() / valid_mv["em_float_mv"]
        mcap_stats["compared_stock_days"] = int(len(valid_mv))
        mcap_stats["float_mv_match_within_1pct"] = round(float((valid_mv["rel_diff_float_mv"] <= 0.01).mean()), 6)
        mcap_stats["float_mv_match_within_5pct"] = round(float((valid_mv["rel_diff_float_mv"] <= 0.05).mean()), 6)
        mcap_stats["float_mv_median_rel_diff"] = round(float(valid_mv["rel_diff_float_mv"].median()), 6)
        mcap_stats["em_notice_date_nonnull_rate"] = round(float(em_shares["NOTICE_DATE"].notna().mean()), 6)
        mcap_stats["em_bse_covered"] = sorted([s for s in em_shares["symbol"].unique() if s.endswith(".XBSE")])
        valid_mv[valid_mv["rel_diff_float_mv"] > 0.05][[
            "symbol", "date", "close", "volume", "turn", "bs_float_mv", "em_float_mv", "rel_diff_float_mv"
        ]].to_csv(RES_DIR / "mismatches_mcap_bs_vs_em.csv", index=False, encoding="utf-8-sig")
    summary["market_cap_reconciliation"] = mcap_stats

    # =========================================================================
    # 8. INDUSTRY RECONCILIATION (Shenwan SwClass2021 vs BaoStock CSRC)
    # =========================================================================
    ind_summary = {
        "shenwan_xls_30_coverage": f"{sw30['symbol'].nunique()}/30",
        "shenwan_xls_delisted_coverage": f"{sw30[sw30['symbol'].isin(roster[roster['stratum'].str.startswith('DELISTED')]['symbol'])]['symbol'].nunique()}/5",
        "shenwan_xls_bse_coverage": f"{sw30[sw30['symbol'].str.endswith('.XBSE')]['symbol'].nunique()}/3",
        "baostock_csrc_30_coverage": f"{bs_ind['symbol'].nunique()}/30",
        "baostock_csrc_nonempty_industry": int((bs_ind["industry"].fillna("").astype(str).str.strip() != "").sum()),
        "baostock_classification_standard": bs_ind["industryClassification"].dropna().unique().tolist(),
    }
    summary["industry_reconciliation"] = ind_summary

    (RES_DIR / "summary_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

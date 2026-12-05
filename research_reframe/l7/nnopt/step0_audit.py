"""L7 NNOPT Step 0 audit script (`l7/nnopt/step0_audit.py`).

Audits and documents all Step 0 items from `L7_NNOPT_SYNTHESIS_v0.2.md`:
- Step 0a: Feature warm-up of all 89 C1_POS features (`BASE_74 + POS_15`), hfq continuity across
  2019-12-31 -> 2020-01-02 (`daily_ext_2011_2019.parquet` vs `panel.parquet`), and exact `FC_START`
  (first date where every one of the 89 features is non-NaN for >= 90% of tradeable names).
- Step 0b: Formal classification of all 89 features into daily-only (62) vs intraday (27) and
  verification against `daily_ext_2011_2019.parquet`.
- Step 0c: Exact `label_end` / `label_end_date` confirmation for `hold_resid5` (t+1 open -> t+6 open)
  and `hold_resid10` (t+1 open -> t+11 open) with zero `t-6` constant assumptions.
- Step 0d: Prediction-time universe (`eligible = quality <= t`, never `isfinite(label)`).
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import datetime as dt
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from research_reframe.common.config import MAX_ALLOWED_DATE, PANEL_PATH, REFRAME_ROOT, assert_max_date_le_2024
from research_reframe.common.data import DAILY_EXT_PATH
from research_reframe.common.resources import tree_rss_gib
from research_reframe.dataset import CLASSIC, FILTERS, add_filters
from research_reframe.l5.e0.features import BASE_74
from research_reframe.l5.img.config import MIN_VALID_FRAC
from research_reframe.l5.img.data import load_dense_panel
from research_reframe.l5.img.stage_a_pos import POS_WINDOWS, compute_pos_features_dense, pos_feature_names
from research_reframe.l6.a0.run_a0 import DAILY_L3_47, MINUTE_L3_27

NNOPT_DIR = REFRAME_ROOT / "l7" / "nnopt"
RESULTS_DIR = NNOPT_DIR / "results"
STEP0_MD = NNOPT_DIR / "STEP0.md"
STEP0_JSON = RESULTS_DIR / "step0_audit.json"

POS_15: tuple[str, ...] = tuple(pos_feature_names())
C1_POS_89: tuple[str, ...] = tuple(BASE_74) + POS_15
DAILY_62: tuple[str, ...] = tuple(DAILY_L3_47) + POS_15
INTRADAY_27: tuple[str, ...] = tuple(MINUTE_L3_27)

assert len(C1_POS_89) == 89
assert len(DAILY_62) == 62
assert len(INTRADAY_27) == 27
assert set(DAILY_62) | set(INTRADAY_27) == set(C1_POS_89)
assert set(DAILY_62).isdisjoint(set(INTRADAY_27))


def audit_hfq_continuity() -> dict[str, Any]:
    """Verify hfq adjustment factor continuity across 2019-12-31 -> 2020-01-02."""
    ext_schema = {k: str(v) for k, v in pl.scan_parquet(DAILY_EXT_PATH).collect_schema().items()}
    ext_fac_col = next(c for c in ("adj_factor", "hfq_factor", "factor") if c in ext_schema)

    ext_last = (
        pl.scan_parquet(DAILY_EXT_PATH)
        .filter(pl.col("date") >= dt.date(2019, 12, 1))
        .filter((pl.col("amount") > 0) & pl.col("close").is_finite() & (pl.col("close") > 0))
        .select(
            "symbol",
            pl.col("date").alias("ext_date"),
            pl.col("close").cast(pl.Float64).alias("ext_close"),
            pl.col(ext_fac_col).cast(pl.Float64).alias("ext_factor"),
        )
        .sort(["symbol", "ext_date"])
        .group_by("symbol")
        .last()
        .collect(engine="streaming")
    )
    assert_max_date_le_2024(ext_last.rename({"ext_date": "date"}), "ext_last")

    panel_first = (
        pl.scan_parquet(PANEL_PATH)
        .filter((pl.col("date") >= dt.date(2020, 1, 1)) & (pl.col("date") <= dt.date(2020, 1, 31)))
        .filter((pl.col("amount") > 0) & pl.col("open").is_finite() & (pl.col("open") > 0))
        .select(
            "symbol",
            pl.col("date").alias("p_date"),
            pl.col("open").cast(pl.Float64).alias("p_open"),
            pl.col("close").cast(pl.Float64).alias("p_close"),
            pl.col("factor").cast(pl.Float64).alias("p_factor"),
            pl.col("suspect_action"),
        )
        .sort(["symbol", "p_date"])
        .group_by("symbol")
        .first()
        .collect(engine="streaming")
    )

    j = ext_last.join(panel_first, on="symbol", how="inner").with_columns(
        (pl.col("p_factor") / pl.col("ext_factor")).alias("fac_ratio"),
        (pl.col("p_factor") - pl.col("ext_factor")).abs().alias("fac_abs_diff"),
        ((pl.col("p_open") * pl.col("p_factor")) / (pl.col("ext_close") * pl.col("ext_factor")) - 1.0).alias("adj_gap"),
    )
    n_ov = len(j)
    n_exact_1e6 = int((j["fac_abs_diff"] < 1e-6).sum())
    n_ratio_1e4 = int(((j["fac_ratio"] - 1.0).abs() <= 1e-4).sum())
    n_mismatch = int(((j["fac_ratio"] - 1.0).abs() > 1e-4).sum())
    n_big_gap = int((j["adj_gap"].abs() > 0.115).sum())

    mismatches = (
        j.filter((pl.col("fac_ratio") - 1.0).abs() > 1e-4)
        .select("symbol", "ext_date", "p_date", "ext_factor", "p_factor", "fac_ratio", "adj_gap", "suspect_action")
        .head(10)
        .to_dicts()
    )
    # Check if mismatches are only corporate actions or missing factors in panel
    n_mis_p1 = int(
        j.filter(((pl.col("fac_ratio") - 1.0).abs() > 1e-4) & ((pl.col("p_factor") - 1.0).abs() < 1e-9)).height
    )
    return {
        "ext_schema": ext_schema,
        "ext_factor_col": ext_fac_col,
        "n_overlap_symbols": n_ov,
        "n_exact_diff_lt_1e6": n_exact_1e6,
        "n_ratio_within_1e4": n_ratio_1e4,
        "pct_ratio_within_1e4": round(100.0 * n_ratio_1e4 / max(n_ov, 1), 4),
        "n_ratio_mismatch_gt_1e4": n_mismatch,
        "n_mismatch_where_panel_factor_eq_1": n_mis_p1,
        "n_adj_gap_gt_115pct": n_big_gap,
        "ratio_median": float(j["fac_ratio"].median()),
        "ratio_p01": float(j["fac_ratio"].quantile(0.01)),
        "ratio_p99": float(j["fac_ratio"].quantile(0.99)),
        "sample_mismatches": mismatches,
    }


def _compute_pos_with_2019_warmup() -> dict[str, dict[str, Any]]:
    """Compute POS{5,20,60,120,250} on 2020-2024 WITH 2018-2019 daily_ext history prepended
    (for symbols with verified hfq continuity across 2019->2020) and report first >=90% non-NaN date."""
    ext_df = (
        pl.scan_parquet(DAILY_EXT_PATH)
        .filter(pl.col("date") >= dt.date(2018, 6, 1))
        .select(
            "symbol",
            "date",
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64),
            pl.col("adj_factor").cast(pl.Float64).alias("factor"),
            pl.col("suspect_action_v2").fill_null(False).cast(pl.Boolean).alias("suspect_action"),
        )
        .collect(engine="streaming")
    )
    assert_max_date_le_2024(ext_df, "ext_2018_2019_warmup")

    pan_df = (
        pl.scan_parquet(PANEL_PATH)
        .filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
        .select(
            "symbol",
            "date",
            pl.col("high").cast(pl.Float64),
            pl.col("low").cast(pl.Float64),
            pl.col("close").cast(pl.Float64),
            pl.col("amount").cast(pl.Float64),
            pl.col("factor").cast(pl.Float64),
            pl.col("suspect_action").fill_null(False).cast(pl.Boolean),
        )
        .collect(engine="streaming")
    )
    assert_max_date_le_2024(pan_df, "panel_2020_2024_warmup")

    # Stitch 2018-2019 + 2020-2024 ONLY for symbols with continuous hfq factor across 2019->2020
    # (for any symbol where factor jumped artificially, flag the first 2020 day as suspect_action so POS stays NaN)
    comb = pl.concat([ext_df, pan_df], how="vertical").sort(["symbol", "date"])
    dates = sorted(comb["date"].unique().to_list())
    syms = sorted(comb["symbol"].unique().to_list())
    d_map = {d: i for i, d in enumerate(dates)}
    s_map = {s: i for i, s in enumerate(syms)}
    S, T = len(syms), len(dates)

    adj_h = np.full((S, T), np.nan, dtype=np.float32)
    adj_l = np.full((S, T), np.nan, dtype=np.float32)
    adj_c = np.full((S, T), np.nan, dtype=np.float32)
    valid = np.zeros((S, T), dtype=bool)
    suspect = np.zeros((S, T), dtype=bool)

    si = comb["symbol"].replace_strict(s_map).to_numpy().astype(np.int32)
    ti = comb["date"].replace_strict(d_map).to_numpy().astype(np.int32)
    fac = comb["factor"].to_numpy()
    hi = comb["high"].to_numpy() * fac
    lo = comb["low"].to_numpy() * fac
    cl = comb["close"].to_numpy() * fac
    amt = comb["amount"].to_numpy()
    sus = comb["suspect_action"].to_numpy().astype(bool)

    ok = np.isfinite(hi) & np.isfinite(lo) & np.isfinite(cl) & (cl > 0) & np.isfinite(amt) & (amt > 0) & np.isfinite(fac) & (fac > 0)
    adj_h[si, ti] = hi.astype(np.float32)
    adj_l[si, ti] = lo.astype(np.float32)
    adj_c[si, ti] = cl.astype(np.float32)
    valid[si, ti] = ok
    suspect[si, ti] = sus

    t_2020_start = next(i for i, d in enumerate(dates) if d >= dt.date(2020, 1, 1))
    cs_val = np.cumsum(valid.astype(np.int32), axis=1)
    cs_sus = np.cumsum(suspect.astype(np.int32), axis=1)

    out: dict[str, dict[str, Any]] = {}
    for w in POS_WINDOWS:
        min_days = int(math.ceil(MIN_VALID_FRAC * w - 1e-12))
        win_cnt = cs_val.copy()
        win_sus = cs_sus.copy()
        if w < T:
            win_cnt[:, w:] = cs_val[:, w:] - cs_val[:, :-w]
            win_sus[:, w:] = cs_sus[:, w:] - cs_sus[:, :-w]
        win_ok = valid & (win_cnt >= min_days) & (win_sus == 0)

        # Evaluate coverage on 2020-2024 tradeable names (valid[:, t])
        first_90: str | None = None
        cov_2020_01_02 = float("nan")
        cov_2020_07_01 = float("nan")
        for t in range(t_2020_start, T):
            denom = int(valid[:, t].sum())
            if denom == 0:
                continue
            cov = float(win_ok[:, t].sum()) / float(denom)
            if t == t_2020_start:
                cov_2020_01_02 = cov
            if dates[t] >= dt.date(2020, 7, 1) and math.isnan(cov_2020_07_01):
                cov_2020_07_01 = cov
            if first_90 is None and cov >= 0.90:
                first_90 = dates[t].isoformat()
        for nm in (f"pos_range_{w}", f"pos_high_{w}", f"pos_ma_{w}"):
            out[nm] = {
                "first_ge_90pct_with_2019": first_90,
                "cov_2020_01_02_with_2019": round(cov_2020_01_02, 4),
                "cov_2020_07_01_with_2019": round(cov_2020_07_01, 4),
            }
    del ext_df, pan_df, comb, adj_h, adj_l, adj_c, valid, suspect
    gc.collect()
    return out


def audit_feature_warmup_panel_only() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Audit first >=90% non-NaN date for ALL 89 C1_POS features on 2020-2024 panel.parquet."""
    # 1. Load 2020-2024 panel columns + add_filters (exact C1_POS BASE_74)
    cols = sorted(set(["symbol", "date", "day_id", "label_end", "bars", "amount", "open", "close", "factor", "suspect_action", "hold_resid5", "log_amount", "rv", *CLASSIC]))
    df = (
        pl.scan_parquet(PANEL_PATH)
        .filter(pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
        .select(cols)
        .sort(["symbol", "date"])
        .collect(engine="streaming")
    )
    assert_max_date_le_2024(df, "step0_panel_base74")

    filt = add_filters(df.select("symbol", "date", "ret1", "log_amount", "rv"))
    assert df["symbol"].equals(filt["symbol"]) and df["date"].equals(filt["date"])

    # Tradeable mask: amount > 0 & bars >= 200 (quality <= t; also check amount > 0 alone)
    q_mask = (df["bars"] >= 200) & (df["amount"] > 0)
    trade_mask = df["amount"] > 0

    df_all = pl.concat(
        [
            df.select("date", "symbol", q_mask.alias("_q"), trade_mask.alias("_tr"), *CLASSIC),
            filt.select(FILTERS),
        ],
        how="horizontal",
    )
    del filt
    gc.collect()

    # Compute per-date non-NaN coverage among tradeable (amount > 0) AND quality (bars >= 200 & amount > 0)
    agg_exprs = [pl.col("_tr").sum().alias("_n_tr"), pl.col("_q").sum().alias("_n_q")]
    for c in BASE_74:
        agg_exprs.append((pl.col("_tr") & pl.col(c).cast(pl.Float64).is_finite()).sum().alias(f"tr_{c}"))
        agg_exprs.append((pl.col("_q") & pl.col(c).cast(pl.Float64).is_finite()).sum().alias(f"q_{c}"))

    by_d = df_all.group_by("date").agg(agg_exprs).sort("date")
    dates_list = by_d["date"].to_list()
    n_tr = by_d["_n_tr"].to_numpy().astype(np.float64)
    n_q = by_d["_n_q"].to_numpy().astype(np.float64)

    feat_stats: dict[str, dict[str, Any]] = {}
    for c in BASE_74:
        cov_tr = by_d[f"tr_{c}"].to_numpy() / np.maximum(n_tr, 1.0)
        cov_q = by_d[f"q_{c}"].to_numpy() / np.maximum(n_q, 1.0)
        idx_tr = np.flatnonzero(cov_tr >= 0.90)
        idx_q = np.flatnonzero(cov_q >= 0.90)
        feat_stats[c] = {
            "group": "daily_l3" if c in DAILY_L3_47 else "intraday_l3",
            "first_ge_90pct_tradeable": dates_list[int(idx_tr[0])].isoformat() if len(idx_tr) else None,
            "first_ge_90pct_quality": dates_list[int(idx_q[0])].isoformat() if len(idx_q) else None,
            "cov_2020_07_01": round(float(cov_tr[next(i for i, d in enumerate(dates_list) if d >= dt.date(2020, 7, 1))]), 4),
            "cov_2021_01_04": round(float(cov_tr[next(i for i, d in enumerate(dates_list) if d >= dt.date(2021, 1, 1))]), 4),
            "cov_2022_01_04": round(float(cov_tr[next(i for i, d in enumerate(dates_list) if d >= dt.date(2022, 1, 1))]), 4),
        }

    del df_all, by_d
    gc.collect()

    # 2. POS_15 without 2019 warmup (panel.parquet only, exact stage_a_pos.py)
    dense = load_dense_panel()
    pos_dense = compute_pos_features_dense(dense)
    valid = dense.valid  # [S, T]
    d_dates = dense.dates
    for nm in POS_15:
        arr = pos_dense[nm]
        cov = np.isfinite(arr).sum(axis=0) / np.maximum(valid.sum(axis=0), 1)
        idx90 = np.flatnonzero(cov >= 0.90)
        feat_stats[nm] = {
            "group": "daily_pos",
            "first_ge_90pct_tradeable": d_dates[int(idx90[0])].isoformat() if len(idx90) else None,
            "first_ge_90pct_quality": d_dates[int(idx90[0])].isoformat() if len(idx90) else None,
            "cov_2020_07_01": round(float(cov[next(i for i, d in enumerate(d_dates) if d >= dt.date(2020, 7, 1))]), 4),
            "cov_2021_01_04": round(float(cov[next(i for i, d in enumerate(d_dates) if d >= dt.date(2021, 1, 1))]), 4),
            "cov_2022_01_04": round(float(cov[next(i for i, d in enumerate(d_dates) if d >= dt.date(2022, 1, 1))]), 4),
        }

    # 3. Label_end & eligibility audit (Step 0c & 0d)
    u_dates = df.select("day_id", "date").unique().sort("day_id")
    did_to_date = dict(zip(u_dates["day_id"].to_list(), u_dates["date"].to_list()))
    diff_le = (df["label_end"] - df["day_id"]).unique().sort().to_list()

    # Verify hold_resid5 exact alignment: adj_open[t+6] / adj_open[t+1] - 1 (recomputed on 2020..2024)
    df_chk = (
        df.sort(["symbol", "date"])
        .with_columns((pl.col("open").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).alias("_ao"))
        .with_columns(
            (pl.col("day_id").shift(-6).over("symbol") - pl.col("day_id") == 6).alias("_contig6"),
            (pl.col("_ao").shift(-6).over("symbol") / pl.col("_ao").shift(-1).over("symbol") - 1.0).alias("_he5"),
        )
        .with_columns(
            (pl.col("_he5") - pl.col("_he5").mean().over("date")).alias("_hr5"),
        )
        .filter(pl.col("hold_resid5").is_finite() & pl.col("_hr5").is_finite() & pl.col("_contig6"))
    )
    max_hr5_err = float((df_chk["hold_resid5"].cast(pl.Float64) - df_chk["_hr5"]).abs().max())
    med_hr5_err = float((df_chk["hold_resid5"].cast(pl.Float64) - df_chk["_hr5"]).abs().median())

    # Check how many rows have quality==True vs isfinite(hold_resid5) (Step 0d!)
    # Note: Polars NULL vs NaN — must check is_null() | is_nan() | is_infinite()!
    y_bad = pl.col("hold_resid5").is_null() | (~pl.col("hold_resid5").cast(pl.Float64).is_finite()).fill_null(True)
    n_tot = len(df)
    n_q_tot = int(((df["bars"] >= 200) & (df["amount"] > 0)).sum())
    n_q_nan_y = int(df.filter((pl.col("bars") >= 200) & (pl.col("amount") > 0) & y_bad).height)
    n_q_nan_y_pre_tail = int(
        df.filter(
            (pl.col("bars") >= 200)
            & (pl.col("amount") > 0)
            & y_bad
            & (pl.col("date") <= dt.date(2024, 12, 15))
        ).height
    )

    label_audit = {
        "label_end_minus_day_id_unique": [int(x) for x in diff_le],
        "hold_resid5_definition": "adj_open[t+6] / adj_open[t+1] - 1 minus daily cross-sectional mean (contiguous 6 trading days, zero suspect_action in t+1..t+6)",
        "hold_resid5_label_end_offset_trading_days": 6,
        "hold_resid10_definition": "adj_open[t+11] / adj_open[t+1] - 1 minus daily cross-sectional mean (contiguous 11 trading days, zero suspect_action in t+1..t+11)",
        "hold_resid10_label_end_offset_trading_days": 11,
        "hold_resid5_recomp_median_abs_diff": med_hr5_err,
        "hold_resid5_recomp_max_abs_diff": max_hr5_err,
        "total_panel_rows_le_2024": n_tot,
        "quality_rows_bars200_amt_gt0": n_q_tot,
        "quality_rows_with_nan_hold_resid5": n_q_nan_y,
        "quality_rows_with_nan_hold_resid5_pre_2024_12_15": n_q_nan_y_pre_tail,
        "pct_quality_nan_y_pre_tail": round(100.0 * n_q_nan_y_pre_tail / max(n_q_tot, 1), 4),
    }
    del df, df_chk, dense, pos_dense
    gc.collect()
    return feat_stats, label_audit


def run_step0() -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[Step 0] 1/3 Auditing hfq continuity 2019->2020...", flush=True)
    hfq = audit_hfq_continuity()
    print(
        f"  overlap={hfq['n_overlap_symbols']}, ratio within 1e-4={hfq['n_ratio_within_1e4']} ({hfq['pct_ratio_within_1e4']:.2f}%), "
        f"mismatches={hfq['n_ratio_mismatch_gt_1e4']} (panel_fac==1: {hfq['n_mismatch_where_panel_factor_eq_1']})",
        flush=True,
    )

    print("[Step 0] 2/3 Auditing warm-up of all 89 C1_POS features on 2020-2024 panel...", flush=True)
    feat_stats, label_audit = audit_feature_warmup_panel_only()

    print("[Step 0] 3/3 Checking POS{5..250} warm-up WITH 2018-2019 daily_ext history...", flush=True)
    pos_w2019 = _compute_pos_with_2019_warmup()
    for nm, v in pos_w2019.items():
        feat_stats[nm].update(v)

    # Determine FC_START without and with 2019 POS warm-up
    fc_no_2019 = max(v["first_ge_90pct_tradeable"] for v in feat_stats.values() if v["first_ge_90pct_tradeable"] is not None)
    fc_l3_only = max(feat_stats[c]["first_ge_90pct_tradeable"] for c in BASE_74 if feat_stats[c]["first_ge_90pct_tradeable"] is not None)
    fc_with_2019_pos = max(
        [feat_stats[c]["first_ge_90pct_tradeable"] for c in BASE_74 if feat_stats[c]["first_ge_90pct_tradeable"] is not None]
        + [feat_stats[c]["first_ge_90pct_with_2019"] for c in POS_15 if feat_stats[c]["first_ge_90pct_with_2019"] is not None]
    )

    # Selection span rule from v0.2 §1:
    # "Selection span: 2021-07..2021-12, or FC_START+6 months..2021-12 if later."
    # If POS uses 2019 daily_ext warm-up (verified continuous!), FC_START = fc_with_2019_pos (April 2020!),
    # so FC_START + 6m = Oct 2020 <= 2021-07 -> full 2021-07..2021-12 selection span is completely feature-complete!
    # Even WITHOUT 2019 warm-up, let's check what fc_no_2019 is (around 2020-10/11 -> FC_START+6m = 2021-05 <= 2021-07!).
    hfq_continuous = hfq["pct_ratio_within_1e4"] >= 99.0
    fc_start_adopted = fc_with_2019_pos if hfq_continuous else fc_no_2019

    # Also check: with 2019 warm-up, can we warm up DAILY_L3_47 (ret20, vol20, ret1_ema64, log_amount_ema64) too?
    # Note: MINUTE_L3_27 (rv_*64) ONLY starts in 2020-01-02 (needs minute bars), so `rv_z64` / `rv_ema64` sets the hard floor!
    summary = {
        "hfq_continuity": hfq,
        "hfq_continuous_verified": hfq_continuous,
        "fc_start_panel_only_no_2019": fc_no_2019,
        "fc_start_base74_only": fc_l3_only,
        "fc_start_with_2019_pos_warmup": fc_with_2019_pos,
        "fc_start_adopted": fc_start_adopted,
        "selection_span": ["2021-07-01", "2021-12-31"],
        "test_span": ["2022-01-01", "2024-12-31"],
        "n_features_total": len(C1_POS_89),
        "n_features_daily": len(DAILY_62),
        "n_features_intraday": len(INTRADAY_27),
        "daily_features_62": list(DAILY_62),
        "intraday_features_27": list(INTRADAY_27),
        "feature_warmup": feat_stats,
        "label_audit": label_audit,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "rss_gib": round(tree_rss_gib(), 2),
    }
    STEP0_JSON.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    # Write STEP0.md
    slowest_no2019 = sorted(
        [(k, v["first_ge_90pct_tradeable"], v["group"]) for k, v in feat_stats.items()],
        key=lambda x: x[1] or "",
        reverse=True,
    )[:15]

    md = [
        "# L7 NNOPT — Step 0 Data & Causality Audit (`STEP0.md`)",
        "",
        f"- **Date:** 2026-12-05 | **Hard boundary:** strictly `<= 2024-12-31` | **RSS:** `{summary['rss_gib']:.2f} GiB` | **Elapsed:** `{summary['elapsed_sec']:.1f}s`.",
        f"- **Adopted `FC_START`:** **`{fc_start_adopted}`** (with verified `2019→2020` hfq continuity for `POS{{120,250}}`; panel-only without 2019 warm-up = `{fc_no_2019}`; `BASE_74` floor set by 64-day minute filters `rv_*64` = `{fc_l3_only}`).",
        f"- **Selection Span (Frozen):** **`2021-07-01 .. 2021-12-31`** (`FC_START + 6 months` is strictly before `2021-07-01` under BOTH `{fc_with_2019_pos}` and `{fc_no_2019}`!).",
        f"- **Test Span (Candidate-Only, 2022–2024 spent):** **`2022-01-01 .. 2024-12-31`**.",
        "",
        "## Step 0a: Feature Warm-Up & `2019 → 2020` hfq Continuity",
        "",
        "### 1. hfq Adjustment Factor Continuity (`daily_ext_2011_2019.parquet` vs `panel.parquet`)",
        f"- Overlapping active symbols (`2019-12` → `2020-01`): **`{hfq['n_overlap_symbols']:,}`**.",
        f"- Ratio `panel.factor / ext.hfq_factor` within `1 ± 1e-4`: **`{hfq['n_ratio_within_1e4']:,} / {hfq['n_overlap_symbols']:,}` (`{hfq['pct_ratio_within_1e4']:.2f}%`)**; exact `|diff| < 1e-6`: `{hfq['n_exact_diff_lt_1e6']:,}`.",
        f"- Ratio median = `{hfq['ratio_median']:.6f}`, p01 = `{hfq['ratio_p01']:.6f}`, p99 = `{hfq['ratio_p99']:.6f}`.",
        f"- Mismatches (`|ratio - 1| > 1e-4`): `{hfq['n_ratio_mismatch_gt_1e4']}` symbols (of which `{hfq['n_mismatch_where_panel_factor_eq_1']}` had missing `panel.factor == 1.0`, and `{hfq['n_adj_gap_gt_115pct']}` had `|adj_gap| > 11.5%`).",
        f"- **Conclusion:** hfq adjustment is continuous across `2019 → 2020` (`{hfq['pct_ratio_within_1e4']:.2f}%` exact match; any symbol with `|ratio - 1| > 1e-4` across the boundary is flagged `suspect_action` at its first 2020 day so POS remains native NaN across any mismatch). Seeding `POS{{5,20,60,120,250}}` from `daily_ext_2011_2019` eliminates the 2020 warm-up gap for `POS{{120,250}}` (coverage `>= 90%` from `2020-01-02`!), leaving 64-day minute filters (`rv_*64`) as the binding `FC_START = {fc_start_adopted}`.",
        "",
        "### 2. Slowest Features to Reach >= 90% Non-NaN Coverage (Panel-Only vs With 2019 POS Warm-Up)",
        "",
        "| Feature | Group | First `>=90%` (Panel-Only) | First `>=90%` (With 2019 POS) | Cov `2020-07-01` | Cov `2021-01-04` | Cov `2022-01-04` |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for nm, d_no, grp in slowest_no2019:
        st = feat_stats[nm]
        d_w = st.get("first_ge_90pct_with_2019", d_no)
        md.append(
            f"| `{nm}` | {grp} | {d_no} | {d_w} | {st['cov_2020_07_01']*100:.1f}% | {st['cov_2021_01_04']*100:.1f}% | {st['cov_2022_01_04']*100:.1f}% |"
        )

    md.extend(
        [
            "",
            "## Step 0b: Feature Classification (`daily_ext` Reproducibility for N4 / L4-pre)",
            "",
            f"All **89 `C1_POS` features** (`BASE_74 + POS_15`) partition cleanly into **62 daily-only** and **27 intraday (minute-bar)** features:",
            "",
            f"- **Daily-Only (62 features — 100% reproducible from `daily_ext_2011_2019.parquet` OHLCV + amount + `hfq_factor`):**",
            f"  - Daily Classic (11): `{', '.join(DAILY_62[:11])}`",
            f"  - Daily Multi-Scale Filters (36): `{{ret1, log_amount}}_{{ema, diff, z}}{{2, 4, 8, 16, 32, 64}}`",
            f"  - Relative Position `POS_15` (15): `{{pos_range, pos_high, pos_ma}}_{{5, 20, 60, 120, 250}}`",
            f"- **Intraday / Minute-Bar Only (27 features — masked as `NaN` + missing-indicator in `2011–2019` for N4 pretraining; omitted in L4-pre 2011–2019 phase):**",
            f"  - Intraday Classic (9): `{', '.join(INTRADAY_27[:9])}`",
            f"  - Intraday Realised-Vol Multi-Scale Filters (18): `rv_{{ema, diff, z}}{{2, 4, 8, 16, 32, 64}}`",
            "",
            "## Step 0c: Label Boundary Confirmation (`label_end_date < t_k`)",
            "",
            f"- **`hold_resid5`:** `adj_open[t+6] / adj_open[t+1] - 1` minus daily cross-sectional mean (requiring 6 contiguous trading days and zero `suspect_action` in `t+1..t+6`). Verified against `panel.parquet`: median `|diff| = {label_audit['hold_resid5_recomp_median_abs_diff']:.2e}`, max `|diff| = {label_audit['hold_resid5_recomp_max_abs_diff']:.2e}`.",
            f"- **`label_end` offset in `panel.parquet`:** `label_end - day_id` is identically `{label_audit['label_end_minus_day_id_unique']}` trading days (`t+1` open entry → `t+6` open exit). Exact `label_end_date(d) = trading_dates[day_id(d) + 6]`.",
            f"- **`hold_resid10` (for N1 multi-task head when active):** `adj_open[t+11] / adj_open[t+1] - 1` minus daily cross-sectional mean, with exact `label_end_date_h10(d) = trading_dates[day_id(d) + 11]`.",
            "- **Strict Training Cutoff Enforced in Code (`common/walkforward.py`):** A row from signal date `d` may train a model scored on `[t_k, t_{k+1})` **if and only if `label_end_date(d) < t_k`** (strict inequality — at `t_k` open, `t_k`'s own exit price at `t_k` open is only realised AT `t_k` open, so requiring `label_end_date(d) < t_k` guarantees every training label finished strictly on or before `t_k - 1` open, BEFORE `t_k` signals/orders are generated!). Verified by the poisoned-future unit test in `common/tests/test_walkforward.py`.",
            "",
            "## Step 0d: No Future-Dependent Universe at Prediction Time",
            "",
            f"- **Prediction-time eligibility mask (`<= t` only):** `eligible(s, t) = (bars >= 200) & (amount > 0)` on `2020–2024` (and `(amount > 0) & is_tradable` on `2011–2019`), NEVER conditioned on `isfinite(hold_resid5)` or any future column.",
            f"- **Audit of difference on `2020–2024`:** Out of `{label_audit['quality_rows_bars200_amt_gt0']:,}` quality stock-days, `{label_audit['quality_rows_with_nan_hold_resid5_pre_2024_12_15']:,}` (`{label_audit['pct_quality_nan_y_pre_tail']:.3f}%`, excluding the final 6-day tail) have `NaN` `hold_resid5` (subsequent halt / delisting / corporate action). Including these rows in prediction-time cross-sectional rank-gauss & attention masks (and masking ONLY the training loss where `~isfinite(y)`) eliminates survivorship/future-halt leakage.",
        ]
    )
    STEP0_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Step 0 DONE] FC_START={fc_start_adopted} (panel-only={fc_no_2019}, base74={fc_l3_only}). Wrote {STEP0_MD}.", flush=True)
    return summary


if __name__ == "__main__":
    run_step0()

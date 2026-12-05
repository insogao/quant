"""I014 Descriptive Analysis: Down-Week SW-L1 Industry Relative Strength & Amount-Share Z-Score.

Research question (Step 7 & Ruling 8):
- In weeks where `sg0` falls more than 1 causal sigma (`R_sg0(w) < -1.0 * sigma_causal(w-1)`),
  does trailing 20/60-day SW-L1 industry relative strength or industry amount-share z-score
  predict next-week (`w + 1`) industry relative return?
- Reports cross-sectional Spearman rank IC with Newey-West HAC t-statistic and p-value,
  separately for each Shenwan L1 taxonomy era:
  - Era 1 (`SW2003`): `2011-01-04 .. 2014-02-20` (23 L1 codes)
  - Era 2 (`SW2014`): `2014-02-21 .. 2021-07-29` (28 L1 codes)
  - Era 3 (`SW2021`): `2021-07-30 .. 2024-12-31` (31 L1 codes)
- Also reports:
  1. Beta-controlled check (Opus Finding 14): cross-sectional rank IC after neutralizing each
     predictor against trailing 60-day industry beta to `sg0`, to check whether any signal is
     merely low-beta defensiveness.
  2. SW2021 1-to-1 taxonomy mapping audit (Ruling 8): explicitly flagging which codes carry
     1-to-1 into SW2021 vs retired/split/new codes.
  3. Non-down weeks and all weeks as context comparisons.

Strict causality & taxonomy hygiene:
- Weekly causal `sigma(w-1)` = trailing 52-week std (`min_periods=26`) of `R_sg0` strictly over
  `[w-52 .. w-1]` (never includes week `w` or any future week).
- All 20d/60d rolling industry features are computed STRICTLY WITHIN each taxonomy era (never
  rolling across `2014-02-21` or `2021-07-30`).
- Any week `w` whose `w` and `w + 1` straddle a taxonomy break date is excluded from next-week IC.
"""
from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr
import statsmodels.api as sm

from .sg0_index import MARKET_DAILY_PATH, assert_strict_pre_2025

SW2014_START = dt.date(2014, 2, 21)
SW2021_START = dt.date(2021, 7, 30)

ERA_BOUNDS: tuple[tuple[str, dt.date, dt.date], ...] = (
    ("SW2003", dt.date(2011, 1, 1), dt.date(2014, 2, 20)),
    ("SW2014", dt.date(2014, 2, 21), dt.date(2021, 7, 29)),
    ("SW2021", dt.date(2021, 7, 30), dt.date(2024, 12, 31)),
)

I014_FEATURES: tuple[str, ...] = (
    "rs_20d",
    "rs_60d",
    "amt_share_z_20d",
    "amt_share_z_60d",
)


def classify_era(d: dt.date) -> str:
    if d < SW2014_START:
        return "SW2003"
    if d < SW2021_START:
        return "SW2014"
    return "SW2021"


def audit_sw_taxonomy_mapping(market_daily_df: pl.DataFrame) -> dict[str, Any]:
    """Audit SW-L1 codes per era and document 1-to-1 SW2021 mapping vs flagged non-1-to-1 codes (Ruling 8)."""
    assert_strict_pre_2025(market_daily_df, "sw_audit")
    sw = market_daily_df.filter(pl.col("scope") == "sw_l1")
    era_codes: dict[str, list[str]] = {}
    for era_name, lo, hi in ERA_BOUNDS:
        sub = sw.filter((pl.col("date") >= pl.lit(lo)) & (pl.col("date") <= pl.lit(hi)))
        era_codes[era_name] = sorted(sub["sw_l1"].unique().to_list())

    s03, s14, s21 = set(era_codes["SW2003"]), set(era_codes["SW2014"]), set(era_codes["SW2021"])
    return {
        "era_code_counts": {k: len(v) for k, v in era_codes.items()},
        "era_codes": era_codes,
        "continuous_all_3_eras_1to1": sorted(s03 & s14 & s21),
        "sw2014_to_sw2021_1to1": sorted(s14 & s21),
        "sw2003_retired_not_1to1": sorted(s03 - s21),
        "sw2014_retired_not_1to1": sorted(s14 - s21),
        "sw2021_new_not_1to1": sorted(s21 - s14),
    }


def _hac_mean_test(series: np.ndarray, maxlags: int | None = None) -> dict[str, Any]:
    """Compute mean and Newey-West HAC t-stat / two-sided p-value for a time series of weekly rank ICs."""
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return {
            "n_weeks": int(n),
            "mean_ic": float(np.mean(x)) if n > 0 else np.nan,
            "std_ic": float(np.std(x, ddof=1)) if n > 1 else np.nan,
            "hac_se": np.nan,
            "hac_t": np.nan,
            "hac_p": np.nan,
            "maxlags": 0,
            "hit_rate_pos": float(np.mean(x > 0.0)) if n > 0 else np.nan,
        }
    lags = int(maxlags) if maxlags is not None else max(1, int(np.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0)))))
    lags = min(lags, n - 2)
    ones = np.ones((n, 1), dtype=np.float64)
    ols = sm.OLS(x, ones).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {
        "n_weeks": int(n),
        "mean_ic": float(ols.params[0]),
        "std_ic": float(np.std(x, ddof=1)),
        "hac_se": float(ols.bse[0]),
        "hac_t": float(ols.tvalues[0]),
        "hac_p": float(ols.pvalues[0]),
        "maxlags": int(lags),
        "hit_rate_pos": float(np.mean(x > 0.0)),
    }


def build_i014_weekly_panel(
    sg0_df: pl.DataFrame,
    market_daily_df: pl.DataFrame,
    *,
    vol_lookback_weeks: int = 52,
    vol_min_weeks: int = 26,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly causal weekly sg0 down-week table and within-era SW-L1 feature/target table.

    Returns `(weekly_sg0_df, weekly_sw_df)`.
    """
    assert_strict_pre_2025(sg0_df, "i014_sg0")
    assert_strict_pre_2025(market_daily_df, "i014_market_daily")

    # 1. Build weekly sg0 return & strictly causal trailing volatility sigma(w-1)
    sg0_pd = (
        sg0_df.select("date", "day_id", "sg0_ret")
        .filter(pl.col("sg0_ret").is_not_null() & pl.col("sg0_ret").is_finite())
        .sort("date")
        .to_pandas()
    )
    sg0_pd["date"] = pd.to_datetime(sg0_pd["date"])
    iso = sg0_pd["date"].dt.isocalendar()
    sg0_pd["iso_year"] = iso.year.astype(int)
    sg0_pd["iso_week"] = iso.week.astype(int)
    sg0_pd["era"] = [classify_era(d.date()) for d in sg0_pd["date"]]

    wk_sg0 = (
        sg0_pd.groupby(["iso_year", "iso_week"], sort=True)
        .agg(
            week_start=("date", "min"),
            week_end=("date", "max"),
            n_days=("sg0_ret", "size"),
            sg0_week_ret=("sg0_ret", lambda s: float(np.prod(1.0 + s.to_numpy()) - 1.0)),
            era_start=("era", "first"),
            era_end=("era", "last"),
        )
        .reset_index()
        .sort_values("week_end")
        .reset_index(drop=True)
    )
    wk_sg0["week_idx"] = np.arange(len(wk_sg0), dtype=np.int64)
    # Strictly causal trailing sigma over [w - 52 .. w - 1] (shift(1) before rolling!)
    wk_sg0["sg0_causal_sigma"] = (
        wk_sg0["sg0_week_ret"]
        .shift(1)
        .rolling(vol_lookback_weeks, min_periods=vol_min_weeks)
        .std(ddof=1)
    )
    wk_sg0["is_down_1sigma"] = (
        wk_sg0["sg0_causal_sigma"].notna()
        & (wk_sg0["sg0_causal_sigma"] > 0.0)
        & (wk_sg0["sg0_week_ret"] < -1.0 * wk_sg0["sg0_causal_sigma"])
    )
    wk_sg0["next_week_era_start"] = wk_sg0["era_start"].shift(-1)
    wk_sg0["next_week_era_end"] = wk_sg0["era_end"].shift(-1)
    wk_sg0["same_era_pair"] = (
        (wk_sg0["era_start"] == wk_sg0["era_end"])
        & (wk_sg0["era_end"] == wk_sg0["next_week_era_start"])
        & (wk_sg0["next_week_era_start"] == wk_sg0["next_week_era_end"])
    )

    # 2. Build daily SW-L1 features STRICTLY WITHIN each taxonomy era (zero cross-era rolling!)
    mkt = (
        market_daily_df.filter(pl.col("scope") == "market")
        .select(
            "date",
            pl.col("ew_ret").alias("mkt_ew_ret"),
            pl.col("total_amount").alias("mkt_total_amount"),
        )
        .sort("date")
    )
    sw = (
        market_daily_df.filter(pl.col("scope") == "sw_l1")
        .select("date", "sw_l1", "ew_ret", "total_amount", "n_valid_ret")
        .join(mkt, on="date", how="inner")
        .join(sg0_df.select("date", "sg0_ret"), on="date", how="left")
        .sort(["sw_l1", "date"])
        .to_pandas()
    )
    sw["date"] = pd.to_datetime(sw["date"])
    sw["era"] = [classify_era(d.date()) for d in sw["date"]]
    sw["amt_share"] = np.where(
        sw["mkt_total_amount"] > 0.0,
        sw["total_amount"] / sw["mkt_total_amount"],
        np.nan,
    )

    # Compute rolling 20d/60d RS, amount-share z-score, and 60d beta strictly within (era, sw_l1)
    feat_parts: list[pd.DataFrame] = []
    for (era_name, code), g in sw.groupby(["era", "sw_l1"], sort=False):
        g = g.sort_values("date").copy()
        r_ind = g["ew_ret"].to_numpy(dtype=np.float64)
        r_mkt = g["mkt_ew_ret"].to_numpy(dtype=np.float64)
        r_sg0 = g["sg0_ret"].to_numpy(dtype=np.float64)
        with np.errstate(invalid="ignore"):
            log_ind = np.where(np.isfinite(r_ind) & (r_ind > -1.0), np.log1p(r_ind), np.nan)
            log_mkt = np.where(np.isfinite(r_mkt) & (r_mkt > -1.0), np.log1p(r_mkt), np.nan)
        s_li = pd.Series(log_ind, index=g.index)
        s_lm = pd.Series(log_mkt, index=g.index)

        g["rs_20d"] = np.expm1(s_li.rolling(20, min_periods=20).sum()) - np.expm1(
            s_lm.rolling(20, min_periods=20).sum()
        )
        g["rs_60d"] = np.expm1(s_li.rolling(60, min_periods=60).sum()) - np.expm1(
            s_lm.rolling(60, min_periods=60).sum()
        )

        s_sh = g["amt_share"].astype(float)
        for w in (20, 60):
            mu = s_sh.rolling(w, min_periods=w).mean()
            sd = s_sh.rolling(w, min_periods=w).std(ddof=1)
            g[f"amt_share_z_{w}d"] = (s_sh - mu) / sd.replace(0.0, np.nan)

        # Causal 60-day industry beta to sg0 (for Opus Finding 14 beta-controlled check)
        s_ri = pd.Series(r_ind, index=g.index)
        s_rs = pd.Series(r_sg0, index=g.index)
        cov60 = s_ri.rolling(60, min_periods=40).cov(s_rs)
        var60 = s_rs.rolling(60, min_periods=40).var(ddof=1)
        g["beta_sg0_60d"] = cov60 / var60.replace(0.0, np.nan)
        feat_parts.append(g)

    sw_feat = pd.concat(feat_parts, ignore_index=True)
    iso_sw = sw_feat["date"].dt.isocalendar()
    sw_feat["iso_year"] = iso_sw.year.astype(int)
    sw_feat["iso_week"] = iso_sw.week.astype(int)

    # Aggregate SW-L1 to weekly: end-of-week causal features + weekly compounded return
    wk_sw = (
        sw_feat.sort_values("date")
        .groupby(["iso_year", "iso_week", "era", "sw_l1"], sort=False)
        .agg(
            week_end=("date", "max"),
            ind_week_ret=("ew_ret", lambda s: float(np.prod(1.0 + s.dropna().to_numpy()) - 1.0) if s.notna().all() and len(s) > 0 else np.nan),
            rs_20d=("rs_20d", "last"),
            rs_60d=("rs_60d", "last"),
            amt_share_z_20d=("amt_share_z_20d", "last"),
            amt_share_z_60d=("amt_share_z_60d", "last"),
            beta_sg0_60d=("beta_sg0_60d", "last"),
        )
        .reset_index()
    )

    # Map week_idx and attach next-week (w + 1) industry return strictly within the SAME era & sw_l1!
    wk_key = wk_sg0[["iso_year", "iso_week", "week_idx", "sg0_week_ret", "sg0_causal_sigma", "is_down_1sigma", "same_era_pair"]]
    wk_sw = wk_sw.merge(wk_key, on=["iso_year", "iso_week"], how="inner")

    next_ret = wk_sw[["week_idx", "era", "sw_l1", "ind_week_ret"]].copy()
    next_ret["week_idx"] = next_ret["week_idx"] - 1
    next_ret = next_ret.rename(columns={"ind_week_ret": "next_ind_week_ret"})

    wk_sw = wk_sw.merge(next_ret, on=["week_idx", "era", "sw_l1"], how="left")
    # Cross-sectional relative next-week return = industry next-week return minus equal-weight mean of industries
    wk_sw["next_week_rel_ret"] = wk_sw["next_ind_week_ret"] - wk_sw.groupby(["week_idx", "era"])["next_ind_week_ret"].transform("mean")
    # Enforce same_era_pair (drop transition week pairs)
    wk_sw = wk_sw[wk_sw["same_era_pair"]].copy()

    return wk_sg0, wk_sw


def run_i014_analysis(
    sg0_df: pl.DataFrame,
    market_daily_df: pl.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run full I014 descriptive analysis per taxonomy era (raw rank IC + beta-controlled rank IC)."""
    tax_audit = audit_sw_taxonomy_mapping(market_daily_df)
    wk_sg0, wk_sw = build_i014_weekly_panel(sg0_df, market_daily_df)

    # Compute weekly cross-sectional rank ICs (raw and beta-residualized)
    ic_rows: list[dict[str, Any]] = []
    for (wk_idx, era_name), g in wk_sw.groupby(["week_idx", "era"], sort=True):
        is_dn = bool(g["is_down_1sigma"].iloc[0])
        has_sig = bool(pd.notna(g["sg0_causal_sigma"].iloc[0]))
        wk_end = g["week_end"].iloc[0]
        sg0_r = float(g["sg0_week_ret"].iloc[0])

        for feat in I014_FEATURES:
            sub = g[[feat, "next_week_rel_ret", "beta_sg0_60d"]].dropna()
            if len(sub) < 10:
                continue
            x = sub[feat].to_numpy(dtype=np.float64)
            y = sub["next_week_rel_ret"].to_numpy(dtype=np.float64)
            b = sub["beta_sg0_60d"].to_numpy(dtype=np.float64)

            ic_raw = float(spearmanr(x, y).statistic)

            # Beta-controlled feature residual (OLS of feature on [1, beta_sg0_60d] within week)
            if np.std(b) > 1e-12:
                X_b = np.column_stack([np.ones(len(b)), b])
                coef, _, _, _ = np.linalg.lstsq(X_b, x, rcond=None)
                x_resid = x - X_b @ coef
                ic_beta_ctrl = float(spearmanr(x_resid, y).statistic) if np.std(x_resid) > 1e-12 else np.nan
            else:
                ic_beta_ctrl = np.nan

            ic_rows.append(
                {
                    "week_idx": int(wk_idx),
                    "week_end": wk_end,
                    "era": era_name,
                    "feature": feat,
                    "n_industries": int(len(sub)),
                    "sg0_week_ret": sg0_r,
                    "has_causal_sigma": has_sig,
                    "is_down_1sigma": is_dn,
                    "rank_ic": ic_raw,
                    "rank_ic_beta_ctrl": ic_beta_ctrl,
                }
            )

    ic_df = pd.DataFrame(ic_rows).sort_values(["era", "feature", "week_idx"]).reset_index(drop=True)

    # Summarize per era (and pooled across eras) for down-weeks vs all weeks with causal sigma
    summary_rows: list[dict[str, Any]] = []
    era_list = ["SW2003", "SW2014", "SW2021", "ALL_POOLED"]
    for era_name in era_list:
        sub_era = ic_df if era_name == "ALL_POOLED" else ic_df[ic_df["era"] == era_name]
        for regime_name, reg_df in [
            ("down_gt_1sigma", sub_era[sub_era["is_down_1sigma"]]),
            ("all_with_sigma", sub_era[sub_era["has_causal_sigma"]]),
        ]:
            for feat in I014_FEATURES:
                f_df = reg_df[reg_df["feature"] == feat].sort_values("week_idx")
                raw_stats = _hac_mean_test(f_df["rank_ic"].to_numpy(dtype=np.float64))
                bc_stats = _hac_mean_test(f_df["rank_ic_beta_ctrl"].to_numpy(dtype=np.float64))
                summary_rows.append(
                    {
                        "era": era_name,
                        "regime": regime_name,
                        "feature": feat,
                        "n_weeks": raw_stats["n_weeks"],
                        "mean_ic": raw_stats["mean_ic"],
                        "hac_se": raw_stats["hac_se"],
                        "hac_t": raw_stats["hac_t"],
                        "hac_p": raw_stats["hac_p"],
                        "hit_rate_pos": raw_stats["hit_rate_pos"],
                        "maxlags": raw_stats["maxlags"],
                        "beta_ctrl_mean_ic": bc_stats["mean_ic"],
                        "beta_ctrl_hac_t": bc_stats["hac_t"],
                        "beta_ctrl_hac_p": bc_stats["hac_p"],
                    }
                )

    # Count down-weeks per era cleanly
    down_counts: dict[str, dict[str, int]] = {}
    for era_name in ("SW2003", "SW2014", "SW2021"):
        sub_w = wk_sg0[(wk_sg0["era_end"] == era_name) & wk_sg0["same_era_pair"] & wk_sg0["sg0_causal_sigma"].notna()]
        down_counts[era_name] = {
            "total_valid_weeks": int(len(sub_w)),
            "down_1sigma_weeks": int(sub_w["is_down_1sigma"].sum()),
        }

    out_summary = {
        "taxonomy_audit": tax_audit,
        "down_week_counts_by_era": down_counts,
        "summary_table": summary_rows,
    }
    return out_summary, ic_df

"""Unit & anti-leakage tests for I014 daily parameter surface (`i014_surface.py`)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm
from scipy.stats import spearmanr

from .i014_industry import SW2014_START, SW2021_START
from .i014_surface import (
    ALL_VIEWS,
    D_GRID,
    ERAS,
    K_GRID,
    L_GRID,
    N_GRID,
    PREDICTORS,
    SURFACE_DIR,
    build_daily_ic_and_events,
    decluster_indices,
    evaluate_surface,
    hac_mean_stats_1d,
    load_inputs_strict_pre_2025,
)


def test_decluster_spacing_and_non_overlap() -> None:
    cand = np.array([10, 11, 12, 15, 16, 20, 21, 30], dtype=np.int64)
    for gap in (1, 2, 3, 5, 10, 20):
        kept = decluster_indices(cand, gap)
        if len(kept) > 1:
            assert int(np.min(np.diff(kept))) >= gap
        # Forward windows [t+1..t+gap] must never overlap
        for a, b in zip(kept[:-1], kept[1:]):
            assert a + gap < b + 1


def test_hac_matches_statsmodels_exact() -> None:
    rng = np.random.default_rng(12345)
    for n in (5, 8, 15, 22, 50, 140):
        x = rng.normal(0.01, 0.12, size=n)
        st = hac_mean_stats_1d(x)
        lags = st["maxlags"]
        ols = sm.OLS(x, np.ones((n, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        assert abs(st["mean_ic"] - float(ols.params[0])) < 1e-12
        assert abs(st["hac_se"] - float(ols.bse[0])) < 1e-12
        assert abs(st["hac_t"] - float(ols.tvalues[0])) < 1e-12
        assert abs(st["hac_p"] - float(ols.pvalues[0])) < 1e-12


def test_strict_pre_2025_and_no_cross_era_straddling() -> None:
    sg0_df, mkt_df = load_inputs_strict_pre_2025()
    assert sg0_df["date"].max() <= dt.date(2024, 12, 31)
    assert mkt_df["date"].max() <= dt.date(2024, 12, 31)

    data = build_daily_ic_and_events(sg0_df, mkt_df)
    dates = data["dates"]
    ic = data["ic_tensor"]
    era_slices = data["era_slices"]

    # Check that at every era boundary:
    # 1. For lookback L, the first L-1 days of SW2014 and SW2021 MUST be NaN (never rolling across break)
    # 2. For horizon N, the last N days of EVERY era MUST be NaN (never straddling a break or end of sample)
    for era_name in ERAS:
        s0, s1 = era_slices[era_name]
        for li, L in enumerate(L_GRID):
            for ni, N in enumerate(N_GRID):
                for pi in range(len(PREDICTORS)):
                    # First L-1 days of era must be NaN (for rs, also day 0 of SW2003 has NaN ew_ret so L days)
                    assert np.all(np.isnan(ic[s0 : s0 + L - 1, pi, li, ni])), (
                        f"Cross-era predictor leak in {era_name} p={pi} L={L} N={N}"
                    )
                    # Last N days of era must be NaN
                    assert np.all(np.isnan(ic[s1 - N : s1, pi, li, ni])), (
                        f"Cross-era forward return leak in {era_name} p={pi} L={L} N={N}"
                    )

    # Check boundary dates explicitly
    idx_2014 = int(np.where(dates == SW2014_START)[0][0])
    idx_2021 = int(np.where(dates == SW2021_START)[0][0])
    assert era_slices["SW2003"][1] == idx_2014
    assert era_slices["SW2014"][0] == idx_2014
    assert era_slices["SW2014"][1] == idx_2021
    assert era_slices["SW2021"][0] == idx_2021
    # Day immediately before 2014-02-21 and 2021-07-30 must have NaN for ALL N >= 1
    assert np.all(np.isnan(ic[idx_2014 - 1]))
    assert np.all(np.isnan(ic[idx_2021 - 1]))


def test_spearman_spot_check_against_scipy() -> None:
    sg0_df, mkt_df = load_inputs_strict_pre_2025()
    data = build_daily_ic_and_events(sg0_df, mkt_df)
    dates = data["dates"]
    ic = data["ic_tensor"]

    # Pick a clean mid-SW2021 date and manually compute Spearman IC for amt_share_z (L=20, N=5) and rs (L=60, N=10)
    sw = (
        mkt_df.filter((pl.col("scope") == "sw_l1") & (pl.col("date") >= pl.lit(SW2021_START)))
        .join(
            mkt_df.filter((pl.col("scope") == "market") & (pl.col("date") >= pl.lit(SW2021_START))).select(
                "date",
                pl.col("ew_ret").alias("mkt_ew_ret"),
                pl.col("total_amount").alias("mkt_amt"),
            ),
            on="date",
            how="inner",
        )
        .sort(["sw_l1", "date"])
        .to_pandas()
    )
    sw["date"] = pd.to_datetime(sw["date"]).dt.date
    sw["amt_share"] = sw["total_amount"] / sw["mkt_amt"]

    test_dates = sorted(sw["date"].unique())
    t_loc = 250
    t_date = test_dates[t_loc]
    t_glob = int(np.where(dates == t_date)[0][0])

    # Manual check for (amt_share_z, L=20, N=5)
    xs, ys = [], []
    for code, g in sw.groupby("sw_l1", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        sh_win = g.loc[t_loc - 19 : t_loc, "amt_share"].to_numpy(dtype=float)
        z = (sh_win[-1] - sh_win.mean()) / sh_win.std(ddof=1)
        fwd = np.prod(1.0 + g.loc[t_loc + 1 : t_loc + 5, "ew_ret"].to_numpy(dtype=float)) - 1.0
        xs.append(z)
        ys.append(fwd)
    ys_rel = np.array(ys) - np.mean(ys)
    ref_ic = float(spearmanr(xs, ys_rel).statistic)
    got_ic = float(ic[t_glob, 0, L_GRID.index(20), N_GRID.index(5)])
    assert abs(ref_ic - got_ic) < 1e-12, f"Mismatch amt_share_z: ref={ref_ic}, got={got_ic}"

    # Manual check for (rs, L=60, N=10)
    xs2, ys2 = [], []
    for code, g in sw.groupby("sw_l1", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        r_ind = np.prod(1.0 + g.loc[t_loc - 59 : t_loc, "ew_ret"].to_numpy(dtype=float)) - 1.0
        r_mkt = np.prod(1.0 + g.loc[t_loc - 59 : t_loc, "mkt_ew_ret"].to_numpy(dtype=float)) - 1.0
        fwd = np.prod(1.0 + g.loc[t_loc + 1 : t_loc + 10, "ew_ret"].to_numpy(dtype=float)) - 1.0
        xs2.append(r_ind - r_mkt)
        ys2.append(fwd)
    ys2_rel = np.array(ys2) - np.mean(ys2)
    ref_ic2 = float(spearmanr(xs2, ys2_rel).statistic)
    got_ic2 = float(ic[t_glob, 1, L_GRID.index(60), N_GRID.index(10)])
    assert abs(ref_ic2 - got_ic2) < 1e-12, f"Mismatch rs: ref={ref_ic2}, got={got_ic2}"


def test_surface_output_completeness() -> None:
    down_csv = SURFACE_DIR / "surface_down_events.csv"
    uncond_csv = SURFACE_DIR / "surface_unconditional.csv"
    if down_csv.exists() and uncond_csv.exists():
        d_df = pd.read_csv(down_csv)
        u_df = pd.read_csv(uncond_csv)
        expected_down = len(ALL_VIEWS) * len(PREDICTORS) * len(D_GRID) * len(K_GRID) * len(L_GRID) * len(N_GRID)
        expected_uncond = len(ALL_VIEWS) * len(PREDICTORS) * len(L_GRID) * len(N_GRID)
        assert len(d_df) == expected_down
        assert len(u_df) == expected_uncond
        assert d_df[["era", "predictor", "D", "k", "L", "N"]].drop_duplicates().shape[0] == expected_down
        assert u_df[["era", "predictor", "L", "N"]].drop_duplicates().shape[0] == expected_uncond

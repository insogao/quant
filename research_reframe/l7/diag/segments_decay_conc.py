"""D2 Segments (R6), D3 Decay Surface (R7), D4 Concentration (R8), MDE (R9), and R10 Decision Map."""
from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as scipy_stats

from ...decision import performance
from ...decision_v3 import compute_fees
from .config import (
    BOOT_MEAN_BLOCK,
    BOOT_N_REPS,
    EX_EPISODE_END,
    EX_EPISODE_START,
    MAX_ALLOWED_DATE,
    SEED_BOOTSTRAP,
    SEED_NULL_B,
    assert_max_date_le_2024,
)
from .data_loader import DiagMarketData
from .shapley_nulls import make_null_b_permuted_pred
from .stats import newey_west_mean, stationary_bootstrap_channel_ranking
from .waterfall import (
    build_signals_index,
    classify_buy_block,
    get_lens_masks,
    run_jt_cohort_book,
)


# ---------------------------------------------------------------------------
# D2: Within-Segment IC, Between vs Within Share, Within-Segment Top-N, Marginal Buckets (R6)
# ---------------------------------------------------------------------------

def _stock_modeled_rt_bps(m: DiagMarketData, di: int, si: int, ticket: float = 20_000.0) -> float:
    a = m.prepared[2]
    op = float(a["open"][di, si])
    if not np.isfinite(op) or op <= 0.0:
        op = float(a["close"][di, si])
    if not np.isfinite(op) or op <= 0.0:
        return np.nan
    sig = float(a["vol20"][di, si]) if np.isfinite(a["vol20"][di, si]) else 0.02
    adv = float(a["size_proxy"][di, si]) if np.isfinite(a["size_proxy"][di, si]) else 1e7
    fb = sum(compute_fees(ticket, sig, adv, False, m.dates[di], op, "tick").values())
    fs = sum(compute_fees(ticket, sig, adv, True, m.dates[di], op, "tick").values())
    return float((fb + fs) / ticket * 1e4)


def run_d2_segments(
    panel_full: pl.DataFrame,
    pred: pl.DataFrame,
    m: DiagMarketData,
) -> dict[str, Any]:
    """D2 Segment Diagnostics (R6)."""
    assert_max_date_le_2024(pred, "d2_pred")
    p_cols = [
        "symbol", "date", "close", "open", "size_group", "size_proxy", "vol20",
        "board", "is_bse", "st_proxy", "ipo_age_days", "ipo_pre_2020", "sw_l1",
        "hold_exec5", "hold_resid5", "hold_resid5_exbse",
    ]
    df = pred.select("date", "symbol", "prediction").join(
        panel_full.select(p_cols), on=["symbol", "date"], how="inner"
    )
    assert_max_date_le_2024(df, "d2_joined")

    # Add causal daily 95th percentile price flag & price buckets & IPO age buckets
    df = df.with_columns(
        pl.col("close").quantile(0.95).over("date").alias("_px_p95"),
        pl.col("prediction").rank(descending=True).over("date").alias("rank_desc"),
        pl.col("prediction").rank(descending=False).over("date").alias("rank_asc"),
        pl.len().over("date").alias("n_day"),
    ).with_columns(
        pl.when(pl.col("close") < 3.0).then(pl.lit("<3"))
        .when(pl.col("close") < 5.0).then(pl.lit("3-5"))
        .when(pl.col("close") < 10.0).then(pl.lit("5-10"))
        .when(pl.col("close") < 50.0).then(pl.lit("10-50"))
        .when(pl.col("close") < 100.0).then(pl.lit("50-100"))
        .when(pl.col("close") < 200.0).then(pl.lit("100-200"))
        .otherwise(pl.lit(">200"))
        .alias("price_bucket"),
        pl.when(pl.col("close") < 5.0).then(pl.lit("price<5"))
        .when(pl.col("close") > pl.col("_px_p95")).then(pl.lit("price>p95"))
        .otherwise(pl.lit("price_mid"))
        .alias("price_tail"),
        pl.when(pl.col("st_proxy")).then(pl.lit("ST_proxy")).otherwise(pl.lit("non_ST_proxy")).alias("st_label"),
        pl.when(pl.col("ipo_pre_2020") | (pl.col("ipo_age_days") > 500)).then(pl.lit(">500d_or_pre2020"))
        .when(pl.col("ipo_age_days") >= 250).then(pl.lit("250-500d"))
        .when(pl.col("ipo_age_days") >= 60).then(pl.lit("60-250d"))
        .otherwise(pl.lit("<60d"))
        .alias("ipo_bucket"),
        pl.when(pl.col("size_group") == 0).then(pl.lit("sg0_low"))
        .when(pl.col("size_group") == 1).then(pl.lit("sg1_mid"))
        .when(pl.col("size_group") == 2).then(pl.lit("sg2_high"))
        .otherwise(pl.lit("sg_na"))
        .alias("liq_bucket"),
        pl.when((pl.col("size_group").is_in([1, 2])) & (~pl.col("is_bse")))
        .then(pl.lit("liquid_ex_bse"))
        .otherwise(pl.lit("sg0_or_bse"))
        .alias("liq_exbse_flag"),
        (pl.col("board") + pl.lit("|") + pl.col("size_group").cast(pl.Utf8).fill_null("na")).alias("board_x_liq"),
        (
            pl.col("board")
            + pl.lit("|")
            + pl.col("size_group").cast(pl.Utf8).fill_null("na")
            + pl.lit("|")
            + pl.col("sw_l1").fill_null("na")
        ).alias("board_x_liq_x_sw"),
    )

    # Compute rt_bps_20k, rankings, and aggregations directly in Polars (zero 3M-row Pandas string copies!)
    import gc
    df = df.with_columns(
        pl.when(pl.col("date") >= pl.lit(dt.date(2023, 8, 28))).then(0.0005).otherwise(0.0010).alias("_stamp"),
        pl.max_horizontal(pl.lit(0.0005), 0.005 / pl.max_horizontal(pl.col("close").cast(pl.Float64), pl.lit(0.01))).alias("_tick_hs"),
        pl.min_horizontal(
            pl.lit(0.10),
            pl.max_horizontal(pl.lit(0.0), pl.col("vol20").cast(pl.Float64).fill_null(0.02))
            * (pl.lit(20_000.0) / pl.max_horizontal(pl.col("size_proxy").cast(pl.Float64).fill_null(1e7), pl.lit(1.0))).sqrt(),
        ).alias("_imp"),
        ((pl.col("date") >= pl.lit(EX_EPISODE_START)) & (pl.col("date") <= pl.lit(EX_EPISODE_END))).alias("in_ep"),
    ).with_columns(
        ((2.0 * max(5.0 / 20_000.0, 0.0002) + pl.col("_stamp") + 2.0 * pl.col("_tick_hs") + 2.0 * pl.col("_imp")) * 1e4).alias("rt_bps_20k")
    ).drop(["_stamp", "_tick_hs", "_imp", "_px_p95", "open", "close", "size_proxy", "vol20", "ipo_age_days", "ipo_pre_2020", "st_proxy", "sw_l1", "hold_resid5_exbse"])

    n_total_obs = len(df)
    axes = ["board", "liq_bucket", "price_tail", "price_bucket", "st_label", "ipo_bucket", "liq_exbse_flag"]
    decomp_axes = ["board", "liq_bucket", "price_tail", "st_label", "ipo_bucket", "board_x_liq", "board_x_liq_x_sw"]

    # 1. Within-segment IC computed purely in Polars group_by -> tiny daily series
    within_ic_rows: list[dict[str, Any]] = []
    valid_df = df.filter(pl.col("prediction").is_finite() & pl.col("hold_exec5").is_finite())
    for axis in axes:
        meta_ax = (
            df.group_by(axis)
            .agg(pl.len().alias("cnt"), pl.col("rt_bps_20k").mean().alias("mean_rt"))
            .sort(axis)
        )
        daily_ic = (
            valid_df.group_by([axis, "date"])
            .agg(
                pl.len().alias("n"),
                pl.col("in_ep").first().alias("in_ep"),
                pl.corr(pl.col("prediction").rank(), pl.col("hold_exec5").rank()).alias("ric"),
                pl.corr("prediction", "hold_exec5").alias("pic"),
            )
            .filter(pl.col("n") >= 15)
            .sort([axis, "date"])
        )
        meta_map = {str(r[axis]): (int(r["cnt"]), float(r["mean_rt"])) for r in meta_ax.iter_rows(named=True)}
        for seg_val in sorted(meta_map.keys()):
            sub_d = daily_ic.filter(pl.col(axis) == seg_val)
            ric_arr = sub_d["ric"].to_numpy().astype(np.float64)
            pic_arr = sub_d["pic"].to_numpy().astype(np.float64)
            exep_m = ~sub_d["in_ep"].to_numpy()
            nw_ric = newey_west_mean(ric_arr, lag=6)
            nw_pic = newey_west_mean(pic_arr, lag=6)
            nw_exep = newey_west_mean(ric_arr[exep_m], lag=6)
            cnt_s, rt_s = meta_map[seg_val]
            within_ic_rows.append(
                {
                    "axis": axis,
                    "segment": seg_val,
                    "n_days": int(nw_ric["n"]),
                    "univ_share": float(cnt_s / max(n_total_obs, 1)),
                    "rank_ic": nw_ric["mean"],
                    "rank_ic_se": nw_ric["se"],
                    "rank_ic_t": nw_ric["t"],
                    "rank_ic_exep": nw_exep["mean"],
                    "rank_ic_exep_t": nw_exep["t"],
                    "pearson_ic": nw_pic["mean"],
                    "mean_rt_bps": rt_s,
                }
            )

    # Between- vs Within-segment covariance share of Rank IC (pure Polars, exact law of total covariance!)
    valid_uv = (
        valid_df.with_columns(
            pl.col("prediction").rank().over("date").alias("_ru"),
            pl.col("hold_resid5").rank().over("date").alias("_rv"),
            pl.len().over("date").alias("_nd"),
        )
        .filter(pl.col("_nd") >= 100)
        .with_columns(
            ((pl.col("_ru") - pl.col("_ru").mean().over("date")) / pl.col("_ru").std(ddof=0).over("date")).alias("_u"),
            ((pl.col("_rv") - pl.col("_rv").mean().over("date")) / pl.col("_rv").std(ddof=0).over("date")).alias("_v"),
        )
        .drop(["_ru", "_rv", "_nd"])
    )
    between_within_rows: list[dict[str, Any]] = []
    for axis in decomp_axes:
        d_agg = (
            valid_uv.with_columns(
                pl.col("_u").mean().over(["date", axis]).alias("_ug"),
                pl.col("_v").mean().over(["date", axis]).alias("_vg"),
            )
            .group_by("date")
            .agg(
                (pl.col("_u") * pl.col("_v")).mean().alias("tot"),
                (pl.col("_ug") * pl.col("_vg")).mean().alias("btw"),
                ((pl.col("_u") - pl.col("_ug")) * (pl.col("_v") - pl.col("_vg"))).mean().alias("wth"),
            )
        )
        m_tot = float(d_agg["tot"].mean())
        m_btw = float(d_agg["btw"].mean())
        m_wth = float(d_agg["wth"].mean())
        between_within_rows.append(
            {
                "axis": axis,
                "total_rank_ic": m_tot,
                "between_ic": m_btw,
                "within_ic": m_wth,
                "between_share": float(m_btw / m_tot) if abs(m_tot) > 1e-9 else np.nan,
                "within_share": float(m_wth / m_tot) if abs(m_tot) > 1e-9 else np.nan,
            }
        )
    del valid_uv, valid_df
    gc.collect()

    # 2. Marginal rank buckets per segment (Top-50, 51-200, Bottom-50) in pure Polars
    bucket_rows: list[dict[str, Any]] = []
    for b_name, b_expr in (
        ("Top-50", pl.col("rank_desc") <= 50),
        ("51-200", (pl.col("rank_desc") > 50) & (pl.col("rank_desc") <= 200)),
        ("Bottom-50", pl.col("rank_asc") <= 50),
    ):
        sb = df.filter(b_expr)
        n_sb = max(len(sb), 1)
        for axis in ("board", "liq_bucket", "price_tail", "price_bucket", "st_label", "ipo_bucket"):
            agg_b = (
                sb.group_by(axis)
                .agg(
                    pl.len().alias("n_obs"),
                    (pl.col("hold_resid5").mean() / 5.0 * 1e4).alias("ex_daily_bp"),
                    (pl.when(~pl.col("in_ep")).then(pl.col("hold_resid5")).otherwise(None).mean() / 5.0 * 1e4).alias("ex_exep_daily_bp"),
                    (pl.col("hold_resid5") > 0.0).mean().alias("hit_rate"),
                    pl.col("rt_bps_20k").mean().alias("mean_rt_bps"),
                )
                .sort(axis)
            )
            for r in agg_b.iter_rows(named=True):
                bucket_rows.append(
                    {
                        "bucket": b_name,
                        "axis": axis,
                        "segment": str(r[axis]),
                        "share": float(r["n_obs"] / n_sb),
                        "n_obs": int(r["n_obs"]),
                        "ex_daily_bp": float(r["ex_daily_bp"]) if r["ex_daily_bp"] is not None else np.nan,
                        "ex_exep_daily_bp": float(r["ex_exep_daily_bp"]) if r["ex_exep_daily_bp"] is not None else np.nan,
                        "hit_rate": float(r["hit_rate"]) if r["hit_rate"] is not None else np.nan,
                        "mean_rt_bps": float(r["mean_rt_bps"]) if r["mean_rt_bps"] is not None else np.nan,
                    }
                )

    # 4. Quarterly BSE share in Top-50 (pure Polars)
    bse_q_df = (
        df.filter(pl.col("rank_desc") <= 50)
        .with_columns(
            (pl.col("date").dt.year().cast(pl.Utf8) + pl.lit("Q") + pl.col("date").dt.quarter().cast(pl.Utf8)).alias("quarter")
        )
        .group_by("quarter")
        .agg(pl.len().alias("n_picks"), pl.col("is_bse").mean().alias("bse_share"))
        .sort("quarter")
    )
    bse_q = [
        {"quarter": str(r["quarter"]), "n_picks": int(r["n_picks"]), "bse_share": float(r["bse_share"])}
        for r in bse_q_df.iter_rows(named=True)
    ]
    del df
    gc.collect()

    # 3. Within-segment Top-N (N=20, 50) JT overlapping-cohort books (H=5, excess over segment EW!)
    sig_full = build_signals_index(pred, m, ex_bse=False)
    first_idx = min(sig_full)
    T, S = m.adj_open.shape
    ledger_dates = m.dates[first_idx:T]
    masks = get_lens_masks(ledger_dates)

    # Build segment boolean masks (T, S) strictly causal at signal day t
    a = m.prepared[2]
    px_cl = a["close"]
    px_p95 = np.nanpercentile(px_cl, 95, axis=1, keepdims=True)
    seg_masks_ts: dict[str, np.ndarray] = {
        "board=main": np.broadcast_to((m.board_code == 0)[None, :], (T, S)),
        "board=chinext": np.broadcast_to((m.board_code == 1)[None, :], (T, S)),
        "board=star": np.broadcast_to((m.board_code == 2)[None, :], (T, S)),
        "board=bse": np.broadcast_to((m.board_code == 3)[None, :], (T, S)),
        "liq=sg0_low": m.size_group == 0,
        "liq=sg1_mid": m.size_group == 1,
        "liq=sg2_high": m.size_group == 2,
        "liq=sg1+sg2_exBSE": np.isin(m.size_group, [1, 2]) & (~m.is_bse[None, :]),
        "price<5": np.isfinite(px_cl) & (px_cl < 5.0),
        "price>=5": np.isfinite(px_cl) & (px_cl >= 5.0),
        "price>p95": np.isfinite(px_cl) & (px_cl > px_p95),
        "ST_proxy": m.st_proxy,
        "non_ST_proxy": ~m.st_proxy,
    }
    within_book_rows: list[dict[str, Any]] = []
    within_liq_exbse_series: dict[str, Any] = {}
    for seg_name, smask in seg_masks_ts.items():
        # Segment's own equal-weighted open-to-open benchmark
        seg_r_mat = np.where(smask, m.r_o2o_1d, np.nan)
        with np.errstate(invalid="ignore"):
            seg_ew = np.nanmean(seg_r_mat, axis=1)[first_idx:T]
        for n_val in (20, 50):
            res = run_jt_cohort_book(
                m, sig_full, h=5, rank_slice=(0, n_val), mode="valid_label",
                eligible_mask=smask, first_idx=first_idx,
            )
            r_seg_ex = res["r_raw"] - seg_ew
            nw_full = newey_west_mean(r_seg_ex, lag=6)
            nw_exep = newey_west_mean(r_seg_ex[masks["ex_2024_09_11"]], lag=6)
            nw_raw = newey_west_mean(res["r_raw"], lag=6)
            within_book_rows.append(
                {
                    "segment": seg_name,
                    "n": n_val,
                    "ex_vs_seg_full_bp": nw_full["mean"] * 1e4,
                    "ex_vs_seg_full_se_bp": nw_full["se"] * 1e4,
                    "ex_vs_seg_full_t": nw_full["t"],
                    "ex_vs_seg_exep_bp": nw_exep["mean"] * 1e4,
                    "ex_vs_seg_exep_se_bp": nw_exep["se"] * 1e4,
                    "ex_vs_seg_exep_t": nw_exep["t"],
                    "raw_full_bp": nw_raw["mean"] * 1e4,
                }
            )
            if seg_name == "liq=sg1+sg2_exBSE" and n_val == 50:
                within_liq_exbse_series = {
                    "r_raw": res["r_raw"],
                    "seg_ew": seg_ew,
                    "r_seg_ex": r_seg_ex,
                    "nw_full": nw_full,
                    "nw_exep": nw_exep,
                }

    return {
        "within_ic": within_ic_rows,
        "between_within_ic": between_within_rows,
        "marginal_buckets": bucket_rows,
        "within_segment_books": within_book_rows,
        "within_liq_exbse_top50": within_liq_exbse_series,
        "bse_quarterly_top50": bse_q,
    }


# ---------------------------------------------------------------------------
# D3: Marginal 1-Day Decay Curve alpha_N(k), Hold Grid H, Break-Even, FWER Null B (R7)
# ---------------------------------------------------------------------------

def _precompute_uncond_1d_o2o(m: DiagMarketData) -> np.ndarray:
    """Unconditional 1-day open-to-open return matrix (T, S): halted days carry 0 until resumption gap.

    For day `t` -> `t+1`: if stock traded at `t` (or carried from last mark) and trades at `t+1`,
    return is `adj_open[t+1] / last_open_at_t - 1`. If halted at `t+1`, return is 0.0 (carry, no
    interpolation), and the full gap is realized on the resumption open!
    """
    T, S = m.adj_open.shape
    a = m.prepared[2]
    trad = np.isfinite(m.adj_open) & (m.adj_open > 0.0) & np.isfinite(a["amount"]) & (a["amount"] > 0.0)
    last_px = np.full(S, np.nan, dtype=np.float64)
    r_uncond = np.full((T, S), np.nan, dtype=np.float64)
    for t in range(T - 1):
        # Update mark at open[t]
        tr_t = trad[t]
        last_px[tr_t] = m.adj_open[t, tr_t]
        # Next open[t+1]
        tr_n = trad[t + 1]
        has_prev = np.isfinite(last_px) & (last_px > 0.0)
        # If tradable at t+1: realize adj_open[t+1]/last_px - 1; if halted at t+1 (but was active): 0.0 carry
        r_uncond[t] = np.where(has_prev & tr_n, m.adj_open[t + 1] / last_px - 1.0, np.where(has_prev, 0.0, np.nan))
    return r_uncond


def _compute_d3_curves_for_signals(
    signals: dict[int, np.ndarray],
    r_uncond_1d: np.ndarray,
    r_valid_1d: np.ndarray,
    ew_o2o: np.ndarray,
    m: DiagMarketData,
    *,
    k_max: int = 20,
    n_list: tuple[int, ...] = (20, 50, 100),
    h_list: tuple[int, ...] = (1, 3, 5, 10, 20),
    compute_extra: bool = True,
) -> dict[str, Any]:
    """Compute alpha_N(k) for k=0..k_max, derived H-day grid, IC(k), and overlap(k)."""
    T = len(m.dates)
    sig_days = sorted(signals.keys())
    n_sig = len(sig_days)

    alpha_uncond: dict[int, np.ndarray] = {n: np.full((n_sig, k_max + 1), np.nan, dtype=np.float64) for n in n_list}
    alpha_valid: dict[int, np.ndarray] = {n: np.full((n_sig, k_max + 1), np.nan, dtype=np.float64) for n in n_list}
    ic_k = np.full((n_sig, k_max + 1), np.nan, dtype=np.float64) if compute_extra else None
    overlap_k = {n: np.full((n_sig, k_max + 1), np.nan, dtype=np.float64) for n in n_list} if compute_extra else None
    c_rt_by_n: dict[int, list[float]] = {n: [] for n in n_list}

    sig_day_dates = [m.dates[di].date() for di in sig_days]
    ex_ep_sig = np.array([not (EX_EPISODE_START <= d <= EX_EPISODE_END) for d in sig_day_dates], dtype=bool)
    sig_sets = {n: {di: set(signals[di][:n].tolist()) for di in sig_days} for n in n_list} if compute_extra else {}

    for row_i, di in enumerate(sig_days):
        sids_all = signals[di]
        entry_i = di + 1
        if entry_i >= T - 1:
            continue

        # Segment-accurate c_RT(N) on entry_i using 1M / N ticket
        if compute_extra:
            for n in n_list:
                top_n = sids_all[:n]
                ticket = 1_000_000.0 / n
                rts = [_stock_modeled_rt_bps(m, entry_i, int(s), ticket=ticket) for s in top_n]
                rts_ok = [v for v in rts if np.isfinite(v)]
                if rts_ok:
                    c_rt_by_n[n].append(float(np.mean(rts_ok)))

        for k in range(k_max + 1):
            t_day = entry_i + k  # 1-day return from open[entry_i + k] to open[entry_i + k + 1]
            if t_day >= T - 1:
                break
            ew_t = ew_o2o[t_day]
            if not np.isfinite(ew_t):
                continue
            ru_row = r_uncond_1d[t_day]
            rv_row = r_valid_1d[t_day]

            for n in n_list:
                top_n = sids_all[:n]
                vals_u = ru_row[top_n]
                ok_u = np.isfinite(vals_u)
                if ok_u.any():
                    alpha_uncond[n][row_i, k] = float(np.mean(vals_u[ok_u]) - ew_t)
                vals_v = rv_row[top_n]
                ok_v = np.isfinite(vals_v)
                if ok_v.any():
                    alpha_valid[n][row_i, k] = float(np.mean(vals_v[ok_v]) - ew_t)

            if compute_extra:
                # Marginal daily Rank IC(k)
                vals_all = rv_row[sids_all]
                ok_ic = np.isfinite(vals_all)
                if ok_ic.sum() >= 50:
                    ranks_sc = np.arange(len(sids_all), 0, -1, dtype=np.float64)[ok_ic]
                    ic_k[row_i, k] = float(np.corrcoef(ranks_sc, scipy_stats.rankdata(vals_all[ok_ic]))[0, 1])
                if k >= 1 and (di + k) in signals:
                    for n in n_list:
                        s0 = sig_sets[n][di]
                        sk = sig_sets[n][di + k]
                        overlap_k[n][row_i, k] = float(len(s0 & sk) / max(len(s0), 1))

    # Summarize marginal alpha_N(k) and H-day derived surface
    marginal_rows: list[dict[str, Any]] = []
    h_grid_rows: list[dict[str, Any]] = []
    max_abs_t_k = 0.0
    max_abs_t_h = 0.0
    breakeven_summary: dict[str, Any] = {}

    for n in n_list:
        c_rt_bp = float(np.mean(c_rt_by_n[n])) if (compute_extra and c_rt_by_n[n]) else 43.5
        a_u = alpha_uncond[n]  # (n_sig, k_max+1)
        a_v = alpha_valid[n]

        mean_k_full = np.zeros(k_max + 1, dtype=np.float64)
        mean_k_exep = np.zeros(k_max + 1, dtype=np.float64)

        for k in range(k_max + 1):
            nw_u = newey_west_mean(a_u[:, k], lag=6)
            nw_v = newey_west_mean(a_v[:, k], lag=6)
            nw_exep = newey_west_mean(a_u[ex_ep_sig, k], lag=6)
            mean_k_full[k] = nw_u["mean"] * 1e4
            mean_k_exep[k] = nw_exep["mean"] * 1e4
            if np.isfinite(nw_u["t"]):
                max_abs_t_k = max(max_abs_t_k, abs(nw_u["t"]))
            marginal_rows.append(
                {
                    "n": n,
                    "k": k,
                    "alpha_uncond_bp": nw_u["mean"] * 1e4,
                    "se_bp": nw_u["se"] * 1e4,
                    "t": nw_u["t"],
                    "n_eff": nw_u["n_eff"],
                    "alpha_valid_bp": nw_v["mean"] * 1e4,
                    "alpha_exep_bp": nw_exep["mean"] * 1e4,
                    "alpha_exep_t": nw_exep["t"],
                    "ic_k": float(np.nanmean(ic_k[:, k])) if compute_extra else np.nan,
                    "overlap_k": float(np.nanmean(overlap_k[n][:, k])) if (compute_extra and k >= 1) else (1.0 if k == 0 else np.nan),
                }
            )

        # Solve exact break-even horizon from cumulative sum_{k=0}^{H-1} alpha_N(k) > c_RT(N) (R7!)
        cum_full = np.cumsum(mean_k_full)  # bp
        cum_exep = np.cumsum(mean_k_exep)  # bp
        net_daily_full = (cum_full - c_rt_bp) / np.arange(1, k_max + 2)
        net_daily_exep = (cum_exep - c_rt_bp) / np.arange(1, k_max + 2)

        be_full_idx = np.where(cum_full > c_rt_bp)[0]
        be_exep_idx = np.where(cum_exep > c_rt_bp)[0]
        half_idx = np.where(mean_k_full <= 0.5 * mean_k_full[0])[0] if mean_k_full[0] > 0 else np.array([], dtype=int)

        breakeven_summary[f"N{n}"] = {
            "c_rt_bp": c_rt_bp,
            "alpha_k0_full_bp": float(mean_k_full[0]),
            "half_life_days": int(half_idx[0]) if len(half_idx) else None,
            "max_cum_alpha_full_bp": float(np.max(cum_full)),
            "breakeven_H_full": int(be_full_idx[0] + 1) if len(be_full_idx) else None,
            "opt_H_full": int(np.argmax(net_daily_full) + 1),
            "opt_net_daily_full_bp": float(np.max(net_daily_full)),
            "max_cum_alpha_exep_bp": float(np.max(cum_exep)),
            "breakeven_H_exep": int(be_exep_idx[0] + 1) if len(be_exep_idx) else None,
            "opt_H_exep": int(np.argmax(net_daily_exep) + 1),
            "opt_net_daily_exep_bp": float(np.max(net_daily_exep)),
        }

        for h in h_list:
            # Derived H-day daily-average return per signal date: mean_{k=0..H-1} alpha_N(k)
            # Newey-West lag = max(H, 6) per R7!
            h_series = np.nanmean(a_u[:, :h], axis=1)
            lag_h = max(h, 6)
            nw_h = newey_west_mean(h_series, lag=lag_h)
            nw_h_exep = newey_west_mean(h_series[ex_ep_sig], lag=lag_h)
            if np.isfinite(nw_h["t"]):
                max_abs_t_h = max(max_abs_t_h, abs(nw_h["t"]))
            gross_bp = nw_h["mean"] * 1e4
            net_bp = gross_bp - (c_rt_bp / h)
            gross_exep_bp = nw_h_exep["mean"] * 1e4
            net_exep_bp = gross_exep_bp - (c_rt_bp / h)
            h_grid_rows.append(
                {
                    "n": n,
                    "h": h,
                    "lag": lag_h,
                    "n_eff": nw_h["n_eff"],
                    "gross_daily_bp": gross_bp,
                    "se_bp": nw_h["se"] * 1e4,
                    "gross_t": nw_h["t"],
                    "c_rt_daily_bp": c_rt_bp / h,
                    "net_daily_bp": net_bp,
                    "gross_exep_daily_bp": gross_exep_bp,
                    "gross_exep_t": nw_h_exep["t"],
                    "net_exep_daily_bp": net_exep_bp,
                }
            )

    return {
        "marginal": marginal_rows,
        "h_grid": h_grid_rows,
        "breakeven": breakeven_summary,
        "max_abs_t_k": max_abs_t_k,
        "max_abs_t_h": max_abs_t_h,
    }


def run_d3_decay(
    pred: pl.DataFrame,
    m: DiagMarketData,
    strata_by_yr: dict[int, dict[tuple[str, int, int], list[str]]],
    *,
    n_null_reps: int = 100,
    seed: int = SEED_NULL_B,
) -> dict[str, Any]:
    """Run D3 Decay Surface + Null B family-wise max-statistic (R7)."""
    r_uncond_1d = _precompute_uncond_1d_o2o(m)
    r_valid_1d = m.r_o2o_1d
    ew_o2o = m.ew_univ_o2o_full

    sig_full = build_signals_index(pred, m, ex_bse=False)
    obs = _compute_d3_curves_for_signals(sig_full, r_uncond_1d, r_valid_1d, ew_o2o, m, compute_extra=True)

    # Also compute ex-BSE decay surface
    sig_exbse = build_signals_index(pred, m, ex_bse=True)
    obs_exbse = _compute_d3_curves_for_signals(
        sig_exbse, r_uncond_1d, r_valid_1d, m.ew_univ_o2o_exbse, m, compute_extra=True
    )

    # Null B family-wise max-statistic across cells (R7)
    null_max_t_k = np.empty(n_null_reps, dtype=np.float64)
    null_max_t_h = np.empty(n_null_reps, dtype=np.float64)
    pred_clean = pred.select("date", "symbol", "prediction")
    for r in range(n_null_reps):
        rng = np.random.default_rng(seed + r * 10007)
        p_perm = make_null_b_permuted_pred(pred_clean, strata_by_yr, rng)
        s_perm = build_signals_index(p_perm, m, ex_bse=False)
        res_r = _compute_d3_curves_for_signals(s_perm, r_uncond_1d, r_valid_1d, ew_o2o, m, compute_extra=False)
        null_max_t_k[r] = res_r["max_abs_t_k"]
        null_max_t_h[r] = res_r["max_abs_t_h"]

    # Attach FWER p-values to every observed cell
    for row in obs["marginal"]:
        t_abs = abs(row["t"]) if np.isfinite(row["t"]) else 0.0
        row["p_fwer_nullB"] = float((1 + np.sum(null_max_t_k >= t_abs)) / (n_null_reps + 1))
    for row in obs["h_grid"]:
        t_abs = abs(row["gross_t"]) if np.isfinite(row["gross_t"]) else 0.0
        row["p_fwer_nullB"] = float((1 + np.sum(null_max_t_h >= t_abs)) / (n_null_reps + 1))

    return {
        "full": obs,
        "ex_bse": obs_exbse,
        "null_b_fwer": {
            "n_reps": n_null_reps,
            "max_t_k_obs": obs["max_abs_t_k"],
            "max_t_k_null_p95": float(np.quantile(null_max_t_k, 0.95)),
            "max_t_k_fwer_p": float((1 + np.sum(null_max_t_k >= obs["max_abs_t_k"])) / (n_null_reps + 1)),
            "max_t_h_obs": obs["max_abs_t_h"],
            "max_t_h_null_p95": float(np.quantile(null_max_t_h, 0.95)),
            "max_t_h_fwer_p": float((1 + np.sum(null_max_t_h >= obs["max_abs_t_h"])) / (n_null_reps + 1)),
        },
    }


# ---------------------------------------------------------------------------
# D4: Concentration Metrics (Leave-Top-k-Out & L1-Normalized Shares vs Null B, R8)
# ---------------------------------------------------------------------------

def _day_concentration_stats(r: np.ndarray, dates: pd.DatetimeIndex) -> dict[str, Any]:
    """Sign-safe day/month/episode concentration statistics on a daily return series."""
    arr = np.asarray(r, dtype=np.float64)
    n = len(arr)
    base = performance(arr)

    k1 = max(1, int(round(0.01 * n)))
    k5 = max(1, int(round(0.05 * n)))
    order_desc = np.argsort(arr)[::-1]

    # Leave-top-k%-days-out (replace top-k days with 0.0 / drop them)
    keep_1 = np.ones(n, dtype=bool)
    keep_1[order_desc[:k1]] = False
    keep_5 = np.ones(n, dtype=bool)
    keep_5[order_desc[:k5]] = False

    d_dates = np.array([d.date() for d in dates])
    keep_ep = ~((d_dates >= EX_EPISODE_START) & (d_dates <= EX_EPISODE_END))

    # Top contiguous 20-day episode
    win20 = np.convolve(np.log1p(np.maximum(arr, -0.999999)), np.ones(20), mode="valid")
    best20_start = int(np.argmax(win20))
    keep_20 = np.ones(n, dtype=bool)
    keep_20[best20_start : best20_start + 20] = False

    p_l1 = performance(arr[keep_1])
    p_l5 = performance(arr[keep_5])
    p_ep = performance(arr[keep_ep])
    p_20 = performance(arr[keep_20])

    # Sign-safe L1-normalized shares: sum_{top k} r_i / sum |r_i|
    l1_tot = float(np.sum(np.abs(arr)))
    l1_top1_day = float(np.sum(arr[order_desc[:k1]]) / l1_tot) if l1_tot > 0 else np.nan
    l1_top5_day = float(np.sum(arr[order_desc[:k5]]) / l1_tot) if l1_tot > 0 else np.nan

    # Monthly L1-normalized shares
    df_m = pd.DataFrame({"ym": pd.to_datetime(dates).to_period("M"), "r": arr})
    m_ret = df_m.groupby("ym", sort=True)["r"].apply(lambda s: float(np.prod(1.0 + s.to_numpy()) - 1.0)).to_numpy()
    m_l1 = float(np.sum(np.abs(m_ret)))
    m_ord = np.argsort(m_ret)[::-1]
    l1_top1_mo = float(m_ret[m_ord[0]] / m_l1) if m_l1 > 0 else np.nan
    l1_top3_mo = float(np.sum(m_ret[m_ord[:3]]) / m_l1) if m_l1 > 0 else np.nan

    return {
        "base_cagr": float(base["annual_return"]),
        "base_sharpe": float(base["sharpe"]),
        "leave_top1pct_days_cagr": float(p_l1["annual_return"]),
        "leave_top1pct_days_sharpe": float(p_l1["sharpe"]),
        "leave_top5pct_days_cagr": float(p_l5["annual_return"]),
        "leave_top5pct_days_sharpe": float(p_l5["sharpe"]),
        "leave_ep_cagr": float(p_ep["annual_return"]),
        "leave_ep_sharpe": float(p_ep["sharpe"]),
        "leave_top20d_ep_cagr": float(p_20["annual_return"]),
        "leave_top20d_ep_sharpe": float(p_20["sharpe"]),
        "top20d_start": str(dates[best20_start].date()),
        "top20d_end": str(dates[best20_start + 19].date()),
        "l1_top1pct_days": l1_top1_day,
        "l1_top5pct_days": l1_top5_day,
        "l1_top1_month": l1_top1_mo,
        "l1_top3_months": l1_top3_mo,
    }


def _stock_and_cohort_concentration(trades_df: pd.DataFrame, m: DiagMarketData, n_days: int) -> dict[str, Any]:
    """Stock-level and weekly-cohort-level concentration (L1 shares + leave-top-k%-names-out)."""
    if len(trades_df) == 0:
        return {}
    closed = trades_df[trades_df["event"].isin(["sell", "writeoff", "terminal"])].copy()
    buys = trades_df[trades_df["event"] == "buy"][["trade_id", "fee"]].rename(columns={"fee": "buy_fee"})
    closed = closed.merge(buys, on="trade_id", how="left")
    closed["buy_fee"] = closed["buy_fee"].fillna(0.0)
    closed["net_pnl"] = closed["gross_pnl"] - closed["fee"] - closed["buy_fee"]
    closed["entry_week"] = pd.to_datetime(closed["entry_date"]).dt.to_period("W").astype(str)

    # Stock-level aggregation
    by_sym = closed.groupby("symbol", sort=False)["net_pnl"].sum().sort_values(ascending=False)
    n_syms = len(by_sym)
    k1_s = max(1, int(round(0.01 * n_syms)))
    k5_s = max(1, int(round(0.05 * n_syms)))
    l1_s = float(np.sum(np.abs(by_sym.to_numpy())))
    tot_pnl = float(by_sym.sum())

    # Leave-top-k%-names-out terminal NAV & implied CAGR (starting from 1M RMB)
    def _cagr_after_drop(drop_sum: float) -> float:
        end_nav = max(1.0, 1_000_000.0 + tot_pnl - drop_sum)
        return float((end_nav / 1_000_000.0) ** (252.0 / n_days) - 1.0)

    # Weekly entry cohort L1 share
    by_wk = closed.groupby("entry_week", sort=False)["net_pnl"].sum().sort_values(ascending=False)
    k5_w = max(1, int(round(0.05 * len(by_wk))))
    l1_w = float(np.sum(np.abs(by_wk.to_numpy())))

    # Top-10 stocks table
    sym_to_board = {str(s): ["main", "chinext", "star", "bse"][int(bc)] for s, bc in zip(m.symbols, m.board_code)}
    top10_stocks = [
        {
            "symbol": str(sym),
            "board": sym_to_board.get(str(sym), "unknown"),
            "net_pnl_rmb": float(val),
            "l1_share": float(val / l1_s) if l1_s > 0 else np.nan,
        }
        for sym, val in by_sym.head(10).items()
    ]

    return {
        "n_unique_traded_stocks": int(n_syms),
        "k1_stocks": int(k1_s),
        "k5_stocks": int(k5_s),
        "l1_top1pct_stocks": float(by_sym.iloc[:k1_s].sum() / l1_s) if l1_s > 0 else np.nan,
        "l1_top5pct_stocks": float(by_sym.iloc[:k5_s].sum() / l1_s) if l1_s > 0 else np.nan,
        "leave_top1pct_stocks_cagr": _cagr_after_drop(float(by_sym.iloc[:k1_s].sum())),
        "leave_top5pct_stocks_cagr": _cagr_after_drop(float(by_sym.iloc[:k5_s].sum())),
        "l1_top5pct_entry_weeks": float(by_wk.iloc[:k5_w].sum() / l1_w) if l1_w > 0 else np.nan,
        "top10_stocks": top10_stocks,
    }


def run_d4_concentration(
    waterfall_res: dict[str, Any],
    null_b_res: dict[str, Any],
    sg0L_res: dict[str, Any],
    m: DiagMarketData,
) -> dict[str, Any]:
    """D4 Concentration on raw & excess returns, compared against Null B and sg0L (R8)."""
    first_idx = waterfall_res["first_idx"]
    dates = waterfall_res["ledger_dates"]
    n_days = len(dates)
    ew_c2c = m.ew_univ_c2c_full[first_idx:]
    sg0L_H5 = sg0L_res["series"]["H5_net"][first_idx:]
    sg0L_H10 = sg0L_res["series"]["H10_net"][first_idx:]

    out: dict[str, Any] = {"variants": {}, "comparators": {}}

    for vname, r_sg0L in (("V0", sg0L_H5), ("V3", sg0L_H5), ("V4", sg0L_H10)):
        arrs = waterfall_res["tracks"][vname]["full"]["arrays"]
        r_raw = arrs["r6_c2c"]
        r_ex_ew = r_raw - ew_c2c
        r_ex_sg0L = r_raw - r_sg0L

        # Top-10 days table (raw)
        ord_d = np.argsort(r_raw)[::-1][:10]
        top10_days = [
            {
                "date": str(dates[idx].date()),
                "raw_ret_pct": float(r_raw[idx] * 100.0),
                "ex_ew_pct": float(r_ex_ew[idx] * 100.0),
                "ex_sg0L_pct": float(r_ex_sg0L[idx] * 100.0),
            }
            for idx in ord_d
        ]

        out["variants"][vname] = {
            "raw": _day_concentration_stats(r_raw, dates),
            "excess_ew": _day_concentration_stats(r_ex_ew, dates),
            "excess_sg0L": _day_concentration_stats(r_ex_sg0L, dates),
            "stock_and_cohort": _stock_and_cohort_concentration(arrs["trades_net"], m, n_days),
            "top10_days": top10_days,
        }

    # Also V4_exBSE raw & excess
    arrs_exbse = waterfall_res["tracks"]["V4"]["ex_bse"]["arrays"]
    out["variants"]["V4_exBSE"] = {
        "raw": _day_concentration_stats(arrs_exbse["r6_c2c"], dates),
        "excess_ew": _day_concentration_stats(arrs_exbse["r6_c2c"] - arrs_exbse["ew_c2c"], dates),
        "stock_and_cohort": _stock_and_cohort_concentration(arrs_exbse["trades_net"], m, n_days),
    }

    # Comparators: Null B (B=100) for V0 & V4 (raw & excess) and sg0L
    out["comparators"]["sg0L_H5_raw"] = _day_concentration_stats(sg0L_H5, dates)
    out["comparators"]["sg0L_H10_raw"] = _day_concentration_stats(sg0L_H10, dates)

    for vname in ("V0", "V4"):
        mat_raw = null_b_res["r_net_c2c_matrix"][vname]  # (B, n_days)
        mat_ex = mat_raw - ew_c2c[None, :]
        for tag, mat in (("raw", mat_raw), ("excess_ew", mat_ex)):
            reps = [_day_concentration_stats(mat[b], dates) for b in range(mat.shape[0])]
            df_r = pd.DataFrame(reps)
            comp_stats: dict[str, Any] = {}
            for col in (
                "base_sharpe", "leave_top1pct_days_sharpe", "leave_top5pct_days_sharpe",
                "leave_ep_sharpe", "l1_top1pct_days", "l1_top5pct_days", "l1_top1_month", "l1_top3_months",
            ):
                vals = df_r[col].to_numpy(dtype=np.float64)
                obs_v = out["variants"][vname][tag][col]
                comp_stats[col] = {
                    "null_mean": float(np.nanmean(vals)),
                    "null_p05": float(np.nanquantile(vals, 0.05)),
                    "null_p95": float(np.nanquantile(vals, 0.95)),
                    "obs_pctile": float(np.mean(vals <= obs_v) * 100.0),
                }
            out["comparators"][f"NullB_{vname}_{tag}"] = comp_stats

    return out


# ---------------------------------------------------------------------------
# MDE Table (R9)
# ---------------------------------------------------------------------------

def compute_mde_table(waterfall_res: dict[str, Any]) -> list[dict[str, Any]]:
    """Minimum detectable difference (80% power, alpha=0.05 two-sided) across years & lenses (R9)."""
    rows: list[dict[str, Any]] = []
    dates = waterfall_res["ledger_dates"]
    masks = get_lens_masks(dates)

    for vname, lag in (("V0", 6), ("V4", 10)):
        a_full = waterfall_res["tracks"][vname]["full"]["arrays"]
        a_exbse = waterfall_res["tracks"][vname]["ex_bse"]["arrays"]

        combos = [
            ("full", a_full["r6_o2o"] - a_full["ew_o2o"], a_full["r6_c2c"], masks["full"]),
            ("ex_bse", a_exbse["r6_o2o"] - a_exbse["ew_o2o"], a_exbse["r6_c2c"], masks["full"]),
            ("ex_2024_09_11", a_full["r6_o2o"] - a_full["ew_o2o"], a_full["r6_c2c"], masks["ex_2024_09_11"]),
            ("2022", a_full["r6_o2o"] - a_full["ew_o2o"], a_full["r6_c2c"], masks["2022"]),
            ("2023", a_full["r6_o2o"] - a_full["ew_o2o"], a_full["r6_c2c"], masks["2023"]),
            ("2024", a_full["r6_o2o"] - a_full["ew_o2o"], a_full["r6_c2c"], masks["2024"]),
        ]
        for sp_name, r_ex, r_raw, mk in combos:
            nw_ex = newey_west_mean(r_ex[mk], lag=lag)
            nw_rw = newey_west_mean(r_raw[mk], lag=lag)
            rows.append(
                {
                    "variant": vname,
                    "split": sp_name,
                    "days": int(mk.sum()),
                    "lag": lag,
                    "n_eff_ex": nw_ex["n_eff"],
                    "se_ex_bp": nw_ex["se"] * 1e4,
                    "mde80_ex_bp": nw_ex["mde_80"] * 1e4,
                    "mde80_ex_ann_pp": nw_ex["mde_80"] * 252.0 * 100.0,
                    "se_raw_bp": nw_rw["se"] * 1e4,
                    "mde80_raw_bp": nw_rw["mde_80"] * 1e4,
                    "mde80_raw_ann_pp": nw_rw["mde_80"] * 252.0 * 100.0,
                }
            )
    return rows


# ---------------------------------------------------------------------------
# R10 Frozen Decision-Map Evaluation
# ---------------------------------------------------------------------------

def evaluate_r10_decision_map(
    pred: pl.DataFrame,
    m: DiagMarketData,
    waterfall_res: dict[str, Any],
    shapley_v4_full: dict[str, Any],
    shapley_v0_full: dict[str, Any],
    d2_res: dict[str, Any],
) -> dict[str, Any]:
    """Strictly evaluate the frozen PREREG.md §5 / R10 decision map."""
    first_idx = waterfall_res["first_idx"]
    T, S = m.adj_open.shape
    a = m.prepared[2]
    dates = waterfall_res["ledger_dates"]
    masks = get_lens_masks(dates)
    sig_full = build_signals_index(pred, m, ex_bse=False)

    # ------------------------------------------------------------------
    # Order 0: Gross-Ceiling Gate (within liquid terciles size_group in {1,2}, ex-BSE)
    # ------------------------------------------------------------------
    liq_exbse_mask = np.isin(m.size_group, [1, 2]) & (~m.is_bse[None, :])
    seg_r_mat = np.where(liq_exbse_mask, m.r_o2o_1d, np.nan)
    with np.errstate(invalid="ignore"):
        ew_liq_exbse = np.nanmean(seg_r_mat, axis=1)[first_idx:T]

    gate_results: dict[str, Any] = {}
    for vname, h in (("V4", 10), ("V0", 5)):
        book_u = run_jt_cohort_book(
            m, sig_full, h=h, rank_slice=(0, 50), mode="unconditional_exit",
            eligible_mask=liq_exbse_mask, first_idx=first_idx,
        )
        r_gross_ex = book_u["r_raw"] - ew_liq_exbse

        # Irreducible regulatory + tick half-spread cost (stamp + commission + tick half-spread ONLY,
        # NO market impact, NO 5-RMB min premium, strictly matching R10!) on liquid ex-BSE Top-50 trades
        irred_rt_list: list[float] = []
        irred_rt_exep: list[float] = []
        for prior in sorted(sig_full.keys()):
            entry_i = prior + 1
            if entry_i >= T:
                continue
            cand = sig_full[prior]
            cand_liq = cand[liq_exbse_mask[prior, cand]][:50]
            day_costs = []
            for s in cand_liq:
                blk, _ = classify_buy_block(m, entry_i, int(s))
                if blk:
                    continue
                op = float(a["open"][entry_i, s])
                if not np.isfinite(op) or op <= 0.0:
                    continue
                # Irreducible rate: 2bp comm each way + stamp on sell + tick half-spread each way
                stamp = 0.0005 if m.dates[entry_i].date() >= dt.date(2023, 8, 28) else 0.0010
                tick_hs = max(0.0005, 0.5 * 0.01 / op)
                irred_rt = 2.0 * 0.0002 + stamp + 2.0 * tick_hs
                day_costs.append(irred_rt)
            if day_costs:
                mc = float(np.mean(day_costs))
                irred_rt_list.append(mc)
                if not (EX_EPISODE_START <= m.dates[entry_i].date() <= EX_EPISODE_END):
                    irred_rt_exep.append(mc)

        irred_daily_full = float(np.mean(irred_rt_list) / h)
        irred_daily_exep = float(np.mean(irred_rt_exep) / h)

        ceil_full_arr = r_gross_ex - irred_daily_full
        ceil_exep_arr = r_gross_ex[masks["ex_2024_09_11"]] - irred_daily_exep

        nw_g_full = newey_west_mean(r_gross_ex, lag=max(h, 6))
        nw_g_exep = newey_west_mean(r_gross_ex[masks["ex_2024_09_11"]], lag=max(h, 6))
        nw_c_full = newey_west_mean(ceil_full_arr, lag=max(h, 6))
        nw_c_exep = newey_west_mean(ceil_exep_arr, lag=max(h, 6))

        gate_failed = bool((nw_c_exep["mean"] <= 0.0) or (nw_c_exep["t"] < 1.0))
        gate_results[vname] = {
            "h": h,
            "gross_ex_full_bp": nw_g_full["mean"] * 1e4,
            "gross_ex_full_se_bp": nw_g_full["se"] * 1e4,
            "gross_ex_full_t": nw_g_full["t"],
            "gross_ex_exep_bp": nw_g_exep["mean"] * 1e4,
            "gross_ex_exep_se_bp": nw_g_exep["se"] * 1e4,
            "gross_ex_exep_t": nw_g_exep["t"],
            "irred_rt_full_bp": float(np.mean(irred_rt_list) * 1e4),
            "irred_daily_full_bp": irred_daily_full * 1e4,
            "irred_rt_exep_bp": float(np.mean(irred_rt_exep) * 1e4),
            "irred_daily_exep_bp": irred_daily_exep * 1e4,
            "ceiling_full_bp": nw_c_full["mean"] * 1e4,
            "ceiling_full_se_bp": nw_c_full["se"] * 1e4,
            "ceiling_full_t": nw_c_full["t"],
            "ceiling_exep_bp": nw_c_exep["mean"] * 1e4,
            "ceiling_exep_se_bp": nw_c_exep["se"] * 1e4,
            "ceiling_exep_t": nw_c_exep["t"],
            "gate_failed_route_to_A": gate_failed,
        }

    # ------------------------------------------------------------------
    # Branches A-E Evaluation (Primary: V4 on ex-2024-09..11; plus V4 Full & V0 ex-2024-09..11)
    # ------------------------------------------------------------------
    # Align Step 1 half-spread (D10-D1)/2 to the 720-day calendar for Signal Shape channel (A)
    s01_daily = waterfall_res["step01"]["by_lens"]["full"]["daily_df"].set_index("date")["half_spread"]
    half_spread_720 = np.array(
        [float(s01_daily.get(d.date(), np.nan)) for d in dates], dtype=np.float64
    )

    branch_evals: dict[str, Any] = {}
    for eval_key, vname, shap_res, lens_k, h in (
        ("V4_ex_2024_09_11_PRIMARY", "V4", shapley_v4_full, "ex_2024_09_11", 10),
        ("V4_full", "V4", shapley_v4_full, "full", 10),
        ("V0_ex_2024_09_11", "V0", shapley_v0_full, "ex_2024_09_11", 5),
        ("V0_full", "V0", shapley_v0_full, "full", 5),
    ):
        mk = masks[lens_k]
        arrs = waterfall_res["tracks"][vname]["full"]["arrays"]
        d_sh = shap_res["daily_shapley_bp"]  # (5, 720) in bp/day

        # Channel daily loss series (bp/day, positive = loss):
        # B: Feasibility (T1)
        # C: Ledger sampling & mechanics (T2 + T3 + T4)
        # D: Costs (T5)
        # E: Beta / benchmark drift (-EW_univ_o2o in bp/day)
        # Note: Signal shape (A) = half_spread - Step2_N50_ex (on signal days; 0 on no-signal gap days)
        r2_ex_bp = arrs["r2_ex"] * 1e4
        r7a_net_bp = arrs["r6_c2c"] * 1e4
        ew_drift_loss_bp = -arrs["ew_o2o"] * 1e4
        sig_shape_bp = np.where(np.isfinite(half_spread_720), half_spread_720 * 1e4 - r2_ex_bp, 0.0)

        ch_names = ["A_signal_shape", "B_feasibility", "C_ledger_mechanics", "D_costs", "E_beta_drift"]
        ch_mat = np.vstack([
            sig_shape_bp[mk],
            d_sh[0, mk],
            (d_sh[1, mk] + d_sh[2, mk] + d_sh[3, mk]),
            d_sh[4, mk],
            ew_drift_loss_bp[mk],
        ])

        boot_ch = stationary_bootstrap_channel_ranking(
            ch_mat, ch_names, mean_block=BOOT_MEAN_BLOCK, n_boot=BOOT_N_REPS, seed=SEED_BOOTSTRAP
        )

        # Total loss per R10: Step 2 N=50 gross excess minus Step 7a net (arithmetic bp/day)
        step2_ex_mean = float(np.mean(r2_ex_bp[mk]))
        step7a_net_mean = float(np.mean(r7a_net_bp[mk]))
        total_loss_r10 = step2_ex_mean - step7a_net_mean
        # Also excess-only loss denominator (Step 2 N=50 gross excess - Step 6 net excess)
        total_loss_ex = float(np.mean(r2_ex_bp[mk] - (arrs["r6_o2o"] - arrs["ew_o2o"])[mk] * 1e4))

        # Step 7b net alpha for Branch E check
        s7b_net_sp = waterfall_res["tracks"][vname]["full"]["step7b_factors"]["net"]["splits"][lens_k]
        alpha_net_bp = float(s7b_net_sp["alpha_bp"])
        alpha_net_t = float(s7b_net_sp["alpha_t"])

        ch_rows: list[dict[str, Any]] = []
        for row in boot_ch["channels"]:
            share_r10 = float(row["mean"] / total_loss_r10) if total_loss_r10 > 1e-9 else np.nan
            share_ex = float(row["mean"] / total_loss_ex) if total_loss_ex > 1e-9 else np.nan
            cond_share = bool(np.isfinite(share_r10) and share_r10 >= 0.40)
            cond_plarg = bool(row["p_largest"] >= 0.60)
            cond_holm = bool((row["mean"] > 0.0) and (row["p_holm"] < 0.05))
            fires = cond_share and cond_plarg and cond_holm
            if row["channel"] == "E_beta_drift":
                fires = fires and (alpha_net_bp > 0.0) and (alpha_net_t > 2.0)
            ch_rows.append(
                {
                    **row,
                    "share_of_r10_total_loss": share_r10,
                    "share_of_exec_loss": share_ex,
                    "cond_share_ge_40pct": cond_share,
                    "cond_plargest_ge_060": cond_plarg,
                    "cond_holm_sig": cond_holm,
                    "channel_fires": fires,
                }
            )

        # Ordered resolution
        gate_v = gate_results[vname]
        if gate_v["gate_failed_route_to_A"]:
            fired_branch = "A"
            fired_reason = (
                f"Order-0 Gross-Ceiling Gate FAILED on {vname} ex-2024-09..11: "
                f"recoverable ceiling = {gate_v['ceiling_exep_bp']:+.2f} bp/day (HAC t = {gate_v['ceiling_exep_t']:+.2f} < 1.0)"
            )
        else:
            fired_branch = "none"
            fired_reason = "No channel group met all three conditions (share >= 40%, P(largest) >= 0.60, Holm p < 0.05)."
            letter_map = {
                "A_signal_shape": "A",
                "B_feasibility": "B",
                "C_ledger_mechanics": "C",
                "D_costs": "D",
                "E_beta_drift": "E",
            }
            for row in ch_rows:
                if row["channel_fires"]:
                    fired_branch = letter_map[row["channel"]]
                    fired_reason = (
                        f"{row['channel']} fired: loss={row['mean']:+.2f} bp/day "
                        f"(share={row['share_of_r10_total_loss']:.1%}, P(largest)={row['p_largest']:.3f}, p_Holm={row['p_holm']:.4f})"
                    )
                    break

        branch_evals[eval_key] = {
            "variant": vname,
            "lens": lens_k,
            "step2_N50_gross_ex_bp": step2_ex_mean,
            "step7a_net_arith_bp": step7a_net_mean,
            "total_loss_r10_bp": total_loss_r10,
            "total_loss_exec_bp": total_loss_ex,
            "step7b_alpha_net_bp": alpha_net_bp,
            "step7b_alpha_net_t": alpha_net_t,
            "channels": ch_rows,
            "fired_branch": fired_branch,
            "fired_reason": fired_reason,
        }

    # ------------------------------------------------------------------
    # D2 Flag: Full-universe Top-50 gross excess t > 2 AND within liquid terciles (ex-BSE) t < 1
    # ------------------------------------------------------------------
    s2_full_v0 = waterfall_res["step2_grid"]["full"]["H5"]["N50"]["summary"]
    liq_top50 = d2_res["within_liq_exbse_top50"]
    d2_flag_full = bool((s2_full_v0["full"]["ex_t"] > 2.0) and (liq_top50["nw_full"]["t"] < 1.0))
    d2_flag_exep = bool((s2_full_v0["ex_2024_09_11"]["ex_t"] > 2.0) and (liq_top50["nw_exep"]["t"] < 1.0))

    primary = branch_evals["V4_ex_2024_09_11_PRIMARY"]
    return {
        "order0_gate": gate_results,
        "evaluations": branch_evals,
        "d2_flag": {
            "full_univ_top50_H5_full_t": float(s2_full_v0["full"]["ex_t"]),
            "full_univ_top50_H5_exep_t": float(s2_full_v0["ex_2024_09_11"]["ex_t"]),
            "liquid_exbse_top50_H5_full_t": float(liq_top50["nw_full"]["t"]),
            "liquid_exbse_top50_H5_exep_t": float(liq_top50["nw_exep"]["t"]),
            "flag_fires_full": d2_flag_full,
            "flag_fires_exep": d2_flag_exep,
            "flag_fires_any": bool(d2_flag_full or d2_flag_exep),
        },
        "primary_verdict": {
            "fired_branch": primary["fired_branch"],
            "fired_reason": primary["fired_reason"],
            "d2_flag_full": d2_flag_full,
            "d2_flag_exep": d2_flag_exep,
        },
    }

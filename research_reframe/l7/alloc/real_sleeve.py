"""Descriptive 2022–2024 real-sleeve track (`C1_POS`: V4, V0, V4_exBSE, V0_exBSE).

Explicitly DESCRIPTIVE ONLY (PREREG.md §5 & L7_ALLOC_SYNTHESIS_v0.2.md Ruling 4):
- No confirmatory verdict is drawn from this 3-year track (80%-power MDE = 0.89–1.25 Sharpe;
  97% of V0's 3-year net profit comes from a 38-day BSE episode in Oct–Nov 2024).
- Reuses unmodified `decision_v3.run_ledger` to generate true `V0_exBSE` and `V4_exBSE` ledgers
  (excluding BSE symbols via `is_bse_expr` strictly <= 2024-12-31).
- Reports `C1_POS` correlation, beta, and down-beta to `sg0` (justifying the 10-year proxy in Track 1),
  to all disjoint SW-L1 Top-10 sector baskets, and to post-hoc descriptive `BIG6_BANKS`.
"""
from __future__ import annotations

import datetime as dt
import gc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from ...data.ext_build.cleaning import is_bse_expr
from ...decision_v2 import prepare_market
from ...decision_v3 import PolicyV3, run_ledger
from .backtest import (
    ArmSpec,
    FACTORIAL_ARMS,
    build_cost_lookup,
    compute_metrics,
    run_single_arm_backtest,
    run_static_avg_weight_control,
)
from .config import (
    E_DAILY_PATH,
    EX_EPISODE_END,
    EX_EPISODE_START,
    IMG_PRED_DIR,
    MAX_ALLOWED_DATE,
    PANEL_PATH,
    PRIMARY_FREQ,
    PRIMARY_GAMMA,
    PRIMARY_WINDOW,
    assert_strict_pre_2025,
    check_rss,
)

MARKET_COLS: list[str] = [
    "date",
    "symbol",
    "day_id",
    "open",
    "high",
    "low",
    "close",
    "factor",
    "vol20",
    "size_proxy",
    "amount",
    "prev_close",
    "suspect_action",
]


def _make_c1_policy(variant: str) -> PolicyV3:
    base = dict(
        n=50,
        structure="single",
        buffer=True,
        costfree=False,
        buy_blocks=True,
        sell_blocks=True,
        stale_days=None,
        lots=True,
        capital=1e6,
        adjust_limit_reference=True,
        limit_mode="price_band",
        sort_sell_cashflows=True,
        last_known_cost_fallback=True,
        block_opening_limit=True,
        spread_mode="tick",
        execution_mode="buffer",
        buffer_mult=2.0,
        exposure_band=0.20,
    )
    if variant == "V0":
        return PolicyV3(**base, h=5)
    if variant == "V4":
        return PolicyV3(**base, h=10)
    raise ValueError(f"Unsupported C1_POS variant={variant!r}")


def load_and_build_c1_sleeves(out_dir: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load V0/V4 net ledgers from `e_daily.parquet` and generate true `V0_exBSE` / `V4_exBSE` via `decision_v3`.

    Returns `(sleeves_wide, meta)` where `sleeves_wide` has index `date` and columns
    `['V4', 'V0', 'V4_exBSE', 'V0_exBSE']` containing daily net returns strictly <= 2024-12-31.
    """
    # 1. Load V0 & V4 canonical net ledgers from Module E (strictly <= 2024-12-31)
    ed = (
        pl.scan_parquet(E_DAILY_PATH)
        .filter(
            (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
            & (pl.col("basis") == "net")
            & (pl.col("variant").is_in(["V0", "V4"]))
        )
        .select("date", "variant", "nav", "return_", "turnover_notional", "cost")
        .collect()
    )
    assert_strict_pre_2025(ed, "e_daily_v0_v4")
    ed_pd = ed.to_pandas()
    ed_pd["date"] = pd.to_datetime(ed_pd["date"])

    series_map: dict[str, pd.Series] = {}
    for v in ("V4", "V0"):
        sub = ed_pd[ed_pd["variant"] == v].sort_values("date").set_index("date")
        series_map[v] = sub["return_"].astype(np.float64)

    # 2. Load market panel (2021-11-01 .. 2024-12-31) & frozen C1_POS predictions to run ex-BSE via decision_v3
    mkt = (
        pl.scan_parquet(PANEL_PATH)
        .filter(
            (pl.col("date") >= pl.lit(dt.date(2021, 11, 1)))
            & (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
        )
        .select(MARKET_COLS)
        .collect(engine="streaming")
    )
    assert_strict_pre_2025(mkt, "c1_exbse_market_panel")

    pred_parts: list[pl.DataFrame] = []
    for f in (2023, 2024, 2025):
        df = pl.read_parquet(IMG_PRED_DIR / f"fold{f}_POS.parquet")
        assert_strict_pre_2025(df, f"fold{f}_POS")
        pred_parts.append(df.select("date", "symbol", "prediction"))
    pred_all = pl.concat(pred_parts, how="vertical")
    n_pred_all = len(pred_all)
    pred_ex_bse = pred_all.filter(~is_bse_expr("symbol"))
    n_pred_bse_dropped = n_pred_all - len(pred_ex_bse)

    prepared = prepare_market(mkt)
    del mkt
    gc.collect()
    check_rss("c1_exbse_prepared")

    exbse_stats: dict[str, Any] = {}
    for v in ("V4", "V0"):
        pol = _make_c1_policy(v)
        d_df, _, st = run_ledger(
            None,
            pred_ex_bse,
            pol,
            prepared=prepared,
            record=True,
            exposure=None,
            max_allowed_date=MAX_ALLOWED_DATE,
        )
        assert d_df["date"].max() <= pd.Timestamp(MAX_ALLOWED_DATE)
        assert st["max_cash_identity_error"] < 1e-4
        assert abs(st["final_asset_pnl_identity_error"]) < 1e-4
        s = d_df.sort_values("date").set_index("date")["return_"].astype(np.float64)
        series_map[f"{v}_exBSE"] = s
        exbse_stats[f"{v}_exBSE"] = {
            "terminal_nav": float(st["terminal_nav"]),
            "trades": int(st["trades"]),
            "max_cash_identity_error": float(st["max_cash_identity_error"]),
            "final_asset_pnl_identity_error": float(st["final_asset_pnl_identity_error"]),
        }
        print(
            f"[REAL SLEEVE] {v}_exBSE terminal_nav={st['terminal_nav']:.2f} "
            f"trades={st['trades']} id_err={st['max_cash_identity_error']:.2e}",
            flush=True,
        )

    del prepared, pred_all, pred_ex_bse
    gc.collect()

    sleeves_wide = pd.DataFrame(series_map).sort_index()
    # Drop initialization day 0 (2022-01-12 where return_ == 0.0 before first trade on 2022-01-13)
    sleeves_wide = sleeves_wide.loc[sleeves_wide.index >= pd.Timestamp("2022-01-13")]

    meta = {
        "min_date": str(sleeves_wide.index.min().date()),
        "max_date": str(sleeves_wide.index.max().date()),
        "n_days": int(len(sleeves_wide)),
        "n_pred_bse_rows_dropped": int(n_pred_bse_dropped),
        "exbse_stats": exbse_stats,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        sleeves_wide.reset_index().to_parquet(out_dir / "c1_sleeves_2022_2024.parquet", index=False, compression="zstd")
    return sleeves_wide, meta


def compute_proxy_and_hedge_diagnostics(
    sleeves_wide: pd.DataFrame,
    sg0_ret: pd.Series,
    sector_returns_wide: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute descriptive correlation, beta, and down-beta of C1_POS sleeves to sg0, SW-L1 sectors, and BIG6."""
    # Align on 2022-01-13 .. 2024-12-31
    idx = sleeves_wide.index.intersection(sg0_ret.index).intersection(sector_returns_wide.index)
    slv = sleeves_wide.loc[idx]
    sg0 = sg0_ret.loc[idx]
    sec = sector_returns_wide.loc[idx]

    ex_mask = ~((idx >= pd.Timestamp(EX_EPISODE_START)) & (idx <= pd.Timestamp(EX_EPISODE_END)))

    proxy_rows: list[dict[str, Any]] = []
    for s_name in slv.columns:
        for slice_name, mask in (("ALL_2022_2024", np.ones(len(idx), dtype=bool)), ("EX_2024_09_11", ex_mask)):
            rs = slv[s_name].to_numpy()[mask]
            rg = sg0.to_numpy()[mask]
            corr = float(np.corrcoef(rs, rg)[0, 1])
            beta = float(np.cov(rs, rg, ddof=1)[0, 1] / np.var(rg, ddof=1))
            dn = rg < 0.0
            dn_beta = float(np.cov(rs[dn], rg[dn], ddof=1)[0, 1] / np.var(rg[dn], ddof=1)) if np.sum(dn) > 5 else np.nan
            m_s = compute_metrics(rs)
            proxy_rows.append(
                {
                    "sleeve": s_name,
                    "slice": slice_name,
                    "days": m_s["days"],
                    "net_ann": m_s["net_ann"],
                    "ann_vol": m_s["ann_vol"],
                    "mdd": m_s["mdd"],
                    "sharpe": m_s["sharpe"],
                    "corr_with_sg0": corr,
                    "beta_to_sg0": beta,
                    "down_beta_to_sg0": dn_beta,
                }
            )

    # Sector & BIG6 correlation / down-beta vs V4 and V4_exBSE
    sec_rows: list[dict[str, Any]] = []
    for asset in sec.columns:
        ra_full = sec[asset].to_numpy()
        valid = np.isfinite(ra_full)
        if int(np.sum(valid)) < 100:
            continue
        for s_name in ("V4", "V4_exBSE"):
            rs = slv[s_name].to_numpy()[valid]
            ra = ra_full[valid]
            corr = float(np.corrcoef(rs, ra)[0, 1])
            dn = rs < -0.01
            dn_corr = float(np.corrcoef(rs[dn], ra[dn])[0, 1]) if np.sum(dn) > 10 else np.nan
            dn_mean_a = float(np.mean(ra[dn])) if np.sum(dn) > 0 else np.nan
            m_a = compute_metrics(ra)
            sec_rows.append(
                {
                    "sleeve": s_name,
                    "asset": asset,
                    "is_posthoc_big6": bool(asset == "BIG6_BANKS"),
                    "days": m_a["days"],
                    "asset_net_ann": m_a["net_ann"],
                    "asset_ann_vol": m_a["ann_vol"],
                    "asset_sharpe": m_a["sharpe"],
                    "corr_with_sleeve": corr,
                    "corr_on_sleeve_lt_m1pct": dn_corr,
                    "mean_asset_ret_on_sleeve_lt_m1pct": dn_mean_a,
                }
            )

    return pd.DataFrame(proxy_rows), pd.DataFrame(sec_rows)


def run_descriptive_real_sleeve_track(
    sleeves_wide: pd.DataFrame,
    sector_returns_wide: pd.DataFrame,
    alloc_costs_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the frozen primary allocator (W=120, monthly, gamma=5) to C1_POS sleeves (descriptive only).

    Also runs a labeled post-hoc `BIG6_BANKS` sensitivity to show the hindsight distortion.
    """
    cost_map, active_map = build_cost_lookup(alloc_costs_df)
    sw_cols = sorted(c for c in sector_returns_wide.columns if c != "BIG6_BANKS")

    headline_arms = [a for a in FACTORIAL_ARMS if a.arm_id in ("1_N", "INV_VOL", "MINVAR_LW", "MOM_MV", "REV_MV")]

    rows: list[dict[str, Any]] = []
    big6_rows: list[dict[str, Any]] = []

    # C1_POS starts 2022-01-13 -> reaches W=120 trading days around 2022-07-15 -> first monthly rebalance 2022-07-29
    # -> evaluation window starts 2022-08-01! (Zero fabrication of pre-2022 C1_POS returns!)
    eval_start_w120 = dt.date(2022, 8, 1)

    for include_big6 in (False, True):
        sec_list = sw_cols + (["BIG6_BANKS"] if include_big6 else [])
        for s_name in ("V4", "V0", "V4_exBSE", "V0_exBSE"):
            # Build combined return panel starting 2021-01-01 (so sectors have full 252d history for momentum,
            # while C1_POS has NaN before 2022-01-13 and enters cleanly once it reaches >= W=120 days!)
            sub_sec = sector_returns_wide.loc[sector_returns_wide.index >= pd.Timestamp("2021-01-01"), sec_list].copy()
            sub_sec.insert(0, s_name, sleeves_wide[s_name].reindex(sub_sec.index))
            dates = sub_sec.index
            assets = list(sub_sec.columns)
            ret_mat = sub_sec.to_numpy(dtype=np.float64)

            eval_mask_full = dates >= pd.Timestamp(eval_start_w120)
            eval_dates = dates[eval_mask_full]
            ex_mask = ~((eval_dates >= pd.Timestamp(EX_EPISODE_START)) & (eval_dates <= pd.Timestamp(EX_EPISODE_END)))
            book_r = sub_sec.loc[eval_dates, s_name].to_numpy(dtype=np.float64)

            # First run MinVar-LW to obtain vol-matched scalar e*
            arm_res_map: dict[str, dict[str, Any]] = {}
            for arm in headline_arms:
                arm_res_map[arm.arm_id] = run_single_arm_backtest(
                    dates,
                    assets,
                    ret_mat,
                    book_name=s_name,
                    arm=arm,
                    window=PRIMARY_WINDOW,
                    freq=PRIMARY_FREQ,
                    eval_start=eval_start_w120,
                    cost_map=cost_map,
                    active_map=active_map,
                    gamma=PRIMARY_GAMMA,
                )

            mv_res = arm_res_map["MINVAR_LW"]
            static_mv = run_static_avg_weight_control(
                dates,
                assets,
                ret_mat,
                mv_res,
                book_name=s_name,
                window=PRIMARY_WINDOW,
                freq=PRIMARY_FREQ,
                eval_start=eval_start_w120,
                cost_map=cost_map,
                active_map=active_map,
            )

            vol_book = float(np.std(book_r, ddof=1) * np.sqrt(252.0))
            vol_mv = float(np.std(mv_res["net_ret"], ddof=1) * np.sqrt(252.0))
            e_star = min(1.0, vol_mv / vol_book) if vol_book > 0 else 1.0
            vm_r = e_star * book_r

            series_list = [
                ("BOOK_ALONE", "Book alone", book_r, np.zeros_like(book_r), np.zeros_like(book_r), 1.0, 0.0),
                ("1_N", "1/N", arm_res_map["1_N"]["net_ret"], arm_res_map["1_N"]["turnover"], arm_res_map["1_N"]["cost"], float(np.mean(arm_res_map["1_N"]["weights"][:, 0])), float(np.mean(arm_res_map["1_N"]["weights"][:, -1])) if include_big6 else 0.0),
                ("INV_VOL", "Inverse-vol", arm_res_map["INV_VOL"]["net_ret"], arm_res_map["INV_VOL"]["turnover"], arm_res_map["INV_VOL"]["cost"], float(np.mean(arm_res_map["INV_VOL"]["weights"][:, 0])), float(np.mean(arm_res_map["INV_VOL"]["weights"][:, -1])) if include_big6 else 0.0),
                ("MINVAR_LW", "Min-variance LW", mv_res["net_ret"], mv_res["turnover"], mv_res["cost"], float(np.mean(mv_res["weights"][:, 0])), float(np.mean(mv_res["weights"][:, -1])) if include_big6 else 0.0),
                ("MOM_MV", "Momentum-MV", arm_res_map["MOM_MV"]["net_ret"], arm_res_map["MOM_MV"]["turnover"], arm_res_map["MOM_MV"]["cost"], float(np.mean(arm_res_map["MOM_MV"]["weights"][:, 0])), float(np.mean(arm_res_map["MOM_MV"]["weights"][:, -1])) if include_big6 else 0.0),
                ("REV_MV", "Reversal-MV", arm_res_map["REV_MV"]["net_ret"], arm_res_map["REV_MV"]["turnover"], arm_res_map["REV_MV"]["cost"], float(np.mean(arm_res_map["REV_MV"]["weights"][:, 0])), float(np.mean(arm_res_map["REV_MV"]["weights"][:, -1])) if include_big6 else 0.0),
                ("VOL_MATCHED", "Vol-matched book+cash", vm_r, np.zeros_like(vm_r), np.zeros_like(vm_r), e_star, 0.0),
                ("STATIC_MINVAR", "Static(w_bar MinVar)", static_mv["net_ret"], static_mv["turnover"], static_mv["cost"], float(np.mean(mv_res["weights"][:, 0])), float(np.mean(mv_res["weights"][:, -1])) if include_big6 else 0.0),
            ]

            target_list = big6_rows if include_big6 else rows
            for aid, lbl, r_arr, to_arr, c_arr, mean_w_book, mean_w_big6 in series_list:
                for sl_name, msk in (("ALL_2208_2412", np.ones(len(eval_dates), dtype=bool)), ("EX_2024_09_11", ex_mask)):
                    m = compute_metrics(r_arr[msk], to_arr[msk], c_arr[msk])
                    target_list.append(
                        {
                            "sleeve": s_name,
                            "universe": "SW_L1_PLUS_POSTHOC_BIG6" if include_big6 else "SW_L1_DISJOINT",
                            "slice": sl_name,
                            "arm_id": aid,
                            "label": lbl,
                            **m,
                            "mean_book_weight": mean_w_book,
                            "mean_big6_weight": mean_w_big6,
                            "vol_match_e": e_star,
                        }
                    )

    return pd.DataFrame(rows), pd.DataFrame(big6_rows)

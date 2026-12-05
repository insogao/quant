"""Descriptive 2022-2024 C1_POS portfolio evaluation using verified `decision_v3.run_ledger()`.

Runs the exact exposure series (`B0`, `Learned-T`, `B1`, `B2`, `B3`, plus discrete quarter-nearest
and analytical `Const(e_bar)`) on the frozen C1_POS predictions (`fold{2023,2024,2025}_POS.parquet`)
inside `decision_v3.py` (V0 canonical R0 ledger: N=50, H=5, 2N buffer, tick costs, 100/200 lots,
opening-limit buy blocks, one-price lower-limit sell retries, cash-withholding exposure reduction,
0.20 forced-trim band).

Reports full 2022-2024, per-year (2022, 2023, 2024), WITHOUT 2024-09..2024-11,
2022-01..2024-08, and 2024-09..2024-11 standalone.
"""
from __future__ import annotations

import datetime as dt
import gc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from ...decision_v2 import prepare_market
from ...decision_v3 import PolicyV3, run_ledger
from .features_and_models import round_to_quarter
from .sg0_index import MAX_ALLOWED_DATE, PANEL_PATH, ROOT, assert_strict_pre_2025
from .stats_eval import compute_performance_metrics

IMG_PRED_DIR = ROOT / "research_reframe" / "l5" / "img" / "results" / "predictions"
FOLDS = (2023, 2024, 2025)
MARKET_COLS = [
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


def _load_c1_pos_predictions() -> pl.DataFrame:
    parts: list[pl.DataFrame] = []
    for f in FOLDS:
        path = IMG_PRED_DIR / f"fold{f}_POS.parquet"
        df = pl.read_parquet(path)
        assert_strict_pre_2025(df, f"c1_pos_fold{f}")
        parts.append(df.select("date", "symbol", "prediction"))
    out = pl.concat(parts, how="vertical")
    assert_strict_pre_2025(out, "c1_pos_pooled")
    return out


def _load_2022_2024_panel() -> pl.DataFrame:
    """Load strictly 2021-12-01..2024-12-31 market columns from panel.parquet (small RSS!)."""
    q = (
        pl.scan_parquet(PANEL_PATH)
        .filter(
            (pl.col("date") >= pl.lit(dt.date(2021, 12, 1)))
            & (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE))
        )
        .select(MARKET_COLS)
    )
    mkt = q.collect(engine="streaming")
    assert_strict_pre_2025(mkt, "c1_pos_market_panel")
    return mkt


def _segment_metrics(
    daily: pd.DataFrame,
    ret_col: str = "return_",
    exp_col: str = "actual_exposure",
    target_exp_col: str = "target_exposure",
) -> dict[str, dict[str, Any]]:
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"])
    if "turnover" not in d.columns and "turnover_notional" in d.columns:
        prev_nav = d["nav"].shift(1).fillna(1e6).replace(0.0, np.nan)
        d["turnover"] = 0.5 * d["turnover_notional"] / prev_nav
    if "cost_bps" not in d.columns and "cost" in d.columns:
        prev_nav = d["nav"].shift(1).fillna(1e6).replace(0.0, np.nan)
        d["cost_bps"] = d["cost"] / prev_nav * 10_000.0
    sep_nov_mask = (d["date"] >= pd.Timestamp("2024-09-01")) & (d["date"] <= pd.Timestamp("2024-11-30"))
    segments = {
        "ALL_2022_2024": d,
        "EX_2024_09_11": d[~sep_nov_mask],
        "ONLY_2024_09_11": d[sep_nov_mask],
        "2022": d[d["date"].dt.year == 2022],
        "2023": d[d["date"].dt.year == 2023],
        "2024": d[d["date"].dt.year == 2024],
    }
    res: dict[str, dict[str, Any]] = {}
    for seg_name, sub in segments.items():
        if len(sub) == 0:
            continue
        m = compute_performance_metrics(
            sub[ret_col].to_numpy(dtype=np.float64),
            exposure=sub[exp_col].to_numpy(dtype=np.float64) if exp_col in sub.columns else None,
        )
        if target_exp_col in sub.columns:
            m["avg_target_exposure"] = float(sub[target_exp_col].mean())
        if "turnover" in sub.columns:
            m["ann_turnover"] = float(sub["turnover"].mean() * 252.0)
        if "cost_bps" in sub.columns:
            m["ann_cost_bps"] = float(sub["cost_bps"].mean() * 252.0)
        res[seg_name] = m
    return res


def run_c1_pos_descriptive_v3(
    exposure_df: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run decision_v3.run_ledger on 2022-2024 C1_POS for B0, Learned-T, B1, B2, B3, and Const."""
    pred = _load_c1_pos_predictions()
    mkt = _load_2022_2024_panel()
    prepared = prepare_market(mkt)
    del mkt
    gc.collect()

    policy = PolicyV3(
        n=50,
        h=5,
        structure="single",
        buffer=True,
        buffer_mult=2.0,
        execution_mode="buffer",
        spread_mode="tick",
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
        exposure_band=0.20,
    )

    sub_exp = exposure_df[exposure_df["year"] >= 2022].copy()
    sub_exp["date"] = pd.to_datetime(sub_exp["date"]).dt.normalize()

    discrete_arms: list[tuple[str, str]] = [
        ("B0", "e_b0"),
        ("Learned-T", "e_learned"),
        ("B1_VolMgd", "e_b1"),
        ("B2_MA200", "e_b2"),
        ("B3_TSMOM12_1", "e_b3"),
    ]

    results: dict[str, Any] = {
        "engine": "decision_v3.run_ledger (V0 canonical R0 tick-cost ledger, tests passed)",
        "arms": {},
    }
    daily_frames: list[pd.DataFrame] = []

    b0_daily: pd.DataFrame | None = None
    learned_mean_exp_2224: float = float(sub_exp["e_learned"].mean())
    learned_mean_exp_1624: float = float(exposure_df["e_learned"].mean())

    for arm_name, col in discrete_arms:
        exp_map = dict(zip(sub_exp["date"], sub_exp[col].astype(float)))
        daily, _, stats = run_ledger(
            panel=None,
            pred=pred,
            policy=policy,
            prepared=prepared,
            record=False,
            exposure=exp_map,
            max_allowed_date=MAX_ALLOWED_DATE,
        )
        assert stats["max_cash_identity_error"] < 1e-5, f"Cash identity error in {arm_name}"
        prev_nav = daily["nav"].shift(1).fillna(policy.capital).replace(0.0, np.nan)
        daily["turnover"] = 0.5 * daily["turnover_notional"] / prev_nav
        daily["cost_bps"] = daily["cost"] / prev_nav * 10_000.0
        if arm_name == "B0":
            b0_daily = daily.copy()
        segs = _segment_metrics(daily, ret_col="return_")
        results["arms"][arm_name] = {
            "mode": "decision_v3_exact",
            "segments": segs,
            "ledger_stats": {
                "trades": int(stats["trades"]),
                "forced_trims": int(stats["forced_trims"]),
                "forced_trim_days": int(stats["forced_trim_days"]),
                "cash_withheld_days": int(stats["cash_withheld_days"]),
                "blocked_buy": int(stats["blocked_buy"]),
                "blocked_sell": int(stats["blocked_sell"]),
                "buffer_retentions": int(stats["buffer_retentions"]),
                "max_cash_identity_error": float(stats["max_cash_identity_error"]),
            },
        }
        d_save = daily[["date", "return_", "nav", "actual_exposure", "target_exposure", "turnover", "cost_bps", "forced_trims"]].rename(columns={"return_": "net_return"}).copy()
        d_save["arm"] = arm_name
        daily_frames.append(d_save)

    # Constant-exposure control on C1_POS:
    # (a) Analytical exact constant exposure e_bar_1624 * r_B0 (0 extra trading cost; cash earns 0%)
    # (b) Quarter-rounded constant exposure in decision_v3 (nearest quarter to e_bar_2224)
    assert b0_daily is not None
    const_e_1624 = learned_mean_exp_1624
    const_daily = b0_daily[["date", "return_", "turnover", "cost_bps"]].copy()
    const_daily["return_"] = const_e_1624 * b0_daily["return_"].to_numpy(dtype=np.float64)
    const_daily["nav"] = 1e6 * np.cumprod(1.0 + const_daily["return_"].to_numpy(dtype=np.float64))
    const_daily["actual_exposure"] = const_e_1624 * b0_daily["actual_exposure"].to_numpy(dtype=np.float64)
    const_daily["target_exposure"] = const_e_1624
    const_daily["turnover"] = const_e_1624 * b0_daily["turnover"].to_numpy(dtype=np.float64)
    const_daily["cost_bps"] = const_e_1624 * b0_daily["cost_bps"].to_numpy(dtype=np.float64)
    const_daily["forced_trims"] = 0
    results["arms"]["Const_e_bar"] = {
        "mode": f"exact_scaled_B0 (constant e={const_e_1624:.4f}, 2016-2024 Learned-T mean)",
        "segments": _segment_metrics(const_daily, ret_col="return_"),
        "ledger_stats": {"note": "Constant scalar blend of B0 ledger returns and cash (0 extra rebalance cost)"},
    }
    const_save = const_daily[["date", "return_", "nav", "actual_exposure", "target_exposure", "turnover", "cost_bps", "forced_trims"]].rename(columns={"return_": "net_return"}).copy()
    const_save["arm"] = "Const_e_bar"
    daily_frames.append(const_save)

    # Also run nearest-quarter constant exposure directly through decision_v3
    q_const = round_to_quarter(learned_mean_exp_2224)
    q_map = {d: q_const for d in sub_exp["date"]}
    q_daily, _, q_stats = run_ledger(
        panel=None,
        pred=pred,
        policy=policy,
        prepared=prepared,
        record=False,
        exposure=q_map,
        max_allowed_date=MAX_ALLOWED_DATE,
    )
    q_prev_nav = q_daily["nav"].shift(1).fillna(policy.capital).replace(0.0, np.nan)
    q_daily["turnover"] = 0.5 * q_daily["turnover_notional"] / q_prev_nav
    q_daily["cost_bps"] = q_daily["cost"] / q_prev_nav * 10_000.0
    results["arms"][f"Const_Q({q_const:.2f})"] = {
        "mode": f"decision_v3_exact (constant quarter e={q_const:.2f})",
        "segments": _segment_metrics(q_daily, ret_col="return_"),
        "ledger_stats": {
            "trades": int(q_stats["trades"]),
            "forced_trims": int(q_stats["forced_trims"]),
            "cash_withheld_days": int(q_stats["cash_withheld_days"]),
        },
    }
    results["learned_mean_exp_2016_2024"] = learned_mean_exp_1624
    results["learned_mean_exp_2022_2024"] = learned_mean_exp_2224

    del prepared, pred
    gc.collect()
    return results, pd.concat(daily_frames, ignore_index=True)

"""L6 Descriptive Study: Long/Short Decomposition & Causal Regime-Conditional IC.

Descriptive study (fits=0, no new model fitting, no hypothesis-test families)
using existing pooled 2022-2024 validation predictions of C1_POS and C0.

Reuses the project's existing backtest & cost model verbatim:
    - Base ledger & execution rules: `research_reframe/decision_v2.py`
    - Canonical P0-1 tick-spread cost update: `research_reframe/p0/p0_1_tick_cost.py`
    - Performance metrics: `research_reframe/decision.py` (`performance`)
    - Newey-West HAC t-stat: `research_reframe/benchmark.py` (`hac`)
    - Daily Spearman RankIC: `research_reframe/ranking_v2.py` (`daily_ic`)

Hard constraints enforced:
    - NEVER reads >= 2025-01-01 or sealed >= 2026-10-01.
    - All regime classifications are strictly causal (data <= t only) with
      tercile thresholds fixed strictly on training years (<= 2021-12-31).
    - Process RSS <= 5.0 GiB (monitored and asserted).
    - Existing files are never modified (only appends descriptive run logs to
      `research_reframe/research_log/attempts.jsonl`).
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr

from ...benchmark import hac
from ...dataset import OUT, disk_check
from ...decision import performance
from ...decision_v2 import (
    COMPONENTS,
    Policy,
    at_limit,
    prepare_market,
    run_ledger as run_ledger_flat,
)
from ...l5.probe.data import tree_rss_gib
from ...ranking_v2 import daily_ic

# Strict data boundaries
FOLDS: tuple[int, ...] = (2023, 2024, 2025)
VAL_YEARS: tuple[int, ...] = (2022, 2023, 2024)
PANEL_START_DATE: dt.date = dt.date(2020, 1, 2)
TRAIN_END_DATE: dt.date = dt.date(2021, 12, 31)
MAX_ALLOWED_DATE: dt.date = dt.date(2024, 12, 31)
MAX_RSS_GIB: float = 5.0

# Short leg assumptions (from specification)
SHORT_BORROW_RATE_ANNUAL: float = 0.08  # 8%/yr 融券借券成本 (actual/365 calendar days)
SHORT_EXTRA_SIDE_BPS: float = 0.0010    # 10bp extra per side (20bp roundtrip)

PANEL_PATH: Path = OUT / "data" / "panel.parquet"
E0_PRED_DIR: Path = OUT / "l5" / "e0" / "results" / "predictions"
IMG_PRED_DIR: Path = OUT / "l5" / "img" / "results" / "predictions"
R0_RESULTS_DIR: Path = OUT / "l6" / "r0" / "results"
ATTEMPTS_PATH: Path = OUT / "research_log" / "attempts.jsonl"

STUDY_DIR: Path = OUT / "l6" / "ls_regime"
RESULTS_DIR: Path = STUDY_DIR / "results"
REPORT_PATH: Path = STUDY_DIR / "REPORT.md"

PANEL_COLS: list[str] = [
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
    "ret1",
    "market_ret",
    "size_group",
]


def load_tick_engine():
    """Import canonical P0-1 tick-spread engine (`half_spread = max(5bp, 0.5*0.01/open)`)."""
    p0_dir = str(OUT / "p0")
    if p0_dir not in sys.path:
        sys.path.insert(0, p0_dir)
    from p0_1_tick_cost import tick_engine  # type: ignore[import-not-found]

    return tick_engine()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_rss(tag: str) -> float:
    rss = tree_rss_gib()
    assert rss <= MAX_RSS_GIB, f"[{tag}] RSS {rss:.3f} GiB exceeded {MAX_RSS_GIB} GiB"
    return rss


def log_attempt(row: dict[str, Any]) -> None:
    record = {
        "trial_family": "l6_ls_regime_descriptive",
        "scope": "l6_ls_regime",
        "experiment": "L6-LS-Regime",
        "descriptive": True,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "max_date_read": MAX_ALLOWED_DATE.isoformat(),
        "fits": 0,
        "rss_gib": round(tree_rss_gib(), 3),
        **row,
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")


def load_panel_strict() -> pl.DataFrame:
    """Load strictly <= 2024-12-31 rows from panel.parquet with predicate pushdown."""
    q = (
        pl.scan_parquet(PANEL_PATH)
        .filter((pl.col("date") >= pl.lit(PANEL_START_DATE)) & (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE)))
        .select(PANEL_COLS)
    )
    df = q.collect(engine="streaming")
    max_d = df["date"].max()
    assert max_d is not None and max_d <= MAX_ALLOWED_DATE, f"Forbidden date read: {max_d}"
    return df


def load_validation_predictions() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Load frozen validation predictions for C0, C1_POS, and valid_ref across folds 2023/2024/2025."""
    c0_parts: list[pl.DataFrame] = []
    c1_parts: list[pl.DataFrame] = []
    ref_parts: list[pl.DataFrame] = []

    for f in FOLDS:
        c0 = pl.read_parquet(E0_PRED_DIR / f"fold{f}_C0.parquet")
        c1 = pl.read_parquet(IMG_PRED_DIR / f"fold{f}_POS.parquet")
        ref = pl.read_parquet(E0_PRED_DIR / f"fold{f}_valid_ref.parquet")

        assert c0["symbol"].equals(c1["symbol"]) and c0["date"].equals(c1["date"]), f"Key mismatch fold {f}"
        assert c0["symbol"].equals(ref["symbol"]) and c0["date"].equals(ref["date"]), f"Ref mismatch fold {f}"
        assert c0["date"].max() <= MAX_ALLOWED_DATE
        assert c1["date"].max() <= MAX_ALLOWED_DATE
        assert ref["date"].max() <= MAX_ALLOWED_DATE
        assert c0["date"].dt.year().unique().to_list() == [f - 1]

        c0_parts.append(c0.with_columns(pl.lit(f).alias("fold")))
        c1_parts.append(c1.with_columns(pl.lit(f).alias("fold")))
        ref_parts.append(ref.with_columns(pl.lit(f).alias("fold")))

    return (
        pl.concat(c0_parts, how="vertical"),
        pl.concat(c1_parts, how="vertical"),
        pl.concat(ref_parts, how="vertical"),
    )


# =============================================================================
# Part 1A: Signal-Day 5-Day Forward Executable Return Decomposition
# =============================================================================


def build_signal_forward_table(
    panel: pl.DataFrame,
    c0_pred: pl.DataFrame,
    c1_pred: pl.DataFrame,
    ref_df: pl.DataFrame,
) -> pl.DataFrame:
    """Attach exact 5-day forward executable return (hold_exec5) and t+1 tradability flags to valid_ref."""
    p = panel.sort(["symbol", "date"]).with_columns(
        (pl.col("open").cast(pl.Float64) * pl.col("factor").cast(pl.Float64)).alias("adj_open"),
        (
            pl.col("prev_close").cast(pl.Float64)
            * pl.col("factor").shift(1).over("symbol").cast(pl.Float64)
            / pl.col("factor").cast(pl.Float64)
        ).alias("ref_close"),
    )
    valid = (pl.col("day_id").shift(-6).over("symbol") - pl.col("day_id") == 6) & ~pl.any_horizontal(
        [pl.col("suspect_action").shift(-k).over("symbol").fill_null(True) for k in range(1, 7)]
    )
    p = p.with_columns(
        pl.when(valid)
        .then(pl.col("adj_open").shift(-6).over("symbol") / pl.col("adj_open").shift(-1).over("symbol") - 1.0)
        .alias("hold_exec5"),
        pl.col("date").shift(-1).over("symbol").alias("next_date"),
        pl.col("open").shift(-1).over("symbol").cast(pl.Float64).alias("next_open"),
        pl.col("ref_close").shift(-1).over("symbol").cast(pl.Float64).alias("next_ref_close"),
        pl.col("amount").shift(-1).over("symbol").cast(pl.Float64).alias("next_amount"),
        pl.col("suspect_action").shift(-1).over("symbol").alias("next_suspect_action"),
        pl.col("open").shift(-6).over("symbol").cast(pl.Float64).alias("exit_open"),
        pl.col("vol20").shift(-5).over("symbol").cast(pl.Float64).alias("exit_vol20"),
        pl.col("size_proxy").shift(-5).over("symbol").cast(pl.Float64).alias("exit_size_proxy"),
        pl.col("date").shift(-6).over("symbol").alias("exit_date"),
    ).with_columns(
        (pl.col("hold_exec5") - pl.col("hold_exec5").mean().over("date")).alias("panel_resid5")
    )

    base = ref_df.select("symbol", "date", "day_id", "truth", "ex_open_limit", "fold").with_columns(
        c0_pred["prediction"].cast(pl.Float64).alias("pred_C0"),
        c1_pred["prediction"].cast(pl.Float64).alias("pred_C1_POS"),
    )
    joined = base.join(
        p.select(
            "symbol",
            "date",
            "hold_exec5",
            "panel_resid5",
            "next_date",
            "next_open",
            "next_ref_close",
            "next_amount",
            "next_suspect_action",
            "exit_open",
            "exit_vol20",
            "exit_size_proxy",
            "exit_date",
            "vol20",
            "size_proxy",
            "amount",
            "size_group",
            "close",
        ),
        on=["symbol", "date"],
        how="left",
    )

    # Exact verification against valid_ref.truth (= panel-level hold_resid5)
    assert joined["hold_exec5"].null_count() == 0, "Unexpected null hold_exec5 in valid_ref"
    max_diff = float((joined["truth"].cast(pl.Float64) - joined["panel_resid5"]).abs().max())
    assert max_diff < 1e-5, f"hold_resid5 reconstruction mismatch: {max_diff}"

    # Compute exact opening limit-up and limit-down on t+1 via decision_v2.at_limit
    syms = joined["symbol"].to_list()
    ndates = joined["next_date"].to_list()
    nopens = joined["next_open"].to_numpy()
    nrefs = joined["next_ref_close"].to_numpy()
    namts = joined["next_amount"].to_numpy()
    nsusp = joined["next_suspect_action"].fill_null(True).to_numpy()

    lim_up = np.zeros(len(syms), dtype=bool)
    lim_dn = np.zeros(len(syms), dtype=bool)
    for idx in range(len(syms)):
        op = nopens[idx]
        rf = nrefs[idx]
        if np.isfinite(op) and np.isfinite(rf) and rf > 0:
            s = syms[idx]
            d = ndates[idx]
            lim_up[idx] = at_limit(s, d, float(op), float(rf), up=True, mode="price_band")
            lim_dn[idx] = at_limit(s, d, float(op), float(rf), up=False, mode="price_band")

    tradable_base = np.isfinite(nopens) & (namts > 0) & (~nsusp)
    long_tradable = tradable_base & (~lim_up)
    short_tradable = tradable_base & (~lim_dn)

    # Precompute approximate per-trade P0-1 tick-cost roundtrip rate for 20k RMB ticket (1e6 / 50)
    # Used ONLY for signal-day 5-day net spread decomposition; full portfolio net uses daily ledger.
    ticket = 20_000.0
    e_vol = np.where(np.isfinite(joined["vol20"].to_numpy()), joined["vol20"].to_numpy(), 0.02)
    e_adv = np.maximum(np.where(np.isfinite(joined["size_proxy"].to_numpy()), joined["size_proxy"].to_numpy(), 1e7), 1.0)
    x_vol = np.where(np.isfinite(joined["exit_vol20"].to_numpy()), joined["exit_vol20"].to_numpy(), e_vol)
    x_adv = np.maximum(np.where(np.isfinite(joined["exit_size_proxy"].to_numpy()), joined["exit_size_proxy"].to_numpy(), e_adv), 1.0)
    e_op = np.maximum(np.where(np.isfinite(nopens), nopens, 10.0), 0.01)
    x_op = np.maximum(np.where(np.isfinite(joined["exit_open"].to_numpy()), joined["exit_open"].to_numpy(), e_op), 0.01)

    stamp_cut = dt.date(2023, 8, 28)
    e_stamp = np.array([0.0005 if (d is not None and d >= stamp_cut) else 0.0010 for d in ndates], dtype=np.float64)
    xdates = joined["exit_date"].to_list()
    x_stamp = np.array([0.0005 if (d is not None and d >= stamp_cut) else 0.0010 for d in xdates], dtype=np.float64)

    comm_rate = max(5.0 / ticket, 0.0002)  # 5 RMB min on 20k = 2.5bp
    e_spread = np.maximum(0.0005, 0.5 * 0.01 / e_op)
    x_spread = np.maximum(0.0005, 0.5 * 0.01 / x_op)
    e_imp = np.minimum(0.10, np.maximum(0.0, e_vol) * np.sqrt(ticket / e_adv))
    x_imp = np.minimum(0.10, np.maximum(0.0, x_vol) * np.sqrt(ticket / x_adv))

    # Long roundtrip cost: buy at t+1 (no stamp), sell at t+6 (stamp)
    long_rt_cost = (comm_rate + e_spread + e_imp) + (comm_rate + x_stamp + x_spread + x_imp)
    # Short roundtrip cost: short-sell at t+1 (stamp + 10bp), cover at t+6 (10bp) + 5d borrow (7 cal days / 365 * 8%)
    cal_days_5 = np.array(
        [(xd - nd).days if (xd is not None and nd is not None) else 7 for nd, xd in zip(ndates, xdates)],
        dtype=np.float64,
    )
    short_borrow_5d = SHORT_BORROW_RATE_ANNUAL * (cal_days_5 / 365.0)
    short_rt_cost = (
        (comm_rate + e_stamp + e_spread + e_imp + SHORT_EXTRA_SIDE_BPS)
        + (comm_rate + x_spread + x_imp + SHORT_EXTRA_SIDE_BPS)
        + short_borrow_5d
    )

    return joined.with_columns(
        pl.Series("open_limit_up", lim_up),
        pl.Series("open_limit_down", lim_dn),
        pl.Series("long_tradable", long_tradable),
        pl.Series("short_tradable", short_tradable),
        pl.Series("long_rt_cost_5d", long_rt_cost),
        pl.Series("short_rt_cost_5d", short_rt_cost),
        pl.Series("short_borrow_5d", short_borrow_5d),
    )


def compute_signal_day_decomposition(sig: pl.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute per-day decile returns (D1..D10) and Top-50 / Bottom-50 decomposition for C1_POS and C0."""
    daily_rows: list[dict[str, Any]] = []
    diag_records: list[dict[str, Any]] = []

    pdf = sig.select(
        "date",
        "symbol",
        "hold_exec5",
        "pred_C1_POS",
        "pred_C0",
        "long_tradable",
        "short_tradable",
        "open_limit_up",
        "open_limit_down",
        "long_rt_cost_5d",
        "short_rt_cost_5d",
        "size_group",
        "amount",
        "next_open",
    ).to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])
    pdf["year"] = pdf["date"].dt.year

    for model, col in (("C1_POS", "pred_C1_POS"), ("C0", "pred_C0")):
        for d, g in pdf.groupby("date", sort=True):
            # All-valid market equal-weight 5-day executable return
            mkt_ret = float(g["hold_exec5"].mean())
            n_all = len(g)

            # Sort ascending by score (D1 = lowest score / short side, D10 = highest score / long side)
            g_asc = g.sort_values([col, "symbol"], ascending=[True, True], kind="mergesort")
            n_g = len(g_asc)
            dec_idx = np.floor(np.arange(n_g) * 10.0 / n_g).astype(int) + 1  # 1..10
            ret_arr = g_asc["hold_exec5"].to_numpy()
            lt_arr = g_asc["long_tradable"].to_numpy()
            st_arr = g_asc["short_tradable"].to_numpy()
            both_t = lt_arr & st_arr

            row: dict[str, Any] = {
                "model": model,
                "date": d,
                "year": int(d.year),
                "n_universe": n_all,
                "mkt_ret5": mkt_ret,
                "mkt_ret5_tradable": float(ret_arr[both_t].mean()),
            }
            for k in range(1, 11):
                m_all = dec_idx == k
                m_tr = m_all & both_t
                row[f"D{k}_raw"] = float(ret_arr[m_all].mean())
                row[f"D{k}_trad"] = float(ret_arr[m_tr].mean()) if m_tr.any() else np.nan

            # Top-50 (long-tradable, exact R0 selection: highest score descending, skipping opening limit-up)
            g_desc = g.sort_values([col, "symbol"], ascending=[False, True], kind="mergesort")
            top50_all = g_desc.iloc[:50]
            top50_tr = g_desc[g_desc["long_tradable"]].iloc[:50]
            top50_skipped = int((~g_desc.iloc[:50]["long_tradable"]).sum())

            # Bottom-50 (short-tradable, exact mirror: lowest score ascending, skipping opening limit-down)
            bot50_all = g_asc.iloc[:50]
            bot50_tr = g_asc[g_asc["short_tradable"]].iloc[:50]
            bot50_skipped = int((~g_asc.iloc[:50]["short_tradable"]).sum())

            top50_gross = float(top50_tr["hold_exec5"].mean())
            bot50_gross = float(bot50_tr["hold_exec5"].mean())
            top50_net = float((top50_tr["hold_exec5"] - top50_tr["long_rt_cost_5d"]).mean())
            # Short leg net return on 5d cohort = -bot50_gross - short_rt_cost_5d
            short50_net = float((-bot50_tr["hold_exec5"] - bot50_tr["short_rt_cost_5d"]).mean())

            row.update(
                top50_gross=top50_gross,
                bot50_gross=bot50_gross,
                top50_gross_unfiltered=float(top50_all["hold_exec5"].mean()),
                bot50_gross_unfiltered=float(bot50_all["hold_exec5"].mean()),
                top50_minus_mkt=top50_gross - mkt_ret,
                mkt_minus_bot50=mkt_ret - bot50_gross,
                ls50_gross=top50_gross - bot50_gross,
                top50_net5d=top50_net,
                short50_net5d=short50_net,
                ls50_net5d=top50_net + short50_net,
                top50_cost5d=float(top50_tr["long_rt_cost_5d"].mean()),
                short50_cost5d=float(bot50_tr["short_rt_cost_5d"].mean()),
                d10_minus_mkt=row["D10_trad"] - row["mkt_ret5_tradable"],
                mkt_minus_d1=row["mkt_ret5_tradable"] - row["D1_trad"],
                d10_minus_d1=row["D10_trad"] - row["D1_trad"],
                top50_skipped_open_limit=top50_skipped,
                bot50_skipped_open_limit=bot50_skipped,
            )
            daily_rows.append(row)

            if model == "C1_POS":
                for bucket_name, sub in (("Top50", top50_tr), ("Bottom50", bot50_tr), ("Market", g)):
                    syms_s = sub["symbol"]
                    diag_records.append(
                        dict(
                            date=d,
                            year=int(d.year),
                            bucket=bucket_name,
                            sg0_share=float((sub["size_group"] == 0).mean()),
                            sg1_share=float((sub["size_group"] == 1).mean()),
                            sg2_share=float((sub["size_group"] == 2).mean()),
                            median_amount=float(sub["amount"].median()),
                            mean_amount=float(sub["amount"].mean()),
                            low_price_lt5_share=float((sub["next_open"] < 5.0).mean()),
                            low_price_lt3_share=float((sub["next_open"] < 3.0).mean()),
                            star_share=float(syms_s.str.startswith(("688", "689")).mean()),
                            chinext_share=float(syms_s.str.startswith(("300", "301")).mean()),
                            bse_share=float(syms_s.str.contains("XBSE").mean()),
                            open_lim_up_rate=float(sub["open_limit_up"].mean()),
                            open_lim_dn_rate=float(sub["open_limit_down"].mean()),
                        )
                    )

    daily_dec = pd.DataFrame(daily_rows)
    diag_df = pd.DataFrame(diag_records)

    # Aggregate decile summary (ALL & per year, for C1_POS and C0)
    dec_summary_rows: list[dict[str, Any]] = []
    ls_decomp_rows: list[dict[str, Any]] = []

    for model in ("C1_POS", "C0"):
        dm = daily_dec[daily_dec["model"] == model]
        slices = [("ALL", dm)] + [(str(y), dm[dm["year"] == y]) for y in VAL_YEARS]
        for period, z in slices:
            d_means_trad = [float(z[f"D{k}_trad"].mean()) for k in range(1, 11)]
            d_means_raw = [float(z[f"D{k}_raw"].mean()) for k in range(1, 11)]
            mono_rho_trad = float(spearmanr(np.arange(1, 11), d_means_trad).statistic)
            mono_rho_raw = float(spearmanr(np.arange(1, 11), d_means_raw).statistic)
            mono_steps_trad = int(sum(d_means_trad[i + 1] > d_means_trad[i] for i in range(9)))

            for k in range(1, 11):
                dec_summary_rows.append(
                    dict(
                        model=model,
                        period=period,
                        days=int(len(z)),
                        decile=k,
                        mean_ret5_trad=d_means_trad[k - 1],
                        mean_ret5_raw=d_means_raw[k - 1],
                        excess_vs_mkt_trad=d_means_trad[k - 1] - float(z["mkt_ret5_tradable"].mean()),
                        ann_approx_trad=d_means_trad[k - 1] * (252.0 / 5.0),
                    )
                )

            top_mkt = float(z["top50_minus_mkt"].mean())
            mkt_bot = float(z["mkt_minus_bot50"].mean())
            ls_gross = float(z["ls50_gross"].mean())
            d10_mkt = float(z["d10_minus_mkt"].mean())
            mkt_d1 = float(z["mkt_minus_d1"].mean())
            d10_d1 = float(z["d10_minus_d1"].mean())

            ls_decomp_rows.append(
                dict(
                    model=model,
                    period=period,
                    days=int(len(z)),
                    mkt_ret5=float(z["mkt_ret5"].mean()),
                    top50_gross=float(z["top50_gross"].mean()),
                    bot50_gross=float(z["bot50_gross"].mean()),
                    top50_minus_mkt=top_mkt,
                    top50_minus_mkt_hac_t=hac(z["top50_minus_mkt"], lags=6),
                    mkt_minus_bot50=mkt_bot,
                    mkt_minus_bot50_hac_t=hac(z["mkt_minus_bot50"], lags=6),
                    ls50_gross=ls_gross,
                    ls50_gross_hac_t=hac(z["ls50_gross"], lags=6),
                    long_share_50=top_mkt / ls_gross if abs(ls_gross) > 1e-12 else np.nan,
                    short_share_50=mkt_bot / ls_gross if abs(ls_gross) > 1e-12 else np.nan,
                    top50_net5d=float(z["top50_net5d"].mean()),
                    short50_net5d=float(z["short50_net5d"].mean()),
                    ls50_net5d=float(z["ls50_net5d"].mean()),
                    ls50_net5d_hac_t=hac(z["ls50_net5d"], lags=6),
                    top50_cost5d=float(z["top50_cost5d"].mean()),
                    short50_cost5d=float(z["short50_cost5d"].mean()),
                    d10_minus_mkt=d10_mkt,
                    mkt_minus_d1=mkt_d1,
                    d10_minus_d1=d10_d1,
                    long_share_dec=d10_mkt / d10_d1 if abs(d10_d1) > 1e-12 else np.nan,
                    short_share_dec=mkt_d1 / d10_d1 if abs(d10_d1) > 1e-12 else np.nan,
                    decile_mono_spearman_trad=mono_rho_trad,
                    decile_mono_spearman_raw=mono_rho_raw,
                    decile_mono_steps=mono_steps_trad,
                    mean_top50_skipped=float(z["top50_skipped_open_limit"].mean()),
                    mean_bot50_skipped=float(z["bot50_skipped_open_limit"].mean()),
                )
            )

    # Bottom-50 shortability summary (C1_POS)
    short_diag_summary: dict[str, Any] = {
        "margin_short_list_available_locally": False,
        "margin_short_list_status": "UNKNOWN (本地无A股融资融券标的名单及历史券源库存数据)",
        "buckets": {},
    }
    for bname, zb in diag_df.groupby("bucket"):
        short_diag_summary["buckets"][bname] = {
            "sg0_small_liq_share": float(zb["sg0_share"].mean()),
            "sg1_mid_liq_share": float(zb["sg1_share"].mean()),
            "sg2_large_liq_share": float(zb["sg2_share"].mean()),
            "median_daily_amount_rmb": float(zb["median_amount"].median()),
            "mean_daily_amount_rmb": float(zb["mean_amount"].mean()),
            "price_lt5_share": float(zb["low_price_lt5_share"].mean()),
            "price_lt3_share": float(zb["low_price_lt3_share"].mean()),
            "star_share": float(zb["star_share"].mean()),
            "chinext_share": float(zb["chinext_share"].mean()),
            "bse_share": float(zb["bse_share"].mean()),
        }

    return daily_dec, pd.DataFrame(dec_summary_rows), pd.DataFrame(ls_decomp_rows), short_diag_summary


# =============================================================================
# Part 1B: Daily Marked-to-Market Short Ledger & Portfolio Combinations
# =============================================================================


def run_short_ledger(
    panel: pl.DataFrame,
    pred: pl.DataFrame,
    tick_mod: Any,
    policy: Policy,
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]],
    borrow_rate_annual: float = SHORT_BORROW_RATE_ANNUAL,
    extra_side_bps: float = SHORT_EXTRA_SIDE_BPS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Mirror of decision_v2 / p0_1_tick_cost `run_ledger` for a 100% Short Bottom-N book.

    Accounting:
        - Initial equity cash = policy.capital (1,000,000 RMB), initial short_liability = 0.
        - NAV = cash - short_liability.
        - Short entry (sell short at open):
            cash += value - fee_open; short_liability += value (qty = value / (op * factor)).
            Blocked if not tradable, suspect_action == 1, or opening LOWER limit.
            Fee = tick_mod.fees(..., sell=True, price=op) + extra_side_bps * value.
        - Short exit (buy to cover at open):
            cash -= value + fee_close; short_liability -= value.
            Blocked if not tradable, suspect_action == 1, or one-price UPPER limit (retried daily).
            Fee = tick_mod.fees(..., sell=False, price=op) + extra_side_bps * value.
        - Daily borrow cost:
            Accrued on overnight short market value (at prev close) over calendar days / 365 * borrow_rate_annual.
        - Target short notional on review day = max(0, open_nav) (1.0x short exposure).
    """
    dates, sid, a = prepared
    symbols = np.array(list(sid))

    # Build ASCENDING rankings (rank 1 = lowest prediction score = top short candidate)
    signals: dict[pd.Timestamp, list[int]] = {}
    for z in pred.filter(pl.col("prediction").is_finite()).partition_by("date"):
        order = z.sort(["prediction", "symbol"], descending=[False, False])["symbol"].to_list()
        signals[pd.Timestamp(z["date"][0])] = [sid[s] for s in order]
    if not signals:
        return pd.DataFrame(), {}

    first = int(dates.get_indexer([min(signals)])[0])
    assert policy.structure == "single", "Short ledger supports single-portfolio structure matching R0"

    cash: float = float(policy.capital)
    pos: dict[int, dict[str, Any]] = {}
    last = np.zeros(len(sid), dtype=np.float64)
    last_sigma = np.full(len(sid), 0.02, dtype=np.float64)
    last_amount = np.full(len(sid), 1e7, dtype=np.float64)
    seen = np.full(len(sid), -100000, dtype=int)

    rows: list[dict[str, Any]] = []
    prev_nav: float = float(policy.capital)
    prev_short_mv: float = 0.0
    max_identity: float = 0.0
    total_gross_pnl_closed: float = 0.0
    total_trading_fee: float = 0.0
    total_extra_short_fee: float = 0.0
    total_borrow_cost: float = 0.0

    stats: dict[str, Any] = dict(
        blocked_short_open=0,
        blocked_short_cover=0,
        small_lot_short_orders=0,
        buffer_retentions=0,
        trades=0,
        closed_trades=0,
        short_opens=0,
        short_covers=0,
    )

    def _short_fees(value: float, sigma: float, amount: float, is_open_short: bool, date: pd.Timestamp, op: float) -> tuple[dict[str, float], float]:
        if policy.costfree or value <= 0:
            return dict.fromkeys(COMPONENTS, 0.0), 0.0
        base = tick_mod.fees(value, sigma, amount, is_open_short, date, op)
        extra = float(abs(value)) * float(extra_side_bps)
        return base, extra

    for i in range(first, len(dates)):
        date = dates[i]
        prior = dates[i - 1] if i > first else None
        ranking = signals.get(prior, [])
        ranks = {s: j + 1 for j, s in enumerate(ranking)}

        daycost = dict.fromkeys(COMPONENTS, 0.0)
        day_extra_fee = 0.0
        day_borrow = 0.0
        turnover = 0.0
        opens = 0
        covers = 0

        def px(sym: int, col: str) -> float:
            raw = float(a[col][i, sym])
            fac = float(a["factor"][i, sym])
            return raw * fac if np.isfinite(raw) and np.isfinite(fac) else float(last[sym])

        # Accrue daily borrow cost on overnight short positions (actual calendar days / 365)
        if i > first and prev_short_mv > 0.0 and not policy.costfree and borrow_rate_annual > 0.0:
            cal_days = max(1, int((dates[i] - dates[i - 1]).days))
            day_borrow = prev_short_mv * float(borrow_rate_annual) * (cal_days / 365.0)
            cash -= day_borrow
            total_borrow_cost += day_borrow

        # Open NAV before open-session trades (after overnight move & borrow accrual)
        open_short_mv_before = sum(p["qty"] * px(k, "open") for k, p in pos.items())
        open_before = cash - open_short_mv_before

        review = i > first and (i - first - 1) % policy.h == 0 and bool(ranking)

        # 1. Cover due short positions (with 2N buffer retention on review days)
        inventory = [item for item in list(pos.items()) if review or item[1].get("pending_exit", False)]
        for sym, p in inventory:
            if i < p["due"]:
                continue
            if policy.buffer and review and not p.get("pending_exit", False) and ranks.get(sym, 10**9) <= 2 * policy.n:
                p["due"] = i + policy.h
                stats["buffer_retentions"] += 1
                continue
            p["pending_exit"] = True
            op = float(a["open"][i, sym])
            fac = float(a["factor"][i, sym])
            tradable = np.isfinite(op) and np.isfinite(fac) and float(a["amount"][i, sym]) > 0
            if not tradable:
                continue
            oneprice = float(a["high"][i, sym]) == float(a["low"][i, sym])
            ref_px = float(a["reference_close" if policy.adjust_limit_reference else "prev_close"][i, sym])
            if policy.sell_blocks and (
                (oneprice and at_limit(str(symbols[sym]), date, op, ref_px, True, policy.limit_mode))
                or a["suspect_action"][i, sym] == 1
            ):
                stats["blocked_short_cover"] += 1
                continue

            value = float(p["qty"]) * op * fac
            sigma = float(a["vol20"][i - 1, sym]) if i else p["sigma"]
            amount = float(a["size_proxy"][i - 1, sym]) if i else p["amount"]
            sigma = sigma if np.isfinite(sigma) else float(last_sigma[sym])
            amount = amount if np.isfinite(amount) else float(last_amount[sym])
            base_cost, extra = _short_fees(value, sigma, amount, False, date, op)
            fee = sum(base_cost.values()) + extra

            cash -= value + fee
            turnover += value
            covers += 1
            stats["trades"] += 1
            stats["short_covers"] += 1
            stats["closed_trades"] += 1
            total_gross_pnl_closed += p["value"] - value  # Short PnL = entry_value - exit_value
            total_trading_fee += sum(base_cost.values())
            total_extra_short_fee += extra
            for key in COMPONENTS:
                daycost[key] += base_cost[key]
            day_extra_fee += extra
            del pos[sym]

        # 2. Open new short positions on review days up to target 1.0x short notional
        if review and ranking:
            effective_n = min(policy.n, len(ranking))
            candidates = ranking[:effective_n]
            existing_short_mv = sum(p["qty"] * px(k, "open") for k, p in pos.items())
            current_open_nav = cash - existing_short_mv
            target_short_mv = max(0.0, current_open_nav)
            short_budget = max(0.0, target_short_mv - existing_short_mv)
            slots = max(0, effective_n - len(pos))
            ticket = short_budget / max(slots, 1)

            for sym in candidates:
                if sym in pos or len(pos) >= policy.n:
                    continue
                if short_budget <= 0.0:
                    break
                op = float(a["open"][i, sym])
                fac = float(a["factor"][i, sym])
                if not np.isfinite(op) or not np.isfinite(fac) or float(a["amount"][i, sym]) <= 0:
                    continue
                oneprice = float(a["high"][i, sym]) == float(a["low"][i, sym])
                ref_px = float(a["reference_close" if policy.adjust_limit_reference else "prev_close"][i, sym])
                lower = at_limit(str(symbols[sym]), date, op, ref_px, False, policy.limit_mode)
                if policy.buy_blocks and (((oneprice or policy.block_opening_limit) and lower) or a["suspect_action"][i, sym] == 1):
                    stats["blocked_short_open"] += 1
                    continue

                sigma = float(a["vol20"][i - 1, sym])
                amount = float(a["size_proxy"][i - 1, sym])
                sigma = sigma if np.isfinite(sigma) else 0.02
                amount = amount if np.isfinite(amount) else 1e7

                raw_val = min(ticket, short_budget)
                if policy.lots:
                    raw_qty = math.floor(raw_val / op / 100.0) * 100
                    if str(symbols[sym]).startswith(("688", "689")) and raw_qty < 200:
                        raw_qty = 0
                    value = float(raw_qty * op)
                    if raw_qty == 0:
                        stats["small_lot_short_orders"] += 1
                        continue
                else:
                    value = float(raw_val)
                if value <= 0.0:
                    continue

                base_cost, extra = _short_fees(value, sigma, amount, True, date, op)
                fee = sum(base_cost.values()) + extra
                cash += value - fee
                short_budget = max(0.0, short_budget - value)
                turnover += value
                opens += 1
                stats["trades"] += 1
                stats["short_opens"] += 1
                total_trading_fee += sum(base_cost.values())
                total_extra_short_fee += extra
                for key in COMPONENTS:
                    daycost[key] += base_cost[key]
                day_extra_fee += extra
                pos[sym] = dict(
                    qty=float(value / (op * fac)),
                    due=i + policy.h,
                    value=value,
                    sigma=sigma,
                    amount=amount,
                    pending_exit=False,
                )

        open_short_mv_after = sum(p["qty"] * px(k, "open") for k, p in pos.items())
        open_after = cash - open_short_mv_after
        total_day_trade_fee = sum(daycost.values()) + day_extra_fee
        identity = open_after - open_before + total_day_trade_fee
        max_identity = max(max_identity, abs(identity))
        assert abs(identity) < max(1e-6, abs(open_before) * 1e-10), (date, identity)

        # Mark-to-market at close
        valid_sigma = np.isfinite(a["vol20"][i])
        valid_amount = np.isfinite(a["size_proxy"][i])
        last_sigma[valid_sigma] = a["vol20"][i, valid_sigma]
        last_amount[valid_amount] = a["size_proxy"][i, valid_amount]
        rawclose = a["close"][i].astype(np.float64)
        factors = a["factor"][i].astype(np.float64)
        mark = rawclose * factors
        good = np.isfinite(mark)
        last[good] = mark[good]
        seen[good] = i

        close_short_mv = sum(p["qty"] * float(last[k]) for k, p in pos.items())
        nav = cash - close_short_mv
        ret_day = nav / prev_nav - 1.0 if prev_nav > 0 else 0.0

        rows.append(
            dict(
                date=date,
                nav=nav,
                return_=ret_day,
                cash=cash,
                short_mv=close_short_mv,
                short_weight=close_short_mv / prev_nav if prev_nav > 0 else 0.0,
                positions=len(pos),
                opens=opens,
                covers=covers,
                base_fee=sum(daycost.values()),
                extra_short_fee=day_extra_fee,
                borrow_cost=day_borrow,
                total_cost=total_day_trade_fee + day_borrow,
                turnover_notional=turnover,
                identity_error=identity,
                **daycost,
            )
        )
        prev_nav = nav
        prev_short_mv = close_short_mv

    # Terminal PnL closure check
    terminal_open_pnl = sum(p["value"] - p["qty"] * float(last[k]) for k, p in pos.items())
    asset_pnl = total_gross_pnl_closed + terminal_open_pnl
    final_identity = prev_nav - (policy.capital + asset_pnl - total_trading_fee - total_extra_short_fee - total_borrow_cost)
    assert abs(final_identity) < max(1e-5, abs(prev_nav) * 1e-9), f"Short PnL closure failed: {final_identity}"

    stats.update(
        max_cash_identity_error=float(max_identity),
        final_asset_pnl_identity_error=float(final_identity),
        terminal_nav=float(prev_nav),
        total_gross_pnl=float(asset_pnl),
        total_base_trading_fee=float(total_trading_fee),
        total_extra_short_fee=float(total_extra_short_fee),
        total_borrow_cost=float(total_borrow_cost),
        total_all_costs=float(total_trading_fee + total_extra_short_fee + total_borrow_cost),
    )
    return pd.DataFrame(rows), stats


def build_local_index_proxies(
    panel: pl.DataFrame,
    ledger_dates: pd.DatetimeIndex,
    ew_h5_daily: pd.DataFrame,
) -> pd.DataFrame:
    """Construct local index return series (strictly <= 2024-12-31) aligned to the 720 ledger dates.

    No local CSI-500/1000 or index futures data exist in D:\\quant, so we provide:
      - MarketEW_H5: R0 tradable equal-weight A-share index (exact same open entry on 2022-01-13)
      - MarketEW_CC: Equal-weight A-share daily close-to-close return (`panel.market_ret`, day0=0)
      - MarketAW_CC: Lagged-`size_proxy`-weighted broad A-share index (cap/liquidity-weighted proxy)
      - SizeGroup0_EW / SizeGroup1_EW / SizeGroup2_EW: Small / Mid / Large liquidity-tier EW proxies
    """
    p = panel.filter(pl.col("date") >= dt.date(2022, 1, 1)).sort(["symbol", "date"]).with_columns(
        pl.col("size_proxy").shift(1).over("symbol").alias("lag_sp"),
        pl.col("size_group").shift(1).over("symbol").alias("lag_sg"),
    )
    daily_mkt = (
        p.filter(pl.col("ret1").is_finite())
        .group_by("date")
        .agg(
            pl.col("ret1").mean().alias("MarketEW_CC"),
            (
                (pl.col("ret1").cast(pl.Float64) * pl.col("lag_sp").cast(pl.Float64).fill_null(0.0)).sum()
                / pl.col("lag_sp").cast(pl.Float64).fill_null(0.0).sum().clip(lower_bound=1.0)
            ).alias("MarketAW_CC"),
            pl.col("ret1").filter(pl.col("lag_sg") == 0).mean().alias("SizeGroup0_EW"),
            pl.col("ret1").filter(pl.col("lag_sg") == 1).mean().alias("SizeGroup1_EW"),
            pl.col("ret1").filter(pl.col("lag_sg") == 2).mean().alias("SizeGroup2_EW"),
        )
        .sort("date")
        .to_pandas()
    )
    daily_mkt["date"] = pd.to_datetime(daily_mkt["date"])

    out = pd.DataFrame({"date": ledger_dates})
    out = out.merge(
        ew_h5_daily[["date", "return_"]].rename(columns={"return_": "MarketEW_H5"}),
        on="date",
        how="left",
    )
    out = out.merge(daily_mkt, on="date", how="left")
    # Day 0 (2022-01-12) is the signal day before any portfolio enters at 2022-01-13 open: zero return
    for c in ["MarketEW_CC", "MarketAW_CC", "SizeGroup0_EW", "SizeGroup1_EW", "SizeGroup2_EW"]:
        out.loc[out.index[0], c] = 0.0
    return out


def summarize_return_series(
    dates: pd.Series,
    returns: pd.Series,
    one_way_daily_to: pd.Series,
    strategy: str,
    meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Summarize daily return series across ALL and per year (2022, 2023, 2024)."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "r": np.asarray(returns, dtype=np.float64),
            "to": np.asarray(one_way_daily_to, dtype=np.float64),
        }
    )
    slices: list[tuple[str, pd.DataFrame]] = [("ALL", df)] + [
        (str(y), df[df["date"].dt.year == y]) for y in VAL_YEARS
    ]
    rows: list[dict[str, Any]] = []
    for seg, z in slices:
        perf = performance(z["r"])
        r_arr = z["r"].to_numpy()
        ann_vol = float(np.std(r_arr, ddof=1) * np.sqrt(252.0)) if len(r_arr) > 1 else np.nan
        daily_to = float(np.nanmean(z["to"].to_numpy())) if len(z) else np.nan
        ann_to = float(daily_to * 252.0) if np.isfinite(daily_to) else np.nan
        rows.append(
            dict(
                strategy=strategy,
                segment=seg,
                **meta,
                **perf,
                annual_vol=ann_vol,
                one_way_daily_turnover=daily_to,
                annual_turnover=ann_to,
            )
        )
    return rows


# =============================================================================
# Part 2: Causal Market & Stock Regimes + Regime-Conditional IC & Returns
# =============================================================================


def compute_causal_market_regimes(panel: pl.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Classify each trading day CAUSALLY (data <= t only) using Broad Equal-Weight A-Share Index.

    Features at day t (strictly <= t):
        - R20_t = prod_{k=0}^{19}(1 + r_{m,t-k}) - 1
        - ER20_t = |sum_{k=0}^{19} ln(1 + r_{m,t-k})| / sum_{k=0}^{19} |ln(1 + r_{m,t-k})|
    Tercile thresholds fixed strictly on training years (date <= 2021-12-31).
    """
    mkt = (
        panel.group_by("date")
        .agg(pl.col("market_ret").first().cast(pl.Float64).alias("market_ret"))
        .sort("date")
        .to_pandas()
    )
    mkt["date"] = pd.to_datetime(mkt["date"])
    assert mkt["date"].max() <= pd.Timestamp(MAX_ALLOWED_DATE)

    r = mkt["market_ret"].to_numpy(dtype=np.float64)
    log_r = np.log1p(r)
    n = len(r)
    r20 = np.full(n, np.nan, dtype=np.float64)
    er20 = np.full(n, np.nan, dtype=np.float64)
    for i in range(19, n):
        win = r[i - 19 : i + 1]
        if np.all(np.isfinite(win)):
            r20[i] = float(np.prod(1.0 + win) - 1.0)
            lwin = log_r[i - 19 : i + 1]
            denom = float(np.sum(np.abs(lwin)))
            er20[i] = abs(float(np.sum(lwin))) / denom if denom > 1e-12 else 0.0

    mkt["r20"] = r20
    mkt["abs_r20"] = np.abs(r20)
    mkt["er20"] = er20

    # Strictly training-years-only (<= 2021-12-31) tercile thresholds
    tr_mask = (mkt["date"] <= pd.Timestamp(TRAIN_END_DATE)) & np.isfinite(mkt["r20"]) & np.isfinite(mkt["er20"])
    n_train = int(tr_mask.sum())
    assert n_train >= 400, f"Too few training days for market regime cutoffs: {n_train}"

    er_q33, er_q67 = [float(x) for x in np.quantile(mkt.loc[tr_mask, "er20"], [1.0 / 3.0, 2.0 / 3.0])]
    absr_q33, absr_q67 = [float(x) for x in np.quantile(mkt.loc[tr_mask, "abs_r20"], [1.0 / 3.0, 2.0 / 3.0])]
    signed_r_q33, signed_r_q67 = [float(x) for x in np.quantile(mkt.loc[tr_mask, "r20"], [1.0 / 3.0, 2.0 / 3.0])]

    # Primary 3-state causal regime:
    #   Trend Up:   R20 >= +q33(|R20|) AND ER20 >= q33(ER20)
    #   Trend Down: R20 <= -q33(|R20|) AND ER20 >= q33(ER20)
    #   Sideways:   otherwise (|R20| < q33(|R20|) OR ER20 < q33(ER20))
    def _classify_3state(row_r20: float, row_er20: float) -> str:
        if not (np.isfinite(row_r20) and np.isfinite(row_er20)):
            return "NA"
        if row_er20 >= er_q33 and abs(row_r20) >= absr_q33:
            return "Trend_Up" if row_r20 > 0 else "Trend_Down"
        return "Sideways"

    def _classify_er_tercile(row_er20: float) -> str:
        if not np.isfinite(row_er20):
            return "NA"
        if row_er20 < er_q33:
            return "ER20_Low"
        if row_er20 < er_q67:
            return "ER20_Mid"
        return "ER20_High"

    def _classify_5state(row_r20: float, row_er20: float) -> str:
        if not (np.isfinite(row_r20) and np.isfinite(row_er20)):
            return "NA"
        if row_er20 < er_q33 or abs(row_r20) < absr_q33:
            return "Sideways"
        strong = row_er20 >= er_q67 and abs(row_r20) >= absr_q67
        if row_r20 > 0:
            return "Strong_Up" if strong else "Mod_Up"
        return "Strong_Down" if strong else "Mod_Down"

    mkt["mkt_regime"] = [_classify_3state(a, b) for a, b in zip(mkt["r20"], mkt["er20"])]
    mkt["mkt_er20_tercile"] = [_classify_er_tercile(b) for b in mkt["er20"]]
    mkt["mkt_regime_5state"] = [_classify_5state(a, b) for a, b in zip(mkt["r20"], mkt["er20"])]
    # Lagged regime (t-1) for strictly causal alignment with day t's daily ledger return
    mkt["mkt_regime_lag1"] = mkt["mkt_regime"].shift(1)
    mkt["mkt_er20_tercile_lag1"] = mkt["mkt_er20_tercile"].shift(1)

    cutoffs = {
        "train_end_date": TRAIN_END_DATE.isoformat(),
        "n_train_valid_days": n_train,
        "er20_q33": er_q33,
        "er20_q67": er_q67,
        "abs_r20_q33": absr_q33,
        "abs_r20_q67": absr_q67,
        "signed_r20_q33": signed_r_q33,
        "signed_r20_q67": signed_r_q67,
    }
    return mkt, cutoffs


def compute_causal_stock_regimes(
    panel: pl.DataFrame,
    ref_df: pl.DataFrame,
    c0_pred: pl.DataFrame,
    c1_pred: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Compute strictly causal stock-level ER20 and ER60 (data <= t only) with training-fixed terciles (<= 2021)."""
    p = (
        panel.select("symbol", "date", "ret1", "suspect_action")
        .sort(["symbol", "date"])
        .with_columns(
            pl.when((~pl.col("suspect_action").fill_null(True)) & pl.col("ret1").is_finite() & (pl.col("ret1") > -0.999))
            .then(pl.col("ret1").cast(pl.Float64).log1p())
            .otherwise(None)
            .alias("log_ret1")
        )
        .with_columns(pl.col("log_ret1").abs().alias("abs_log_ret1"))
    )
    for w in (20, 60):
        net = pl.col("log_ret1").rolling_sum(w, min_samples=w).over("symbol")
        tot = pl.col("abs_log_ret1").rolling_sum(w, min_samples=w).over("symbol")
        p = p.with_columns(
            net.alias(f"net_lr{w}"),
            pl.when(tot > 1e-12).then(net.abs() / tot).when(tot.is_not_null()).then(0.0).otherwise(None).alias(f"stock_er{w}"),
        )

    # Fix tercile thresholds strictly on training rows (date <= 2021-12-31)
    tr = p.filter(pl.col("date") <= pl.lit(TRAIN_END_DATE))
    cutoffs: dict[str, Any] = {"train_end_date": TRAIN_END_DATE.isoformat()}
    for w in (20, 60):
        s_er = tr[f"stock_er{w}"].drop_nulls().drop_nans()
        q33 = float(s_er.quantile(1.0 / 3.0))
        q67 = float(s_er.quantile(2.0 / 3.0))
        s_absr = tr[f"net_lr{w}"].abs().drop_nulls().drop_nans()
        r33 = float(s_absr.quantile(1.0 / 3.0))
        cutoffs[f"stock_er{w}_q33"] = q33
        cutoffs[f"stock_er{w}_q67"] = q67
        cutoffs[f"stock_abs_lr{w}_q33"] = r33
        cutoffs[f"stock_er{w}_train_n"] = int(len(s_er))

    # Keep only validation rows joined with predictions & truth
    val_stock = (
        ref_df.select("symbol", "date", "day_id", "truth", "ex_open_limit")
        .with_columns(
            c0_pred["prediction"].cast(pl.Float64).alias("pred_C0"),
            c1_pred["prediction"].cast(pl.Float64).alias("pred_C1_POS"),
        )
        .join(
            p.filter(pl.col("date") > pl.lit(TRAIN_END_DATE)).select(
                "symbol", "date", "stock_er20", "stock_er60", "net_lr20", "net_lr60"
            ),
            on=["symbol", "date"],
            how="left",
        )
    )

    # Assign training-fixed terciles and causal 3-state trend direction for ER20 and ER60
    exprs = []
    for w in (20, 60):
        q33 = cutoffs[f"stock_er{w}_q33"]
        q67 = cutoffs[f"stock_er{w}_q67"]
        r33 = cutoffs[f"stock_abs_lr{w}_q33"]
        exprs.append(
            pl.when(pl.col(f"stock_er{w}").is_null() | pl.col(f"stock_er{w}").is_nan())
            .then(pl.lit("NA"))
            .when(pl.col(f"stock_er{w}") < q33)
            .then(pl.lit(f"ER{w}_Low"))
            .when(pl.col(f"stock_er{w}") < q67)
            .then(pl.lit(f"ER{w}_Mid"))
            .otherwise(pl.lit(f"ER{w}_High"))
            .alias(f"stock_er{w}_tercile")
        )
        # Also within-day cross-sectional tercile (strictly causal: data <= t)
        rk = pl.col(f"stock_er{w}").rank(method="average").over("date") / pl.col(f"stock_er{w}").count().over("date")
        exprs.append(
            pl.when(pl.col(f"stock_er{w}").is_null() | pl.col(f"stock_er{w}").is_nan())
            .then(pl.lit("NA"))
            .when(rk <= 1.0 / 3.0)
            .then(pl.lit(f"CS_ER{w}_Low"))
            .when(rk <= 2.0 / 3.0)
            .then(pl.lit(f"CS_ER{w}_Mid"))
            .otherwise(pl.lit(f"CS_ER{w}_High"))
            .alias(f"stock_er{w}_cs_tercile")
        )
        # 3-state stock trend direction (Up / Sideways / Down)
        exprs.append(
            pl.when(pl.col(f"stock_er{w}").is_null() | pl.col(f"stock_er{w}").is_nan())
            .then(pl.lit("NA"))
            .when((pl.col(f"stock_er{w}") >= q33) & (pl.col(f"net_lr{w}") >= r33))
            .then(pl.lit(f"Stock{w}_Trend_Up"))
            .when((pl.col(f"stock_er{w}") >= q33) & (pl.col(f"net_lr{w}") <= -r33))
            .then(pl.lit(f"Stock{w}_Trend_Down"))
            .otherwise(pl.lit(f"Stock{w}_Sideways"))
            .alias(f"stock_trend{w}")
        )
    val_stock = val_stock.with_columns(exprs)
    return val_stock, cutoffs


def compute_regime_conditional_ic(
    val_stock: pl.DataFrame,
    mkt_regimes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute daily RankIC of C1_POS and C0 conditioned on causal market regimes and stock regimes."""
    # 1. Overall daily IC series (ex_open_limit and all)
    mkt_map = mkt_regimes[["date", "mkt_regime", "mkt_er20_tercile", "mkt_regime_5state"]].copy()
    mkt_map["date"] = pd.to_datetime(mkt_map["date"])

    mkt_ic_rows: list[dict[str, Any]] = []
    stock_ic_rows: list[dict[str, Any]] = []
    daily_ic_frames: list[pd.DataFrame] = []

    for universe in ("ex_open_limit", "all"):
        sub = val_stock.filter(pl.col("ex_open_limit")) if universe == "ex_open_limit" else val_stock
        days = sub["day_id"].to_numpy()
        truth = sub["truth"].to_numpy()
        dmap = dict(
            zip(
                sub.select("day_id", "date").unique()["day_id"].to_list(),
                sub.select("day_id", "date").unique()["date"].to_list(),
            )
        )

        # Market-regime conditional IC
        for model, col in (("C1_POS", "pred_C1_POS"), ("C0", "pred_C0")):
            di = daily_ic(days, sub[col].to_numpy(), truth).sort("day").to_pandas()
            di["date"] = pd.to_datetime([dmap[int(x)] for x in di["day"]])
            di["year"] = di["date"].dt.year
            di = di.merge(mkt_map, on="date", how="left")
            di["model"] = model
            di["universe"] = universe
            daily_ic_frames.append(di)

            for scheme, order in (
                ("mkt_regime", ["Trend_Up", "Sideways", "Trend_Down"]),
                ("mkt_er20_tercile", ["ER20_Low", "ER20_Mid", "ER20_High"]),
                ("mkt_regime_5state", ["Strong_Up", "Mod_Up", "Sideways", "Mod_Down", "Strong_Down"]),
            ):
                for period_label, zp in [("ALL", di)] + [(str(y), di[di["year"] == y]) for y in VAL_YEARS]:
                    for reg in order:
                        zr = zp[zp[scheme] == reg].sort_values("date")
                        a = zr["ic"].dropna()
                        mkt_ic_rows.append(
                            dict(
                                universe=universe,
                                model=model,
                                scheme=scheme,
                                regime=reg,
                                period=period_label,
                                n_days=int(len(a)),
                                mean_n_stocks=float(zr["n"].mean()) if len(zr) else np.nan,
                                mean_ic=float(a.mean()) if len(a) else np.nan,
                                std_ic=float(a.std(ddof=1)) if len(a) > 1 else np.nan,
                                icir=float(a.mean() / a.std(ddof=1)) if len(a) > 1 and a.std(ddof=1) > 0 else np.nan,
                                hac_t=hac(a, lags=6) if len(a) >= 3 else np.nan,
                                pos_rate=float((a > 0).mean()) if len(a) else np.nan,
                            )
                        )

        # Stock-regime conditional IC (computed cross-sectionally within each stock regime bucket per day)
        stock_schemes = [
            ("stock_er20_tercile", ["ER20_Low", "ER20_Mid", "ER20_High"]),
            ("stock_er60_tercile", ["ER60_Low", "ER60_Mid", "ER60_High"]),
            ("stock_er20_cs_tercile", ["CS_ER20_Low", "CS_ER20_Mid", "CS_ER20_High"]),
            ("stock_er60_cs_tercile", ["CS_ER60_Low", "CS_ER60_Mid", "CS_ER60_High"]),
            ("stock_trend20", ["Stock20_Trend_Up", "Stock20_Sideways", "Stock20_Trend_Down"]),
            ("stock_trend60", ["Stock60_Trend_Up", "Stock60_Sideways", "Stock60_Trend_Down"]),
        ]
        for scheme, order in stock_schemes:
            for reg in order:
                zsub = sub.filter(pl.col(scheme) == reg)
                if len(zsub) == 0:
                    continue
                zdays = zsub["day_id"].to_numpy()
                ztruth = zsub["truth"].to_numpy()
                for model, col in (("C1_POS", "pred_C1_POS"), ("C0", "pred_C0")):
                    di = daily_ic(zdays, zsub[col].to_numpy(), ztruth).filter(pl.col("n") >= 20).sort("day").to_pandas()
                    di["date"] = pd.to_datetime([dmap[int(x)] for x in di["day"]])
                    di["year"] = di["date"].dt.year
                    for period_label, zp in [("ALL", di)] + [(str(y), di[di["year"] == y]) for y in VAL_YEARS]:
                        a = zp["ic"].dropna()
                        stock_ic_rows.append(
                            dict(
                                universe=universe,
                                model=model,
                                scheme=scheme,
                                regime=reg,
                                period=period_label,
                                n_days=int(len(a)),
                                mean_n_stocks=float(zp["n"].mean()) if len(zp) else np.nan,
                                mean_ic=float(a.mean()) if len(a) else np.nan,
                                std_ic=float(a.std(ddof=1)) if len(a) > 1 else np.nan,
                                icir=float(a.mean() / a.std(ddof=1)) if len(a) > 1 and a.std(ddof=1) > 0 else np.nan,
                                hac_t=hac(a, lags=6) if len(a) >= 3 else np.nan,
                                pos_rate=float((a > 0).mean()) if len(a) else np.nan,
                            )
                        )

    return pd.DataFrame(mkt_ic_rows), pd.DataFrame(stock_ic_rows), pd.concat(daily_ic_frames, ignore_index=True)


def compute_returns_by_market_regime(
    port_daily: pd.DataFrame,
    daily_dec: pd.DataFrame,
    mkt_regimes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Condition daily ledger net returns (on lagged regime_{t-1}) and 5-day signal returns (on regime_t)."""
    # 1. Daily ledger returns aligned with STRICTLY LAGGED regime_{t-1}
    # Exclude day 0 (2022-01-12) when portfolio is 100% cash before first open trade on 2022-01-13
    active = port_daily[port_daily["date"] > pd.Timestamp("2022-01-12")].copy()
    reg_cols = mkt_regimes[["date", "mkt_regime_lag1", "mkt_er20_tercile_lag1"]].copy()
    reg_cols["date"] = pd.to_datetime(reg_cols["date"])
    active = active.merge(reg_cols, on="date", how="left")
    active["year"] = active["date"].dt.year

    ledger_reg_rows: list[dict[str, Any]] = []
    strat_cols = [
        ("C1_POS_LongOnly_Net", "c1_long_net"),
        ("C1_POS_LongOnly_Gross", "c1_long_gross"),
        ("C1_POS_LS100_Net", "c1_ls100_net"),
        ("C1_POS_Long_EWHedge_Net", "c1_hedge_ew_net"),
        ("C0_LongOnly_Net", "c0_long_net"),
        ("MarketEW_H5", "mkt_ew_h5"),
    ]
    for strat_label, col in strat_cols:
        for scheme, order in (
            ("mkt_regime_lag1", ["Trend_Up", "Sideways", "Trend_Down"]),
            ("mkt_er20_tercile_lag1", ["ER20_Low", "ER20_Mid", "ER20_High"]),
        ):
            for period_label, zp in [("ALL", active)] + [(str(y), active[active["year"] == y]) for y in VAL_YEARS]:
                for reg in order:
                    zr = zp[zp[scheme] == reg].sort_values("date")
                    r = zr[col].dropna().to_numpy(dtype=np.float64)
                    n = len(r)
                    if n == 0:
                        continue
                    cum = float(np.prod(1.0 + r) - 1.0)
                    ann_geo = float((1.0 + cum) ** (252.0 / n) - 1.0) if (1.0 + cum) > 0 else np.nan
                    mean_d = float(np.mean(r))
                    std_d = float(np.std(r, ddof=1)) if n > 1 else np.nan
                    sharpe = float(mean_d / std_d * np.sqrt(252.0)) if (n > 1 and std_d > 0) else np.nan
                    ledger_reg_rows.append(
                        dict(
                            strategy=strat_label,
                            scheme=scheme,
                            regime=reg,
                            period=period_label,
                            n_days=n,
                            mean_daily_bps=mean_d * 1e4,
                            ann_arith=mean_d * 252.0,
                            ann_geo=ann_geo,
                            cumulative=cum,
                            ann_vol=std_d * np.sqrt(252.0) if np.isfinite(std_d) else np.nan,
                            cond_sharpe=sharpe,
                            hac_t=hac(r, lags=6) if n >= 3 else np.nan,
                            win_rate=float((r > 0).mean()),
                        )
                    )

    # 2. Signal-day 5-day forward Top-50 & L/S returns aligned with causal regime_t (known at close of t)
    sig_c1 = daily_dec[daily_dec["model"] == "C1_POS"].copy()
    sig_c1 = sig_c1.merge(
        mkt_regimes[["date", "mkt_regime", "mkt_er20_tercile"]],
        on="date",
        how="left",
    )
    sig_reg_rows: list[dict[str, Any]] = []
    for scheme, order in (
        ("mkt_regime", ["Trend_Up", "Sideways", "Trend_Down"]),
        ("mkt_er20_tercile", ["ER20_Low", "ER20_Mid", "ER20_High"]),
    ):
        for period_label, zp in [("ALL", sig_c1)] + [(str(y), sig_c1[sig_c1["year"] == y]) for y in VAL_YEARS]:
            for reg in order:
                zr = zp[zp[scheme] == reg].sort_values("date")
                n = len(zr)
                if n == 0:
                    continue
                sig_reg_rows.append(
                    dict(
                        scheme=scheme,
                        regime=reg,
                        period=period_label,
                        n_days=n,
                        mkt_ret5=float(zr["mkt_ret5"].mean()),
                        top50_gross5d=float(zr["top50_gross"].mean()),
                        top50_net5d=float(zr["top50_net5d"].mean()),
                        top50_net5d_hac_t=hac(zr["top50_net5d"], lags=6) if n >= 3 else np.nan,
                        top50_minus_mkt5d=float(zr["top50_minus_mkt"].mean()),
                        mkt_minus_bot50_5d=float(zr["mkt_minus_bot50"].mean()),
                        ls50_gross5d=float(zr["ls50_gross"].mean()),
                        ls50_net5d=float(zr["ls50_net5d"].mean()),
                    )
                )

    return pd.DataFrame(ledger_reg_rows), pd.DataFrame(sig_reg_rows)


# =============================================================================
# Main Orchestrator
# =============================================================================


def run_study() -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    disk_check()

    code_hash = sha256_file(Path(__file__))
    log_attempt(
        {
            "status": "started",
            "job": "l6_ls_regime_study",
            "code_sha256": code_hash,
            "cost_model_source": "research_reframe/decision_v2.py + research_reframe/p0/p0_1_tick_cost.py",
        }
    )

    print("[LS-Regime] Loading panel (<= 2024-12-31) and validation predictions...", flush=True)
    panel = load_panel_strict()
    c0_pred, c1_pred, ref_df = load_validation_predictions()
    check_rss("after_load")

    # -------------------------------------------------------------------------
    # Part 1A: Signal-day 5-day executable return decomposition
    # -------------------------------------------------------------------------
    print("[LS-Regime] Part 1A: Building 5-day forward executable returns & decile decomposition...", flush=True)
    sig_df = build_signal_forward_table(panel, c0_pred, c1_pred, ref_df)
    daily_dec, dec_summary, ls_decomp, short_diag = compute_signal_day_decomposition(sig_df)
    daily_dec.to_parquet(RESULTS_DIR / "part1_signal_daily_decomp.parquet", index=False, compression="zstd")
    dec_summary.to_csv(RESULTS_DIR / "part1_deciles.csv", index=False)
    ls_decomp.to_csv(RESULTS_DIR / "part1_ls_signal_decomp.csv", index=False)
    (RESULTS_DIR / "part1_shortability_diag.json").write_text(json.dumps(short_diag, indent=2, ensure_ascii=False), encoding="utf-8")
    del sig_df
    gc.collect()
    check_rss("after_part1a")

    # -------------------------------------------------------------------------
    # Part 1B: Daily marked-to-market Long, Short, Long-Short & Index-Hedged ledgers
    # -------------------------------------------------------------------------
    print("[LS-Regime] Part 1B: Preparing market arrays & running Long / Short / Hedged ledgers...", flush=True)
    mkt_cols = [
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
    mkt_panel = panel.select(mkt_cols)
    prepared = prepare_market(mkt_panel)
    tick_mod = load_tick_engine()
    check_rss("after_prepare_market")

    pol_net = Policy(
        n=50,
        h=5,
        structure="single",
        buffer=True,
        costfree=False,
        stale_days=None,
        lots=True,
        block_opening_limit=True,
        capital=1e6,
    )
    pol_gross = Policy(
        n=50,
        h=5,
        structure="single",
        buffer=True,
        costfree=True,
        stale_days=None,
        lots=True,
        block_opening_limit=True,
        capital=1e6,
    )

    preds_map = {
        "C1_POS": c1_pred.select("date", "symbol", "prediction"),
        "C0": c0_pred.select("date", "symbol", "prediction"),
    }

    long_ledgers: dict[tuple[str, str], pd.DataFrame] = {}
    short_ledgers: dict[tuple[str, str], pd.DataFrame] = {}
    short_stats_all: dict[str, Any] = {}

    for model, pr in preds_map.items():
        # Long-only gross & net_tick (exact R0 engine)
        d_lg, _, st_lg = run_ledger_flat(mkt_panel, pr, pol_gross, prepared, record=False)
        d_ln, _, st_ln = tick_mod.run_ledger(mkt_panel, pr, pol_net, prepared, record=False)
        assert d_ln["date"].max() <= pd.Timestamp(MAX_ALLOWED_DATE)
        long_ledgers[(model, "gross")] = d_lg
        long_ledgers[(model, "net")] = d_ln

        # Short-only gross, net_base_only (no borrow/extra), and net_short (8%/yr borrow + 10bp/side)
        d_sg, st_sg = run_short_ledger(mkt_panel, pr, tick_mod, pol_gross, prepared, borrow_rate_annual=0.0, extra_side_bps=0.0)
        d_sb, st_sb = run_short_ledger(mkt_panel, pr, tick_mod, pol_net, prepared, borrow_rate_annual=0.0, extra_side_bps=0.0)
        d_sn, st_sn = run_short_ledger(
            mkt_panel,
            pr,
            tick_mod,
            pol_net,
            prepared,
            borrow_rate_annual=SHORT_BORROW_RATE_ANNUAL,
            extra_side_bps=SHORT_EXTRA_SIDE_BPS,
        )
        short_ledgers[(model, "gross")] = d_sg
        short_ledgers[(model, "net_base")] = d_sb
        short_ledgers[(model, "net")] = d_sn
        short_stats_all[f"{model}_gross"] = st_sg
        short_stats_all[f"{model}_net_base"] = st_sb
        short_stats_all[f"{model}_net"] = st_sn
        print(
            f"[LS-Regime] {model}: LongNet end={st_ln['terminal_nav']:,.0f}, "
            f"ShortGross end={st_sg['terminal_nav']:,.0f}, ShortNet end={st_sn['terminal_nav']:,.0f}",
            flush=True,
        )

    # Verify exact reproduction against R0 results if present
    r0_ret_path = R0_RESULTS_DIR / "r0_returns.csv"
    r0_repro_err: dict[str, float] = {}
    if r0_ret_path.exists():
        r0_ret = pd.read_csv(r0_ret_path)
        for model, r0_m in (("C1_POS", "C1"), ("C0", "C0")):
            for basis, r0_b in (("gross", "gross"), ("net", "net_tick")):
                ref_row = r0_ret[
                    (r0_ret["model"] == r0_m)
                    & (r0_ret["n"] == 50)
                    & (r0_ret["valuation"] == "carry")
                    & (r0_ret["cost_basis"] == r0_b)
                    & (r0_ret["segment"] == "ALL")
                ].iloc[0]
                my_perf = performance(long_ledgers[(model, basis)]["return_"])
                err = abs(float(my_perf["annual_return"]) - float(ref_row["annual_return"]))
                r0_repro_err[f"{model}_{basis}"] = err
                assert err < 1e-10, f"R0 reproduction mismatch for {model} {basis}: {err}"
        print(f"[LS-Regime] Verified exact R0 reproduction: max err = {max(r0_repro_err.values()):.3e}", flush=True)

    # Equal-weight market H5 ledger (matching R0) + local index proxies
    ew_pred = c0_pred.select("date", "symbol").with_columns(pl.lit(0.0).alias("prediction"))
    ew_pol = Policy(
        n=int(mkt_panel["symbol"].n_unique()),
        h=5,
        structure="single",
        costfree=True,
        stale_days=None,
        block_opening_limit=True,
        capital=1e6,
    )
    d_ew_h5, _, _ = run_ledger_flat(mkt_panel, ew_pred, ew_pol, prepared, record=False)
    del prepared, mkt_panel
    gc.collect()
    check_rss("after_ledgers")

    ledger_dates = pd.DatetimeIndex(long_ledgers[("C1_POS", "net")]["date"])
    idx_df = build_local_index_proxies(panel, ledger_dates, d_ew_h5)

    # Helper to compute one-way daily turnover fraction for a ledger
    def _daily_to(df: pd.DataFrame, cap: float = 1e6) -> np.ndarray:
        prev = df["nav"].shift(1, fill_value=cap).replace(0.0, np.nan)
        return (0.5 * df["turnover_notional"] / prev).to_numpy(dtype=np.float64)

    # Assemble combined portfolio daily return panel
    port_rows: list[dict[str, Any]] = []
    port_daily = pd.DataFrame({"date": ledger_dates})
    port_daily["mkt_ew_h5"] = idx_df["MarketEW_H5"].to_numpy()
    port_daily["mkt_ew_cc"] = idx_df["MarketEW_CC"].to_numpy()
    port_daily["mkt_aw_cc"] = idx_df["MarketAW_CC"].to_numpy()
    port_daily["sg0_ew"] = idx_df["SizeGroup0_EW"].to_numpy()
    port_daily["sg1_ew"] = idx_df["SizeGroup1_EW"].to_numpy()
    port_daily["sg2_ew"] = idx_df["SizeGroup2_EW"].to_numpy()

    for model in ("C1_POS", "C0"):
        key_prefix = "c1" if model == "C1_POS" else "c0"
        d_lg = long_ledgers[(model, "gross")]
        d_ln = long_ledgers[(model, "net")]
        d_sg = short_ledgers[(model, "gross")]
        d_sb = short_ledgers[(model, "net_base")]
        d_sn = short_ledgers[(model, "net")]

        r_lg = d_lg["return_"].to_numpy(dtype=np.float64)
        r_ln = d_ln["return_"].to_numpy(dtype=np.float64)
        r_sg = d_sg["return_"].to_numpy(dtype=np.float64)
        r_sb = d_sb["return_"].to_numpy(dtype=np.float64)
        r_sn = d_sn["return_"].to_numpy(dtype=np.float64)

        to_lg = _daily_to(d_lg)
        to_ln = _daily_to(d_ln)
        to_sg = _daily_to(d_sg)
        to_sb = _daily_to(d_sb)
        to_sn = _daily_to(d_sn)

        r_ew = port_daily["mkt_ew_h5"].to_numpy(dtype=np.float64)
        r_aw = port_daily["mkt_aw_cc"].to_numpy(dtype=np.float64)
        r_sg0 = port_daily["sg0_ew"].to_numpy(dtype=np.float64)
        r_sg1 = port_daily["sg1_ew"].to_numpy(dtype=np.float64)
        r_sg2 = port_daily["sg2_ew"].to_numpy(dtype=np.float64)

        port_daily[f"{key_prefix}_long_gross"] = r_lg
        port_daily[f"{key_prefix}_long_net"] = r_ln
        port_daily[f"{key_prefix}_short_gross"] = r_sg
        port_daily[f"{key_prefix}_short_net"] = r_sn
        port_daily[f"{key_prefix}_ls100_gross"] = r_lg + r_sg
        port_daily[f"{key_prefix}_ls100_net"] = r_ln + r_sn
        port_daily[f"{key_prefix}_ls50_net"] = 0.5 * (r_ln + r_sn)
        port_daily[f"{key_prefix}_hedge_ew_gross"] = r_lg - r_ew
        port_daily[f"{key_prefix}_hedge_ew_net"] = r_ln - r_ew

        # Summarize all portfolios
        specs = [
            (f"{model}_LongOnly_Gross", r_lg, to_lg, dict(model=model, kind="LongOnly", cost_basis="gross")),
            (f"{model}_LongOnly_Net", r_ln, to_ln, dict(model=model, kind="LongOnly", cost_basis="net_tick")),
            (f"{model}_ShortOnly_Gross", r_sg, to_sg, dict(model=model, kind="ShortOnly", cost_basis="gross")),
            (f"{model}_ShortOnly_NetBase", r_sb, to_sb, dict(model=model, kind="ShortOnly", cost_basis="net_tick_no_borrow")),
            (f"{model}_ShortOnly_Net", r_sn, to_sn, dict(model=model, kind="ShortOnly", cost_basis="net_short_8pct_10bp")),
            (f"{model}_LS_100L100S_Gross", r_lg + r_sg, to_lg + to_sg, dict(model=model, kind="LS_100L100S", cost_basis="gross")),
            (f"{model}_LS_100L100S_NetBase", r_ln + r_sb, to_ln + to_sb, dict(model=model, kind="LS_100L100S", cost_basis="net_tick_no_borrow")),
            (f"{model}_LS_100L100S_Net", r_ln + r_sn, to_ln + to_sn, dict(model=model, kind="LS_100L100S", cost_basis="net_short_8pct_10bp")),
            (f"{model}_LS_50L50S_Gross", 0.5 * (r_lg + r_sg), 0.5 * (to_lg + to_sg), dict(model=model, kind="LS_50L50S", cost_basis="gross")),
            (f"{model}_LS_50L50S_Net", 0.5 * (r_ln + r_sn), 0.5 * (to_ln + to_sn), dict(model=model, kind="LS_50L50S", cost_basis="net_short_8pct_10bp")),
            (f"{model}_Long_Hedge_MarketEW_Gross", r_lg - r_ew, to_lg, dict(model=model, kind="Long_Hedge_MarketEW", cost_basis="gross_no_basis")),
            (f"{model}_Long_Hedge_MarketEW_Net", r_ln - r_ew, to_ln, dict(model=model, kind="Long_Hedge_MarketEW", cost_basis="net_tick_no_basis")),
        ]
        if model == "C1_POS":
            specs.extend(
                [
                    ("C1_POS_Long_Hedge_MarketEW_CC_Net", r_ln - port_daily["mkt_ew_cc"].to_numpy(), to_ln, dict(model=model, kind="Hedge_Sens", cost_basis="net_tick_no_basis")),
                    ("C1_POS_Long_Hedge_MarketAW_Net", r_ln - r_aw, to_ln, dict(model=model, kind="Hedge_Sens", cost_basis="net_tick_no_basis")),
                    ("C1_POS_Long_Hedge_SmallCapEW_Net", r_ln - r_sg0, to_ln, dict(model=model, kind="Hedge_Sens", cost_basis="net_tick_no_basis")),
                    ("C1_POS_Long_Hedge_MidCapEW_Net", r_ln - r_sg1, to_ln, dict(model=model, kind="Hedge_Sens", cost_basis="net_tick_no_basis")),
                    ("C1_POS_Long_Hedge_LargeCapEW_Net", r_ln - r_sg2, to_ln, dict(model=model, kind="Hedge_Sens", cost_basis="net_tick_no_basis")),
                    # Basis drag sensitivity on EW hedge (5%/yr and 8%/yr futures discount)
                    ("C1_POS_Long_Hedge_MarketEW_Net_Basis5pct", r_ln - r_ew - 0.05 / 252.0, to_ln, dict(model=model, kind="Hedge_Basis_Sens", cost_basis="net_tick_5pct_basis")),
                    ("C1_POS_Long_Hedge_MarketEW_Net_Basis8pct", r_ln - r_ew - 0.08 / 252.0, to_ln, dict(model=model, kind="Hedge_Basis_Sens", cost_basis="net_tick_8pct_basis")),
                ]
            )
        for sname, r_arr, to_arr, meta in specs:
            port_rows.extend(summarize_return_series(ledger_dates, r_arr, to_arr, sname, meta))

    # Add MarketEW_H5 benchmark row
    port_rows.extend(
        summarize_return_series(
            ledger_dates,
            port_daily["mkt_ew_h5"],
            np.zeros(len(ledger_dates)),
            "MarketEW_H5_Gross",
            dict(model="MarketEW", kind="Benchmark", cost_basis="gross"),
        )
    )

    port_summary = pd.DataFrame(port_rows)
    port_summary.to_csv(RESULTS_DIR / "part1_portfolio_returns.csv", index=False)
    port_daily.to_parquet(RESULTS_DIR / "part1_portfolio_daily.parquet", index=False, compression="zstd")
    (RESULTS_DIR / "part1_short_ledger_stats.json").write_text(
        json.dumps(short_stats_all, indent=2, default=str), encoding="utf-8"
    )

    # -------------------------------------------------------------------------
    # Part 2: Causal Market & Stock Regimes + Regime-Conditional IC & Returns
    # -------------------------------------------------------------------------
    print("[LS-Regime] Part 2: Computing causal market & stock regimes (terciles fixed <= 2021)...", flush=True)
    mkt_regimes, mkt_cutoffs = compute_causal_market_regimes(panel)
    val_stock, stock_cutoffs = compute_causal_stock_regimes(panel, ref_df, c0_pred, c1_pred)
    check_rss("after_regimes")

    mkt_ic_df, stock_ic_df, daily_ic_df = compute_regime_conditional_ic(val_stock, mkt_regimes)
    ledger_reg_df, sig_reg_df = compute_returns_by_market_regime(port_daily, daily_dec, mkt_regimes)

    mkt_regimes.to_parquet(RESULTS_DIR / "part2_market_regimes.parquet", index=False, compression="zstd")
    mkt_ic_df.to_csv(RESULTS_DIR / "part2_ic_by_market_regime.csv", index=False)
    stock_ic_df.to_csv(RESULTS_DIR / "part2_ic_by_stock_regime.csv", index=False)
    daily_ic_df.to_parquet(RESULTS_DIR / "part2_daily_ic_with_regime.parquet", index=False, compression="zstd")
    ledger_reg_df.to_csv(RESULTS_DIR / "part2_ledger_returns_by_market_regime.csv", index=False)
    sig_reg_df.to_csv(RESULTS_DIR / "part2_signal_returns_by_market_regime.csv", index=False)

    elapsed = time.perf_counter() - t0
    peak_rss = check_rss("final")

    # Build compact metadata summary
    def _pick_port(sname: str, seg: str = "ALL") -> dict[str, Any]:
        r = port_summary[(port_summary["strategy"] == sname) & (port_summary["segment"] == seg)].iloc[0]
        return {
            "days": int(r["days"]),
            "annual_return": float(r["annual_return"]),
            "max_drawdown": float(r["max_drawdown"]),
            "sharpe": float(r["sharpe"]),
            "annual_turnover": float(r["annual_turnover"]),
            "cumulative": float(r["cumulative"]),
        }

    summary = {
        "folds": list(FOLDS),
        "val_years": list(VAL_YEARS),
        "panel_start_date": PANEL_START_DATE.isoformat(),
        "train_end_date": TRAIN_END_DATE.isoformat(),
        "max_allowed_date": MAX_ALLOWED_DATE.isoformat(),
        "short_borrow_rate_annual": SHORT_BORROW_RATE_ANNUAL,
        "short_extra_side_bps": SHORT_EXTRA_SIDE_BPS,
        "r0_reproduction_max_err": r0_repro_err,
        "market_regime_cutoffs": mkt_cutoffs,
        "stock_regime_cutoffs": stock_cutoffs,
        "headline_ALL": {
            "C1_POS_LongOnly_Gross": _pick_port("C1_POS_LongOnly_Gross"),
            "C1_POS_LongOnly_Net": _pick_port("C1_POS_LongOnly_Net"),
            "C1_POS_LS_100L100S_Gross": _pick_port("C1_POS_LS_100L100S_Gross"),
            "C1_POS_LS_100L100S_Net": _pick_port("C1_POS_LS_100L100S_Net"),
            "C1_POS_LS_50L50S_Net": _pick_port("C1_POS_LS_50L50S_Net"),
            "C1_POS_Long_Hedge_MarketEW_Net": _pick_port("C1_POS_Long_Hedge_MarketEW_Net"),
            "C0_LongOnly_Net": _pick_port("C0_LongOnly_Net"),
            "C0_LS_100L100S_Net": _pick_port("C0_LS_100L100S_Net"),
            "C0_Long_Hedge_MarketEW_Net": _pick_port("C0_Long_Hedge_MarketEW_Net"),
            "MarketEW_H5_Gross": _pick_port("MarketEW_H5_Gross"),
        },
        "elapsed_seconds": round(elapsed, 2),
        "peak_rss_gib": round(peak_rss, 3),
        "code_sha256": code_hash,
    }
    (RESULTS_DIR / "ls_regime_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    log_attempt(
        {
            "status": "completed",
            "job": "l6_ls_regime_study",
            "code_sha256": code_hash,
            "seconds": round(elapsed, 2),
            "peak_rss_gib": round(peak_rss, 3),
            "headline_ALL": summary["headline_ALL"],
            "market_regime_cutoffs": mkt_cutoffs,
        }
    )
    disk_check()
    print(f"[LS-Regime] Completed in {elapsed:.1f}s, peak RSS = {peak_rss:.3f} GiB.", flush=True)
    return summary


if __name__ == "__main__":
    res = run_study()
    print(json.dumps(res["headline_ALL"], indent=2))

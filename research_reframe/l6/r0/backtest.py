"""L6 R0: Net-return backtest comparing C0 (L3 LightGBM, 74 features) vs C1 (C0 + POS).

Design reference:
    D:\\quant\\research_reframe\\l5_design\\L6_DESIGN_claude.md §1 (R0)

Strictly reuses the project's existing backtest engine and cost model without
writing a new cost model:
    - Base ledger & execution rules: `research_reframe/decision_v2.py`
      (`Policy`, `prepare_market`, `run_ledger`, `segment_summary`, `COMPONENTS`)
    - Canonical P0-1 tick-adjusted spread update (`half_spread = max(5bp, 0.5*0.01/open)`):
      `research_reframe/p0/p0_1_tick_cost.py` (`tick_engine()`)
    - Performance metrics: `research_reframe/decision.py` (`performance`)
    - Cost decomposition helper: `research_reframe/reconcile_v2.py` (`describe_costs`)
    - Daily RankIC helper: `research_reframe/ranking_v2.py` (`daily_ic`)

Hard constraints enforced:
    - NEVER reads test years (>= 2025-01-01) or sealed data (>= 2026-10-01).
    - No interpolation of missing prices, factors, or predictions.
    - Process RSS <= 5 GiB (monitored and asserted).
    - Descriptive only; no new hypothesis tests.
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
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from ...dataset import OUT, disk_check
from ...decision import performance
from ...decision_v2 import COMPONENTS, Policy, prepare_market, run_ledger as run_ledger_flat, segment_summary
from ...l5.probe.data import tree_rss_gib
from ...ranking_v2 import daily_ic
from ...reconcile_v2 import describe_costs

# Strict data boundary: pooled validation years 2022, 2023, 2024 (folds 2023/2024/2025).
FOLDS: tuple[int, ...] = (2023, 2024, 2025)
VAL_YEARS: tuple[int, ...] = (2022, 2023, 2024)
MAX_ALLOWED_DATE: dt.date = dt.date(2024, 12, 31)
PANEL_START_DATE: dt.date = dt.date(2020, 1, 2)
MAX_RSS_GIB: float = 5.0

PANEL_PATH: Path = OUT / "data" / "panel.parquet"
E0_PRED_DIR: Path = OUT / "l5" / "e0" / "results" / "predictions"
IMG_PRED_DIR: Path = OUT / "l5" / "img" / "results" / "predictions"
ATTEMPTS_PATH: Path = OUT / "research_log" / "attempts.jsonl"

R0_DIR: Path = OUT / "l6" / "r0"
RESULTS_DIR: Path = R0_DIR / "results"
REPORT_PATH: Path = R0_DIR / "REPORT.md"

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


def load_tick_engine():
    """Import and construct the project's canonical P0-1 tick-spread ledger engine.

    Source: `research_reframe/p0/p0_1_tick_cost.py:tick_engine()` wrapping
    `research_reframe/decision_v2.py` with `half_spread = max(5bp, 0.5 * 0.01 / open)`.
    """
    p0_dir = str(OUT / "p0")
    if p0_dir not in sys.path:
        sys.path.insert(0, p0_dir)
    from p0_1_tick_cost import tick_engine  # type: ignore[import-not-found]

    return tick_engine()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log_attempt(row: dict[str, Any]) -> None:
    record = {
        "trial_family": "l6_r0_backtest",
        "scope": "l6_r0",
        "experiment": "L6-R0",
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


def load_market_panel(start_date: dt.date = PANEL_START_DATE) -> pl.DataFrame:
    """Load strictly <= 2024-12-31 market columns from `panel.parquet` with predicate pushdown."""
    q = (
        pl.scan_parquet(PANEL_PATH)
        .filter((pl.col("date") >= pl.lit(start_date)) & (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE)))
        .select(MARKET_COLS)
    )
    mkt = q.collect(engine="streaming")
    max_d = mkt["date"].max()
    assert max_d is not None and max_d <= MAX_ALLOWED_DATE, f"Forbidden date read: {max_d}"
    return mkt


def load_validation_predictions() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Load frozen validation predictions for C0, C1 (C0+POS), and valid_ref across folds 2023/2024/2025."""
    c0_parts: list[pl.DataFrame] = []
    c1_parts: list[pl.DataFrame] = []
    ref_parts: list[pl.DataFrame] = []

    for f in FOLDS:
        c0 = pl.read_parquet(E0_PRED_DIR / f"fold{f}_C0.parquet")
        c1 = pl.read_parquet(IMG_PRED_DIR / f"fold{f}_POS.parquet")
        ref = pl.read_parquet(E0_PRED_DIR / f"fold{f}_valid_ref.parquet")

        assert c0["symbol"].equals(c1["symbol"]) and c0["date"].equals(c1["date"]), f"Key mismatch on fold {f}"
        assert c0["symbol"].equals(ref["symbol"]) and c0["date"].equals(ref["date"]), f"Ref mismatch on fold {f}"
        assert c0["date"].max() <= MAX_ALLOWED_DATE, f"C0 fold {f} exceeds {MAX_ALLOWED_DATE}"
        assert c1["date"].max() <= MAX_ALLOWED_DATE, f"C1 fold {f} exceeds {MAX_ALLOWED_DATE}"
        assert ref["date"].max() <= MAX_ALLOWED_DATE, f"REF fold {f} exceeds {MAX_ALLOWED_DATE}"
        assert c0["date"].dt.year().unique().to_list() == [f - 1]

        c0_parts.append(c0.with_columns(pl.lit(f).alias("fold")))
        c1_parts.append(c1.with_columns(pl.lit(f).alias("fold")))
        ref_parts.append(ref.with_columns(pl.lit(f).alias("fold")))

    c0_all = pl.concat(c0_parts, how="vertical")
    c1_all = pl.concat(c1_parts, how="vertical")
    ref_all = pl.concat(ref_parts, how="vertical")
    return c0_all, c1_all, ref_all


def compute_daily_ic_summary(
    c0: pl.DataFrame,
    c1: pl.DataFrame,
    ref: pl.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute descriptive daily Spearman IC per year (2022/2023/2024) and per stratum (ALL/S1/S2/S3)."""
    base = ref.select("symbol", "date", "day_id", "truth", "ex_open_limit").with_columns(
        c0["prediction"].alias("C0"),
        c1["prediction"].alias("C1"),
    )

    daily_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []

    for measure in ("ex_open_limit", "all"):
        sub = base.filter(pl.col("ex_open_limit")) if measure == "ex_open_limit" else base
        days = sub["day_id"].to_numpy()
        truth = sub["truth"].to_numpy()
        day_to_date = sub.select("day_id", "date").unique().sort("day_id")
        dmap = dict(zip(day_to_date["day_id"].to_list(), day_to_date["date"].to_list()))

        ic_map: dict[str, pd.DataFrame] = {}
        for model in ("C0", "C1"):
            di = daily_ic(days, sub[model].to_numpy(), truth).sort("day").to_pandas()
            di["date"] = pd.to_datetime([dmap[int(x)] for x in di["day"]])
            di["year"] = di["date"].dt.year
            di["model"] = model
            di["measure"] = measure
            ic_map[model] = di
            daily_frames.append(di)

        # Segments matching decision_v2.segment_summary + per-year breakdown
        merged = ic_map["C0"][["day", "date", "year", "n", "ic"]].merge(
            ic_map["C1"][["day", "ic"]],
            on="day",
            suffixes=("_C0", "_C1"),
        )
        slices: list[tuple[str, pd.DataFrame]] = [
            ("ALL", merged),
            ("S1", merged[merged["date"] < pd.Timestamp("2022-01-01")]),
            ("S2", merged[(merged["date"] >= pd.Timestamp("2022-01-01")) & (merged["date"] < pd.Timestamp("2024-01-01"))]),
            ("S3", merged[merged["date"] >= pd.Timestamp("2024-01-01")]),
            ("2022", merged[merged["year"] == 2022]),
            ("2023", merged[merged["year"] == 2023]),
            ("2024", merged[merged["year"] == 2024]),
        ]
        for period, z in slices:
            if len(z) == 0:
                summary_rows.append(
                    dict(
                        measure=measure,
                        period=period,
                        days=0,
                        mean_n=np.nan,
                        ic_C0=np.nan,
                        ic_std_C0=np.nan,
                        ic_C1=np.nan,
                        ic_std_C1=np.nan,
                        delta_ic=np.nan,
                        pos_day_rate_delta=np.nan,
                    )
                )
            else:
                diff = z["ic_C1"] - z["ic_C0"]
                summary_rows.append(
                    dict(
                        measure=measure,
                        period=period,
                        days=int(len(z)),
                        mean_n=float(z["n"].mean()),
                        ic_C0=float(z["ic_C0"].mean()),
                        ic_std_C0=float(z["ic_C0"].std(ddof=1)),
                        ic_C1=float(z["ic_C1"].mean()),
                        ic_std_C1=float(z["ic_C1"].std(ddof=1)),
                        delta_ic=float(diff.mean()),
                        pos_day_rate_delta=float((diff > 0).mean()),
                    )
                )

    return pd.DataFrame(summary_rows), pd.concat(daily_frames, ignore_index=True)


def summarize_daily_ledger(
    d: pd.DataFrame,
    strategy_name: str,
    capital: float,
    meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Summarize daily ledger across ALL, S1, S2, S3 (matching `decision_v2.segment_summary`) and per year."""
    d = d.copy()
    d["prev_nav"] = d["nav"].shift(1, fill_value=float(capital))
    d["one_way_daily_turnover"] = 0.5 * d["turnover_notional"] / d["prev_nav"].replace(0.0, np.nan)

    # Cross-check exact consistency with decision_v2.segment_summary on ALL/S1/S2/S3
    ref_segs = {r["segment"]: r for r in segment_summary(d, strategy_name)}

    slices: list[tuple[str, pd.DataFrame]] = [
        ("ALL", d),
        ("S1", d[d["date"] < pd.Timestamp("2022-01-01")]),
        ("S2", d[(d["date"] >= pd.Timestamp("2022-01-01")) & (d["date"] < pd.Timestamp("2024-01-01"))]),
        ("S3", d[d["date"] >= pd.Timestamp("2024-01-01")]),
        ("2022", d[d["date"].dt.year == 2022]),
        ("2023", d[d["date"].dt.year == 2023]),
        ("2024", d[d["date"].dt.year == 2024]),
    ]

    rows: list[dict[str, Any]] = []
    for seg, z in slices:
        perf = performance(z["return_"])
        if seg in ref_segs:
            for k in ("days", "annual_return", "max_drawdown", "sharpe", "cumulative"):
                v1, v2 = perf[k], ref_segs[seg][k]
                if pd.isna(v1) and pd.isna(v2):
                    continue
                assert abs(float(v1) - float(v2)) < 1e-12, (strategy_name, seg, k, v1, v2)

        orders = int(z["buys"].sum() + z["sells"].sum()) if len(z) else 0
        state = (
            "no_oos"
            if not len(z)
            else (
                "active"
                if orders
                else ("no_trades_cash_only" if z["positions"].max() == 0 else "no_trades_marked_holdings")
            )
        )
        daily_to = float(z["one_way_daily_turnover"].mean()) if len(z) else np.nan
        ann_to = float(daily_to * 252.0) if np.isfinite(daily_to) else np.nan
        rows.append(
            dict(
                strategy=strategy_name,
                segment=seg,
                **meta,
                **perf,
                one_way_daily_turnover=daily_to,
                annual_turnover=ann_to,
                status=state,
                orders=orders,
                start_nav=float(z["prev_nav"].iloc[0]) if len(z) else np.nan,
                end_nav=float(z["nav"].iloc[-1]) if len(z) else np.nan,
                mean_cash_weight=float((z["cash"] / z["nav"].replace(0.0, np.nan)).mean()) if len(z) else np.nan,
                mean_positions=float(z["positions"].mean()) if len(z) else np.nan,
                total_cost=float(z["cost"].sum()) if len(z) else 0.0,
                writeoff=float(z["writeoff"].sum()) if len(z) else 0.0,
                cost_drag_ann=float((z["cost"] / z["prev_nav"]).mean() * 252.0) if len(z) else np.nan,
            )
        )
    return rows


def run_r0() -> dict[str, Any]:
    """Execute full L6 R0 backtest comparison of C0 vs C1 (C0 + POS)."""
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    disk_check()

    code_hash = sha256_file(Path(__file__))
    cost_model_files = {
        "base_ledger": str(OUT / "decision_v2.py"),
        "base_ledger_sha256": sha256_file(OUT / "decision_v2.py"),
        "tick_cost_patch": str(OUT / "p0" / "p0_1_tick_cost.py"),
        "tick_cost_patch_sha256": sha256_file(OUT / "p0" / "p0_1_tick_cost.py"),
        "performance_helper": str(OUT / "decision.py"),
    }

    log_attempt(
        {
            "status": "started",
            "job": "l6_r0_c0_vs_c1_backtest",
            "code_sha256": code_hash,
            "cost_model_source": "research_reframe/decision_v2.py + research_reframe/p0/p0_1_tick_cost.py",
        }
    )

    mkt = load_market_panel(PANEL_START_DATE)
    c0_pred, c1_pred, ref_df = load_validation_predictions()
    prepared = prepare_market(mkt)
    tick_mod = load_tick_engine()

    rss_after_load = tree_rss_gib()
    assert rss_after_load <= MAX_RSS_GIB, f"RSS {rss_after_load:.2f} GiB exceeded {MAX_RSS_GIB} GiB"

    # 1. Daily IC per year and per stratum
    ic_summary, ic_daily = compute_daily_ic_summary(c0_pred, c1_pred, ref_df)
    ic_summary.to_csv(RESULTS_DIR / "r0_daily_ic_summary.csv", index=False)
    ic_daily.to_parquet(RESULTS_DIR / "r0_daily_ic_series.parquet", index=False, compression="zstd")

    # 2. Portfolio backtests (identical policy applied to C0 and C1)
    # Primary: N=50, H=5 single-portfolio buffer, open_limit buy block, lots=True, capital=1e6
    # Valuation: carry (primary) and stale20 (20-day writeoff sensitivity)
    # Cost basis: gross (costfree), net_tick (P0-1 canonical), net_flat5bp (decision_v2 unmodified)
    # Also run N=20 (carry, gross & net_tick) as descriptive concentration sensitivity, plus MarketEW_H5.
    model_preds: dict[str, pl.DataFrame] = {
        "C0": c0_pred.select("date", "symbol", "prediction"),
        "C1": c1_pred.select("date", "symbol", "prediction"),
    }

    specs: list[tuple[str, int, str, str]] = []
    for model in ("C0", "C1"):
        for val in ("carry", "stale20"):
            for basis in ("gross", "net_tick", "net_flat5bp"):
                specs.append((model, 50, val, basis))
        # Secondary N=20 sensitivity (carry, gross & net_tick)
        for basis in ("gross", "net_tick"):
            specs.append((model, 20, "carry", basis))

    return_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    daily_frames: list[pd.DataFrame] = []

    for model, n_hold, val, basis in specs:
        stale_days = None if val == "carry" else 20
        costfree = basis == "gross"
        policy = Policy(
            n=n_hold,
            h=5,
            structure="single",
            buffer=True,
            costfree=costfree,
            stale_days=stale_days,
            lots=True,
            block_opening_limit=True,
            capital=1e6,
        )
        run_fn = tick_mod.run_ledger if basis == "net_tick" else run_ledger_flat
        d, t, stats = run_fn(mkt, model_preds[model], policy, prepared, record=True)

        assert d["cash"].min() >= -1e-7 and d["nav"].min() >= 0.0
        assert d["date"].max() <= pd.Timestamp(MAX_ALLOWED_DATE)
        assert stats["max_cash_identity_error"] < 1e-4
        assert abs(stats["final_asset_pnl_identity_error"]) < 1e-4

        strat_name = f"{model}_H5_buffer_open_limit_N{n_hold}_{val}_{basis}"
        meta = dict(model=model, n=n_hold, valuation=val, cost_basis=basis)
        return_rows.extend(summarize_daily_ledger(d, strat_name, policy.capital, meta))

        cc = describe_costs(d, t, stats, strat_name)
        cc.update(
            first_ticket=policy.capital / n_hold,
            initial_portfolio_holdings=n_hold,
            review_sessions=5,
            buffer=True,
            lots=True,
            execution="open_limit",
            valuation=val,
            cost_basis=basis,
            model=model,
            n=n_hold,
            one_way_daily_turnover=float((0.5 * d["turnover_notional"] / d["nav"].shift(1, fill_value=policy.capital)).mean()),
            annual_turnover=float((0.5 * d["turnover_notional"] / d["nav"].shift(1, fill_value=policy.capital)).mean() * 252.0),
            terminal_unresolved_fraction=stats["terminal_no_positive_trade_value"] / max(stats["terminal_nav"], 1e-30),
            terminal_unpriced_fraction=stats["terminal_unpriced_value"] / max(stats["terminal_nav"], 1e-30),
        )
        cost_rows.append(cc)

        d_save = d.copy()
        d_save["strategy"] = strat_name
        daily_frames.append(d_save)

        rss_now = tree_rss_gib()
        assert rss_now <= MAX_RSS_GIB, f"RSS {rss_now:.2f} GiB exceeded {MAX_RSS_GIB} GiB"
        print(
            f"[R0] {strat_name}: days={len(d)} end_NAV={stats['terminal_nav']:,.2f} "
            f"trades={stats['trades']} unres={cc['terminal_unresolved_fraction']:.4f} RSS={rss_now:.2f}GiB",
            flush=True,
        )
        del t
        gc.collect()

    # 3. Equal-weight market reference (same 672 validation signal dates, exact portfolio_v2.py recipe)
    ew_pred = c0_pred.select("date", "symbol").with_columns(pl.lit(0.0).alias("prediction"))
    n_syms = int(mkt["symbol"].n_unique())
    for val in ("carry", "stale20"):
        stale_days = None if val == "carry" else 20
        ew_pol = Policy(
            n=n_syms,
            h=5,
            structure="single",
            costfree=True,
            stale_days=stale_days,
            block_opening_limit=True,
            capital=1e6,
        )
        d_ew, _, st_ew = run_ledger_flat(mkt, ew_pred, ew_pol, prepared, record=False)
        ew_name = f"MarketEW_H5_{val}"
        return_rows.extend(
            summarize_daily_ledger(
                d_ew,
                ew_name,
                ew_pol.capital,
                dict(model="MarketEW", n=n_syms, valuation=val, cost_basis="gross"),
            )
        )
        d_ew["strategy"] = ew_name
        daily_frames.append(d_ew)
        print(f"[R0] {ew_name}: days={len(d_ew)} end_NAV={st_ew['terminal_nav']:,.2f}", flush=True)

    returns_df = pd.DataFrame(return_rows)
    costs_df = pd.DataFrame(cost_rows)
    daily_df = pd.concat(daily_frames, ignore_index=True)

    returns_df.to_csv(RESULTS_DIR / "r0_returns.csv", index=False)
    costs_df.to_csv(RESULTS_DIR / "r0_costs.csv", index=False)
    daily_df.to_parquet(RESULTS_DIR / "r0_daily.parquet", index=False, compression="zstd")

    elapsed = time.perf_counter() - t0
    peak_rss = tree_rss_gib()

    # Compact summary for metadata & attempts.jsonl
    def _pick(model: str, val: str, basis: str, seg: str) -> dict[str, Any]:
        sub = returns_df[
            (returns_df["model"] == model)
            & (returns_df["n"] == 50)
            & (returns_df["valuation"] == val)
            & (returns_df["cost_basis"] == basis)
            & (returns_df["segment"] == seg)
        ].iloc[0]
        return {
            "days": int(sub["days"]),
            "annual_return": float(sub["annual_return"]),
            "max_drawdown": float(sub["max_drawdown"]),
            "sharpe": float(sub["sharpe"]),
            "annual_turnover": float(sub["annual_turnover"]),
            "cumulative": float(sub["cumulative"]),
        }

    summary = {
        "folds": list(FOLDS),
        "val_years": list(VAL_YEARS),
        "signal_days_per_year": 224,
        "signal_days_pooled": 672,
        "ledger_days_pooled": int(
            returns_df[(returns_df["model"] == "C0") & (returns_df["n"] == 50) & (returns_df["valuation"] == "carry") & (returns_df["cost_basis"] == "net_tick") & (returns_df["segment"] == "ALL")]["days"].iloc[0]
        ),
        "policy_primary": asdict(
            Policy(n=50, h=5, structure="single", buffer=True, costfree=False, stale_days=None, lots=True, block_opening_limit=True, capital=1e6)
        ),
        "cost_model_files": cost_model_files,
        "elapsed_seconds": round(elapsed, 2),
        "peak_rss_gib": round(peak_rss, 3),
        "primary_carry_ALL": {
            "C0_gross": _pick("C0", "carry", "gross", "ALL"),
            "C0_net_tick": _pick("C0", "carry", "net_tick", "ALL"),
            "C1_gross": _pick("C1", "carry", "gross", "ALL"),
            "C1_net_tick": _pick("C1", "carry", "net_tick", "ALL"),
        },
        "stale20_ALL": {
            "C0_gross": _pick("C0", "stale20", "gross", "ALL"),
            "C0_net_tick": _pick("C0", "stale20", "net_tick", "ALL"),
            "C1_gross": _pick("C1", "stale20", "gross", "ALL"),
            "C1_net_tick": _pick("C1", "stale20", "net_tick", "ALL"),
        },
    }
    (RESULTS_DIR / "r0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    log_attempt(
        {
            "status": "completed",
            "job": "l6_r0_c0_vs_c1_backtest",
            "code_sha256": code_hash,
            "cost_model_source": "research_reframe/decision_v2.py + research_reframe/p0/p0_1_tick_cost.py",
            "seconds": round(elapsed, 2),
            "peak_rss_gib": round(peak_rss, 3),
            "primary_carry_ALL": summary["primary_carry_ALL"],
            "stale20_ALL": summary["stale20_ALL"],
        }
    )
    disk_check()
    return summary


if __name__ == "__main__":
    res = run_r0()
    print(json.dumps(res["primary_carry_ALL"], indent=2))

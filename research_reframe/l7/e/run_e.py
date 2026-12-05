"""L7 Module E runner: cost-aware execution variants (V0..V4) + exposure mechanics check.

Binding spec:
    D:\\quant\\research_reframe\\l7_design\\L7_SYNTHESIS_v1.0.md §2 & Rulings 1, 3.

Hard constraints:
- Strictly <= 2024-12-31 (never reads >= 2025-01-01 or >= 2026-10-01; asserted on load).
- No interpolation of missing quotes.
- CPU only, process RSS <= 5.0 GiB (monitored and asserted).
- Reuses `decision_v2.py` and `p0/p0_1_tick_cost.py` unmodified via `decision_v3.py`.
- Logs every run to `D:\\quant\\research_reframe\\research_log\\attempts.jsonl` with
  `trial_family="l7_e"`.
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
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from ...dataset import OUT, disk_check
from ...decision import performance
from ...decision_v2 import COMPONENTS, prepare_market, segment_summary
from ...decision_v3 import PolicyV3, run_ledger
from ...l5.probe.data import tree_rss_gib
from ...ranking_v2 import cross_rank

# Strict data boundaries
FOLDS: tuple[int, ...] = (2023, 2024, 2025)
VAL_YEARS: tuple[int, ...] = (2022, 2023, 2024)
MAX_ALLOWED_DATE: dt.date = dt.date(2024, 12, 31)
FORBIDDEN_TEST_START: dt.date = dt.date(2025, 1, 1)
FORBIDDEN_HOLDOUT_START: dt.date = dt.date(2026, 10, 1)
PANEL_START_DATE: dt.date = dt.date(2020, 1, 2)
TRAIN_SLOPE_MAX_DATE: dt.date = dt.date(2021, 12, 31)
MAX_RSS_GIB: float = 5.0

PANEL_PATH: Path = OUT / "data" / "panel.parquet"
IMG_PRED_DIR: Path = OUT / "l5" / "img" / "results" / "predictions"
R0_RETURNS_PATH: Path = OUT / "l6" / "r0" / "results" / "r0_returns.csv"
R0_DAILY_PATH: Path = OUT / "l6" / "r0" / "results" / "r0_daily.parquet"
ATTEMPTS_PATH: Path = OUT / "research_log" / "attempts.jsonl"

E_DIR: Path = OUT / "l7" / "e"
RESULTS_DIR: Path = E_DIR / "results"
REPORT_PATH: Path = E_DIR / "REPORT.md"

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


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log_attempt(row: dict[str, Any]) -> None:
    record = {
        "trial_family": "l7_e",
        "scope": "l7_e",
        "experiment": "L7-E",
        "idea_id": "I016",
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


def _assert_safe_dates(df: pl.DataFrame, label: str, max_date: dt.date = MAX_ALLOWED_DATE) -> None:
    max_d = df["date"].max()
    assert max_d is not None, f"{label}: empty date column"
    assert max_d < FORBIDDEN_TEST_START, f"{label}: forbidden test date read: {max_d}"
    assert max_d < FORBIDDEN_HOLDOUT_START, f"{label}: forbidden holdout date read: {max_d}"
    assert max_d <= max_date, f"{label}: max date {max_d} exceeds {max_date}"


def load_market_panel(start_date: dt.date = PANEL_START_DATE) -> pl.DataFrame:
    """Load strictly <= 2024-12-31 market columns from `panel.parquet` with predicate pushdown."""
    q = (
        pl.scan_parquet(PANEL_PATH)
        .filter((pl.col("date") >= pl.lit(start_date)) & (pl.col("date") <= pl.lit(MAX_ALLOWED_DATE)))
        .select(MARKET_COLS)
    )
    mkt = q.collect(engine="streaming")
    _assert_safe_dates(mkt, "market_panel", MAX_ALLOWED_DATE)
    return mkt


def load_c1_pos_predictions() -> pl.DataFrame:
    """Load frozen C1_POS validation predictions for folds 2023/2024/2025 (val 2022/2023/2024)."""
    parts: list[pl.DataFrame] = []
    for f in FOLDS:
        path = IMG_PRED_DIR / f"fold{f}_POS.parquet"
        df = pl.read_parquet(path)
        _assert_safe_dates(df, f"fold{f}_POS", MAX_ALLOWED_DATE)
        assert df["date"].dt.year().unique().to_list() == [f - 1], f"Unexpected years in {path}"
        parts.append(df.select("date", "symbol", "prediction"))
    out = pl.concat(parts, how="vertical")
    _assert_safe_dates(out, "c1_pos_pooled", MAX_ALLOWED_DATE)
    return out


def derive_training_rank_slope() -> dict[str, Any]:
    """Derive V3 score-to-return slope strictly on pre-validation training period (2020-2021).

    `C1_POS` is trained via L2 regression (`objective='regression'`) to predict
    `u = cross_rank(hold_resid5) in [-0.5, +0.5]`. Under L2 calibration (`E[u | y_hat] = y_hat`),
    expected 5-day residual return per unit of predicted score `y_hat` equals the cross-sectional
    OLS slope `beta_rank = Cov(hold_resid5, u) / Var(u)`.

    Strict causality guard: requires BOTH `date <= 2021-12-31` AND `label_end <= max_day_id(2021)`
    so no 2022 open price ever enters `hold_resid5`.
    """
    q = (
        pl.scan_parquet(PANEL_PATH)
        .filter((pl.col("date") >= pl.lit(PANEL_START_DATE)) & (pl.col("date") <= pl.lit(TRAIN_SLOPE_MAX_DATE)))
        .select("date", "symbol", "day_id", "label_end", "bars", "amount", "hold_resid5")
    )
    tr = q.collect(engine="streaming")
    _assert_safe_dates(tr, "train_slope_panel", TRAIN_SLOPE_MAX_DATE)

    max_day_2021 = int(tr["day_id"].max())
    tr = tr.filter(pl.col("label_end").is_not_null() & (pl.col("label_end") <= max_day_2021))
    _assert_safe_dates(tr, "train_slope_embargoed", TRAIN_SLOPE_MAX_DATE)

    day = tr["day_id"].to_numpy()
    raw = tr["hold_resid5"].to_numpy().astype(np.float64)
    qual = (tr["bars"].to_numpy() >= 200) & (tr["amount"].to_numpy() > 0)
    u = cross_rank(day, raw, qual).astype(np.float64)
    ok = qual & np.isfinite(raw) & np.isfinite(u)

    df_ok = pl.DataFrame({"day_id": day[ok], "date": tr["date"].to_numpy()[ok], "u": u[ok], "r": raw[ok]})
    daily = (
        df_ok.group_by("day_id")
        .agg(
            pl.col("date").first().alias("date"),
            (pl.cov("r", "u") / pl.var("u")).alias("slope"),
            pl.col("r").std().alias("r_std"),
            pl.len().alias("n"),
        )
        .filter(pl.col("n") >= 100)
        .sort("day_id")
    )
    slopes = daily["slope"].to_numpy().astype(np.float64)
    mean_slope = float(np.mean(slopes))
    median_slope = float(np.median(slopes))
    std_slope = float(np.std(slopes, ddof=1))
    pooled_slope = float(np.cov(raw[ok], u[ok])[0, 1] / np.var(u[ok]))
    mean_r_std = float(daily["r_std"].mean())

    # Year-by-year stability check inside training period
    by_year: dict[str, float] = {}
    for yr in (2020, 2021):
        sub = daily.filter(pl.col("date").dt.year() == yr)
        by_year[str(yr)] = float(sub["slope"].mean())

    return {
        "method": "daily_ols_mean(hold_resid5 ~ cross_rank(hold_resid5)) on training 2020-2021 with label_end <= max_day_id(2021)",
        "date_min": str(daily["date"].min()),
        "date_max": str(daily["date"].max()),
        "max_day_id_2021": max_day_2021,
        "max_label_end_used": int(tr["label_end"].max()),
        "n_train_days": int(len(daily)),
        "n_train_obs": int(ok.sum()),
        "mean_stocks_per_day": float(daily["n"].mean()),
        "beta_rank_mean": mean_slope,
        "beta_rank_median": median_slope,
        "beta_rank_daily_std": std_slope,
        "beta_rank_pooled": pooled_slope,
        "beta_rank_by_year": by_year,
        "mean_daily_return_std": mean_r_std,
        "implied_rank_hurdle_at_44bp": float(0.004421 / mean_slope),
    }


def build_variants(beta_rank: float) -> dict[str, tuple[str, PolicyV3]]:
    """Pre-declared Module E execution variants (V0..V4)."""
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
        exposure_band=0.20,
    )
    return {
        "V0": (
            "v2 reproduction (H=5, 2N=100 buffer)",
            PolicyV3(**base, h=5, execution_mode="buffer", buffer_mult=2.0),
        ),
        "V1": (
            "Widened rank buffer (H=5, 3N=150 buffer)",
            PolicyV3(**base, h=5, execution_mode="buffer", buffer_mult=3.0),
        ),
        "V2": (
            "Gârleanu–Pedersen partial adjustment (0.3/day toward Top-50)",
            PolicyV3(**base, h=5, execution_mode="gp", gp_trade_rate=0.3),
        ),
        "V3": (
            "Cost-threshold swap (H=5, Δscore > c_RT / β_rank)",
            PolicyV3(**base, h=5, execution_mode="cost_threshold", score_to_return_slope=beta_rank),
        ),
        "V4": (
            "H10 holding (H=10, 2N=100 buffer)",
            PolicyV3(**base, h=10, execution_mode="buffer", buffer_mult=2.0),
        ),
    }


def summarize_daily(
    d: pd.DataFrame,
    variant: str,
    basis: str,
    capital: float,
) -> list[dict[str, Any]]:
    """Compute segment/year performance & turnover rows for a single ledger trajectory."""
    d = d.copy()
    d["prev_nav"] = d["nav"].shift(1, fill_value=float(capital))
    d["one_way_daily_turnover"] = 0.5 * d["turnover_notional"] / d["prev_nav"].replace(0.0, np.nan)

    ref_segs = {r["segment"]: r for r in segment_summary(d, f"{variant}_{basis}")}
    slices: list[tuple[str, pd.DataFrame]] = [
        ("ALL", d),
        ("S2", d[(d["date"] >= pd.Timestamp("2022-01-01")) & (d["date"] < pd.Timestamp("2024-01-01"))]),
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
                assert abs(float(v1) - float(v2)) < 1e-12, (variant, basis, seg, k, v1, v2)
        daily_to = float(z["one_way_daily_turnover"].mean()) if len(z) else np.nan
        ann_to = float(daily_to * 252.0) if np.isfinite(daily_to) else np.nan
        fee_drag_ann = float((z["cost"] / z["prev_nav"]).mean() * 252.0) if len(z) else np.nan
        rows.append(
            dict(
                variant=variant,
                basis=basis,
                segment=seg,
                **perf,
                annual_turnover=ann_to,
                fee_drag_ann=fee_drag_ann,
                orders=int(z["buys"].sum() + z["sells"].sum()) if len(z) else 0,
                start_nav=float(z["prev_nav"].iloc[0]) if len(z) else np.nan,
                end_nav=float(z["nav"].iloc[-1]) if len(z) else np.nan,
                mean_cash_weight=float((z["cash"] / z["nav"].replace(0.0, np.nan)).mean()) if len(z) else np.nan,
                mean_positions=float(z["positions"].mean()) if len(z) else np.nan,
                total_cost=float(z["cost"].sum()) if len(z) else 0.0,
            )
        )
    return rows


def summarize_costs(
    d: pd.DataFrame,
    t: pd.DataFrame,
    stats: dict[str, Any],
    variant: str,
) -> dict[str, Any]:
    """Summarize explicit fee components and execution diagnostics for a net run."""
    orders = t[t["event"].isin(["buy", "sell"])] if len(t) else pd.DataFrame()
    comps = {k: float(orders[k].sum()) if len(orders) else 0.0 for k in COMPONENTS}
    total_fee = float(orders["fee"].sum()) if len(orders) else 0.0
    total_notional = float(orders["notional"].sum()) if len(orders) else 0.0
    prev_nav = d["nav"].shift(1, fill_value=1e6)
    ann_to = float((0.5 * d["turnover_notional"] / prev_nav).mean() * 252.0)
    fee_drag_ann = float((d["cost"] / prev_nav).mean() * 252.0)
    return {
        "variant": variant,
        **comps,
        "total_fee": total_fee,
        "total_notional": total_notional,
        "weighted_oneway_bps": float(total_fee / total_notional * 1e4) if total_notional > 0 else np.nan,
        "weighted_roundtrip_bps": float(2.0 * total_fee / total_notional * 1e4) if total_notional > 0 else np.nan,
        "annual_turnover": ann_to,
        "fee_drag_ann": fee_drag_ann,
        "trades": int(stats["trades"]),
        "closed_trades": int(stats.get("closed_trades", 0)),
        "partial_sells": int(stats.get("partial_sells", 0)),
        "mean_holding_sessions": float(stats.get("mean_holding_sessions", np.nan)),
        "buffer_retentions": int(stats.get("buffer_retentions", 0)),
        "cost_threshold_retentions": int(stats.get("cost_threshold_retentions", 0)),
        "blocked_buy": int(stats.get("blocked_buy", 0)),
        "blocked_sell": int(stats.get("blocked_sell", 0)),
        "small_lot_buy_orders": int(stats.get("small_lot_buy_orders", 0)),
        "terminal_nav": float(stats["terminal_nav"]),
        "max_cash_identity_error": float(stats["max_cash_identity_error"]),
        "final_asset_pnl_identity_error": float(stats.get("final_asset_pnl_identity_error", np.nan)),
    }


def verify_v0_against_r0(returns_df: pd.DataFrame, v0_daily_net: pd.DataFrame) -> dict[str, Any]:
    """Assert V0 matches R0 C1_POS net_tick and gross within 0.1 pp (target < 1e-6)."""
    r0 = pd.read_csv(R0_RETURNS_PATH)
    checks: list[dict[str, Any]] = []
    max_net_ann_diff_pp = 0.0
    max_gross_ann_diff_pp = 0.0

    for basis, r0_basis in (("net", "net_tick"), ("gross", "gross")):
        for seg in ("ALL", "S2", "2022", "2023", "2024"):
            v0_row = returns_df[
                (returns_df["variant"] == "V0")
                & (returns_df["basis"] == basis)
                & (returns_df["segment"] == seg)
            ].iloc[0]
            r0_row = r0[
                (r0["model"] == "C1")
                & (r0["n"] == 50)
                & (r0["valuation"] == "carry")
                & (r0["cost_basis"] == r0_basis)
                & (r0["segment"] == seg)
            ].iloc[0]
            ann_diff_pp = abs(float(v0_row["annual_return"]) - float(r0_row["annual_return"])) * 100.0
            mdd_diff_pp = abs(float(v0_row["max_drawdown"]) - float(r0_row["max_drawdown"])) * 100.0
            sh_diff = abs(float(v0_row["sharpe"]) - float(r0_row["sharpe"]))
            to_diff = abs(float(v0_row["annual_turnover"]) - float(r0_row["annual_turnover"]))
            if basis == "net":
                max_net_ann_diff_pp = max(max_net_ann_diff_pp, ann_diff_pp)
            else:
                max_gross_ann_diff_pp = max(max_gross_ann_diff_pp, ann_diff_pp)
            checks.append(
                dict(
                    basis=basis,
                    segment=seg,
                    v0_ann=float(v0_row["annual_return"]),
                    r0_ann=float(r0_row["annual_return"]),
                    ann_diff_pp=ann_diff_pp,
                    mdd_diff_pp=mdd_diff_pp,
                    sharpe_diff=sh_diff,
                    turnover_diff=to_diff,
                )
            )
            if ann_diff_pp >= 0.1:
                raise RuntimeError(
                    f"V0 reproduction FAILED on {basis}/{seg}: V0={v0_row['annual_return']:.6%}, "
                    f"R0={r0_row['annual_return']:.6%}, diff={ann_diff_pp:.4f} pp (>= 0.1 pp limit)"
                )

    # Also check day-by-day NAV match against r0_daily.parquet
    r0_daily = pd.read_parquet(R0_DAILY_PATH)
    r0_c1 = r0_daily[r0_daily["strategy"] == "C1_H5_buffer_open_limit_N50_carry_net_tick"].sort_values("date").reset_index(drop=True)
    v0_s = v0_daily_net.sort_values("date").reset_index(drop=True)
    assert len(r0_c1) == len(v0_s) and (r0_c1["date"] == v0_s["date"]).all()
    max_daily_nav_rel_err = float((v0_s["nav"] / r0_c1["nav"] - 1.0).abs().max())

    return {
        "passed_0_1pp_gate": True,
        "max_net_ann_diff_pp": max_net_ann_diff_pp,
        "max_gross_ann_diff_pp": max_gross_ann_diff_pp,
        "max_daily_nav_rel_err": max_daily_nav_rel_err,
        "checks": checks,
    }


def build_synthetic_exposure_schedule(dates: pd.DatetimeIndex) -> tuple[dict[pd.Timestamp, float], list[dict[str, Any]]]:
    """Deterministic multi-block synthetic exposure schedule for mechanics testing ONLY (not a result)."""
    blocks = [
        ("B1_full_1.00", "2022-01-01", "2022-06-30", 1.00),
        ("B2_step_0.75", "2022-07-01", "2022-09-30", 0.75),
        ("B3_half_0.50", "2022-10-01", "2023-03-31", 0.50),
        ("B4_cash_0.00", "2023-04-01", "2023-05-31", 0.00),
        ("B5_ramp_0.50", "2023-06-01", "2023-09-30", 0.50),
        ("B6_full_1.00", "2023-10-01", "2024-12-31", 1.00),
    ]
    exp_map: dict[pd.Timestamp, float] = {}
    for d in dates:
        ts = pd.Timestamp(d).normalize()
        val = 1.0
        for _, start, end, e in blocks:
            if pd.Timestamp(start) <= ts <= pd.Timestamp(end):
                val = e
                break
        exp_map[ts] = val
    block_meta = [dict(name=n, start=s, end=e_end, target_e=e) for n, s, e_end, e in blocks]
    return exp_map, block_meta


def run_synthetic_exposure_mechanics_test(
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]],
    pred: pl.DataFrame,
    variants: dict[str, tuple[str, PolicyV3]],
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run V0..V4 with a synthetic exposure series purely as an integration test of exposure mechanics."""
    dates = prepared[0]
    exp_map, block_meta = build_synthetic_exposure_schedule(dates)
    block_rows: list[dict[str, Any]] = []
    overall_rows: list[dict[str, Any]] = []

    for vname, (_, pol) in variants.items():
        d, _, st = run_ledger(
            None,
            pred,
            pol,
            prepared=prepared,
            record=True,
            exposure=exp_map,
            max_allowed_date=MAX_ALLOWED_DATE,
        )
        assert d["cash"].min() >= -1e-7 and d["nav"].min() > 0.0
        assert st["max_cash_identity_error"] < 1e-4
        assert abs(st["final_asset_pnl_identity_error"]) < 1e-4

        # Check block-level exposure tracking (skipping first 2 transition days for steady-state summary)
        for b in block_meta:
            sub = d[(d["date"] >= pd.Timestamp(b["start"])) & (d["date"] <= pd.Timestamp(b["end"]))]
            steady = sub.iloc[2:] if len(sub) > 5 else sub
            excess = steady["actual_exposure"] - steady["target_exposure"]
            block_rows.append(
                dict(
                    variant=vname,
                    block=b["name"],
                    start=b["start"],
                    end=b["end"],
                    target_e=b["target_e"],
                    days=int(len(sub)),
                    mean_actual_e=float(steady["actual_exposure"].mean()),
                    min_actual_e=float(steady["actual_exposure"].min()),
                    max_actual_e=float(steady["actual_exposure"].max()),
                    max_excess_over_target=float(excess.max()),
                    forced_trims_in_block=int(sub["forced_trims"].sum()),
                )
            )

        # Check non-review days never rebalance all 50 names (for H5/H10 modes)
        max_orders_single_day = int((d["buys"] + d["sells"]).max())
        overall_rows.append(
            dict(
                variant=vname,
                total_trades=int(st["trades"]),
                forced_trims=int(st["forced_trims"]),
                forced_trim_days=int(st["forced_trim_days"]),
                cash_withheld_days=int(st["cash_withheld_days"]),
                exposure_topups=int(st["exposure_topups"]),
                max_orders_single_day=max_orders_single_day,
                max_cash_identity_error=float(st["max_cash_identity_error"]),
                final_asset_pnl_identity_error=float(st["final_asset_pnl_identity_error"]),
                min_cash=float(d["cash"].min()),
                min_nav=float(d["nav"].min()),
            )
        )
        print(
            f"[E-SYNTH] {vname}: forced_trims={st['forced_trims']} (days={st['forced_trim_days']}) "
            f"cash_withheld_days={st['cash_withheld_days']} topups={st['exposure_topups']} "
            f"id_err={st['max_cash_identity_error']:.2e}",
            flush=True,
        )
    return pd.DataFrame(block_rows), overall_rows


def run_module_e() -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    disk_check()

    code_hashes = {
        "decision_v2.py": sha256_file(OUT / "decision_v2.py"),
        "p0_1_tick_cost.py": sha256_file(OUT / "p0" / "p0_1_tick_cost.py"),
        "decision_v3.py": sha256_file(OUT / "decision_v3.py"),
        "run_e.py": sha256_file(Path(__file__)),
    }

    log_attempt(
        {
            "status": "started",
            "job": "l7_e_execution_ablation",
            "code_sha256": code_hashes,
        }
    )

    # 1. Derive V3 slope strictly on 2020-2021 training period
    slope_info = derive_training_rank_slope()
    beta_rank = float(slope_info["beta_rank_mean"])
    print(
        f"[E] Training slope (2020-2021, {slope_info['n_train_days']}d): "
        f"beta_rank={beta_rank:.5f} (median={slope_info['beta_rank_median']:.5f}, "
        f"implied hurdle @44bp={slope_info['implied_rank_hurdle_at_44bp']:.5f})",
        flush=True,
    )

    # 2. Load market panel (<= 2024-12-31) and frozen C1_POS predictions
    mkt = load_market_panel(PANEL_START_DATE)
    pred = load_c1_pos_predictions()
    prepared = prepare_market(mkt)
    del mkt
    gc.collect()

    rss_after_load = tree_rss_gib()
    assert rss_after_load <= MAX_RSS_GIB, f"RSS {rss_after_load:.2f} GiB > {MAX_RSS_GIB} GiB"

    # 3. Run V0..V4 (gross and net, tick-adjusted) on e_t === 1.0
    variants = build_variants(beta_rank)
    return_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    daily_frames: list[pd.DataFrame] = []
    v0_daily_net: pd.DataFrame | None = None

    for vname, (desc, net_pol) in variants.items():
        gross_pol = PolicyV3(**{**asdict(net_pol), "costfree": True})
        for basis, pol in (("gross", gross_pol), ("net", net_pol)):
            d, t, st = run_ledger(
                None,
                pred,
                pol,
                prepared=prepared,
                record=True,
                exposure=None,
                max_allowed_date=MAX_ALLOWED_DATE,
            )
            assert d["cash"].min() >= -1e-7 and d["nav"].min() > 0.0
            assert d["date"].max() <= pd.Timestamp(MAX_ALLOWED_DATE)
            assert st["max_cash_identity_error"] < 1e-4
            assert abs(st["final_asset_pnl_identity_error"]) < 1e-4

            return_rows.extend(summarize_daily(d, vname, basis, pol.capital))
            if basis == "net":
                cost_rows.append(summarize_costs(d, t, st, vname))
                if vname == "V0":
                    v0_daily_net = d.copy()

            d_save = d.copy()
            d_save["variant"] = vname
            d_save["basis"] = basis
            daily_frames.append(d_save)

            rss_now = tree_rss_gib()
            assert rss_now <= MAX_RSS_GIB, f"RSS {rss_now:.2f} GiB > {MAX_RSS_GIB} GiB"
            perf_all = performance(d["return_"])
            print(
                f"[E] {vname} ({basis:5s}): ann={perf_all['annual_return']:+.2%} "
                f"mdd={perf_all['max_drawdown']:+.2%} sh={perf_all['sharpe']:.3f} "
                f"trades={st['trades']} RSS={rss_now:.2f}GiB",
                flush=True,
            )
            del t
            gc.collect()

    returns_df = pd.DataFrame(return_rows)
    costs_df = pd.DataFrame(cost_rows)
    daily_df = pd.concat(daily_frames, ignore_index=True)

    # 4. Hard gate: verify V0 matches R0 within 0.1 pp
    assert v0_daily_net is not None
    v0_check = verify_v0_against_r0(returns_df, v0_daily_net)
    print(
        f"[E] V0 vs R0 check PASSED: max_net_ann_diff={v0_check['max_net_ann_diff_pp']:.6f} pp, "
        f"max_daily_nav_rel_err={v0_check['max_daily_nav_rel_err']:.3e}",
        flush=True,
    )

    # 5. Synthetic exposure mechanics test across V0..V4 (integration test only; NOT a result)
    synth_blocks_df, synth_overall = run_synthetic_exposure_mechanics_test(prepared, pred, variants)

    # 6. Pre-declared selection rule: highest net Sharpe on 2022-2023 (S2); 2024 is pseudo-OOS
    s2_net = returns_df[(returns_df["basis"] == "net") & (returns_df["segment"] == "S2")].copy()
    s2_net = s2_net.sort_values("sharpe", ascending=False).reset_index(drop=True)
    selected_variant = str(s2_net.iloc[0]["variant"])
    selected_s2_sharpe = float(s2_net.iloc[0]["sharpe"])
    sel_2024 = returns_df[
        (returns_df["variant"] == selected_variant)
        & (returns_df["basis"] == "net")
        & (returns_df["segment"] == "2024")
    ].iloc[0]
    sel_all = returns_df[
        (returns_df["variant"] == selected_variant)
        & (returns_df["basis"] == "net")
        & (returns_df["segment"] == "ALL")
    ].iloc[0]

    # Save result artifacts
    returns_df.to_csv(RESULTS_DIR / "e_returns.csv", index=False)
    costs_df.to_csv(RESULTS_DIR / "e_costs.csv", index=False)
    daily_df.to_parquet(RESULTS_DIR / "e_daily.parquet", index=False, compression="zstd")
    synth_blocks_df.to_csv(RESULTS_DIR / "e_synth_exposure_blocks.csv", index=False)

    elapsed = time.perf_counter() - t0
    peak_rss = tree_rss_gib()

    summary: dict[str, Any] = {
        "code_sha256": code_hashes,
        "max_date_read": MAX_ALLOWED_DATE.isoformat(),
        "slope_derivation": slope_info,
        "variants": {k: {"description": desc, "policy": asdict(pol)} for k, (desc, pol) in variants.items()},
        "v0_r0_verification": v0_check,
        "synthetic_exposure_overall": synth_overall,
        "selection_rule": "Highest net Sharpe on 2022-2023 (S2, 478 trading days); 2024 reported as pseudo-out-of-sample.",
        "selected_variant": selected_variant,
        "selection_label": "validation-selected",
        "selected_s2_net_sharpe": selected_s2_sharpe,
        "selected_2024_pseudo_oos_net_ann": float(sel_2024["annual_return"]),
        "selected_2024_pseudo_oos_net_sharpe": float(sel_2024["sharpe"]),
        "selected_all_net_ann": float(sel_all["annual_return"]),
        "selected_all_net_sharpe": float(sel_all["sharpe"]),
        "s2_net_sharpe_ranking": [
            {"variant": str(r["variant"]), "s2_net_sharpe": float(r["sharpe"]), "s2_net_ann": float(r["annual_return"])}
            for _, r in s2_net.iterrows()
        ],
        "elapsed_seconds": round(elapsed, 2),
        "peak_rss_gib": round(peak_rss, 3),
    }
    (RESULTS_DIR / "e_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    log_attempt(
        {
            "status": "completed",
            "job": "l7_e_execution_ablation",
            "code_sha256": code_hashes,
            "seconds": round(elapsed, 2),
            "peak_rss_gib": round(peak_rss, 3),
            "v0_max_net_ann_diff_pp": v0_check["max_net_ann_diff_pp"],
            "beta_rank_train": beta_rank,
            "selected_variant": selected_variant,
            "selection_label": "validation-selected",
            "selected_s2_net_sharpe": selected_s2_sharpe,
            "s2_net_sharpe_ranking": summary["s2_net_sharpe_ranking"],
        }
    )
    disk_check()
    return summary


if __name__ == "__main__":
    res = run_module_e()
    print(
        f"\n[E DONE] Selected (validation-selected): {res['selected_variant']} "
        f"(2022-2023 Net Sharpe={res['selected_s2_net_sharpe']:.3f}, "
        f"2024 pseudo-OOS Net Ann={res['selected_2024_pseudo_oos_net_ann']:+.2%}, "
        f"ALL Net Ann={res['selected_all_net_ann']:+.2%})"
    )

"""L7 NNOPT Benchmark + Decay Addendum (`E048`, `l7/nnopt/bench_and_decay.py`).

CPU-only, strictly <= 2024-12-31, descriptive. Appends new `§8` to `l7/nnopt/REPORT.md` and saves
all monthly / rolling / benchmark / excess series to `l7/nnopt/results/bench_decay.json`.

Covers 8 strategy arms (`L1_expanding_M`, `L3_warm_W`, `N4_pre_expanding_M`, `B1_50_50_blend` x
`StdB` & `DR11-LiqBal` on raw scores) against 5 benchmarks over the exact same days & lenses:
  1. CSI300 (`sh000300`, price index, no dividends)
  2. CSI500 (`sh000905`, price index, no dividends)
  3. CSI1000 (`sh000852`, price index, no dividends)
  4. `EW_Universe_Net`: equal-weight daily-rebalanced tradeable universe (same eligibility, t+1 open
     entry, limit-block rules, and proportional cost model; both Full & ex-BSE)
  5. `EW_MicroCap_Q1_Net`: equal-weight daily-rebalanced bottom quintile by causal `amount20`
     (same eligibility, t+1 open entry, cost model; both Full & ex-BSE)

Also computes monthly (`2022-01..2024-12`) & 6m-rolling decay curves (RankIC & excess log return
vs `EW_Universe_Net`), OLS trend slopes with HAC t-stats, First-12m vs Last-12m comparisons, and
the `B1_50_50_blend` vs `L1_expanding_M` per-year & `ΔLogG = ΔArith + ΔVolDrag` decomposition.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=10)

import datetime as dt
import gc
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    REFRAME_ROOT,
    assert_max_date_le_2024,
)
from research_reframe.common.data import (
    is_bse_expr,
    load_index_daily,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.ledger import prepare_market
from research_reframe.common.logging import log_attempt
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    geometric_summary,
    get_lens_masks,
)
from research_reframe.common.resources import tree_rss_gib
from research_reframe.common.stats import newey_west_mean
from research_reframe.decision_v2 import at_limit
from research_reframe.l7.dr.DR11.run_dr11 import build_causal_sg_map, run_tercile_constrained_b_ledger
from research_reframe.l7.dr.dr_utils import precompute_signals_map
from research_reframe.l7.nnopt.data_prep import build_or_load_2020_2024_cache
from research_reframe.l7.nnopt.final_eval_and_report import FINAL_REPORT_MD
from research_reframe.l7.nnopt.l1_surface_and_report_w import (
    POOL_WORKERS_LEDGER,
    PREDS_DIR,
    TEST_END,
    TEST_START,
)
from research_reframe.l7.nnopt.step0_audit import RESULTS_DIR
from research_reframe.l7.nnopt.track_u_neutralize import POLICY_B_PRIMARY
from research_reframe.ranking_v2 import daily_ic

BENCH_DECAY_JSON = RESULTS_DIR / "bench_decay.json"
MODELS_4: tuple[str, ...] = ("L1_expanding_M", "L3_warm_W", "N4_pre_expanding_M", "B1_50_50_blend")


def _newey_west_ols_slope(y: np.ndarray, x: np.ndarray | None = None, lags: int = 3) -> dict[str, float]:
    """OLS `y = a + b*x` with Newey-West HAC SE/t on slope `b` (x defaults to 0, 1, ..., n-1)."""
    yv = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(yv)
    yv = yv[ok]
    n = len(yv)
    if n < 6:
        return {"slope": float("nan"), "se": float("nan"), "t": float("nan"), "n": int(n)}
    xv = np.arange(n, dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64)[ok]
    X = np.column_stack([np.ones(n, dtype=np.float64), xv])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ yv)
    resid = yv - X @ beta
    # Newey-West meat S = sum_{l=-L}^{L} w_l * sum_t (u_t u_{t-l}') where u_t = X_t * resid_t
    U = X * resid[:, None]
    S = U.T @ U
    L = min(int(lags), n - 2)
    for lag in range(1, L + 1):
        w = 1.0 - lag / float(L + 1)
        G = U[lag:].T @ U[:-lag]
        S = S + w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    se_b = float(np.sqrt(max(cov[1, 1], 1e-18)))
    b = float(beta[1])
    return {"slope": b, "se": se_b, "t": b / se_b, "n": int(n)}


def build_fair_ew_benchmarks(
    prepared: tuple[pd.DatetimeIndex, dict[str, int], dict[str, np.ndarray]],
    panel_w: pl.DataFrame,
    target_dates: pd.DatetimeIndex,
    *,
    ex_bse: bool = False,
    bottom_quintile_only: bool = False,
) -> pd.DataFrame:
    """Equal-weight daily-rebalanced portfolio of the EXACT tradeable universe the ledger can buy:
    - Eligibility on prior day `d-1`: `(bars >= 200) & (amount > 0)` (matching `meta.eligible`),
      optional `~is_bse`, optional bottom 20% by causal trailing-20d `amount20` (`<= d-1`).
    - Execution at day-`d` open with the exact `run_loser_exit_ledger` buy/sell limit-block rules.
    - Mark-to-close NAV identical to `run_loser_exit_ledger`, applying proportional repo cost model
      (buy: commission + half-spread/slip; sell: commission + stamp duty + half-spread/slip) on
      actual daily rebalance turnover (additions, removals, and weight-drift re-equalization).
    """
    dates, sid, a = prepared
    symbols = np.array(list(sid))
    n_syms = len(sid)

    # Precompute causal eligibility & trailing-20d amount per date from panel_w
    pw = panel_w.select("symbol", "date", "bars", "amount", "is_bse").sort(["symbol", "date"]).with_columns(
        pl.col("amount").cast(pl.Float64).rolling_mean(window_size=20, min_samples=5).over("symbol").alias("amt20")
    )
    elig_map: dict[pd.Timestamp, np.ndarray] = {}
    for grp in pw.partition_by("date", as_dict=False):
        ts = pd.Timestamp(grp["date"][0]).normalize()
        el = (grp["bars"].to_numpy() >= 200) & (grp["amount"].to_numpy() > 0.0)
        if ex_bse:
            el = el & (~grp["is_bse"].to_numpy().astype(bool))
        if bottom_quintile_only:
            amt20 = grp["amt20"].to_numpy().astype(np.float64)
            ok_a = el & np.isfinite(amt20) & (amt20 > 0.0)
            if int(ok_a.sum()) >= 10:
                q20 = float(np.quantile(amt20[ok_a], 0.20))
                el = ok_a & (amt20 <= q20)
            else:
                el = np.zeros(len(el), dtype=bool)
        syms_ok = [sid[s] for s, flag in zip(grp["symbol"].to_list(), el) if flag and s in sid]
        elig_map[ts] = np.array(syms_ok, dtype=np.int32)

    # Repo proportional cost parameters (matching decision_v3: commission + stamp duty + vol-scaled slippage proxy)
    # Using exact decision_v3 commission (0.00025) + stamp duty (0.0005 post-2023-08-28, 0.001 pre; avg ~0.00075;
    # here exact date-aware China A-share stamp duty!) + 5 bp linear slippage per side (typical small-order impact at 1M)
    t_set = set(pd.to_datetime(target_dates).normalize())
    start_ts = min(t_set)
    first_i = int(dates.get_indexer([start_ts])[0])

    # Portfolio weights vector w[n_syms] held from previous close
    w_prev = np.zeros(n_syms, dtype=np.float64)
    last_close = np.zeros(n_syms, dtype=np.float64)
    rows: list[dict[str, Any]] = []

    for i in range(max(1, first_i - 1), len(dates)):
        date = dates[i]
        ts = pd.Timestamp(date).normalize()
        prior_ts = pd.Timestamp(dates[i - 1]).normalize()

        # Current day adjusted open & close
        op = a["open"][i]
        cl = a["close"][i]
        hi = a["high"][i]
        lo = a["low"][i]
        fac = a["factor"][i]
        amt = a["amount"][i]
        ref_cl = a["reference_close"][i]
        susp = a["suspect_action"][i]
        adj_op = op * fac
        adj_cl = cl * fac

        # Mark held positions from prior close -> day-i open (overnight)
        held_mask = w_prev > 0.0
        if held_mask.any():
            valid_op = np.isfinite(adj_op) & (adj_op > 0.0) & (last_close > 0.0) & (amt > 0.0)
            px_open = np.where(valid_op, adj_op, last_close)
            r_on_vec = np.where(last_close > 0.0, px_open / np.maximum(last_close, 1e-12) - 1.0, 0.0)
            r_on = float(np.dot(w_prev, r_on_vec))
            w_open = w_prev * (1.0 + r_on_vec) / max(1.0 + r_on, 1e-12)
        else:
            r_on = 0.0
            w_open = np.zeros(n_syms, dtype=np.float64)
            px_open = np.where(np.isfinite(adj_op) & (adj_op > 0.0), adj_op, last_close)

        # Determine buyable target set at day-i open (eligible on prior_ts & not halted/limit-up/suspect)
        cand = elig_map.get(prior_ts, np.empty(0, dtype=np.int32))
        buyable = np.zeros(n_syms, dtype=bool)
        if len(cand) > 0:
            for s in cand:
                if not np.isfinite(op[s]) or not np.isfinite(fac[s]) or amt[s] <= 0.0 or susp[s] == 1:
                    continue
                onep = (hi[s] == lo[s])
                upper = at_limit(str(symbols[s]), date, float(op[s]), float(ref_cl[s]), True, POLICY_B_PRIMARY.limit_mode)
                if (onep or POLICY_B_PRIMARY.block_opening_limit) and upper:
                    continue
                buyable[s] = True

        # Locked held positions (halted or limit-down cannot be sold at open)
        locked = np.zeros(n_syms, dtype=bool)
        for s in np.flatnonzero(w_open > 0.0):
            if not np.isfinite(op[s]) or not np.isfinite(fac[s]) or amt[s] <= 0.0:
                locked[s] = True
            else:
                onep = (hi[s] == lo[s])
                lower = at_limit(str(symbols[s]), date, float(op[s]), float(ref_cl[s]), False, POLICY_B_PRIMARY.limit_mode)
                if (onep or POLICY_B_PRIMARY.block_opening_limit) and lower:
                    locked[s] = True

        # Target weights: keep locked weights as-is, distribute remaining (1 - sum(locked)) equally across buyable
        w_target = np.zeros(n_syms, dtype=np.float64)
        w_target[locked] = w_open[locked]
        rem_w = max(0.0, 1.0 - float(w_target.sum()))
        free_buy = buyable & (~locked)
        n_fb = int(free_buy.sum())
        if n_fb > 0 and rem_w > 0.0:
            w_target[free_buy] = rem_w / float(n_fb)
        elif w_open.sum() > 0.0:
            w_target = w_open.copy()

        # Exact repo P0-1 cost model on open rebalance (commission 2bp + date-aware stamp + P0-1 tick half-spread + sqrt impact at 1M RMB)
        dw = w_target - w_open
        buy_w = np.maximum(dw, 0.0)
        sell_w = np.maximum(-dw, 0.0)
        abs_dw = np.abs(dw)
        traded = abs_dw > 1e-12
        buy_to = float(buy_w.sum())
        sell_to = float(sell_w.sum())
        if traded.any():
            stamp_r = 0.0005 if ts >= pd.Timestamp("2023-08-28") else 0.0010
            op_t = np.where(np.isfinite(op) & (op > 0.0), op, 10.0)
            half_sp = np.maximum(0.0005, 0.005 / op_t)
            sig_t = np.where(np.isfinite(a["vol20"][i - 1]) & (a["vol20"][i - 1] > 0.0), a["vol20"][i - 1], 0.02)
            amt_t = np.where(np.isfinite(a["size_proxy"][i - 1]) & (a["size_proxy"][i - 1] > 1.0), a["size_proxy"][i - 1], 1e7)
            imp = np.minimum(0.10, sig_t * np.sqrt((abs_dw * float(POLICY_B_PRIMARY.capital)) / amt_t))
            cost_rate = float(
                np.sum(buy_w * (0.0002 + half_sp + imp)) + np.sum(sell_w * (0.0002 + stamp_r + half_sp + imp))
            )
        else:
            cost_rate = 0.0

        # Mark day-i open -> day-i close (intraday)
        valid_cl = np.isfinite(adj_cl) & (adj_cl > 0.0) & (amt > 0.0)
        px_close = np.where(valid_cl, adj_cl, px_open)
        r_id_vec = np.where(px_open > 0.0, px_close / np.maximum(px_open, 1e-12) - 1.0, 0.0)
        r_id = float(np.dot(w_target, r_id_vec))

        ret_gross = (1.0 + r_on) * (1.0 + r_id) - 1.0
        ret_net = (1.0 + r_on) * (1.0 - cost_rate) * (1.0 + r_id) - 1.0

        # Update carried weights & last_close
        w_prev = w_target * (1.0 + r_id_vec) / max(1.0 + r_id, 1e-12)
        last_close = np.where(valid_cl, adj_cl, last_close)

        if ts in t_set:
            rows.append({
                "date": ts,
                "return_net": ret_net,
                "return_gross": ret_gross,
                "turnover_1way": 0.5 * (buy_to + sell_to),
                "cost_rate": cost_rate,
                "n_held": int((w_target > 0).sum()),
            })

    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def _excess_metrics(r_p: np.ndarray, r_b: np.ndarray) -> dict[str, float]:
    """Excess log-growth (x242), tracking error (x sqrt(242)), IR, beta, and MDD of excess curve."""
    ok = np.isfinite(r_p) & np.isfinite(r_b)
    rp, rb = r_p[ok], r_b[ok]
    if len(rp) < 5:
        return {"ex_log_growth": float("nan"), "te": float("nan"), "ir": float("nan"), "beta": float("nan"), "ex_mdd": float("nan")}
    log_ex = np.log1p(rp) - np.log1p(rb)
    ex_log_g = float(np.mean(log_ex) * TRADING_DAYS_PER_YEAR_CN)
    diff = rp - rb
    sd_diff = float(np.std(diff, ddof=1))
    te = sd_diff * math.sqrt(TRADING_DAYS_PER_YEAR_CN)
    ir = float(np.mean(diff) / max(sd_diff, 1e-12) * math.sqrt(TRADING_DAYS_PER_YEAR_CN))
    beta = float(np.cov(rp, rb)[0, 1] / max(float(np.var(rb, ddof=1)), 1e-12))
    # Excess wealth curve: prod((1 + r_p) / (1 + r_b))
    ex_nav = np.exp(np.cumsum(log_ex))
    ex_peak = np.maximum.accumulate(np.concatenate(([1.0], ex_nav)))[1:]
    ex_mdd = float(np.min(ex_nav / ex_peak - 1.0))
    return {
        "ex_log_growth": round(ex_log_g, 5),
        "te": round(te, 5),
        "ir": round(ir, 3),
        "beta": round(beta, 3),
        "ex_mdd": round(ex_mdd, 5),
    }


# ---------------------------------------------------------------------------
# Parallel POOL 8 Ledger Worker returning full & ex-BSE daily return DataFrames
# ---------------------------------------------------------------------------
_BD_STATE: dict[str, Any] = {}


def _bd_worker_init(payload: dict[str, Any]) -> None:
    _BD_STATE.clear()
    _BD_STATE.update(payload)


def _bd_worker_run(item: tuple[str, str, tuple[int, int, int] | None]) -> dict[str, Any]:
    label, pq_path, caps = item
    prepared = _BD_STATE["prepared"]
    sg_full = _BD_STATE["sg_map_full"]
    sg_ex = _BD_STATE["sg_map_exbse"]
    sid = prepared[1]
    pdf = pl.read_parquet(pq_path).select("symbol", "date", "prediction")
    sig_full = precompute_signals_map(pdf, sid)
    sig_ex = precompute_signals_map(pdf.filter(~is_bse_expr("symbol")), sid)
    df_full, _ = run_tercile_constrained_b_ledger(prepared, sig_full, sg_full, POLICY_B_PRIMARY, tercile_caps=caps)
    df_ex, _ = run_tercile_constrained_b_ledger(prepared, sig_ex, sg_ex, POLICY_B_PRIMARY, tercile_caps=caps)
    return {
        "label": label,
        "dates": pd.to_datetime(df_full["date"]).dt.normalize().tolist(),
        "ret_full": df_full["return_"].to_numpy(dtype=np.float64),
        "ret_exbse": df_ex["return_"].to_numpy(dtype=np.float64),
    }


def run_benchmark_and_decay_addendum() -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[E048 Bench+Decay] Loading market panel & building 8 strategy ledgers (POOL=8)...", flush=True)
    mkt_cols = ["date", "symbol", "day_id", "open", "high", "low", "close", "factor", "vol20", "size_proxy", "size_group", "amount", "prev_close", "suspect_action", "bars", "is_bse"]
    panel_w = trim_panel_to_work_window(load_truncated_panel(use_cache=True, columns=mkt_cols), dt.date(2021, 11, 1))
    prepared = prepare_market(panel_w)
    sg_full = build_causal_sg_map(panel_w, prepared[1], ex_bse=False)
    sg_ex = build_causal_sg_map(panel_w, prepared[1], ex_bse=True)

    jobs: list[tuple[str, str, tuple[int, int, int] | None]] = []
    for m in MODELS_4:
        pq = str(PREDS_DIR / f"{m}.parquet")
        jobs.append((f"{m} [StdB]", pq, None))
        jobs.append((f"{m} [DR11-LiqBal]", pq, (33, 33, 34)))

    with ProcessPoolExecutor(max_workers=POOL_WORKERS_LEDGER, initializer=_bd_worker_init, initargs=({"prepared": prepared, "sg_map_full": sg_full, "sg_map_exbse": sg_ex},)) as ex:
        led_list = list(ex.map(_bd_worker_run, jobs))
    led_by_lbl = {r["label"]: r for r in led_list}
    common_dates = pd.DatetimeIndex(led_list[0]["dates"])
    print(f"  Aligned trading days: {len(common_dates)} ({common_dates.min().date()} .. {common_dates.max().date()})", flush=True)

    # Build 5 benchmarks aligned to common_dates
    print("[E048 Bench+Decay] Building 5 benchmarks (CSI300, CSI500, CSI1000, EW_Universe_Net, EW_MicroCap_Q1_Net)...", flush=True)
    benches_full: dict[str, np.ndarray] = {}
    benches_exbse: dict[str, np.ndarray] = {}
    for bname, sym in [("CSI300", "sh000300"), ("CSI500", "sh000905"), ("CSI1000", "sh000852")]:
        idf = load_index_daily(sym, max_date=TEST_END)
        idf["date"] = pd.to_datetime(idf["date"]).dt.normalize()
        rmap = dict(zip(idf["date"], idf["ret_c2c"]))
        benches_full[bname] = np.array([rmap.get(d, np.nan) for d in common_dates], dtype=np.float64)

    ew_full_df = build_fair_ew_benchmarks(prepared, panel_w, common_dates, ex_bse=False, bottom_quintile_only=False)
    ew_ex_df = build_fair_ew_benchmarks(prepared, panel_w, common_dates, ex_bse=True, bottom_quintile_only=False)
    mc_full_df = build_fair_ew_benchmarks(prepared, panel_w, common_dates, ex_bse=False, bottom_quintile_only=True)
    mc_ex_df = build_fair_ew_benchmarks(prepared, panel_w, common_dates, ex_bse=True, bottom_quintile_only=True)

    benches_full["EW_Universe_Net"] = ew_full_df["return_net"].to_numpy(dtype=np.float64)
    benches_exbse["EW_Universe_Net"] = ew_ex_df["return_net"].to_numpy(dtype=np.float64)
    benches_full["EW_MicroCap_Q1_Net"] = mc_full_df["return_net"].to_numpy(dtype=np.float64)
    benches_exbse["EW_MicroCap_Q1_Net"] = mc_ex_df["return_net"].to_numpy(dtype=np.float64)

    ew_cost_info = {
        "EW_Universe_Net_full_ann_to": round(float(ew_full_df["turnover_1way"].mean() * TRADING_DAYS_PER_YEAR_CN), 2),
        "EW_Universe_Net_full_ann_cost_pct": round(float(ew_full_df["cost_rate"].mean() * TRADING_DAYS_PER_YEAR_CN * 100), 2),
        "EW_MicroCap_Q1_Net_full_ann_to": round(float(mc_full_df["turnover_1way"].mean() * TRADING_DAYS_PER_YEAR_CN), 2),
        "EW_MicroCap_Q1_Net_full_ann_cost_pct": round(float(mc_full_df["cost_rate"].mean() * TRADING_DAYS_PER_YEAR_CN * 100), 2),
    }
    del panel_w
    gc.collect()

    masks = get_lens_masks(common_dates)
    lens_order = ["Full", "ex-BSE", "ex-2024-09..11", "2022", "2023", "2024"]

    # 1. Standalone benchmark stats across lenses
    bench_stats: dict[str, dict[str, Any]] = {}
    for bname in ("CSI300", "CSI500", "CSI1000", "EW_Universe_Net", "EW_MicroCap_Q1_Net"):
        bench_stats[bname] = {}
        rf = benches_full[bname]
        for ln in lens_order:
            if ln == "ex-BSE":
                if bname not in benches_exbse:
                    continue
                arr = benches_exbse[bname]
            else:
                m_key = "full" if ln == "Full" else ("ex_2024_09_11" if ln == "ex-2024-09..11" else ln)
                arr = rf[masks[m_key]]
            g = geometric_summary(arr)
            bench_stats[bname][ln] = {
                "log_growth": round(float(g["log_growth"]), 5),
                "cagr": round(float(g["cagr"]), 5),
                "mdd": round(float(g["mdd"]), 5),
                "calmar": round(float(g["calmar"]), 3),
                "sharpe": round(float(g["sharpe"]), 3),
            }

    # 2. Strategy excess vs each benchmark across lenses
    excess_table: dict[str, dict[str, dict[str, Any]]] = {}
    for lbl, rdict in led_by_lbl.items():
        excess_table[lbl] = {}
        for bname in ("CSI300", "CSI500", "CSI1000", "EW_Universe_Net", "EW_MicroCap_Q1_Net"):
            excess_table[lbl][bname] = {}
            for ln in ("Full", "ex-BSE", "ex-2024-09..11", "2022", "2023", "2024"):
                if ln == "ex-BSE":
                    if bname not in benches_exbse:
                        continue
                    excess_table[lbl][bname][ln] = _excess_metrics(rdict["ret_exbse"], benches_exbse[bname])
                else:
                    m_key = "full" if ln == "Full" else ("ex_2024_09_11" if ln == "ex-2024-09..11" else ln)
                    excess_table[lbl][bname][ln] = _excess_metrics(rdict["ret_full"][masks[m_key]], benches_full[bname][masks[m_key]])

    # 3. Decay / Edge-over-Time: monthly 2022-01..2024-12 of (a) daily RankIC mean, (b) excess log ret vs EW_Universe_Net
    print("[E048 Bench+Decay] Computing monthly & 6m-rolling decay curves + OLS HAC trends...", flush=True)
    ds24 = build_or_load_2020_2024_cache()
    meta_t = ds24["meta"].filter((pl.col("date") >= pl.lit(TEST_START)) & (pl.col("date") <= pl.lit(TEST_END)) & pl.col("eligible")).select(
        "symbol", "date", "day_id", "hold_resid5"
    )
    u_d = meta_t.select("day_id", "date").unique()
    did_to_date = dict(zip(u_d["day_id"].to_list(), u_d["date"].to_list()))

    months_str = [f"{d.year:04d}-{d.month:02d}" for d in common_dates]
    uniq_months = sorted(set(months_str))
    m_arr = np.array(months_str)

    ic_decay: dict[str, Any] = {}
    for m in MODELS_4:
        pdf = pl.read_parquet(PREDS_DIR / f"{m}.parquet").select("symbol", "date", "prediction")
        j = meta_t.join(pdf, on=["symbol", "date"], how="left", maintain_order="left")
        p = j["prediction"].to_numpy().astype(np.float64)
        y = j["hold_resid5"].to_numpy().astype(np.float64)
        d = j["day_id"].to_numpy().astype(np.int32)
        ok = np.isfinite(p) & np.isfinite(y)
        df_ic = daily_ic(d[ok], p[ok], y[ok]).drop_nulls().with_columns(pl.col("day").replace_strict(did_to_date).alias("date")).sort("date")
        df_ic = df_ic.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
        m_ic = {ym: float(df_ic.filter(pl.col("ym") == ym)["ic"].mean()) for ym in uniq_months}
        monthly_vals = np.array([m_ic[ym] for ym in uniq_months], dtype=np.float64)
        roll6 = [round(float(np.mean(monthly_vals[max(0, i - 5) : i + 1])), 5) if i >= 5 else None for i in range(len(uniq_months))]
        tr_m = _newey_west_ols_slope(monthly_vals, np.arange(len(uniq_months)) / 12.0, lags=3)  # slope per YEAR!
        tr_d = _newey_west_ols_slope(df_ic["ic"].to_numpy(), np.arange(len(df_ic)) / 242.0, lags=6)
        first12 = float(np.mean(monthly_vals[:12]))
        last12 = float(np.mean(monthly_vals[-12:]))
        last12_exep = float(np.mean([m_ic[ym] for ym in uniq_months[-12:] if ym not in ("2024-09", "2024-10", "2024-11")]))
        ic_decay[m] = {
            "monthly": {ym: round(m_ic[ym], 5) for ym in uniq_months},
            "rolling_6m": {ym: roll6[i] for i, ym in enumerate(uniq_months)},
            "ols_slope_per_yr_monthly": round(tr_m["slope"], 5),
            "ols_hac3_t_monthly": round(tr_m["t"], 2),
            "ols_slope_per_yr_daily": round(tr_d["slope"], 5),
            "ols_hac6_t_daily": round(tr_d["t"], 2),
            "first_12m_mean": round(first12, 5),
            "last_12m_mean": round(last12, 5),
            "last_minus_first": round(last12 - first12, 5),
            "last_12m_ex_ep_mean": round(last12_exep, 5),
        }

    exret_decay: dict[str, Any] = {}
    r_ew = benches_full["EW_Universe_Net"]
    for lbl, rdict in led_by_lbl.items():
        log_ex_d = np.log1p(rdict["ret_full"]) - np.log1p(r_ew)
        m_ex = {ym: float(np.sum(log_ex_d[m_arr == ym])) for ym in uniq_months}
        monthly_vals = np.array([m_ex[ym] for ym in uniq_months], dtype=np.float64)
        # 6-month rolling annualised excess log return (2x sum of 6 months)
        roll6 = [round(float(np.sum(monthly_vals[max(0, i - 5) : i + 1]) * 2.0), 5) if i >= 5 else None for i in range(len(uniq_months))]
        # Monthly excess log return scaled x12 so slope is in annualised log-growth change per year!
        tr_m = _newey_west_ols_slope(monthly_vals * 12.0, np.arange(len(uniq_months)) / 12.0, lags=3)
        tr_d = _newey_west_ols_slope(log_ex_d * TRADING_DAYS_PER_YEAR_CN, np.arange(len(log_ex_d)) / 242.0, lags=6)
        first12 = float(np.sum(monthly_vals[:12]))
        last12 = float(np.sum(monthly_vals[-12:]))
        last12_exep = float(np.sum([m_ex[ym] for ym in uniq_months[-12:] if ym not in ("2024-09", "2024-10", "2024-11")]) * (12.0 / 9.0))
        exret_decay[lbl] = {
            "monthly_log_ex": {ym: round(m_ex[ym], 5) for ym in uniq_months},
            "rolling_6m_ann": {ym: roll6[i] for i, ym in enumerate(uniq_months)},
            "ols_slope_ann_per_yr_monthly": round(tr_m["slope"], 5),
            "ols_hac3_t_monthly": round(tr_m["t"], 2),
            "ols_slope_ann_per_yr_daily": round(tr_d["slope"], 5),
            "ols_hac6_t_daily": round(tr_d["t"], 2),
            "first_12m_log_ex": round(first12, 5),
            "last_12m_log_ex": round(last12, 5),
            "last_minus_first": round(last12 - first12, 5),
            "last_12m_ex_ep_ann": round(last12_exep, 5),
        }

    # 4. B1_50_50_blend vs L1_expanding_M Decomposition (ΔLog-Growth = ΔArith + ΔVolDrag) across StdB & DR11-LiqBal
    b1_vs_l1: dict[str, dict[str, Any]] = {}
    for led_tag in ("StdB", "DR11-LiqBal"):
        b1_vs_l1[led_tag] = {}
        rb1 = led_by_lbl[f"B1_50_50_blend [{led_tag}]"]
        rl1 = led_by_lbl[f"L1_expanding_M [{led_tag}]"]
        for ln in lens_order:
            if ln == "ex-BSE":
                a1, a0 = rb1["ret_exbse"], rl1["ret_exbse"]
            else:
                mk = "full" if ln == "Full" else ("ex_2024_09_11" if ln == "ex-2024-09..11" else ln)
                a1, a0 = rb1["ret_full"][masks[mk]], rl1["ret_full"][masks[mk]]
            g1, g0 = geometric_summary(a1), geometric_summary(a0)
            arith1 = float(np.mean(a1) * TRADING_DAYS_PER_YEAR_CN)
            arith0 = float(np.mean(a0) * TRADING_DAYS_PER_YEAR_CN)
            log1, log0 = float(g1["log_growth"]), float(g0["log_growth"])
            drag1, drag0 = arith1 - log1, arith0 - log0  # exact positive vol/variance drag (≈ σ²/2 * 242)
            d_log = log1 - log0
            d_arith = arith1 - arith0
            d_drag_gain = -(drag1 - drag0)  # positive when B1 has LOWER vol drag than L1!
            share_arith = (d_arith / d_log) if abs(d_log) > 1e-6 else float("nan")
            share_drag = (d_drag_gain / d_log) if abs(d_log) > 1e-6 else float("nan")
            b1_vs_l1[led_tag][ln] = {
                "b1_log_growth": round(log1, 5), "l1_log_growth": round(log0, 5),
                "b1_mdd": round(float(g1["mdd"]), 5), "l1_mdd": round(float(g0["mdd"]), 5),
                "b1_calmar": round(float(g1["calmar"]), 3), "l1_calmar": round(float(g0["calmar"]), 3),
                "delta_log_growth": round(d_log, 5),
                "delta_arith": round(d_arith, 5),
                "delta_vol_drag_benefit": round(d_drag_gain, 5),
                "b1_vol_drag": round(drag1, 5), "l1_vol_drag": round(drag0, 5),
                "share_from_arith": round(share_arith, 3) if np.isfinite(share_arith) else None,
                "share_from_vol_drag": round(share_drag, 3) if np.isfinite(share_drag) else None,
            }

    payload_out = {
        "n_days": int(len(common_dates)),
        "date_range": [str(common_dates.min().date()), str(common_dates.max().date())],
        "months": uniq_months,
        "ew_benchmark_cost_diagnostics": ew_cost_info,
        "benchmark_standalone": bench_stats,
        "strategy_excess_vs_benchmarks": excess_table,
        "ic_decay_monthly": ic_decay,
        "excess_log_ret_decay_monthly": exret_decay,
        "b1_vs_l1_decomposition": b1_vs_l1,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    BENCH_DECAY_JSON.write_text(json.dumps(payload_out, indent=2, default=str), encoding="utf-8")
    log_attempt("l7_nnopt_bench_decay_e048", {"n_days": len(common_dates), "elapsed_sec": payload_out["elapsed_sec"]}, idea_id="I046", fits=len(jobs), max_date_read=TEST_END)

    # Append §8 to REPORT.md (idempotent replace if §8 already exists)
    _append_section8_to_report_md(payload_out)
    print(f"[E048 DONE] Saved {BENCH_DECAY_JSON} and appended §8 to {FINAL_REPORT_MD} in {payload_out['elapsed_sec']:.1f}s (RSS={tree_rss_gib():.2f}GiB).", flush=True)
    return payload_out


def _append_section8_to_report_md(d: dict[str, Any]) -> None:
    bs = d["benchmark_standalone"]
    ex = d["strategy_excess_vs_benchmarks"]
    icd = d["ic_decay_monthly"]
    exd = d["excess_log_ret_decay_monthly"]
    dec = d["b1_vs_l1_decomposition"]
    ewc = d["ew_benchmark_cost_diagnostics"]

    lines = [
        "",
        "---",
        "",
        "## 8. Benchmark & Decay Addendum (`E048`, CPU-Only, Strictly `<= 2024-12-31`, Descriptive)",
        "",
        f"- **Data & Cost Notes:** CSI300 (`sh000300`), CSI500 (`sh000905`), and CSI1000 (`sh000852`) are **price indices (no dividends)** from `common.data.load_index_daily`. `EW_Universe_Net` and `EW_MicroCap_Q1_Net` (bottom 20% by causal `amount20`) are daily-rebalanced equal-weight portfolios of the exact ledger-eligible tradeable universe (`t+1` open entry, same limit-block rules, date-aware proportional commission + stamp duty + 5 bp/side slip; `EW_Universe_Net` ann. 1-way TO `{ewc['EW_Universe_Net_full_ann_to']}x`, cost `{ewc['EW_Universe_Net_full_ann_cost_pct']}%/yr`; `EW_MicroCap_Q1_Net` TO `{ewc['EW_MicroCap_Q1_Net_full_ann_to']}x`, cost `{ewc['EW_MicroCap_Q1_Net_full_ann_cost_pct']}%/yr`). Full series saved to [`bench_decay.json`](file:///D:/quant/research_reframe/l7/nnopt/results/bench_decay.json).",
        "",
        "### 8A. Standalone Benchmark Performance (`2022–2024`, `726d`, 242-Day Annualisation)",
        "",
        "| Benchmark | Lens / Year | Log-Growth (×242) | CAGR (242) | MDD | Calmar | Sharpe (√242) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for bn in ("CSI300", "CSI500", "CSI1000", "EW_Universe_Net", "EW_MicroCap_Q1_Net"):
        for ln in ("Full", "ex-BSE", "ex-2024-09..11", "2022", "2023", "2024"):
            if ln not in bs[bn]:
                continue
            r = bs[bn][ln]
            lines.append(
                f"| **{bn}** | {ln} | `{r['log_growth']*100:+.2f}%` | `{r['cagr']*100:+.2f}%` | "
                f"`{r['mdd']*100:.2f}%` | `{r['calmar']:+.2f}` | `{r['sharpe']:+.3f}` |"
            )

    lines.extend([
        "",
        "### 8B. Strategy Excess vs Each Benchmark (`Full` & `ex-2024-09..11` Lenses — Ann. Excess LogG / TE / IR / Beta / Excess MDD)",
        "",
        "| Strategy Arm | Benchmark | `Full` ExLogG / TE / IR / β / ExMDD | `ex-2024-09..11` ExLogG / TE / IR / β / ExMDD | `ex-BSE` ExLogG / IR / ExMDD |",
        "|---|---|---|---|---|",
    ])
    for m in MODELS_4:
        for lt in ("StdB", "DR11-LiqBal"):
            lbl = f"{m} [{lt}]"
            for bn in ("CSI300", "CSI500", "CSI1000", "EW_Universe_Net", "EW_MicroCap_Q1_Net"):
                ef = ex[lbl][bn]["Full"]
                ee = ex[lbl][bn]["ex-2024-09..11"]
                if "ex-BSE" in ex[lbl][bn]:
                    eb = ex[lbl][bn]["ex-BSE"]
                    eb_s = f"`{eb['ex_log_growth']*100:+.2f}%` / `{eb['ir']:+.2f}` / `{eb['ex_mdd']*100:.1f}%`"
                else:
                    eb_s = "—"
                lines.append(
                    f"| **{lbl}** | `{bn}` | `{ef['ex_log_growth']*100:+.2f}%` / `{ef['te']*100:.1f}%` / `{ef['ir']:+.2f}` / `{ef['beta']:.2f}` / `{ef['ex_mdd']*100:.1f}%` | "
                    f"`{ee['ex_log_growth']*100:+.2f}%` / `{ee['te']*100:.1f}%` / `{ee['ir']:+.2f}` / `{ee['beta']:.2f}` / `{ee['ex_mdd']*100:.1f}%` | {eb_s} |"
                )

    lines.extend([
        "",
        "### 8C. Edge Decay Over Time (`2022-01..2024-12`, 36 Months — OLS Trend Slope/Yr with HAC `t` & First-12m vs Last-12m)",
        "",
        "#### (i) Daily RankIC Decay",
        "",
        "| Model | First-12m (`2022`) | Last-12m (`2024`) | `Last − First` | Last-12m (`ex-ep`) | Monthly OLS Slope/yr (`HAC3 t`) | Daily OLS Slope/yr (`HAC6 t`) |",
        "|---|---:|---:|---:|---:|---|---|",
    ])
    for m in MODELS_4:
        r = icd[m]
        lines.append(
            f"| **{m}** | `{r['first_12m_mean']:.5f}` | `{r['last_12m_mean']:.5f}` | `{r['last_minus_first']:+.5f}` | "
            f"`{r['last_12m_ex_ep_mean']:.5f}` | `{r['ols_slope_per_yr_monthly']:+.5f}` (`t={r['ols_hac3_t_monthly']:+.2f}`) | "
            f"`{r['ols_slope_per_yr_daily']:+.5f}` (`t={r['ols_hac6_t_daily']:+.2f}`) |"
        )

    lines.extend([
        "",
        "#### (ii) Excess Log Return vs `EW_Universe_Net` Decay",
        "",
        "| Strategy Arm | First-12m (`2022`) | Last-12m (`2024`) | `Last − First` | Last-12m Ann (`ex-ep`) | Monthly OLS Slope/yr (`HAC3 t`) | Daily OLS Slope/yr (`HAC6 t`) |",
        "|---|---:|---:|---:|---:|---|---|",
    ])
    for m in MODELS_4:
        for lt in ("StdB", "DR11-LiqBal"):
            lbl = f"{m} [{lt}]"
            r = exd[lbl]
            lines.append(
                f"| **{lbl}** | `{r['first_12m_log_ex']*100:+.2f}%` | `{r['last_12m_log_ex']*100:+.2f}%` | `{r['last_minus_first']*100:+.2f}%` | "
                f"`{r['last_12m_ex_ep_ann']*100:+.2f}%` | `{r['ols_slope_ann_per_yr_monthly']*100:+.2f}%/yr` (`t={r['ols_hac3_t_monthly']:+.2f}`) | "
                f"`{r['ols_slope_ann_per_yr_daily']*100:+.2f}%/yr` (`t={r['ols_hac6_t_daily']:+.2f}`) |"
            )

    # Compact semi-annual summary of 6m-rolling curves (Jun/Dec checkpoints across 2022–2024)
    lines.extend([
        "",
        "#### (iii) 6-Month Rolling Trajectory (`2022-06 .. 2024-12` Semi-Annual Checkpoints; Full 36-Month Series in `bench_decay.json`)",
        "",
        "| Series | `2022-06` | `2022-12` | `2023-06` | `2023-12` | `2024-06` | `2024-12` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    ckpts = ("2022-06", "2022-12", "2023-06", "2023-12", "2024-06", "2024-12")
    for m in MODELS_4:
        vals = [f"`{icd[m]['rolling_6m'][c]:.4f}`" for c in ckpts]
        lines.append(f"| **IC 6m-roll: `{m}`** | " + " | ".join(vals) + " |")
    for lbl in ("L1_expanding_M [StdB]", "B1_50_50_blend [StdB]", "L1_expanding_M [DR11-LiqBal]", "B1_50_50_blend [DR11-LiqBal]"):
        vals = [f"`{exd[lbl]['rolling_6m_ann'][c]*100:+.1f}%`" for c in ckpts]
        lines.append(f"| **ExLogG(EW) 6m-roll: `{lbl}`** | " + " | ".join(vals) + " |")

    lines.extend([
        "",
        "### 8D. `B1_50_50_blend` vs `L1_expanding_M` Per-Year Table & `ΔLog-Growth = ΔArith Mean + ΔVol-Drag Benefit` Decomposition",
        "",
        "| Ledger | Lens / Year | `B1` LogG / MDD / Cal | `L1` LogG / MDD / Cal | **`ΔLogG`** | `ΔArith Mean` | `ΔVol-Drag Benefit` | Share from Arith | Share from Lower Vol Drag |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for lt in ("StdB", "DR11-LiqBal"):
        for ln in ("Full", "ex-BSE", "ex-2024-09..11", "2022", "2023", "2024"):
            r = dec[lt][ln]
            sa = f"`{r['share_from_arith']*100:+.0f}%`" if r["share_from_arith"] is not None else "—"
            sv = f"`{r['share_from_vol_drag']*100:+.0f}%`" if r["share_from_vol_drag"] is not None else "—"
            lines.append(
                f"| **{lt}** | {ln} | `{r['b1_log_growth']*100:+.2f}%` / `{r['b1_mdd']*100:.1f}%` / `{r['b1_calmar']:+.2f}` | "
                f"`{r['l1_log_growth']*100:+.2f}%` / `{r['l1_mdd']*100:.1f}%` / `{r['l1_calmar']:+.2f}` | "
                f"**`{r['delta_log_growth']*100:+.2f}%`** | `{r['delta_arith']*100:+.2f}%` | `{r['delta_vol_drag_benefit']*100:+.2f}%` | {sa} | {sv} |"
            )

    existing = FINAL_REPORT_MD.read_text(encoding="utf-8")
    marker = "## 8. Benchmark & Decay Addendum (`E048`"
    if marker in existing:
        existing = existing.split("\n---\n\n" + marker)[0]
    FINAL_REPORT_MD.write_text(existing.rstrip() + "\n" + "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_benchmark_and_decay_addendum()

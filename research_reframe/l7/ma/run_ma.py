"""L7 Module MA (I024 / E022): Moving-average exposure rules on open-based sg0 (2012–2024).

Strictly follows `D:\\quant\\research_reframe\\l7_design\\L7_AB_MA_SYNTHESIS_v0.2.md` and
`D:\\quant\\research_reframe\\l7\\ma\\PREREG.md`.

Key guarantees:
- Hard data boundary: all series strictly <= 2024-12-31 (`assert_max_date_le_2024`).
- Zero look-ahead: signal uses index NAV closes <= t; exposure change executes at `t+1 open`
  (overnight earns old exposure, intraday earns new exposure, 20 bp cost per |Delta e|).
- Exact 112-cell grid asserted in code: 48 (R1) + 16 (R2) + 48 (R3) = 112 unique cells
  on an identical 2012–2024 evaluation calendar.
- Primary cell (frozen): R1, S=5, L=20, e_low=0.5, signal=sg0, t+1 open, 20 bp.
- Candidate gate (all 5): one-sided p < 0.05 at t+1 open; Delta Sharpe > 0 at t+2 lag;
  Delta Sharpe > 0 on ex-2015; Delta Sharpe > 0 on 2016–2024; matching positive signs in
  all 4 neighbors (S in {3, 10} at L=20; L in {15, 30} at S=5).
- Surface inference: studentized Romano-Wolf stepdown with Ledoit-Wolf HAC SEs at
  mean_block=20 and mean_block=40 sensitivity.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults()

import datetime as dt
import gc
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    MAX_ALLOWED_DATE,
    REFRAME_ROOT,
    assert_max_date_le_2024,
    sha256_file,
)
from research_reframe.common.data import (
    load_explicit_predictions,
    load_index_daily,
    load_open_based_sg0_and_ew,
    load_truncated_panel,
    trim_panel_to_work_window,
)
from research_reframe.common.ledger import prepare_market, run_preset
from research_reframe.common.logging import (
    append_experiment_csv,
    append_idea_csv,
    log_attempt,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.common.stats import (
    cdar_95,
    romano_wolf_studentized_sharpe_diff,
    stationary_bootstrap_sharpe_diff,
    ulcer_index,
)

MA_DIR = REFRAME_ROOT / "l7" / "ma"
RESULTS_DIR = MA_DIR / "results"
PREREG_PATH = MA_DIR / "PREREG.md"
REPORT_PATH = MA_DIR / "REPORT.md"

EVAL_START = dt.date(2012, 1, 1)
EVAL_END = MAX_ALLOWED_DATE
DEFAULT_COST_BPS = 20.0
SENS_COST_BPS = 40.0
S_GRID: tuple[int, ...] = (3, 5, 10)
L_GRID: tuple[int, ...] = (15, 20, 30, 60)
ELOW_GRID: tuple[float, ...] = (0.0, 0.5)
SIG_GRID: tuple[str, ...] = ("sg0", "EW")

SEED_PRIMARY_BOOT = 2026120401
SEED_RW_B20 = 2026120402
SEED_RW_B40 = 2026120403
SEED_RAND_SHIFT = 2026120404


@dataclass(frozen=True)
class MACell:
    family: str       # 'R1', 'R2', 'R3'
    s: int | None     # None for R2 (ignores S)
    l: int
    e_low: float
    signal_index: str  # 'sg0' or 'EW'

    @property
    def cell_id(self) -> str:
        s_str = "NA" if self.s is None else str(self.s)
        e_str = "0" if self.e_low == 0.0 else "05"
        return f"{self.family}_S{s_str}_L{self.l}_e{e_str}_{self.signal_index}"


def build_ma_grid() -> list[MACell]:
    """Construct the pre-registered 112 unique MA rule cells and assert exact count == 112."""
    cells: list[MACell] = []
    for sig in SIG_GRID:
        for e_low in ELOW_GRID:
            # R1: slope(MA_S) < 0 and slope(MA_L) < 0  (12 * 2 * 2 = 48)
            for s in S_GRID:
                for l in L_GRID:
                    if s < l:
                        cells.append(MACell("R1", s, l, e_low, sig))
            # R2: close < MA_L, ignores S              (4 * 2 * 2 = 16)
            for l in L_GRID:
                cells.append(MACell("R2", None, l, e_low, sig))
            # R3: MA_S < MA_L                          (12 * 2 * 2 = 48)
            for s in S_GRID:
                for l in L_GRID:
                    if s < l:
                        cells.append(MACell("R3", s, l, e_low, sig))
    assert len(cells) == 112, f"Expected 112 cells, got {len(cells)}"
    assert len({c.cell_id for c in cells}) == 112, "Duplicate cell_ids in MA grid"
    return cells


def causal_sma(nav: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal simple moving average `MA_w[t] = mean(nav[t-w+1 : t+1])` (NaN for t < w-1)."""
    x = np.asarray(nav, dtype=np.float64)
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    if window < 1 or n < window:
        return out
    cs = np.concatenate([[0.0], np.cumsum(x)])
    out[window - 1 :] = (cs[window:] - cs[:-window]) / float(window)
    return out


def compute_signal_exposure(
    nav: np.ndarray,
    cell: MACell,
) -> np.ndarray:
    """Compute target exposure `e_target[t] in {e_low, 1.0}` using ONLY closes `<= t`.

    - R1: `MA_S[t] - MA_S[t-1] < 0` AND `MA_L[t] - MA_L[t-1] < 0`
          (mathematically identical to `nav[t] < nav[t-S]` AND `nav[t] < nav[t-L]`)
    - R2: `nav[t] < MA_L[t]`
    - R3: `MA_S[t] < MA_L[t]`

    Warm-up indices where required MAs are NaN return NaN (caller slices strictly after warm-up).
    """
    x = np.asarray(nav, dtype=np.float64)
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    ma_l = causal_sma(x, cell.l)

    if cell.family == "R1":
        assert cell.s is not None
        ma_s = causal_sma(x, cell.s)
        slope_s = np.full(n, np.nan, dtype=np.float64)
        slope_l = np.full(n, np.nan, dtype=np.float64)
        slope_s[1:] = ma_s[1:] - ma_s[:-1]
        slope_l[1:] = ma_l[1:] - ma_l[:-1]
        valid = np.isfinite(slope_s) & np.isfinite(slope_l)
        cond = (slope_s < 0.0) & (slope_l < 0.0)
        out[valid] = np.where(cond[valid], cell.e_low, 1.0)
    elif cell.family == "R2":
        valid = np.isfinite(x) & np.isfinite(ma_l)
        cond = x < ma_l
        out[valid] = np.where(cond[valid], cell.e_low, 1.0)
    elif cell.family == "R3":
        assert cell.s is not None
        ma_s = causal_sma(x, cell.s)
        valid = np.isfinite(ma_s) & np.isfinite(ma_l)
        cond = ma_s < ma_l
        out[valid] = np.where(cond[valid], cell.e_low, 1.0)
    else:
        raise ValueError(f"Unknown family={cell.family!r}")
    return out


def apply_open_execution(
    target_e: np.ndarray,
    r_c2c: np.ndarray,
    r_on: np.ndarray,
    r_id: np.ndarray,
    eval_mask: np.ndarray,
    *,
    lag: int = 1,
    cost_bps: float = DEFAULT_COST_BPS,
    additive_split: bool = False,
) -> dict[str, np.ndarray]:
    """Apply no-look-ahead open execution at `t + lag` open over `eval_mask`.

    For day `idx`:
    - `e_new[idx] = target_e[idx - lag]` (decided from closes `<= idx - lag`, executed at `open[idx]`).
    - `e_old[idx] = target_e[idx - lag - 1]` (held entering `open[idx]`, earns overnight `r_on[idx]`).
    - On non-switch days (`e_new == e_old`): `net_ret = e_old * r_c2c` (zero trade at open).
    - On switch days (`e_new != e_old`):
      - Default compounded exact wealth split:
        `net_ret = (1 + e_old * r_on) * (1 + e_new * r_id) - 1 - cost * |e_new - e_old|`
      - Optional additive linear split (`additive_split=True`, cross-check):
        `net_ret = e_old * r_on + e_new * r_id - cost * |e_new - e_old|`
    """
    assert lag >= 1
    idx = np.flatnonzero(eval_mask)
    assert len(idx) > 0 and int(idx[0]) >= lag + 1, "Insufficient warm-up before eval_mask"

    e_new = target_e[idx - lag]
    e_old = target_e[idx - lag - 1]
    assert np.all(np.isfinite(e_new)) and np.all(np.isfinite(e_old)), (
        "NaN exposure encountered inside evaluation window (warm-up too short)"
    )

    rc = r_c2c[idx]
    ro = r_on[idx]
    ri = r_id[idx]
    assert np.all(np.isfinite(rc)) and np.all(np.isfinite(ro)) and np.all(np.isfinite(ri))

    cost_rate = float(cost_bps) * 1e-4
    delta_e = np.abs(e_new - e_old)
    switched = delta_e > 1e-12
    cost_arr = cost_rate * delta_e

    if additive_split:
        gross_switch = e_old * ro + e_new * ri
    else:
        gross_switch = (1.0 + e_old * ro) * (1.0 + e_new * ri) - 1.0

    gross = np.where(switched, gross_switch, e_old * rc)
    net = gross - cost_arr
    return {
        "e_old": e_old,
        "e_new": e_new,
        "switched": switched,
        "delta_e": delta_e,
        "cost": cost_arr,
        "gross_ret": gross,
        "net_ret": net,
    }


def compute_strategy_metrics(
    net_ret: np.ndarray,
    bench_sg0_ret: np.ndarray,
    e_new: np.ndarray,
    switched: np.ndarray,
    cost: np.ndarray,
) -> dict[str, float]:
    """Compute CAGR, ann vol, Sharpe, MDD, CDaR(95%), Ulcer, capture asymmetry, switches/yr."""
    r = np.asarray(net_ret, dtype=np.float64)
    b = np.asarray(bench_sg0_ret, dtype=np.float64)
    n = len(r)
    if n < 2:
        return {}
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
    dd = nav / peak - 1.0
    mdd = float(np.min(dd))
    ann_ret = float(nav[-1] ** (252.0 / n) - 1.0) if nav[-1] > 0 else -1.0
    cum_ret = float(nav[-1] - 1.0)
    sd = float(np.std(r, ddof=1))
    ann_vol = float(sd * math.sqrt(252.0))
    sharpe = float(np.mean(r) / sd * math.sqrt(252.0)) if sd > 0.0 else float("nan")
    calmar = float(ann_ret / abs(mdd)) if mdd < 0.0 else float("nan")

    up = b > 0.0
    dn = b < 0.0
    up_cap = float(np.sum(r[up]) / np.sum(b[up])) if np.any(up) and abs(np.sum(b[up])) > 1e-12 else float("nan")
    dn_cap = float(np.sum(r[dn]) / np.sum(b[dn])) if np.any(dn) and abs(np.sum(b[dn])) > 1e-12 else float("nan")
    cap_asym = up_cap - dn_cap if (np.isfinite(up_cap) and np.isfinite(dn_cap)) else float("nan")

    q10 = float(np.quantile(b, 0.10))
    dn10 = b <= q10
    dn_cap_10 = float(np.sum(r[dn10]) / np.sum(b[dn10])) if np.any(dn10) and abs(np.sum(b[dn10])) > 1e-12 else float("nan")

    return {
        "days": int(n),
        "annual_return": ann_ret,
        "cumulative": cum_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "calmar": calmar,
        "cdar_95": cdar_95(r),
        "ulcer_index": ulcer_index(r),
        "avg_exposure": float(np.mean(e_new)),
        "switches_total": int(np.sum(switched)),
        "switches_per_yr": float(np.sum(switched) * 252.0 / n),
        "ann_cost_bps": float(np.sum(cost) * (252.0 / n) * 1e4),
        "upside_capture": up_cap,
        "downside_capture": dn_cap,
        "capture_asymmetry": cap_asym,
        "downside_capture_bot10": dn_cap_10,
    }


def make_const_exposure_metrics(
    e_bar: float,
    sg0_c2c: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    r = float(e_bar) * np.asarray(sg0_c2c, dtype=np.float64)
    n = len(r)
    m = compute_strategy_metrics(
        r,
        sg0_c2c,
        np.full(n, float(e_bar), dtype=np.float64),
        np.zeros(n, dtype=bool),
        np.zeros(n, dtype=np.float64),
    )
    return r, m


def run_random_timing_null(
    e_seq: np.ndarray,
    r_c2c: np.ndarray,
    r_on: np.ndarray,
    r_id: np.ndarray,
    obs_delta_sharpe: float,
    *,
    min_shift: int = 60,
    n_reps: int = 2000,
    cost_bps: float = DEFAULT_COST_BPS,
    seed: int = SEED_RAND_SHIFT,
) -> dict[str, Any]:
    """Circularly shift primary exposure sequence by random offset >= `min_shift` days.

    Preserves exact mean exposure and exact switch count (up to the single circular wrap seam).
    """
    n = len(e_seq)
    assert n > 2 * min_shift + 10
    e_bar = float(np.mean(e_seq))
    r_const = e_bar * r_c2c
    sr_const = float(np.mean(r_const) / np.std(r_const, ddof=1) * math.sqrt(252.0))
    cost_rate = float(cost_bps) * 1e-4

    rng = np.random.default_rng(seed)
    shifts = rng.integers(min_shift, n - min_shift + 1, size=n_reps)
    null_deltas = np.empty(n_reps, dtype=np.float64)
    sqrt_252 = math.sqrt(252.0)

    for b, k in enumerate(shifts):
        en = np.roll(e_seq, int(k))
        eo = np.roll(en, 1)
        de = np.abs(en - eo)
        sw = de > 1e-12
        gross = np.where(sw, (1.0 + eo * r_on) * (1.0 + en * r_id) - 1.0, eo * r_c2c)
        net = gross - cost_rate * de
        sd = float(np.std(net, ddof=1))
        sr = float(np.mean(net) / sd * sqrt_252) if sd > 0.0 else np.nan
        null_deltas[b] = sr - sr_const

    valid = null_deltas[np.isfinite(null_deltas)]
    pct = float(np.mean(valid <= obs_delta_sharpe) * 100.0)
    p_emp = float((1 + np.sum(valid >= obs_delta_sharpe)) / (len(valid) + 1))
    return {
        "n_reps": int(len(valid)),
        "min_shift": int(min_shift),
        "seed": int(seed),
        "obs_delta_sharpe": float(obs_delta_sharpe),
        "null_mean": float(np.mean(valid)),
        "null_sd": float(np.std(valid, ddof=1)),
        "null_p05": float(np.quantile(valid, 0.05)),
        "null_p50": float(np.quantile(valid, 0.50)),
        "null_p95": float(np.quantile(valid, 0.95)),
        "obs_percentile": pct,
        "p_empirical_one_sided": p_emp,
    }


def _fmt_pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:+.{digits}f}%" if np.isfinite(x) else "n/a"


def _fmt_pct_unsigned(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%" if np.isfinite(x) else "n/a"


def _fmt_f(x: float, digits: int = 3, signed: bool = False) -> str:
    if not np.isfinite(x):
        return "n/a"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def run_ma_experiment() -> dict[str, Any]:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    assert PREREG_PATH.exists(), f"Missing PREREG.md at {PREREG_PATH}"
    prereg_sha = sha256_file(PREREG_PATH)

    # 1. Load open-based causal sg0 & EW (2011–2024, strictly <= 2024-12-31)
    df = load_open_based_sg0_and_ew(use_cache=True)
    assert_max_date_le_2024(df, "ma_open_sg0_ew")
    df_valid = df.filter(
        pl.col("sg0_ret").is_not_null()
        & pl.col("sg0_ret_on").is_not_null()
        & pl.col("sg0_ret_id_port").is_not_null()
        & pl.col("ew_nav").is_not_null()
    ).sort("date")
    assert_max_date_le_2024(df_valid, "ma_valid_series")

    dates = df_valid["date"].to_list()
    years = np.array([d.year for d in dates], dtype=np.int32)
    sg0_nav = df_valid["sg0_nav"].to_numpy().astype(np.float64)
    ew_nav = df_valid["ew_nav"].to_numpy().astype(np.float64)
    sg0_c2c = df_valid["sg0_ret"].to_numpy().astype(np.float64)
    sg0_on = df_valid["sg0_ret_on"].to_numpy().astype(np.float64)
    sg0_id_port = df_valid["sg0_ret_id_port"].to_numpy().astype(np.float64)
    sg0_id_ew = df_valid["sg0_ret_id"].to_numpy().astype(np.float64)

    # Identical evaluation mask across all 112 cells: 2012-01-01 .. 2024-12-31
    eval_mask = np.array([EVAL_START <= d <= EVAL_END for d in dates], dtype=bool)
    eval_dates = [d for d, m in zip(dates, eval_mask) if m]
    eval_years = years[eval_mask]
    n_eval = len(eval_dates)
    assert eval_dates[0].year == 2012 and eval_dates[-1] <= MAX_ALLOWED_DATE

    sg0_eval_c2c = sg0_c2c[eval_mask]
    sg0_eval_on = sg0_on[eval_mask]
    sg0_eval_id = sg0_id_port[eval_mask]

    # Check stock-level r_id_ew vs portfolio-consistent r_id_port discrepancy
    id_diff_bp = float(np.mean(np.abs(sg0_id_ew[eval_mask] - sg0_id_port[eval_mask])) * 1e4)

    # 2. Evaluate all 112 grid cells on identical 2012–2024 calendar
    cells = build_ma_grid()
    assert len(cells) == 112
    primary_cell = MACell("R1", 5, 20, 0.5, "sg0")
    primary_idx = next(i for i, c in enumerate(cells) if c == primary_cell)

    nav_by_sig = {"sg0": sg0_nav, "EW": ew_nav}
    R_rules = np.empty((len(cells), n_eval), dtype=np.float64)
    R_bench = np.empty((len(cells), n_eval), dtype=np.float64)
    cell_records: list[dict[str, Any]] = []
    primary_exec: dict[str, np.ndarray] = {}

    for idx_c, cell in enumerate(cells):
        tgt = compute_signal_exposure(nav_by_sig[cell.signal_index], cell)
        ex = apply_open_execution(
            tgt, sg0_c2c, sg0_on, sg0_id_port, eval_mask, lag=1, cost_bps=DEFAULT_COST_BPS
        )
        m_rule = compute_strategy_metrics(ex["net_ret"], sg0_eval_c2c, ex["e_new"], ex["switched"], ex["cost"])
        r_b, m_bench = make_const_exposure_metrics(m_rule["avg_exposure"], sg0_eval_c2c)
        R_rules[idx_c] = ex["net_ret"]
        R_bench[idx_c] = r_b
        if idx_c == primary_idx:
            primary_exec = ex
            primary_tgt = tgt

        # Also check ex-2015 and 2016–2024 quick ΔSharpe for every cell
        m_ex15 = eval_years != 2015
        m_1624 = eval_years >= 2016
        d_sr_ex15 = (
            compute_strategy_metrics(ex["net_ret"][m_ex15], sg0_eval_c2c[m_ex15], ex["e_new"][m_ex15], ex["switched"][m_ex15], ex["cost"][m_ex15])["sharpe"]
            - make_const_exposure_metrics(float(np.mean(ex["e_new"][m_ex15])), sg0_eval_c2c[m_ex15])[1]["sharpe"]
        )
        d_sr_1624 = (
            compute_strategy_metrics(ex["net_ret"][m_1624], sg0_eval_c2c[m_1624], ex["e_new"][m_1624], ex["switched"][m_1624], ex["cost"][m_1624])["sharpe"]
            - make_const_exposure_metrics(float(np.mean(ex["e_new"][m_1624])), sg0_eval_c2c[m_1624])[1]["sharpe"]
        )

        cell_records.append(
            {
                "cell_idx": idx_c,
                "cell_id": cell.cell_id,
                "family": cell.family,
                "s": cell.s,
                "l": cell.l,
                "e_low": cell.e_low,
                "signal_index": cell.signal_index,
                "days": n_eval,
                "avg_exposure": m_rule["avg_exposure"],
                "annual_return": m_rule["annual_return"],
                "bench_annual_return": m_bench["annual_return"],
                "delta_annual_return": m_rule["annual_return"] - m_bench["annual_return"],
                "sharpe": m_rule["sharpe"],
                "bench_sharpe": m_bench["sharpe"],
                "delta_sharpe": m_rule["sharpe"] - m_bench["sharpe"],
                "delta_sharpe_ex2015": float(d_sr_ex15),
                "delta_sharpe_2016_2024": float(d_sr_1624),
                "max_drawdown": m_rule["max_drawdown"],
                "bench_max_drawdown": m_bench["max_drawdown"],
                "cdar_95": m_rule["cdar_95"],
                "bench_cdar_95": m_bench["cdar_95"],
                "delta_cdar_95": m_rule["cdar_95"] - m_bench["cdar_95"],
                "ulcer_index": m_rule["ulcer_index"],
                "bench_ulcer_index": m_bench["ulcer_index"],
                "switches_per_yr": m_rule["switches_per_yr"],
                "ann_cost_bps": m_rule["ann_cost_bps"],
                "upside_capture": m_rule["upside_capture"],
                "downside_capture": m_rule["downside_capture"],
                "capture_asymmetry": m_rule["capture_asymmetry"],
                "downside_capture_bot10": m_rule["downside_capture_bot10"],
            }
        )

    # 3. Studentized Romano–Wolf across all 112 cells (mean_block=20 AND block-40 sensitivity)
    print(f"[MA] Running studentized Romano-Wolf over 112 cells (B=10,000, block=20 & 40)...", flush=True)
    rw20 = romano_wolf_studentized_sharpe_diff(
        R_rules, R_bench, mean_block=20.0, n_boot=10_000, seed=SEED_RW_B20, one_sided=True
    )
    rw40 = romano_wolf_studentized_sharpe_diff(
        R_rules, R_bench, mean_block=40.0, n_boot=10_000, seed=SEED_RW_B40, one_sided=True
    )
    for idx_c, rec in enumerate(cell_records):
        rec["lw_hac_se_b20"] = float(rw20["lw_hac_se"][idx_c])
        rec["t_stat_b20"] = float(rw20["t_stat"][idx_c])
        rec["raw_p_one_sided_b20"] = float(rw20["raw_p_boot"][idx_c])
        rec["rw_p_b20"] = float(rw20["rw_p"][idx_c])
        rec["lw_hac_se_b40"] = float(rw40["lw_hac_se"][idx_c])
        rec["t_stat_b40"] = float(rw40["t_stat"][idx_c])
        rec["raw_p_one_sided_b40"] = float(rw40["raw_p_boot"][idx_c])
        rec["rw_p_b40"] = float(rw40["rw_p"][idx_c])

    surface_df = pd.DataFrame(cell_records)
    surface_df.to_csv(RESULTS_DIR / "ma_surface_112.csv", index=False)

    # 4. Primary cell detailed evaluation: lenses, per-year, t+2 lag, 40 bp cost, additive check, random-timing null
    primary_boot = stationary_bootstrap_sharpe_diff(
        R_rules[primary_idx], R_bench[primary_idx], mean_block=20.0, n_boot=10_000, seed=SEED_PRIMARY_BOOT
    )
    primary_boot_b40 = stationary_bootstrap_sharpe_diff(
        R_rules[primary_idx], R_bench[primary_idx], mean_block=40.0, n_boot=10_000, seed=SEED_PRIMARY_BOOT + 1
    )

    # t+2 lag robustness
    ex_lag2 = apply_open_execution(
        primary_tgt, sg0_c2c, sg0_on, sg0_id_port, eval_mask, lag=2, cost_bps=DEFAULT_COST_BPS
    )
    m_lag2 = compute_strategy_metrics(ex_lag2["net_ret"], sg0_eval_c2c, ex_lag2["e_new"], ex_lag2["switched"], ex_lag2["cost"])
    r_b_lag2, m_b_lag2 = make_const_exposure_metrics(m_lag2["avg_exposure"], sg0_eval_c2c)
    boot_lag2 = stationary_bootstrap_sharpe_diff(
        ex_lag2["net_ret"], r_b_lag2, mean_block=20.0, n_boot=10_000, seed=SEED_PRIMARY_BOOT + 2
    )

    # 40 bp cost sensitivity
    ex_40bp = apply_open_execution(
        primary_tgt, sg0_c2c, sg0_on, sg0_id_port, eval_mask, lag=1, cost_bps=SENS_COST_BPS
    )
    m_40bp = compute_strategy_metrics(ex_40bp["net_ret"], sg0_eval_c2c, ex_40bp["e_new"], ex_40bp["switched"], ex_40bp["cost"])
    r_b_40bp, m_b_40bp = make_const_exposure_metrics(m_40bp["avg_exposure"], sg0_eval_c2c)
    boot_40bp = stationary_bootstrap_sharpe_diff(
        ex_40bp["net_ret"], r_b_40bp, mean_block=20.0, n_boot=10_000, seed=SEED_PRIMARY_BOOT + 3
    )

    # Additive linear split cross-check (using stock-level equal-weight r_id)
    ex_lin = apply_open_execution(
        primary_tgt, sg0_c2c, sg0_on, sg0_id_ew, eval_mask, lag=1, cost_bps=DEFAULT_COST_BPS, additive_split=True
    )
    m_lin = compute_strategy_metrics(ex_lin["net_ret"], sg0_eval_c2c, ex_lin["e_new"], ex_lin["switched"], ex_lin["cost"])
    _, m_b_lin = make_const_exposure_metrics(m_lin["avg_exposure"], sg0_eval_c2c)

    # Random-timing null (B=2,000 circular shifts >= 60 days)
    rand_null = run_random_timing_null(
        primary_exec["e_new"],
        sg0_eval_c2c,
        sg0_eval_on,
        sg0_eval_id,
        obs_delta_sharpe=float(primary_boot["delta_sharpe"]),
        min_shift=60,
        n_reps=2000,
        cost_bps=DEFAULT_COST_BPS,
        seed=SEED_RAND_SHIFT,
    )

    # Lenses: Full, ex-2015, ex-2024-09..11, 2016–2024
    lens_defs: list[tuple[str, np.ndarray]] = [
        ("Full (2012-2024)", np.ones(n_eval, dtype=bool)),
        ("ex-2015", eval_years != 2015),
        ("ex-2024-09..11", np.array([not (EX_EPISODE_START <= d <= EX_EPISODE_END) for d in eval_dates], dtype=bool)),
        ("2016-2024", eval_years >= 2016),
    ]
    lens_rows: list[dict[str, Any]] = []
    lens_boots: dict[str, dict[str, Any]] = {}
    for l_name, mask in lens_defs:
        r_p = primary_exec["net_ret"][mask]
        e_p = primary_exec["e_new"][mask]
        sw_p = primary_exec["switched"][mask]
        c_p = primary_exec["cost"][mask]
        b_all = sg0_eval_c2c[mask]

        m_p = compute_strategy_metrics(r_p, b_all, e_p, sw_p, c_p)
        r_c, m_c = make_const_exposure_metrics(m_p["avg_exposure"], b_all)
        _, m_ai = make_const_exposure_metrics(1.0, b_all)
        if l_name == "Full (2012-2024)":
            sb = primary_boot
        else:
            sb = stationary_bootstrap_sharpe_diff(r_p, r_c, mean_block=20.0, n_boot=10_000, seed=SEED_PRIMARY_BOOT + 10)
        lens_boots[l_name] = sb

        for arm_lbl, met in (("Primary MA", m_p), ("Const(e_bar)", m_c), ("Always-In", m_ai)):
            lens_rows.append(
                {
                    "lens": l_name,
                    "arm": arm_lbl,
                    **met,
                    "delta_sharpe_vs_const": (m_p["sharpe"] - m_c["sharpe"]) if arm_lbl == "Primary MA" else np.nan,
                    "p_one_sided_vs_const": sb["p_one_sided_gt"] if arm_lbl == "Primary MA" else np.nan,
                }
            )

    # Per calendar year table (2012..2024) + lag-1 autocorrelation of sg0 by year
    per_year_rows: list[dict[str, Any]] = []
    for yr in range(2012, 2025):
        mask = eval_years == yr
        r_p = primary_exec["net_ret"][mask]
        e_p = primary_exec["e_new"][mask]
        sw_p = primary_exec["switched"][mask]
        c_p = primary_exec["cost"][mask]
        b_all = sg0_eval_c2c[mask]
        m_p = compute_strategy_metrics(r_p, b_all, e_p, sw_p, c_p)
        _, m_c = make_const_exposure_metrics(m_p["avg_exposure"], b_all)
        _, m_ai = make_const_exposure_metrics(1.0, b_all)
        ac1 = float(np.corrcoef(b_all[:-1], b_all[1:])[0, 1]) if len(b_all) > 2 else np.nan
        per_year_rows.append(
            {
                "year": yr,
                "days": int(mask.sum()),
                "e_bar": m_p["avg_exposure"],
                "switches": m_p["switches_total"],
                "primary_cum": m_p["cumulative"],
                "const_cum": m_c["cumulative"],
                "always_in_cum": m_ai["cumulative"],
                "primary_sharpe": m_p["sharpe"],
                "const_sharpe": m_c["sharpe"],
                "always_in_sharpe": m_ai["sharpe"],
                "delta_sharpe": m_p["sharpe"] - m_c["sharpe"],
                "primary_mdd": m_p["max_drawdown"],
                "const_mdd": m_c["max_drawdown"],
                "always_in_mdd": m_ai["max_drawdown"],
                "sg0_ac1": ac1,
            }
        )
    full_ac1 = float(np.corrcoef(sg0_eval_c2c[:-1], sg0_eval_c2c[1:])[0, 1])

    # 5. Four neighboring cells check (S ± 1 step, L ± 1 step around primary R1 S=5 L=20 e=0.5 sg0)
    neighbor_cells = [
        MACell("R1", 3, 20, 0.5, "sg0"),
        MACell("R1", 10, 20, 0.5, "sg0"),
        MACell("R1", 5, 15, 0.5, "sg0"),
        MACell("R1", 5, 30, 0.5, "sg0"),
    ]
    rec_by_id = {r["cell_id"]: r for r in cell_records}
    neighbor_checks = [
        {
            "cell_id": nc.cell_id,
            "s": nc.s,
            "l": nc.l,
            "delta_sharpe": rec_by_id[nc.cell_id]["delta_sharpe"],
            "raw_p_b20": rec_by_id[nc.cell_id]["raw_p_one_sided_b20"],
            "rw_p_b20": rec_by_id[nc.cell_id]["rw_p_b20"],
            "positive": bool(rec_by_id[nc.cell_id]["delta_sharpe"] > 0.0),
        }
        for nc in neighbor_cells
    ]

    # 6. Candidate Gate evaluation (strictly per synthesis v0.2: ALL 5 required)
    g1_t1_sig = bool(primary_boot["delta_sharpe"] > 0.0 and primary_boot["p_one_sided_gt"] < 0.05)
    g2_t2_pos = bool(boot_lag2["delta_sharpe"] > 0.0)
    g3_ex15_pos = bool(lens_boots["ex-2015"]["delta_sharpe"] > 0.0)
    g4_1624_pos = bool(lens_boots["2016-2024"]["delta_sharpe"] > 0.0)
    g5_neighbors = all(nc["positive"] for nc in neighbor_checks)
    gate_pass = bool(g1_t1_sig and g2_t2_pos and g3_ex15_pos and g4_1624_pos and g5_neighbors)

    gate_checks = {
        "G1_t1_one_sided_p_lt_0_05": {"pass": g1_t1_sig, "delta_sharpe": float(primary_boot["delta_sharpe"]), "p_one_sided": float(primary_boot["p_one_sided_gt"])},
        "G2_t2_lag_delta_sharpe_gt_0": {"pass": g2_t2_pos, "delta_sharpe": float(boot_lag2["delta_sharpe"]), "p_one_sided": float(boot_lag2["p_one_sided_gt"])},
        "G3_ex2015_delta_sharpe_gt_0": {"pass": g3_ex15_pos, "delta_sharpe": float(lens_boots["ex-2015"]["delta_sharpe"]), "p_one_sided": float(lens_boots["ex-2015"]["p_one_sided_gt"])},
        "G4_2016_2024_delta_sharpe_gt_0": {"pass": g4_1624_pos, "delta_sharpe": float(lens_boots["2016-2024"]["delta_sharpe"]), "p_one_sided": float(lens_boots["2016-2024"]["p_one_sided_gt"])},
        "G5_all_4_neighbors_gt_0": {"pass": g5_neighbors, "neighbors": neighbor_checks},
        "ALL_PASS_CANDIDATE": gate_pass,
    }

    # 7. Descriptive signal indices: sh000001 (SSE Composite) and sh000852 (CSI 1000) from 2018-08
    desc_idx_rows: list[dict[str, Any]] = []
    sg0_pd = df_valid.select("date", "sg0_ret", "sg0_ret_on", "sg0_ret_id_port").to_pandas()
    sg0_pd["date"] = pd.to_datetime(sg0_pd["date"])
    for sym_code, sym_name in (("sh000001", "SSE Composite"), ("sh000852", "CSI 1000")):
        idx_df = load_index_daily(sym_code, max_date=MAX_ALLOWED_DATE)
        m_df = pd.merge(sg0_pd, idx_df[["date", "close"]], on="date", how="inner").sort_values("date").reset_index(drop=True)
        nav_i = m_df["close"].to_numpy(dtype=np.float64)
        tgt_i = compute_signal_exposure(nav_i, MACell("R1", 5, 20, 0.5, sym_code))
        # Evaluate strictly after 2018-11-01 (ensuring >= 25d warm-up from 2018-08)
        d_list = [ts.date() for ts in m_df["date"]]
        ev_i = np.array([d >= dt.date(2019, 1, 1) for d in d_list], dtype=bool)
        ex_i = apply_open_execution(
            tgt_i,
            m_df["sg0_ret"].to_numpy(dtype=np.float64),
            m_df["sg0_ret_on"].to_numpy(dtype=np.float64),
            m_df["sg0_ret_id_port"].to_numpy(dtype=np.float64),
            ev_i,
            lag=1,
            cost_bps=DEFAULT_COST_BPS,
        )
        b_i = m_df["sg0_ret"].to_numpy(dtype=np.float64)[ev_i]
        met_i = compute_strategy_metrics(ex_i["net_ret"], b_i, ex_i["e_new"], ex_i["switched"], ex_i["cost"])
        r_ci, met_ci = make_const_exposure_metrics(met_i["avg_exposure"], b_i)
        sb_i = stationary_bootstrap_sharpe_diff(ex_i["net_ret"], r_ci, mean_block=20.0, n_boot=5_000, seed=SEED_PRIMARY_BOOT + 50)
        desc_idx_rows.append(
            {
                "symbol": sym_code,
                "name": sym_name,
                "window": f"{d_list[int(np.flatnonzero(ev_i)[0])]}..{d_list[-1]}",
                "days": met_i["days"],
                "avg_exposure": met_i["avg_exposure"],
                "annual_return": met_i["annual_return"],
                "const_annual_return": met_ci["annual_return"],
                "sharpe": met_i["sharpe"],
                "const_sharpe": met_ci["sharpe"],
                "delta_sharpe": float(sb_i["delta_sharpe"]),
                "p_one_sided": float(sb_i["p_one_sided_gt"]),
                "max_drawdown": met_i["max_drawdown"],
                "const_mdd": met_ci["max_drawdown"],
                "switches_per_yr": met_i["switches_per_yr"],
            }
        )

    # 8. Descriptive V4 Overlay (2022–2024, spent) via exact unmodified decision_v3.run_ledger
    print("[MA] Running descriptive V4 overlay via unmodified decision_v3.run_ledger...", flush=True)
    mkt_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
        "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
    ]
    panel_w = trim_panel_to_work_window(
        load_truncated_panel(use_cache=True, columns=mkt_cols),
        dt.date(2021, 11, 1),
    )
    prepared = prepare_market(panel_w)
    pred = load_explicit_predictions()

    # Exposure map for each execution date d: primary rule's e_new[d] (decided strictly from closes <= prev_date!)
    exp_map = {pd.Timestamp(d): float(ev) for d, ev in zip(eval_dates, primary_exec["e_new"])}
    d_v4_base, _, st_v4_base = run_preset("V4", pred, prepared=prepared, costfree=False, record=False)
    d_v4_ma, _, st_v4_ma = run_preset("V4", pred, prepared=prepared, costfree=False, record=False, exposure=exp_map)
    # Closest discrete constant exposure to primary's 2022-2024 mean exposure (for comparison inside decision_v3)
    e_2224 = [exp_map.get(pd.Timestamp(d).normalize(), 1.0) for d in d_v4_base["date"]]
    e_bar_2224 = float(np.mean(e_2224))
    nearest_const = min((0.5, 0.75, 1.0), key=lambda x: abs(x - e_bar_2224))
    exp_const_map = {pd.Timestamp(d): float(nearest_const) for d in d_v4_base["date"]}
    d_v4_const, _, st_v4_const = run_preset("V4", pred, prepared=prepared, costfree=False, record=False, exposure=exp_const_map)

    def _v4_summary(name: str, d_df: pd.DataFrame, st: dict[str, Any]) -> dict[str, Any]:
        dt_s = pd.to_datetime(d_df["date"]).dt.date
        m_ex = np.array([not (EX_EPISODE_START <= x <= EX_EPISODE_END) for x in dt_s], dtype=bool)
        r_full = d_df["return_"].to_numpy(dtype=np.float64)
        r_ex = r_full[m_ex]
        def _calc(arr: np.ndarray) -> dict[str, float]:
            nv = np.cumprod(1.0 + arr)
            pk = np.maximum.accumulate(np.r_[1.0, nv])[1:]
            sd = float(np.std(arr, ddof=1))
            return {
                "cagr": float(nv[-1] ** (252.0 / len(arr)) - 1.0),
                "sharpe": float(np.mean(arr) / sd * math.sqrt(252.0)) if sd > 0 else np.nan,
                "mdd": float(np.min(nv / pk - 1.0)),
                "cdar_95": cdar_95(arr),
            }
        return {
            "arm": name,
            "full": _calc(r_full),
            "ex_ep": _calc(r_ex),
            "mean_target_exposure": float(d_df["target_exposure"].mean()),
            "mean_actual_exposure": float(d_df["actual_exposure"].mean()),
            "forced_trims": int(st.get("forced_trims", 0)),
            "forced_trim_days": int(st.get("forced_trim_days", 0)),
            "cash_withheld_days": int(st.get("cash_withheld_days", 0)),
            "total_cost_rmb": float(d_df["cost"].sum()),
        }

    v4_overlay = {
        "primary_e_bar_2022_2024": e_bar_2224,
        "nearest_discrete_const": nearest_const,
        "arms": [
            _v4_summary("V4 Always-In (e=1.0)", d_v4_base, st_v4_base),
            _v4_summary("V4 + Primary MA (decision_v3)", d_v4_ma, st_v4_ma),
            _v4_summary(f"V4 + Const({nearest_const:.2f}) (decision_v3)", d_v4_const, st_v4_const),
        ],
    }

    del panel_w, prepared, pred
    gc.collect()

    # Save daily primary series for reproducibility
    pd.DataFrame(
        {
            "date": eval_dates,
            "sg0_ret_c2c": sg0_eval_c2c,
            "sg0_ret_on": sg0_eval_on,
            "sg0_ret_id_port": sg0_eval_id,
            "e_old": primary_exec["e_old"],
            "e_new": primary_exec["e_new"],
            "switched": primary_exec["switched"],
            "cost": primary_exec["cost"],
            "primary_net_ret": primary_exec["net_ret"],
            "const_e_bar_ret": R_bench[primary_idx],
        }
    ).to_parquet(RESULTS_DIR / "ma_primary_daily.parquet", index=False)

    elapsed = time.perf_counter() - t0
    mem = check_memory_headroom("ma_finish")

    summary: dict[str, Any] = {
        "experiment": "E022",
        "idea_id": "I024",
        "trial_family": "l7_ma",
        "prereg_sha256": prereg_sha,
        "eval_window": f"{eval_dates[0]}..{eval_dates[-1]}",
        "n_eval_days": n_eval,
        "n_grid_cells": len(cells),
        "primary_cell": asdict(primary_cell),
        "id_ew_vs_port_mean_abs_diff_bp": id_diff_bp,
        "sg0_full_ac1": full_ac1,
        "primary_boot_b20": primary_boot,
        "primary_boot_b40": primary_boot_b40,
        "primary_lag2_boot": boot_lag2,
        "primary_lag2_metrics": m_lag2,
        "primary_40bp_boot": boot_40bp,
        "primary_40bp_metrics": m_40bp,
        "primary_linear_split_check": {
            "delta_sharpe": float(m_lin["sharpe"] - m_b_lin["sharpe"]),
            "annual_return": float(m_lin["annual_return"]),
            "sharpe": float(m_lin["sharpe"]),
        },
        "random_timing_null": rand_null,
        "gate_checks": gate_checks,
        "verdict": "PASS_CANDIDATE" if gate_pass else "FAIL",
        "rw_summary": {
            "n_sig_raw_05_b20": int(np.sum(surface_df["raw_p_one_sided_b20"] < 0.05)),
            "n_sig_rw_05_b20": int(np.sum(surface_df["rw_p_b20"] < 0.05)),
            "n_sig_rw_10_b20": int(np.sum(surface_df["rw_p_b20"] < 0.10)),
            "n_sig_rw_05_b40": int(np.sum(surface_df["rw_p_b40"] < 0.05)),
            "n_sig_rw_10_b40": int(np.sum(surface_df["rw_p_b40"] < 0.10)),
            "primary_rw_p_b20": float(rec_by_id[primary_cell.cell_id]["rw_p_b20"]),
            "primary_rw_p_b40": float(rec_by_id[primary_cell.cell_id]["rw_p_b40"]),
            "best_cell_b20": surface_df.sort_values("t_stat_b20", ascending=False).iloc[0].to_dict(),
        },
        "lens_rows": lens_rows,
        "per_year_rows": per_year_rows,
        "descriptive_indices": desc_idx_rows,
        "v4_overlay": v4_overlay,
        "elapsed_seconds": elapsed,
        "peak_rss_gib": mem["tree_rss_gib"],
    }

    (RESULTS_DIR / "ma_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    _write_ma_report(summary, surface_df)
    _log_ma_records(summary)
    return summary


def _write_ma_report(summary: dict[str, Any], surface_df: pd.DataFrame) -> None:
    gate = summary["gate_checks"]
    verdict = summary["verdict"]
    p20 = summary["primary_boot_b20"]
    p40 = summary["primary_boot_b40"]
    pl2 = summary["primary_lag2_boot"]
    p40c = summary["primary_40bp_boot"]
    rn = summary["random_timing_null"]
    rws = summary["rw_summary"]

    lines: list[str] = [
        "# L7 Module MA (I024 / E022) — Moving-Average Exposure Rules Report",
        "",
        f"- **Verdict:** **`{verdict}`** (`PASS_CANDIDATE` requires all 5 pre-registered gate checks; MA is an exploratory family `l7_ma` separate from the closed L7 Holm family; any candidate proceeds to its own pre-registered one-shot index test on `2025-01..2026-09`).",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/ma/PREREG.md) (`sha256`: `{summary['prereg_sha256']}`).",
        f"- **Sample & Calendar:** `{summary['eval_window']}` ({summary['n_eval_days']} trading days, 2011 warm-up, strictly `<= 2024-12-31`, identical across all {summary['n_grid_cells']} unique cells).",
        f"- **Primary cell (frozen):** `R1, S=5, L=20, e_low=0.5, signal=sg0, t+1 open execution, 20 bp/|Δe|`.",
        f"- **Mathematical equivalence note:** Because simple moving average slope satisfies `MA_k(t) - MA_k(t-1) = (NAV_t - NAV_{{t-k}}) / k`, rule family **R1** (`MA_S` slope `< 0` AND `MA_L` slope `< 0`) is mathematically identical to a **dual time-series momentum (TSMOM)** rule: `P_t < P_{{t-5}}` AND `P_t < P_{{t-20}}`.",
        "",
        "## 1. Returns Summary: Primary vs `Const(ē)` vs Always-In",
        "",
        "### 1.1 Across Lenses (`Full`, `ex-2015`, `ex-2024-09..11`, `2016–2024`)",
        "",
        "| Lens | Arm | Days | Avg Exp `ē` | CAGR | Ann Vol | Sharpe | `ΔSharpe` vs `Const(ē)` | 1-sided `p` | Max DD | CDaR(95%) | Ulcer | Sw/yr |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["lens_rows"]:
        ds = _fmt_f(r["delta_sharpe_vs_const"], 3, signed=True) if np.isfinite(r["delta_sharpe_vs_const"]) else "—"
        pv = _fmt_f(r["p_one_sided_vs_const"], 4) if np.isfinite(r["p_one_sided_vs_const"]) else "—"
        lines.append(
            f"| {r['lens']} | **{r['arm']}** | {r['days']} | {r['avg_exposure']:.3f} | "
            f"{_fmt_pct(r['annual_return'])} | {_fmt_pct_unsigned(r['ann_vol'])} | {_fmt_f(r['sharpe'], 3)} | "
            f"{ds} | {pv} | {_fmt_pct(r['max_drawdown'])} | {_fmt_pct_unsigned(r['cdar_95'])} | "
            f"{_fmt_pct_unsigned(r['ulcer_index'])} | {r['switches_per_yr']:.1f} |"
        )

    lines.extend([
        "",
        "### 1.2 Per Calendar Year (`2012–2024`) & `sg0` Lag-1 Autocorrelation",
        "",
        f"Full-sample `sg0` lag-1 daily return autocorrelation: `{summary['sg0_full_ac1']:+.4f}`.",
        "",
        "| Year | Days | `ē` | Switches | Primary Ret | `Const(ē)` Ret | Always-In Ret | Primary SR | `Const(ē)` SR | `ΔSR` | Primary MDD | Always-In MDD | `sg0` AC(1) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for yr in summary["per_year_rows"]:
        lines.append(
            f"| {yr['year']} | {yr['days']} | {yr['e_bar']:.3f} | {yr['switches']} | "
            f"{_fmt_pct(yr['primary_cum'])} | {_fmt_pct(yr['const_cum'])} | {_fmt_pct(yr['always_in_cum'])} | "
            f"{_fmt_f(yr['primary_sharpe'], 2)} | {_fmt_f(yr['const_sharpe'], 2)} | {_fmt_f(yr['delta_sharpe'], 2, signed=True)} | "
            f"{_fmt_pct(yr['primary_mdd'])} | {_fmt_pct(yr['always_in_mdd'])} | {yr['sg0_ac1']:+.3f} |"
        )

    # 2. Candidate Gate
    lines.extend([
        "",
        "## 2. Candidate Gate Evaluation (All 5 Required)",
        "",
        "| Check | Criterion | Observed | Status |",
        "|---|---|---|---|",
        f"| **G1** | `t+1 open` one-sided `p < 0.05` (`ΔSR > 0`, block=20, B=10,000) | `ΔSR = {p20['delta_sharpe']:+.4f}`, `p = {p20['p_one_sided_gt']:.4f}` (block=40 `p = {p40['p_one_sided_gt']:.4f}`, LW-HAC SE = `{p20['lw_hac_se']:.4f}`) | **{'PASS' if gate['G1_t1_one_sided_p_lt_0_05']['pass'] else 'FAIL'}** |",
        f"| **G2** | `t+2 open` lag `ΔSR > 0` | `ΔSR = {pl2['delta_sharpe']:+.4f}` (`p = {pl2['p_one_sided_gt']:.4f}`) | **{'PASS' if gate['G2_t2_lag_delta_sharpe_gt_0']['pass'] else 'FAIL'}** |",
        f"| **G3** | `ex-2015` lens `ΔSR > 0` | `ΔSR = {gate['G3_ex2015_delta_sharpe_gt_0']['delta_sharpe']:+.4f}` (`p = {gate['G3_ex2015_delta_sharpe_gt_0']['p_one_sided']:.4f}`) | **{'PASS' if gate['G3_ex2015_delta_sharpe_gt_0']['pass'] else 'FAIL'}** |",
        f"| **G4** | `2016–2024` lens `ΔSR > 0` (comparable with Module T) | `ΔSR = {gate['G4_2016_2024_delta_sharpe_gt_0']['delta_sharpe']:+.4f}` (`p = {gate['G4_2016_2024_delta_sharpe_gt_0']['p_one_sided']:.4f}`) | **{'PASS' if gate['G4_2016_2024_delta_sharpe_gt_0']['pass'] else 'FAIL'}** |",
        f"| **G5** | All 4 neighbors (`S±1`, `L±1`) `ΔSR > 0` | " + ", ".join(f"`({n['s']},{n['l']})`: `{n['delta_sharpe']:+.3f}`" for n in gate["G5_all_4_neighbors_gt_0"]["neighbors"]) + f" | **{'PASS' if gate['G5_all_4_neighbors_gt_0']['pass'] else 'FAIL'}** |",
        f"| **Gate** | **ALL 5** | **`{verdict}`** | **{'PASS' if gate['ALL_PASS_CANDIDATE'] else 'FAIL'}** |",
    ])

    # 3. Secondary Metrics, Cost Sensitivity, Random-Timing Null
    p_row = surface_df[surface_df["cell_id"] == "R1_S5_L20_e05_sg0"].iloc[0]
    lines.extend([
        "",
        "## 3. Secondary Metrics, Robustness & Random-Timing Null",
        "",
        f"- **Tail drawdown & risk (Primary vs `Const(ē)`):** `ΔCDaR(95%) = {p_row['delta_cdar_95']*100:+.2f} pp` (`{p_row['cdar_95']*100:.2f}%` vs `{p_row['bench_cdar_95']*100:.2f}%`); Ulcer Index `{p_row['ulcer_index']*100:.2f}%` vs `{p_row['bench_ulcer_index']*100:.2f}%`.",
        f"- **Capture asymmetry (vs Always-In `sg0`):** Upside capture `{p_row['upside_capture']:.3f}`, Downside capture `{p_row['downside_capture']:.3f}`, Asymmetry (`Up − Down`) = `{p_row['capture_asymmetry']:+.3f}`; Bottom-10% down-day capture `{p_row['downside_capture_bot10']:.3f}`.",
        f"- **Activity & cost:** `{p_row['switches_per_yr']:.1f}` switches/yr, annualized cost `{p_row['ann_cost_bps']:.1f}` bp/yr at 20 bp/|Δe|.",
        f"- **40 bp cost sensitivity:** CAGR `{_fmt_pct(summary['primary_40bp_metrics']['annual_return'])}`, `ΔSharpe = {p40c['delta_sharpe']:+.4f}` (one-sided `p = {p40c['p_one_sided_gt']:.4f}`).",
        f"- **Open-split consistency check:** Mean `|r_id_ew - r_id_port| = {summary['id_ew_vs_port_mean_abs_diff_bp']:.3f}` bp/d; linear additive open-split with stock-level `r_id_ew` yields `ΔSharpe = {summary['primary_linear_split_check']['delta_sharpe']:+.4f}` (vs compounded `{p20['delta_sharpe']:+.4f}`).",
        f"- **Random-timing null (`B = {rn['n_reps']}` circular shifts `>= {rn['min_shift']}` days):** Null `ΔSharpe` mean `{rn['null_mean']:+.4f}` (SD `{rn['null_sd']:.4f}`, 5th/50th/95th = `{rn['null_p05']:+.4f}` / `{rn['null_p50']:+.4f}` / `{rn['null_p95']:+.4f}`). Observed `ΔSharpe = {rn['obs_delta_sharpe']:+.4f}` lies at the **{rn['obs_percentile']:.2f}th percentile** (empirical one-sided `p = {rn['p_empirical_one_sided']:.4f}`).",
        "",
        "## 4. Full 112-Cell Surface & Studentized Romano–Wolf Stepdown",
        "",
        f"- **Surface counts (`K = 112` unique cells):** Raw 1-sided `p < 0.05` (block 20): **{rws['n_sig_raw_05_b20']}/112**; Studentized RW `p < 0.05`: **{rws['n_sig_rw_05_b20']}/112** (block 20) / **{rws['n_sig_rw_05_b40']}/112** (block 40); Studentized RW `p < 0.10`: **{rws['n_sig_rw_10_b20']}/112** (block 20) / **{rws['n_sig_rw_10_b40']}/112** (block 40).",
        f"- **Primary cell studentized RW p-value:** `rw_p (block=20) = {rws['primary_rw_p_b20']:.4f}`, `rw_p (block=40) = {rws['primary_rw_p_b40']:.4f}`.",
        f"- **Top studentized cell across 112 cells:** `{rws['best_cell_b20']['cell_id']}` (`ΔSR = {rws['best_cell_b20']['delta_sharpe']:+.4f}`, `t_HAC = {rws['best_cell_b20']['t_stat_b20']:+.2f}`, `rw_p(20) = {rws['best_cell_b20']['rw_p_b20']:.4f}`, `rw_p(40) = {rws['best_cell_b20']['rw_p_b40']:.4f}`).",
        "",
        "### 4.1 Surface Heatmaps (`ΔSharpe` and `rw_p` at block=20)",
        "",
    ])

    for sig in SIG_GRID:
        for e_low in ELOW_GRID:
            e_lbl = "0.0" if e_low == 0.0 else "0.5"
            lines.append(f"#### Signal = `{sig}`, `e_low = {e_lbl}` (`ΔSharpe [rw_p]`)")
            lines.append("")
            lines.append("| Family / S | L = 15 | L = 20 | L = 30 | L = 60 |")
            lines.append("|---|---:|---:|---:|---:|")
            sub = surface_df[(surface_df["signal_index"] == sig) & (surface_df["e_low"] == e_low)]
            for fam, s_list in (("R1", [3, 5, 10]), ("R2", [None]), ("R3", [3, 5, 10])):
                for s_val in s_list:
                    lbl = f"{fam} (S={s_val})" if s_val is not None else "R2 (price<MA_L)"
                    vals = []
                    for l_val in L_GRID:
                        if s_val is None:
                            m = sub[(sub["family"] == fam) & (sub["l"] == l_val)]
                        else:
                            m = sub[(sub["family"] == fam) & (sub["s"] == s_val) & (sub["l"] == l_val)]
                        r0 = m.iloc[0]
                        mark = "**" if (sig == "sg0" and e_low == 0.5 and fam == "R1" and s_val == 5 and l_val == 20) else ""
                        vals.append(f"{mark}{r0['delta_sharpe']:+.3f} [{r0['rw_p_b20']:.3f}]{mark}")
                    lines.append(f"| {lbl} | " + " | ".join(vals) + " |")
            lines.append("")

    # 5. Descriptive signal indices & V4 overlay
    lines.extend([
        "## 5. Descriptive Signal Indices (`2019–2024`, Outside 112-Cell Family)",
        "",
        "| Signal Index | Window | Days | `ē` | CAGR | `Const(ē)` CAGR | Sharpe | `ΔSharpe` | 1-sided `p` | MDD | Sw/yr |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in summary["descriptive_indices"]:
        lines.append(
            f"| `{r['symbol']}` ({r['name']}) | `{r['window']}` | {r['days']} | {r['avg_exposure']:.3f} | "
            f"{_fmt_pct(r['annual_return'])} | {_fmt_pct(r['const_annual_return'])} | {_fmt_f(r['sharpe'], 3)} | "
            f"{_fmt_f(r['delta_sharpe'], 3, signed=True)} | {_fmt_f(r['p_one_sided'], 4)} | {_fmt_pct(r['max_drawdown'])} | {r['switches_per_yr']:.1f} |"
        )

    lines.extend([
        "",
        "## 6. Descriptive V4 Overlay via Unmodified `decision_v3` (`2022–2024`, Spent)",
        "",
        f"Note: `2022–2024` is spent; no verdict is drawn from this section. Primary MA schedule (`ē = {summary['v4_overlay']['primary_e_bar_2022_2024']:.3f}` over 2022–2024) was passed directly to `decision_v3.run_ledger(..., exposure=e_t)` (NOT a NAV multiplier).",
        "",
        "| Arm (`decision_v3`, Net) | Full CAGR | Full Sharpe | Full MDD | Full CDaR95 | ex-2024-09..11 CAGR | ex-2024-09..11 Sharpe | Target Exp | Realized Exp | Forced Trims (Days) | Cash-Withheld Days |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for a in summary["v4_overlay"]["arms"]:
        lines.append(
            f"| **{a['arm']}** | {_fmt_pct(a['full']['cagr'])} | {_fmt_f(a['full']['sharpe'], 3)} | "
            f"{_fmt_pct(a['full']['mdd'])} | {_fmt_pct_unsigned(a['full']['cdar_95'])} | "
            f"{_fmt_pct(a['ex_ep']['cagr'])} | {_fmt_f(a['ex_ep']['sharpe'], 3)} | "
            f"{a['mean_target_exposure']:.3f} | {a['mean_actual_exposure']:.3f} | "
            f"{a['forced_trims']} ({a['forced_trim_days']}) | {a['cash_withheld_days']} |"
        )

    lines.extend([
        "",
        "## 7. Literature Context",
        "",
        "- **Faber (2007):** *A Quantitative Approach to Tactical Asset Allocation* (Journal of Wealth Management) — foundational price-vs-moving-average timing rule (`R2`) showing drawdown reduction and risk-adjusted improvement across asset classes.",
        "- **Moskowitz, Ooi & Pedersen (2012):** *Time Series Momentum* (Journal of Financial Economics) — documents positive autocorrelation / trend persistence across horizons; our primary `R1` slope-and rule is mathematically identical to dual-horizon time-series momentum (`P_t < P_{t-5}` and `P_t < P_{t-20}`).",
        "- **Han, Yang & Zhou (2013):** *A New Anomaly: The Cross-Sectional Profitability of Technical Analysis* (Journal of Financial and Quantitative Analysis) — demonstrates moving-average timing gains are concentrated in high-volatility / low-liquidity / small-cap equities, directly matching our `sg0` small-cap tercile focus.",
        "- **Zakamulin (2017):** *Market Timing with Moving Averages: The Anatomy and Performance of Trading Rules* (Palgrave Macmillan) — formalizes the equivalence between MA slope rules and momentum filters and emphasizes out-of-sample / data-snooping controls (studentized Romano–Wolf) when evaluating multi-parameter MA surfaces.",
        "",
        "## 8. Artifacts",
        "",
        f"- [`ma_summary.json`](file:///D:/quant/research_reframe/l7/ma/results/ma_summary.json)",
        f"- [`ma_surface_112.csv`](file:///D:/quant/research_reframe/l7/ma/results/ma_surface_112.csv)",
        f"- [`ma_primary_daily.parquet`](file:///D:/quant/research_reframe/l7/ma/results/ma_primary_daily.parquet)",
        f"- Elapsed: `{summary['elapsed_seconds']:.1f}s`, RSS: `{summary['peak_rss_gib']:.2f} GiB`.",
    ])

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _log_ma_records(summary: dict[str, Any]) -> None:
    p20 = summary["primary_boot_b20"]
    verdict = summary["verdict"]
    log_attempt(
        "l7_ma",
        {
            "scope": "l7_ma",
            "status": "completed",
            "verdict": verdict,
            "prereg_sha256": summary["prereg_sha256"],
            "n_grid_cells": summary["n_grid_cells"],
            "primary_delta_sharpe": p20["delta_sharpe"],
            "primary_p_one_sided": p20["p_one_sided_gt"],
            "primary_rw_p_b20": summary["rw_summary"]["primary_rw_p_b20"],
            "primary_rw_p_b40": summary["rw_summary"]["primary_rw_p_b40"],
            "lag2_delta_sharpe": summary["primary_lag2_boot"]["delta_sharpe"],
            "rand_null_pct": summary["random_timing_null"]["obs_percentile"],
            "gate_checks": {k: v["pass"] for k, v in summary["gate_checks"].items() if isinstance(v, dict)},
        },
        experiment="E022",
        idea_id="I024",
        fits=0,
    )
    status_cn = "候补通过" if verdict == "PASS_CANDIDATE" else "已否决"
    append_idea_csv(
        "I024",
        date_str="2026-12-04",
        source="用户提出/L7架构综合",
        category="择时/仓位",
        content="短期均线斜率与交叉仓位规则(R1/R2/R3 112格，t+1开盘执行，主单元R1 S=5 L=20 e_low=0.5 sg0，vs Const(e_bar))",
        status=status_cn,
    )
    append_experiment_csv(
        "E022",
        date_str="2026-12-04",
        name="L7 Module MA: 均线仓位规则112格表面与t+1开盘检验",
        ideas="I024",
        metric="ΔSharpe(vs Const(e_bar)), 1-sided boot p, studentized RW p",
        result=f"ΔSR={p20['delta_sharpe']:+.3f}, p={p20['p_one_sided_gt']:.4f}, RW_p(20)={summary['rw_summary']['primary_rw_p_b20']:.4f}, t+2 ΔSR={summary['primary_lag2_boot']['delta_sharpe']:+.3f}",
        conclusion=f"{verdict} ({'全部5项门槛通过，进入2025-01..2026-09指数一次性检验候选' if verdict == 'PASS_CANDIDATE' else '未通过全部5项门槛'})",
        report_path="research_reframe/l7/ma/REPORT.md",
    )


if __name__ == "__main__":
    res = run_ma_experiment()
    p20 = res["primary_boot_b20"]
    print(
        f"\n[MA DONE] verdict={res['verdict']} primary_dSR={p20['delta_sharpe']:+.4f} "
        f"p1={p20['p_one_sided_gt']:.4f} rw20={res['rw_summary']['primary_rw_p_b20']:.4f} "
        f"rw40={res['rw_summary']['primary_rw_p_b40']:.4f} lag2_dSR={res['primary_lag2_boot']['delta_sharpe']:+.4f} "
        f"elapsed={res['elapsed_seconds']:.1f}s"
    )

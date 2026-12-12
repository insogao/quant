"""E070 Amendment A2: Intraday VWAP Support & Resistance (Tolerance Grid + N-Bar Confirmation).

Spec: `research_reframe/l7_design/L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md` §8 (frozen before viewing results).
- Two strictly causal reference lines:
    * Y: Yesterday's 1m VWAP, ex-div adjusted (`vwap_{t-1} * factor_{t-1} / factor_t`).
    * R: Today's running cumulative VWAP from 09:30 strictly through bar `m - 1`, starting 15 min after open (`hhmm_bj >= 945`).
- Percentage tolerance grid: `level(d) = ref * (1 + d)` for `d in {-1.5%, -1.0%, -0.5%, 0%, +0.5%, +1.0%, +1.5%}`.
- Events (first touch per stock-day-line):
    * Support test (from above): `close[m-1] > level[m]` AND `low[m] <= level[m]`.
    * Resistance test (from below): `close[m-1] < level[m]` AND `high[m] >= level[m]`.
- Confirmation (strictly bars `m+1 .. m+N`, `N in {5, 15, 30}`, requiring `m + N < n_bars`):
    * Hold: all `N` closes on original side (`> lvl` for Support, `< lvl` for Resistance).
    * Break: all `N` closes on opposite side (`< lvl` for Support, `> lvl` for Resistance).
    * Undecided: otherwise.
- Metrics:
    * Hold rate & Break rate (and Undecided rate = 1 - Hold - Break).
    * Post-confirmation returns from `close[m+N]` to EOD close and to `t+1` open (ex-div adjusted to day `t`),
      reported separately for Hold and Break confirmations.
- Primary Tests (4: Y/R x Support/Resistance, Holm m=4):
    * Intersection-Union Test (IUT): Hold rate at `d=0` strictly exceeds BOTH `d=-0.5%` and `d=+0.5%`.
    * Daily paired inference (Newey-West HAC / daily clustered SE), `>= 7/9` Discovery years positive, `2022-24` same sign.
    * All three `N in {5, 15, 30}` reported without cherry-picking.
- Strictly <= 2024-12-31, single process, <= 12 threads, <= 12 GB RAM, monthly 1m streaming.
- Logs as A-family 2nd look (`E070_A2`) in `research_reframe/research_log/attempts.jsonl`.
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import os
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "12")
os.environ.setdefault("OMP_NUM_THREADS", "12")

import numpy as np
import polars as pl
from scipy import stats as sp_stats

from research_reframe.common.config import RESEARCH_POLICY
from research_reframe.common.load_1m import iter_1m_months, load_1m
from research_reframe.common.paths import quant_root
from research_reframe.common.stats import newey_west_mean
from research_reframe.l7.patterns.first_red import classify_three_state, holm_adjust
from research_reframe.l7.patterns.run_patterns import _load_daily_matrices
from research_reframe.l7.patterns.study_b3_swing import (
    ATTEMPTS_PATH,
    DISC_END,
    DISC_START,
    OUT_DIR,
    REP_END,
    REP_START,
)

ROOT = quant_root()

D_GRID: tuple[float, ...] = (-0.015, -0.010, -0.005, 0.0, 0.005, 0.010, 0.015)
D_LABELS: tuple[str, ...] = ("-1.5%", "-1.0%", "-0.5%", "0.0%", "+0.5%", "+1.0%", "+1.5%")
IDX_DM05: int = 2
IDX_D0: int = 3
IDX_DP05: int = 4
N_LIST: tuple[int, ...] = (5, 15, 30)
MAX_B: int = 245
SESOI_HOLD_PP: float = 0.50  # +0.50 percentage points above both ±0.5% virtual lines


# ---------------------------------------------------------------------------
# 1. Core Vectorized (G, B) First-Touch & N-Bar Confirmation Engine
# ---------------------------------------------------------------------------

def evaluate_a2_batch(
    high_2d: np.ndarray,
    low_2d: np.ndarray,
    close_2d: np.ndarray,
    close_prev_2d: np.ndarray,
    ref_2d: np.ndarray,
    valid_touch_2d: np.ndarray,
    n_bars: np.ndarray,
    eod_close: np.ndarray,
    next_open: np.ndarray,
    ti_arr: np.ndarray,
    *,
    T: int,
    d_grid: tuple[float, ...] = D_GRID,
    n_list: tuple[int, ...] = N_LIST,
) -> dict[str, np.ndarray]:
    """Vectorized A2 evaluation over a batch of `G` stock-days (shape `(G, B)`).

    Returns daily-summed accumulator arrays indexed by `(dir_idx, n_idx, d_idx, ti)` where:
      - `dir_idx`: 0 = Support (from above), 1 = Resistance (from below)
      - `n_idx`: 0 -> N=5, 1 -> N=15, 2 -> N=30
      - `d_idx`: 0..len(d_grid)-1
      - `ti`: 0..T-1
    Arrays returned:
      - `cnt`: total valid touch events (where `m + N < n_bars`)
      - `hold_cnt`, `brk_cnt`: counts of Hold and Break confirmations
      - `hold_reod_sum`, `hold_rnxt_sum`, `hold_r_cnt`: post-confirmation returns on Hold
      - `brk_reod_sum`, `brk_rnxt_sum`, `brk_r_cnt`: post-confirmation returns on Break
    """
    G, B = close_2d.shape
    K = len(d_grid)
    M_N = len(n_list)
    max_n = max(n_list)
    offs = np.arange(1, max_n + 1, dtype=np.int32)[None, :]  # (1, max_n)

    shape = (2, M_N, K, T)
    cnt = np.zeros(shape, dtype=np.int64)
    hold_cnt = np.zeros(shape, dtype=np.int64)
    brk_cnt = np.zeros(shape, dtype=np.int64)
    hold_reod_sum = np.zeros(shape, dtype=np.float64)
    hold_rnxt_sum = np.zeros(shape, dtype=np.float64)
    hold_r_cnt = np.zeros(shape, dtype=np.int64)
    brk_reod_sum = np.zeros(shape, dtype=np.float64)
    brk_rnxt_sum = np.zeros(shape, dtype=np.float64)
    brk_r_cnt = np.zeros(shape, dtype=np.int64)

    if G == 0:
        return {
            "cnt": cnt, "hold_cnt": hold_cnt, "brk_cnt": brk_cnt,
            "hold_reod_sum": hold_reod_sum, "hold_rnxt_sum": hold_rnxt_sum, "hold_r_cnt": hold_r_cnt,
            "brk_reod_sum": brk_reod_sum, "brk_rnxt_sum": brk_rnxt_sum, "brk_r_cnt": brk_r_cnt,
        }

    # Broadcast ref_2d if (G, 1) -> stays lightweight
    is_const_ref = (ref_2d.shape[1] == 1)

    for di, d_val in enumerate(d_grid):
        mult = 1.0 + d_val
        lvl = ref_2d * mult  # (G, 1) or (G, B)
        lvl_ok = valid_touch_2d & np.isfinite(lvl) & (lvl > 0.0) & np.isfinite(close_prev_2d)

        # Support (dir=0): came from above (prev_close > lvl) & touched (low <= lvl)
        # Resistance (dir=1): came from below (prev_close < lvl) & touched (high >= lvl)
        for dir_i in (0, 1):
            if dir_i == 0:
                touch = lvl_ok & (close_prev_2d > lvl) & (low_2d <= lvl)
            else:
                touch = lvl_ok & (close_prev_2d < lvl) & (high_2d >= lvl)

            has_t = touch.any(axis=1)
            rows = np.flatnonzero(has_t)
            if len(rows) == 0:
                continue
            m = np.argmax(touch[rows], axis=1).astype(np.int32)  # first touch bar index

            # Gather forward closes & levels for [m+1 .. m+max_n]
            idx_fwd = np.minimum(m[:, None] + offs, B - 1)  # (R, max_n)
            cl_fwd = close_2d[rows[:, None], idx_fwd]  # (R, max_n)
            if is_const_ref:
                lv_fwd = lvl[rows]  # (R, 1)
            else:
                lv_fwd = lvl[rows[:, None], idx_fwd]  # (R, max_n)

            above_fwd = np.isfinite(cl_fwd) & np.isfinite(lv_fwd) & (cl_fwd > lv_fwd)
            below_fwd = np.isfinite(cl_fwd) & np.isfinite(lv_fwd) & (cl_fwd < lv_fwd)

            if dir_i == 0:
                orig_side = above_fwd
                opp_side = below_fwd
            else:
                orig_side = below_fwd
                opp_side = above_fwd

            nb_r = n_bars[rows]
            ti_r = ti_arr[rows]
            eod_r = eod_close[rows]
            nxt_r = next_open[rows]

            for ni, N_bar in enumerate(n_list):
                valid_n = (m + N_bar) < nb_r
                if not np.any(valid_n):
                    continue
                ti_v = ti_r[valid_n]
                orig_v = np.all(orig_side[valid_n, :N_bar], axis=1)
                opp_v = np.all(opp_side[valid_n, :N_bar], axis=1)

                cnt[dir_i, ni, di] += np.bincount(ti_v, minlength=T)
                if np.any(orig_v):
                    hold_cnt[dir_i, ni, di] += np.bincount(ti_v[orig_v], minlength=T)
                    c_conf = cl_fwd[valid_n, N_bar - 1][orig_v]
                    ok_c = np.isfinite(c_conf) & (c_conf > 0.0) & np.isfinite(eod_r[valid_n][orig_v]) & np.isfinite(nxt_r[valid_n][orig_v])
                    if np.any(ok_c):
                        ti_h = ti_v[orig_v][ok_c]
                        reod = eod_r[valid_n][orig_v][ok_c] / c_conf[ok_c] - 1.0
                        rnxt = nxt_r[valid_n][orig_v][ok_c] / c_conf[ok_c] - 1.0
                        hold_reod_sum[dir_i, ni, di] += np.bincount(ti_h, weights=reod, minlength=T)
                        hold_rnxt_sum[dir_i, ni, di] += np.bincount(ti_h, weights=rnxt, minlength=T)
                        hold_r_cnt[dir_i, ni, di] += np.bincount(ti_h, minlength=T)

                if np.any(opp_v):
                    brk_cnt[dir_i, ni, di] += np.bincount(ti_v[opp_v], minlength=T)
                    c_conf = cl_fwd[valid_n, N_bar - 1][opp_v]
                    ok_c = np.isfinite(c_conf) & (c_conf > 0.0) & np.isfinite(eod_r[valid_n][opp_v]) & np.isfinite(nxt_r[valid_n][opp_v])
                    if np.any(ok_c):
                        ti_b = ti_v[opp_v][ok_c]
                        reod = eod_r[valid_n][opp_v][ok_c] / c_conf[ok_c] - 1.0
                        rnxt = nxt_r[valid_n][opp_v][ok_c] / c_conf[ok_c] - 1.0
                        brk_reod_sum[dir_i, ni, di] += np.bincount(ti_b, weights=reod, minlength=T)
                        brk_rnxt_sum[dir_i, ni, di] += np.bincount(ti_b, weights=rnxt, minlength=T)
                        brk_r_cnt[dir_i, ni, di] += np.bincount(ti_b, minlength=T)

    return {
        "cnt": cnt, "hold_cnt": hold_cnt, "brk_cnt": brk_cnt,
        "hold_reod_sum": hold_reod_sum, "hold_rnxt_sum": hold_rnxt_sum, "hold_r_cnt": hold_r_cnt,
        "brk_reod_sum": brk_reod_sum, "brk_rnxt_sum": brk_rnxt_sum, "brk_r_cnt": brk_r_cnt,
    }


# ---------------------------------------------------------------------------
# 2. Intersection-Union Test (IUT) on Daily Paired Series
# ---------------------------------------------------------------------------

def _iut_daily_diff(
    dates: list[dt.date],
    val_d0: np.ndarray,
    val_dm: np.ndarray,
    val_dp: np.ndarray,
    *,
    scale: float = 100.0,  # 100.0 for pp (rates), 10000.0 for bp (returns)
    hac_lag: int = 5,
    invert_sign: bool = False,
) -> dict[str, Any]:
    """Intersection-Union Test: `val(0) > val(-0.5%)` AND `val(0) > val(+0.5%)` (or `<` if invert_sign)."""
    sign = -1.0 if invert_sign else 1.0
    dl = sign * (val_d0 - val_dm)
    dr = sign * (val_d0 - val_dp)
    ok = np.isfinite(dl) & np.isfinite(dr)
    n_days = int(ok.sum())
    if n_days < 15:
        return {"n_days": n_days, "error": "too_few_days"}

    dl_v = dl[ok]
    dr_v = dr[ok]
    d_ok = [dates[i] for i in range(len(dates)) if ok[i]]

    nwl = newey_west_mean(dl_v, lag=hac_lag)
    nwr = newey_west_mean(dr_v, lag=hac_lag)
    dof = max(n_days - 1, 1)
    t95 = float(sp_stats.t.ppf(0.95, df=dof))

    ml, sel, tl = float(nwl["mean"]), float(nwl["se"]), float(nwl["t"])
    mr, ser, tr = float(nwr["mean"]), float(nwr["se"]), float(nwr["t"])
    pl = float(sp_stats.t.sf(tl, df=dof))
    pr = float(sp_stats.t.sf(tr, df=dof))
    ci90_u_l = ml + t95 * sel
    ci90_u_r = mr + t95 * ser

    # Per-year check: year is positive iff BOTH left and right diffs > 0
    by_yr: dict[str, dict[str, Any]] = {}
    pos_yrs = 0
    tot_yrs = 0
    for yr in sorted({d.year for d in d_ok}):
        ym = np.array([d.year == yr for d in d_ok], dtype=bool)
        if int(ym.sum()) >= 5:
            yl = float(np.mean(dl_v[ym]))
            yr_ = float(np.mean(dr_v[ym]))
            y_iu = min(yl, yr_)
            by_yr[str(yr)] = {
                "n_days": int(ym.sum()),
                "diff_left": round(yl * scale, 3),
                "diff_right": round(yr_ * scale, 3),
                "diff_iu": round(y_iu * scale, 3),
            }
            tot_yrs += 1
            if y_iu > 0.0:
                pos_yrs += 1

    return {
        "n_days": n_days,
        "diff_left": round(ml * scale, 3),
        "se_left": round(sel * scale, 3),
        "t_left": round(tl, 3),
        "p_left": round(pl, 6),
        "diff_right": round(mr * scale, 3),
        "se_right": round(ser * scale, 3),
        "t_right": round(tr, 3),
        "p_right": round(pr, 6),
        "diff_iu": round(min(ml, mr) * scale, 3),
        "p_iu": round(max(pl, pr), 6),
        "ci90_upper_iu": round(min(ci90_u_l, ci90_u_r) * scale, 3),
        "pos_years": pos_yrs,
        "total_years": tot_yrs,
        "by_year": by_yr,
    }


# ---------------------------------------------------------------------------
# 3. Main Monthly Streaming Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    D = _load_daily_matrices()
    dates: list[dt.date] = D["dates"]
    symbols: list[str] = D["symbols"]
    d2i, s2i = D["d2i"], D["s2i"]
    T, S = D["open"].shape

    # Pre-allocate global accumulators for Y and R
    K = len(D_GRID)
    M_N = len(N_LIST)
    shape = (2, M_N, K, T)

    def _empty_acc() -> dict[str, np.ndarray]:
        return {
            "cnt": np.zeros(shape, dtype=np.int64),
            "hold_cnt": np.zeros(shape, dtype=np.int64),
            "brk_cnt": np.zeros(shape, dtype=np.int64),
            "hold_reod_sum": np.zeros(shape, dtype=np.float64),
            "hold_rnxt_sum": np.zeros(shape, dtype=np.float64),
            "hold_r_cnt": np.zeros(shape, dtype=np.int64),
            "brk_reod_sum": np.zeros(shape, dtype=np.float64),
            "brk_rnxt_sum": np.zeros(shape, dtype=np.float64),
            "brk_r_cnt": np.zeros(shape, dtype=np.int64),
        }

    acc_Y = _empty_acc()
    acc_R = _empty_acc()

    prev_day_vwap: dict[str, tuple[dt.date, float]] = {}

    print("[A2] Streaming 1m v2_monthly parts (2013-03..2024-12)...", flush=True)
    for yr, mo, _files in iter_1m_months(dt.date(2013, 3, 1), REP_END, layout="v2_monthly", window_policy=RESEARCH_POLICY):
        m_start = dt.date(yr, mo, 1)
        m_end = min(REP_END, (dt.date(yr + 1, 1, 1) if mo == 12 else dt.date(yr, mo + 1, 1)) - dt.timedelta(days=1))
        df_m = load_1m(
            m_start, m_end,
            columns=["ts", "symbol", "high", "low", "close", "volume", "amount"],
            layout="v2_monthly", window_policy=RESEARCH_POLICY, add_beijing_cols=True,
        )
        if df_m.height == 0:
            continue

        # 1. Exact daily 1m VWAP = sum(amount) / sum(volume) per (symbol, date)
        day_vwap = (
            df_m.group_by(["symbol", "date"])
            .agg(pl.col("amount").sum().alias("_amt"), pl.col("volume").sum().alias("_vol"))
            .with_columns(
                pl.when(pl.col("_vol") > 0.0).then(pl.col("_amt") / pl.col("_vol")).otherwise(None).alias("vwap")
            )
            .sort(["symbol", "date"])
        )
        vwap_prev_map: dict[tuple[str, dt.date], float] = {}
        cur_sym = ""
        last_v = float("nan")
        for sym_s, d_val, v_val in zip(day_vwap["symbol"].to_list(), day_vwap["date"].to_list(), day_vwap["vwap"].to_list()):
            if sym_s != cur_sym:
                cur_sym = sym_s
                prev_info = prev_day_vwap.get(sym_s)
                last_v = prev_info[1] if (prev_info is not None and prev_info[0] < d_val) else float("nan")
            if np.isfinite(last_v):
                vwap_prev_map[(sym_s, d_val)] = last_v
            if v_val is not None and np.isfinite(v_val) and v_val > 0.0:
                last_v = float(v_val)
                prev_day_vwap[sym_s] = (d_val, last_v)

        if yr == 2013 and mo == 3:
            del df_m, day_vwap
            continue

        # 2. Eligible stock-days for this month (exclude ST, IPO<60, one-line board, open limit-up/dn)
        m_dates = [d for d in dates if m_start <= d <= m_end]
        if not m_dates:
            del df_m, day_vwap
            continue

        sd_syms: list[str] = []
        sd_dates: list[dt.date] = []
        sd_tis: list[int] = []
        sd_yadj: list[float] = []
        sd_eod: list[float] = []
        sd_nxt: list[float] = []

        for d_val in m_dates:
            ti = d2i[d_val]
            if ti < 1 or ti >= T - 1:
                continue
            elig_s = np.flatnonzero(
                D["elig_base"][ti]
                & (~D["open_at_lim_up"][ti])
                & (~D["open_at_lim_dn"][ti])
                & np.isfinite(D["high"][ti]) & np.isfinite(D["low"][ti])
                & (D["high"][ti] > D["low"][ti] + 1e-8)  # exclude one-line boards
                & np.isfinite(D["close"][ti]) & (D["close"][ti] > 0.0)
                & np.isfinite(D["next_open_on_t"][ti]) & (D["next_open_on_t"][ti] > 0.0)
            )
            for si_ in elig_s:
                sym_s = symbols[si_]
                vp_raw = vwap_prev_map.get((sym_s, d_val), float("nan"))
                f_prev = float(D["factor"][ti - 1, si_])
                f_now = float(D["factor"][ti, si_])
                y_adj = (vp_raw * (f_prev / f_now)) if (np.isfinite(vp_raw) and np.isfinite(f_prev) and np.isfinite(f_now) and f_now > 0.0) else float("nan")
                sd_syms.append(sym_s)
                sd_dates.append(d_val)
                sd_tis.append(ti)
                sd_yadj.append(y_adj)
                sd_eod.append(float(D["close"][ti, si_]))
                sd_nxt.append(float(D["next_open_on_t"][ti, si_]))

        G = len(sd_syms)
        if G == 0:
            del df_m, day_vwap
            continue

        sd_df = pl.DataFrame({
            "symbol": sd_syms,
            "date": sd_dates,
            "sd_id": np.arange(G, dtype=np.int32),
        })

        # 3. Join & compute strictly causal R (running VWAP through bar m-1, hhmm >= 945) in ONE Polars pass
        bars = (
            df_m.join(sd_df, on=["symbol", "date"], how="inner")
            .sort(["sd_id", "ts"])
            .with_columns(
                pl.int_range(pl.len()).over("sd_id").alias("b_idx"),
                pl.col("close").shift(1).over("sd_id").alias("cl_prev"),
                pl.col("amount").cum_sum().shift(1).over("sd_id").alias("_ca"),
                pl.col("volume").cum_sum().shift(1).over("sd_id").alias("_cv"),
            )
            .filter(pl.col("b_idx") < MAX_B)
            .with_columns(
                pl.when((pl.col("hhmm_bj") >= 945) & (pl.col("_cv") > 0.0))
                .then(pl.col("_ca") / pl.col("_cv"))
                .otherwise(None)
                .alias("r_vwap")
            )
            .select(["sd_id", "b_idx", "hhmm_bj", "high", "low", "close", "cl_prev", "r_vwap"])
        )

        # Scatter into contiguous (G, MAX_B) float64 arrays
        sid = bars["sd_id"].to_numpy()
        bix = bars["b_idx"].to_numpy()

        high_2d = np.full((G, MAX_B), np.nan, dtype=np.float64)
        low_2d = np.full((G, MAX_B), np.nan, dtype=np.float64)
        close_2d = np.full((G, MAX_B), np.nan, dtype=np.float64)
        cl_prev_2d = np.full((G, MAX_B), np.nan, dtype=np.float64)
        r_2d = np.full((G, MAX_B), np.nan, dtype=np.float64)
        hhmm_2d = np.zeros((G, MAX_B), dtype=np.int16)

        high_2d[sid, bix] = bars["high"].to_numpy()
        low_2d[sid, bix] = bars["low"].to_numpy()
        close_2d[sid, bix] = bars["close"].to_numpy()
        cl_prev_2d[sid, bix] = bars["cl_prev"].to_numpy()
        r_2d[sid, bix] = bars["r_vwap"].to_numpy()
        hhmm_2d[sid, bix] = bars["hhmm_bj"].to_numpy()
        n_bars = np.bincount(sid, minlength=G).astype(np.int32)
        del bars, sid, bix, df_m, day_vwap, sd_df

        ti_arr = np.array(sd_tis, dtype=np.int32)
        y_arr = np.array(sd_yadj, dtype=np.float64)[:, None]  # (G, 1)
        eod_arr = np.array(sd_eod, dtype=np.float64)
        nxt_arr = np.array(sd_nxt, dtype=np.float64)

        # Valid touch masks:
        #   Y: bar_idx >= 1 (so prev_close exists)
        #   R: hhmm >= 945 (15 min after open) AND bar_idx >= 15
        b_range = np.arange(MAX_B, dtype=np.int32)[None, :]
        valid_Y = (b_range >= 1) & (b_range < n_bars[:, None])
        valid_R = (b_range >= 15) & (hhmm_2d >= 945) & (b_range < n_bars[:, None])

        res_Y = evaluate_a2_batch(high_2d, low_2d, close_2d, cl_prev_2d, y_arr, valid_Y, n_bars, eod_arr, nxt_arr, ti_arr, T=T)
        res_R = evaluate_a2_batch(high_2d, low_2d, close_2d, cl_prev_2d, r_2d, valid_R, n_bars, eod_arr, nxt_arr, ti_arr, T=T)

        for k_acc in acc_Y:
            acc_Y[k_acc] += res_Y[k_acc]
            acc_R[k_acc] += res_R[k_acc]

        if mo in (6, 12):
            print(f"  [A2] Streamed through {yr}-{mo:02d} (month G={G:,})", flush=True)
        del high_2d, low_2d, close_2d, cl_prev_2d, r_2d, hhmm_2d, res_Y, res_R
        gc.collect()

    # -----------------------------------------------------------------------
    # 4. Aggregate Curves & Run Primary 4-Test Holm IUT (Discovery + 2022-24)
    # -----------------------------------------------------------------------
    disc_idx = np.array([i for i, d in enumerate(dates) if DISC_START <= d <= DISC_END], dtype=np.int32)
    rep_idx = np.array([i for i, d in enumerate(dates) if REP_START <= d <= REP_END], dtype=np.int32)
    span_map = {"discovery": disc_idx, "replication": rep_idx}

    def _safe_rate(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        return np.where(den >= 5, num / np.maximum(den, 1), np.nan)

    def _safe_mean(sm: np.ndarray, den: np.ndarray) -> np.ndarray:
        return np.where(den >= 5, sm / np.maximum(den, 1), np.nan)

    out: dict[str, Any] = {
        "meta": {
            "spec": "L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md §8 (Amendment A2)",
            "disc_span": f"{DISC_START}..{DISC_END}",
            "rep_span": f"{REP_START}..{REP_END}",
            "d_grid": list(D_LABELS),
            "N_list": list(N_LIST),
            "sesoi_hold_pp": SESOI_HOLD_PP,
            "a_family_look_number": 2,
        },
        "curves": {},
        "iut_hold_rate": {},
        "iut_post_returns": {},
        "verdicts_by_N": {},
    }

    for ref_k, acc in (("Y", acc_Y), ("R", acc_R)):
        out["curves"][ref_k] = {}
        out["iut_hold_rate"][ref_k] = {}
        out["iut_post_returns"][ref_k] = {}
        for dir_i, dir_k in ((0, "support"), (1, "resistance")):
            out["curves"][ref_k][dir_k] = {}
            out["iut_hold_rate"][ref_k][dir_k] = {}
            out["iut_post_returns"][ref_k][dir_k] = {}
            for ni, N_bar in enumerate(N_LIST):
                nk = f"N{N_bar}"
                out["curves"][ref_k][dir_k][nk] = {}
                out["iut_hold_rate"][ref_k][dir_k][nk] = {}
                out["iut_post_returns"][ref_k][dir_k][nk] = {}

                # Daily rate & return matrices: (K, T)
                hr_day = _safe_rate(acc["hold_cnt"][dir_i, ni], acc["cnt"][dir_i, ni])
                br_day = _safe_rate(acc["brk_cnt"][dir_i, ni], acc["cnt"][dir_i, ni])
                h_reod_day = _safe_mean(acc["hold_reod_sum"][dir_i, ni], acc["hold_r_cnt"][dir_i, ni])
                h_rnxt_day = _safe_mean(acc["hold_rnxt_sum"][dir_i, ni], acc["hold_r_cnt"][dir_i, ni])
                b_reod_day = _safe_mean(acc["brk_reod_sum"][dir_i, ni], acc["brk_r_cnt"][dir_i, ni])
                b_rnxt_day = _safe_mean(acc["brk_rnxt_sum"][dir_i, ni], acc["brk_r_cnt"][dir_i, ni])

                for sp_k, sidx in span_map.items():
                    d_sub = [dates[i] for i in sidx]
                    curve_rows: dict[str, Any] = {}
                    for di, dlbl in enumerate(D_LABELS):
                        tot_n = int(acc["cnt"][dir_i, ni, di, sidx].sum())
                        tot_h = int(acc["hold_cnt"][dir_i, ni, di, sidx].sum())
                        tot_b = int(acc["brk_cnt"][dir_i, ni, di, sidx].sum())
                        tot_hr = int(acc["hold_r_cnt"][dir_i, ni, di, sidx].sum())
                        tot_br = int(acc["brk_r_cnt"][dir_i, ni, di, sidx].sum())
                        curve_rows[dlbl] = {
                            "n_events": tot_n,
                            "hold_rate_pct": round(100.0 * tot_h / max(tot_n, 1), 2),
                            "break_rate_pct": round(100.0 * tot_b / max(tot_n, 1), 2),
                            "hold_rate_daymean_pct": round(float(np.nanmean(hr_day[di, sidx])) * 100.0, 2) if np.any(np.isfinite(hr_day[di, sidx])) else None,
                            "hold_ret_eod_bp": round(float(acc["hold_reod_sum"][dir_i, ni, di, sidx].sum()) / max(tot_hr, 1) * 10000.0, 2) if tot_hr > 0 else None,
                            "hold_ret_nxt_bp": round(float(acc["hold_rnxt_sum"][dir_i, ni, di, sidx].sum()) / max(tot_hr, 1) * 10000.0, 2) if tot_hr > 0 else None,
                            "brk_ret_eod_bp": round(float(acc["brk_reod_sum"][dir_i, ni, di, sidx].sum()) / max(tot_br, 1) * 10000.0, 2) if tot_br > 0 else None,
                            "brk_ret_nxt_bp": round(float(acc["brk_rnxt_sum"][dir_i, ni, di, sidx].sum()) / max(tot_br, 1) * 10000.0, 2) if tot_br > 0 else None,
                        }
                    out["curves"][ref_k][dir_k][nk][sp_k] = curve_rows

                    # Primary IUT on Hold Rate: d=0 > d=-0.5% AND d=0 > d=+0.5%
                    out["iut_hold_rate"][ref_k][dir_k][nk][sp_k] = _iut_daily_diff(
                        d_sub,
                        hr_day[IDX_D0, sidx],
                        hr_day[IDX_DM05, sidx],
                        hr_day[IDX_DP05, sidx],
                        scale=100.0,
                        hac_lag=5,
                    )
                    # Secondary IUT on post-Hold returns (for Resistance Hold, expected return is negative -> invert_sign=True!)
                    inv = (dir_i == 1)
                    out["iut_post_returns"][ref_k][dir_k][nk][sp_k] = {
                        "hold_to_eod": _iut_daily_diff(d_sub, h_reod_day[IDX_D0, sidx], h_reod_day[IDX_DM05, sidx], h_reod_day[IDX_DP05, sidx], scale=10000.0, hac_lag=5, invert_sign=inv),
                        "hold_to_next_open": _iut_daily_diff(d_sub, h_rnxt_day[IDX_D0, sidx], h_rnxt_day[IDX_DM05, sidx], h_rnxt_day[IDX_DP05, sidx], scale=10000.0, hac_lag=5, invert_sign=inv),
                    }

    # Holm-Bonferroni (m=4) per N across (Y_support, Y_resistance, R_support, R_resistance)
    for N_bar in N_LIST:
        nk = f"N{N_bar}"
        p_raw = {
            f"{rk}_{dk}": float(out["iut_hold_rate"][rk][dk][nk]["discovery"].get("p_iu", 1.0))
            for rk in ("Y", "R") for dk in ("support", "resistance")
        }
        p_h = holm_adjust(p_raw)
        v_map: dict[str, Any] = {}
        for rk in ("Y", "R"):
            for dk in ("support", "resistance"):
                key = f"{rk}_{dk}"
                d_obj = out["iut_hold_rate"][rk][dk][nk]["discovery"]
                r_obj = out["iut_hold_rate"][rk][dk][nk]["replication"]
                if "error" in d_obj:
                    verd = "INCONCLUSIVE"
                else:
                    verd = classify_three_state(
                        effect_bp=float(d_obj["diff_iu"]),
                        p_holm=float(p_h[key]),
                        ci90_upper_bp=float(d_obj["ci90_upper_iu"]),
                        pos_years=int(d_obj["pos_years"]),
                        total_years=int(d_obj["total_years"]),
                        sesoi_bp=SESOI_HOLD_PP,
                        min_pos_years=7,
                    )
                    if verd == "PASS" and ("error" in r_obj or float(r_obj["diff_iu"]) <= 0.0):
                        verd = "INCONCLUSIVE (REP_SIGN_FAIL)"
                v_map[key] = {
                    "p_iu": p_raw[key],
                    "p_holm": p_h[key],
                    "disc_diff_iu_pp": d_obj.get("diff_iu"),
                    "disc_ci90_upper_pp": d_obj.get("ci90_upper_iu"),
                    "disc_pos_years": f"{d_obj.get('pos_years', 0)}/{d_obj.get('total_years', 0)}",
                    "rep_diff_iu_pp": r_obj.get("diff_iu"),
                    "verdict": verd,
                }
        out["verdicts_by_N"][nk] = v_map

    out_js = OUT_DIR / "a2_vwap_sr_summary.json"
    out_js.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[A2] Saved {out_js}", flush=True)

    # Log A-family 2nd look in attempts.jsonl (idempotent)
    log_entry = {
        "ts": dt.datetime.now().isoformat(timespec="seconds"),
        "experiment_id": "E070_A2",
        "family": "E070_PATTERN_EVENTS_A",
        "look_number": 2,
        "look_type": "pre_registered_user_hypothesis_second_A_look",
        "window": f"{DISC_START}..{DISC_END} (+ {REP_START}..{REP_END} sign check)",
        "verdicts_N5": {k: v["verdict"] for k, v in out["verdicts_by_N"]["N5"].items()},
        "verdicts_N15": {k: v["verdict"] for k, v in out["verdicts_by_N"]["N15"].items()},
        "verdicts_N30": {k: v["verdict"] for k, v in out["verdicts_by_N"]["N30"].items()},
        "note": "E070 Amendment A2 (§8): Intraday VWAP (Y & R) Support/Resistance tolerance grid + N-bar confirmation (Holm m=4 IUT). 2nd look for A-family.",
    }
    # Honest append (no dedup, L8 2026-12-11): set env QUANT_ATTEMPT_KIND=replay for identical engineering re-runs.
    from research_reframe.common.logging import append_attempt_record

    rec_logged = append_attempt_record(log_entry, path=ATTEMPTS_PATH)
    print(f"({rec_logged['kind']}) [A2] Logged A-family look #2 to {ATTEMPTS_PATH}", flush=True)

    _write_report(out)


def _write_report(R: dict[str, Any]) -> None:
    lines: list[str] = []
    a = lines.append

    a("# E070 Amendment A2: Intraday VWAP Support & Resistance (`REPORT_A2_VWAP_SR.md`)")
    a("")
    a("- **Spec:** `research_reframe/l7_design/L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md` §8 (frozen before viewing results)")
    a("- **Data Window:** Discovery `2013-04-01..2021-12-31` + Sign Check `2022-01-04..2024-12-31` (strictly `<= 2024-12-31`; zero `>= 2025` access)")
    a("- **Look Ledger:** A-family **2nd look** (`E070_A2` logged in `research_reframe/research_log/attempts.jsonl`)")
    a("- **Reference Lines:** `Y` = ex-div adjusted yesterday 1m VWAP; `R` = strictly causal today running cumulative VWAP through bar `m-1` (starting `09:45`, 15 min after open).")
    a("- **Primary Test (4 hypotheses: `Y/R × Support/Resistance`, Holm `m=4`, all three `N ∈ {5, 15, 30}` reported):** Intersection-Union Test that Hold Rate at `d = 0.0%` exceeds BOTH `d = -0.5%` and `d = +0.5%` (`SESOI = +0.50 pp`, `>= 7/9` Discovery years positive, `2022–24` same sign).")
    a("")
    a("---")
    a("")
    a("## 0. Hold Rate Curve vs Tolerance `d` (`Y/R × Support/Resistance × N`, Pooled %)")
    a("")
    for sp_k, sp_l in (("discovery", "### 0.1 Discovery (`2013-04..2021-12`)"), ("replication", "### 0.2 Replication (`2022–24`)")):
        a(sp_l)
        a("")
        a("| Line × Dir | `N` | `n(d=0)` | `-1.5%` | `-1.0%` | `-0.5%` | **`0.0%` (True)** | `+0.5%` | `+1.0%` | `+1.5%` | `0% − max(±0.5%)` (pp) |")
        a("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for rk in ("Y", "R"):
            for dk, dlbl in (("support", "Support"), ("resistance", "Resistance")):
                for N_bar in N_LIST:
                    nk = f"N{N_bar}"
                    cr = R["curves"][rk][dk][nk][sp_k]
                    n0 = cr["0.0%"]["n_events"]
                    vals = [cr[dl]["hold_rate_pct"] for dl in D_LABELS]
                    bump = vals[IDX_D0] - max(vals[IDX_DM05], vals[IDX_DP05])
                    a(
                        f"| `{rk}` {dlbl} | `{N_bar}` | {n0:,} | `{vals[0]:.2f}%` | `{vals[1]:.2f}%` | `{vals[2]:.2f}%` | "
                        f"**`{vals[3]:.2f}%`** | `{vals[4]:.2f}%` | `{vals[5]:.2f}%` | `{vals[6]:.2f}%` | `{bump:+.2f}` |"
                    )
        a("")

    a("---")
    a("")
    a("## 1. Three-State Verdict Table (Primary 4-Test Holm `m=4` IUT on Hold Rate, `SESOI = +0.50 pp`)")
    a("")
    a("| `N` | Hypothesis | Disc `Δ(0 vs -0.5%)` (pp) | Disc `Δ(0 vs +0.5%)` (pp) | Disc `Δ_IU` (pp) | `p_IU` | `p_Holm` | 90% Upper (pp) | Disc Pos Yrs | Rep `22–24` `Δ_IU` (pp) | **Verdict** |")
    a("|---|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    for N_bar in N_LIST:
        nk = f"N{N_bar}"
        for rk in ("Y", "R"):
            for dk, dlbl in (("support", "Support"), ("resistance", "Resistance")):
                key = f"{rk}_{dk}"
                v = R["verdicts_by_N"][nk][key]
                d_obj = R["iut_hold_rate"][rk][dk][nk]["discovery"]
                r_obj = R["iut_hold_rate"][rk][dk][nk]["replication"]
                a(
                    f"| `{N_bar}` | **`{rk}` {dlbl}** | `{d_obj['diff_left']:+.2f}` (`t={d_obj['t_left']:.2f}`) | "
                    f"`{d_obj['diff_right']:+.2f}` (`t={d_obj['t_right']:.2f}`) | `{d_obj['diff_iu']:+.2f}` | "
                    f"`{v['p_iu']:.4f}` | `{v['p_holm']:.4f}` | `{d_obj['ci90_upper_iu']:+.2f}` | "
                    f"`{v['disc_pos_years']}` | `{r_obj['diff_iu']:+.2f}` | **{v['verdict']}** |"
                )

    a("")
    a("---")
    a("")
    a("## 2. Break Rate Curve & Post-Confirmation Returns at `d = 0.0%` vs `±0.5%` (Secondary)")
    a("")
    a("| Span | Line × Dir | `N` | `d=0` Hold % / Break % | `d=0` Hold→EOD (bp) | `d=0` Hold→NextOpen (bp) | `d=0` Break→EOD (bp) | `d=0` Break→NextOpen (bp) | Hold→EOD IUT `Δ_IU` (bp, `p_IU`) | Hold→NextOpen IUT `Δ_IU` (bp, `p_IU`) |")
    a("|---|---|---|---|---:|---:|---:|---:|---|---|")
    for sp_k, sp_l in (("discovery", "Disc"), ("replication", "Rep 22–24")):
        for rk in ("Y", "R"):
            for dk, dlbl in (("support", "Sup"), ("resistance", "Res")):
                for N_bar in N_LIST:
                    nk = f"N{N_bar}"
                    c0 = R["curves"][rk][dk][nk][sp_k]["0.0%"]
                    pr_eod = R["iut_post_returns"][rk][dk][nk][sp_k]["hold_to_eod"]
                    pr_nxt = R["iut_post_returns"][rk][dk][nk][sp_k]["hold_to_next_open"]
                    a(
                        f"| {sp_l} | `{rk}` {dlbl} | `{N_bar}` | `{c0['hold_rate_pct']:.1f}%` / `{c0['break_rate_pct']:.1f}%` | "
                        f"`{c0['hold_ret_eod_bp']:+.1f}` | `{c0['hold_ret_nxt_bp']:+.1f}` | "
                        f"`{c0['brk_ret_eod_bp']:+.1f}` | `{c0['brk_ret_nxt_bp']:+.1f}` | "
                        f"`{pr_eod['diff_iu']:+.1f}` (`p={pr_eod['p_iu']:.3f}`) | `{pr_nxt['diff_iu']:+.1f}` (`p={pr_nxt['p_iu']:.3f}`) |"
                    )

    a("")
    a("*(Note: For Resistance Hold→Return IUT, sign is inverted so positive `Δ_IU` means stronger downward rejection after holding below resistance.)*")
    a("")
    a("---")
    a("")
    a("## 3. Per-Year IUT `Δ_IU` of Hold Rate (`N = 15`, pp, `2013..2024`)")
    a("")
    a("| Year | `Y` Support (pp) | `Y` Resistance (pp) | `R` Support (pp) | `R` Resistance (pp) |")
    a("|---|---:|---:|---:|---:|")
    for yr in [str(y) for y in range(2013, 2025)]:
        sp_k = "discovery" if int(yr) <= 2021 else "replication"
        row = [yr]
        for rk in ("Y", "R"):
            for dk in ("support", "resistance"):
                yd = R["iut_hold_rate"][rk][dk]["N15"][sp_k].get("by_year", {}).get(yr)
                row.append(f"`{yd['diff_iu']:+.2f}`" if yd else "—")
        a("| " + " | ".join(row) + " |")

    out_md = OUT_DIR / "REPORT_A2_VWAP_SR.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[A2] Saved {out_md}", flush=True)


if __name__ == "__main__":
    main()

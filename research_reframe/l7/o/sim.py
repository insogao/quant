"""Module O (`l7/o`) fast exact 5-sleeve mark-to-market simulator, ceiling audit, & R-dip engine."""
from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.l7.o.data import FILL_MIN, RDIP_FALLBACK_MIN, SIGNAL_MIN, WINDOWS

STAMP_CUT_DATE = dt.date(2023, 8, 28)


def p0_tick_fee(
    value: float,
    sigma: float,
    adv: float,
    sell: bool,
    date_v: dt.date,
    price: float,
) -> float:
    """Exact P0-1 tick-spread fee matching `decision_v3.compute_fees(..., spread_mode='tick')` to 1e-12."""
    val = abs(float(value))
    if val <= 0.0:
        return 0.0
    comm = val * 0.0002
    min_prem = max(0.0, 5.0 - comm)
    stamp = val * (0.0005 if date_v >= STAMP_CUT_DATE else 0.001) if sell else 0.0
    half_spread = max(0.0005, 0.5 * 0.01 / price) if price > 0.0 else 0.0005
    spread = val * half_spread
    sig = max(0.0, float(sigma)) if math.isfinite(sigma) else 0.02
    a = max(float(adv), 1.0) if math.isfinite(adv) else 1e7
    impact = val * min(0.1, sig * math.sqrt(val / a))
    return comm + min_prem + stamp + spread + impact


def p0_buy_value(budget: float, sigma: float, adv: float, price: float) -> float:
    """Solve `value + buy_fee(value) == budget` (matches `decision_v3.compute_buy_value`)."""
    b = float(budget)
    if b <= 5.0:
        return 0.0
    half_spread = max(0.0005, 0.5 * 0.01 / price) if price > 0.0 else 0.0005
    sig = max(0.0, float(sigma)) if math.isfinite(sigma) else 0.02
    a = max(float(adv), 1.0) if math.isfinite(adv) else 1e7
    x = b - 5.0
    for _ in range(10):
        imp = min(0.1, sig * math.sqrt(max(x, 0.0) / a))
        c = 0.0002 if x * 0.0002 >= 5.0 else 0.0
        fixed = 0.0 if c > 0.0 else 5.0
        deriv = 1.0 + c + half_spread + imp * (1.5 if imp < 0.1 else 1.0)
        resid = x * (1.0 + c + half_spread + imp) + fixed - b
        x = max(0.0, x - resid / deriv)
    return max(0.0, min(x, b))


def lot_round_buy(value: float, price: float, is_star: bool) -> tuple[int, float]:
    if price <= 0.0 or value <= 0.0:
        return 0, 0.0
    raw_qty = int(math.floor(value / price / 100.0)) * 100
    if is_star and raw_qty < 200:
        return 0, 0.0
    return raw_qty, float(raw_qty) * price


def _at_limit_price(px: float, ref: float, rates: tuple[float, ...], up: bool) -> bool:
    if not (math.isfinite(px) and math.isfinite(ref) and ref > 0.0):
        return False
    sign = 1.0 if up else -1.0
    for r in rates:
        lim = math.floor(ref * (1.0 + sign * r) * 100.0 + 0.500000001) / 100.0
        if abs(px - lim) < 0.0051:
            return True
    return False


def _rates_for_symbol(sym: str, d: dt.date) -> tuple[float, ...]:
    if "XBSE" in sym:
        return (0.30,)
    if sym.startswith(("688", "689")) or (sym.startswith(("300", "301")) and d >= dt.date(2020, 8, 24)):
        return (0.20,)
    return (0.05, 0.10)


class OMarketEnv:
    """Pre-indexed dense market + morning snapshot environment for ultra-fast Module O simulations."""

    def __init__(
        self,
        calendar: list[dt.date],
        panel: pl.DataFrame,
        snap_df: pl.DataFrame,
        rdip_df: pl.DataFrame,
        top_df: pl.DataFrame,
        *,
        ex_bse: bool = False,
    ) -> None:
        self.ex_bse = ex_bse
        self.dates = calendar
        self.n_days = len(calendar)
        self.date_to_i = {d: i for i, d in enumerate(calendar)}

        p_use = panel.filter(~pl.col("symbol").str.contains("XBSE")) if ex_bse else panel
        syms = sorted(p_use["symbol"].unique().to_list())
        self.symbols = syms
        self.n_syms = len(syms)
        self.sym_to_j = {s: j for j, s in enumerate(syms)}
        self.is_star = np.array([s.startswith(("688", "689")) for s in syms], dtype=bool)
        self.is_bse = np.array(["XBSE" in s for s in syms], dtype=bool)

        sym_df = pl.DataFrame({"symbol": syms, "s_idx": np.arange(self.n_syms, dtype=np.int32)})
        dt_df = pl.DataFrame({"date": calendar, "d_idx": np.arange(self.n_days, dtype=np.int32)})

        # Dense [T, S] daily arrays (float32/64)
        T, S = self.n_days, self.n_syms
        self.open = np.full((T, S), np.nan, dtype=np.float64)
        self.high = np.full((T, S), np.nan, dtype=np.float64)
        self.low = np.full((T, S), np.nan, dtype=np.float64)
        self.close = np.full((T, S), np.nan, dtype=np.float64)
        self.factor = np.full((T, S), np.nan, dtype=np.float64)
        self.amount = np.zeros((T, S), dtype=np.float64)
        self.vol20 = np.full((T, S), np.nan, dtype=np.float64)
        self.size_proxy = np.full((T, S), np.nan, dtype=np.float64)
        self.ref_close = np.full((T, S), np.nan, dtype=np.float64)
        self.suspect = np.zeros((T, S), dtype=np.int8)
        self.L_ma5 = np.full((T, S), np.nan, dtype=np.float64)
        self.L_ma10 = np.full((T, S), np.nan, dtype=np.float64)
        self.L_vwap = np.full((T, S), np.nan, dtype=np.float64)

        pj = p_use.join(sym_df, on="symbol", how="inner").join(dt_df, on="date", how="inner")
        di = pj["d_idx"].to_numpy()
        si = pj["s_idx"].to_numpy()
        for col, arr in (
            ("open", self.open), ("high", self.high), ("low", self.low), ("close", self.close),
            ("factor", self.factor), ("amount", self.amount), ("vol20", self.vol20),
            ("size_proxy", self.size_proxy), ("ref_close", self.ref_close),
            ("L_ma5", self.L_ma5), ("L_ma10", self.L_ma10), ("L_vwap", self.L_vwap),
        ):
            arr[di, si] = pj[col].to_numpy()
        self.suspect[di, si] = pj["suspect_action"].fill_null(0).to_numpy().astype(np.int8)

        # Forward-filled adjusted close for daily mark-to-market of halted positions
        adj_c = self.close * self.factor
        self.last_adj_close = np.zeros((T, S), dtype=np.float64)
        cur = np.zeros(S, dtype=np.float64)
        for t in range(T):
            g = np.isfinite(adj_c[t]) & (adj_c[t] > 0.0)
            cur[g] = adj_c[t, g]
            self.last_adj_close[t] = cur

        # Join morning snapshot with panel sw_l1 & open to compute sw_l1 EW return since open AND EW_univ(w)
        s_join = (
            pj.select("d_idx", "s_idx", "symbol", "date", "open", "factor", "amount", "ref_close", "suspect_action", "sw_l1")
            .join(snap_df, on=["symbol", "date"], how="left")
        )

        # Compute PIT sw_l1 equal-weight return since open for each window w in {1, 3, 5, 15, 30}
        sw_ret_exprs = []
        for w, sm in SIGNAL_MIN.items():
            sw_ret_exprs.append(
                pl.when((pl.col("open") > 0.0) & pl.col(f"c_{sm}").is_finite() & (pl.col("amount") > 0.0))
                .then((pl.col(f"c_{sm}") / pl.col("open") - 1.0).cast(pl.Float64))
                .otherwise(None)
                .alias(f"own_r_{w}")
            )
        s_join = s_join.with_columns(sw_ret_exprs)
        sec_ew = (
            s_join.filter(pl.col("sw_l1").is_not_null())
            .group_by(["d_idx", "sw_l1"])
            .agg([pl.col(f"own_r_{w}").mean().alias(f"sec_r_{w}") for w in SIGNAL_MIN])
        )
        s_join = s_join.join(sec_ew, on=["d_idx", "sw_l1"], how="left")

        # Dense [T, S] morning fill VWAPs, signals, and fillability masks
        self.fill_vwap: dict[int, np.ndarray] = {w: np.full((T, S), np.nan, dtype=np.float64) for w in WINDOWS}
        self.fill_ok: dict[int, np.ndarray] = {w: np.zeros((T, S), dtype=bool) for w in WINDOWS}
        self.own_sig: dict[int, np.ndarray] = {w: np.full((T, S), np.nan, dtype=np.float64) for w in SIGNAL_MIN}
        self.sec_sig: dict[int, np.ndarray] = {w: np.full((T, S), np.nan, dtype=np.float64) for w in SIGNAL_MIN}
        self.fallback_1031_vwap = np.full((T, S), np.nan, dtype=np.float64)
        self.fallback_1031_ok = np.zeros((T, S), dtype=bool)

        sj_di = s_join["d_idx"].to_numpy()
        sj_si = s_join["s_idx"].to_numpy()
        sj_sym = s_join["symbol"].to_list()
        sj_dt = s_join["date"].to_list()
        sj_ref = s_join["ref_close"].to_numpy().astype(np.float64)
        sj_sus = s_join["suspect_action"].fill_null(0).to_numpy() == 1
        sj_op = s_join["open"].to_numpy().astype(np.float64)
        sj_amt = s_join["amount"].fill_null(0.0).to_numpy().astype(np.float64)

        # Precompute exact board limit bounds (vectorized!)
        is_bse_r = np.array(["XBSE" in s for s in sj_sym], dtype=bool)
        is_20_r = np.array(
            [s.startswith(("688", "689")) or (s.startswith(("300", "301")) and d >= dt.date(2020, 8, 24))
             for s, d in zip(sj_sym, sj_dt)],
            dtype=bool,
        )
        band_main = np.where(is_bse_r, 0.30, np.where(is_20_r, 0.20, 0.10))
        lim_up_main = np.floor(sj_ref * (1.0 + band_main) * 100.0 + 0.500000001) / 100.0
        lim_dn_main = np.floor(sj_ref * (1.0 - band_main) * 100.0 + 0.500000001) / 100.0
        lim_up_st = np.floor(sj_ref * 1.05 * 100.0 + 0.500000001) / 100.0
        lim_dn_st = np.floor(sj_ref * 0.95 * 100.0 + 0.500000001) / 100.0
        is_main_board = (~is_bse_r) & (~is_20_r)

        def _is_at_up(px_arr: np.ndarray) -> np.ndarray:
            hit = np.abs(px_arr - lim_up_main) < 0.0051
            hit_st = is_main_board & (np.abs(px_arr - lim_up_st) < 0.0051)
            return np.isfinite(px_arr) & np.isfinite(sj_ref) & (hit | hit_st)

        def _is_at_dn(px_arr: np.ndarray) -> np.ndarray:
            hit = np.abs(px_arr - lim_dn_main) < 0.0051
            hit_st = is_main_board & (np.abs(px_arr - lim_dn_st) < 0.0051)
            return np.isfinite(px_arr) & np.isfinite(sj_ref) & (hit | hit_st)

        # w = 0: open fill (matches decision_v3 block_opening_limit=True)
        ok0 = np.isfinite(sj_op) & (sj_op > 0.0) & (sj_amt > 0.0) & (~sj_sus) & (~_is_at_up(sj_op))
        self.fill_vwap[0][sj_di, sj_si] = sj_op
        self.fill_ok[0][sj_di, sj_si] = ok0

        # w in {1, 3, 5, 15, 30} + 10:31 fallback
        for w, fm in list(FILL_MIN.items()) + [(RDIP_FALLBACK_MIN, RDIP_FALLBACK_MIN)]:
            v_arr = s_join[f"v_{fm}"].to_numpy().astype(np.float64)
            h_arr = s_join[f"h_{fm}"].to_numpy().astype(np.float64)
            l_arr = s_join[f"l_{fm}"].to_numpy().astype(np.float64)
            c_arr = s_join[f"c_{fm}"].to_numpy().astype(np.float64)
            vol_arr = s_join[f"vol_{fm}"].fill_null(0.0).to_numpy().astype(np.float64)
            oneprice = np.isfinite(h_arr) & np.isfinite(l_arr) & (h_arr == l_arr)
            lim_locked = oneprice & (_is_at_up(c_arr) | _is_at_dn(c_arr))
            ok_w = np.isfinite(v_arr) & (v_arr > 0.0) & (vol_arr > 0.0) & (~sj_sus) & (~lim_locked)
            if w == RDIP_FALLBACK_MIN:
                self.fallback_1031_vwap[sj_di, sj_si] = v_arr
                self.fallback_1031_ok[sj_di, sj_si] = ok_w
            else:
                self.fill_vwap[w][sj_di, sj_si] = v_arr
                self.fill_ok[w][sj_di, sj_si] = ok_w
                self.own_sig[w][sj_di, sj_si] = s_join[f"own_r_{w}"].to_numpy().astype(np.float64)
                self.sec_sig[w][sj_di, sj_si] = s_join[f"sec_r_{w}"].to_numpy().astype(np.float64)

        # Matched-timing EW_univ(w) benchmark: entry VWAP(t+1, w) -> open(t+6) (Opus B7!)
        self.ew_univ_5d: dict[int, np.ndarray] = {}
        self.ew_univ_intraday: dict[int, np.ndarray] = {}  # open(t+1) -> fill_vwap(t+1, w)
        adj_open = self.open * self.factor
        for w in WINDOWS:
            adj_entry = self.fill_vwap[w] * self.factor
            ew_5d = np.full(T, np.nan, dtype=np.float64)
            ew_id = np.full(T, np.nan, dtype=np.float64)
            for t in range(T):
                if t + 5 < T:
                    ok_e = self.fill_ok[w][t] & np.isfinite(adj_entry[t]) & (adj_entry[t] > 0.0)
                    ok_x = np.isfinite(adj_open[t + 5]) & (adj_open[t + 5] > 0.0) & (self.amount[t + 5] > 0.0) & (self.suspect[t + 5] != 1)
                    m = ok_e & ok_x
                    if np.any(m):
                        ew_5d[t] = float(np.mean(adj_open[t + 5, m] / adj_entry[t, m] - 1.0))
                if w > 0:
                    m2 = self.fill_ok[0][t] & self.fill_ok[w][t] & np.isfinite(adj_open[t]) & (adj_open[t] > 0.0)
                    if np.any(m2):
                        ew_id[t] = float(np.mean(adj_entry[t, m2] / adj_open[t, m2] - 1.0))
                else:
                    ew_id[t] = 0.0
            self.ew_univ_5d[w] = ew_5d
            self.ew_univ_intraday[w] = ew_id

        # Pre-index Top K=100 candidate lists by entry day index t
        self.cands_by_day: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        t_j = top_df.join(sym_df, on="symbol", how="inner").join(dt_df, on="date", how="inner")
        for g in t_j.sort(["d_idx", "prediction", "symbol"], descending=[False, True, False]).partition_by("d_idx"):
            d_i = int(g["d_idx"][0])
            self.cands_by_day[d_i] = (
                g["s_idx"].to_numpy().astype(np.int32),
                g["prediction"].to_numpy().astype(np.float64),
            )
        self.entry_days = sorted(self.cands_by_day.keys())

        # Pre-index R-dip 09:31..10:30 bars by (d_idx, s_idx) -> (low_arr, high_arr, close_arr, vol_arr)
        self.rdip_bars: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        rj = rdip_df.join(sym_df, on="symbol", how="inner").join(dt_df, on="date", how="inner")
        # Fast grouping via numpy split after sorting by (d_idx, s_idx, cst_min)
        rj = rj.sort(["d_idx", "s_idx", "cst_min"])
        r_di = rj["d_idx"].to_numpy()
        r_si = rj["s_idx"].to_numpy()
        r_lo = rj["low"].to_numpy().astype(np.float64)
        r_hi = rj["high"].to_numpy().astype(np.float64)
        r_cl = rj["close"].to_numpy().astype(np.float64)
        r_vo = rj["volume"].to_numpy().astype(np.float64)
        if len(r_di) > 0:
            keys_code = r_di.astype(np.int64) * 100000 + r_si.astype(np.int64)
            splits = np.flatnonzero(keys_code[1:] != keys_code[:-1]) + 1
            starts = np.r_[0, splits]
            ends = np.r_[splits, len(r_di)]
            for st_i, en_i in zip(starts, ends):
                self.rdip_bars[(int(r_di[st_i]), int(r_si[st_i]))] = (
                    r_lo[st_i:en_i],
                    r_hi[st_i:en_i],
                    r_cl[st_i:en_i],
                    r_vo[st_i:en_i],
                )

    def compute_ceiling_audit(self, ex_ep_mask: np.ndarray) -> list[dict[str, Any]]:
        """Amendment v0.2a #6: share of t+1 open -> t+6 open Top-50 candidate excess already realised by w."""
        T = self.n_days
        adj_open = self.open * self.factor
        out_rows: list[dict[str, Any]] = []
        tot_exc_full = np.full(T, np.nan, dtype=np.float64)
        real_exc: dict[int, np.ndarray] = {w: np.full(T, np.nan, dtype=np.float64) for w in WINDOWS}
        rem_exc: dict[int, np.ndarray] = {w: np.full(T, np.nan, dtype=np.float64) for w in WINDOWS}

        for t in self.entry_days:
            if t + 5 >= T:
                continue
            s_arr, _ = self.cands_by_day[t]
            top50 = s_arr[:50]
            ok0 = self.fill_ok[0][t, top50] & np.isfinite(adj_open[t + 5, top50]) & (adj_open[t + 5, top50] > 0.0) & (self.amount[t + 5, top50] > 0.0)
            if np.any(ok0) and np.isfinite(self.ew_univ_5d[0][t]):
                s0 = top50[ok0]
                tot_exc_full[t] = float(np.mean(adj_open[t + 5, s0] / adj_open[t, s0] - 1.0)) - self.ew_univ_5d[0][t]
            for w in WINDOWS:
                adj_e = self.fill_vwap[w][t, top50] * self.factor[t, top50]
                ok_w = self.fill_ok[w][t, top50] & np.isfinite(adj_e) & (adj_e > 0.0)
                ok_id = ok_w & self.fill_ok[0][t, top50] & np.isfinite(adj_open[t, top50]) & (adj_open[t, top50] > 0.0)
                if np.any(ok_id) and np.isfinite(self.ew_univ_intraday[w][t]):
                    sid_v = top50[ok_id]
                    real_exc[w][t] = float(np.mean((self.fill_vwap[w][t, sid_v] * self.factor[t, sid_v]) / adj_open[t, sid_v] - 1.0)) - self.ew_univ_intraday[w][t]
                ok_rem = ok_w & np.isfinite(adj_open[t + 5, top50]) & (adj_open[t + 5, top50] > 0.0) & (self.amount[t + 5, top50] > 0.0)
                if np.any(ok_rem) and np.isfinite(self.ew_univ_5d[w][t]):
                    srem = top50[ok_rem]
                    rem_exc[w][t] = float(np.mean(adj_open[t + 5, srem] / (self.fill_vwap[w][t, srem] * self.factor[t, srem]) - 1.0)) - self.ew_univ_5d[w][t]

        for lens_name, mask in (("Full", np.ones(T, dtype=bool)), ("ex-2024-09..11", ex_ep_mask)):
            valid_tot = mask & np.isfinite(tot_exc_full)
            mean_tot_bp = float(np.mean(tot_exc_full[valid_tot]) * 1e4)
            for w in WINDOWS:
                v_r = mask & np.isfinite(real_exc[w]) & np.isfinite(tot_exc_full)
                v_m = mask & np.isfinite(rem_exc[w]) & np.isfinite(tot_exc_full)
                m_real_bp = float(np.mean(real_exc[w][v_r]) * 1e4) if np.any(v_r) else np.nan
                m_rem_bp = float(np.mean(rem_exc[w][v_m]) * 1e4) if np.any(v_m) else np.nan
                share = m_real_bp / mean_tot_bp if abs(mean_tot_bp) > 1e-6 else np.nan
                out_rows.append(
                    {
                        "lens": lens_name,
                        "w": w,
                        "total_5d_excess_bp": mean_tot_bp,
                        "realised_by_w_bp": m_real_bp,
                        "remaining_after_w_bp": m_rem_bp,
                        "share_realised": share,
                        "bounded_ge_80pct": bool(np.isfinite(share) and share >= 0.80),
                    }
                )
        return out_rows


def _rank_01(x: np.ndarray) -> np.ndarray:
    """Mid-rank percentile in [0, 1] (higher = better); NaNs receive 0.5 (neutral)."""
    n = len(x)
    out = np.full(n, 0.5, dtype=np.float64)
    ok = np.isfinite(x)
    m = int(np.sum(ok))
    if m <= 1:
        return out
    vals = x[ok]
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(m, dtype=np.float64)
    ranks[order] = np.arange(m, dtype=np.float64) / float(m - 1)
    out[ok] = ranks
    return out


def simulate_5sleeve_signal_rule(
    env: OMarketEnv,
    *,
    w: int,
    signal_kind: str = "R0",  # 'R0', 'own+', 'own-', 'sec+', 'sec-', 'rel+', 'rel-', 'random'
    lam: float = 1.0,
    n_buy: int = 50,
    capital: float = 1e6,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Exact 5-cohort overlapping-sleeve (H=5) mark-to-market simulation with P0-1 tick fees & A-share lots."""
    T = env.n_days
    first = env.entry_days[0]
    n_coh = 5
    sleeves: list[dict[str, Any]] = [{"cash": capital / n_coh, "pos": {}} for _ in range(n_coh)]

    nav_arr = np.full(T, np.nan, dtype=np.float64)
    ret_arr = np.full(T, np.nan, dtype=np.float64)
    to_arr = np.zeros(T, dtype=np.float64)
    cash_frac_arr = np.full(T, np.nan, dtype=np.float64)
    cohort_net_5d = np.full(T, np.nan, dtype=np.float64)
    cohort_exc_5d = np.full(T, np.nan, dtype=np.float64)

    prev_nav = capital
    total_unfillable = 0
    total_buys = 0
    total_cash_slots = 0

    for t in range(first, T):
        d_cur = env.dates[t]
        turnover_day = 0.0
        # 1. Process exits (scheduled at t+5 open or pending retry at open) across all sleeves
        for c in range(n_coh):
            sl = sleeves[c]
            to_del = []
            for s, pos in sl["pos"].items():
                if t < pos["due"] and not pos["pending"]:
                    continue
                op = env.open[t, s]
                fac = env.factor[t, s]
                trad = math.isfinite(op) and op > 0.0 and math.isfinite(fac) and fac > 0.0 and env.amount[t, s] > 0.0
                if not trad or env.suspect[t, s] == 1:
                    pos["pending"] = True
                    continue
                onep = math.isfinite(env.high[t, s]) and env.high[t, s] == env.low[t, s]
                if onep and _at_limit_price(op, env.ref_close[t, s], _rates_for_symbol(env.symbols[s], d_cur), up=False):
                    pos["pending"] = True
                    continue
                val = pos["qty"] * op * fac
                sig = env.vol20[t - 1, s] if t > 0 else 0.02
                adv = env.size_proxy[t - 1, s] if t > 0 else 1e7
                fee = p0_tick_fee(val, sig, adv, True, d_cur, op)
                sl["cash"] += val - fee
                turnover_day += val
                to_del.append(s)
            for s in to_del:
                del sl["pos"][s]

        # 2. Entry for active cohort `c_act = (t - first) % 5`
        if t in env.cands_by_day:
            c_act = (t - first) % n_coh
            sl = sleeves[c_act]
            s_arr, sc_arr = env.cands_by_day[t]
            if signal_kind == "R0":
                order = np.arange(len(s_arr))
            elif signal_kind == "random":
                assert rng is not None
                order = rng.permutation(len(s_arr))
            else:
                if signal_kind.startswith("own"):
                    sig_v = env.own_sig[w][t, s_arr]
                elif signal_kind.startswith("sec"):
                    sig_v = env.sec_sig[w][t, s_arr]
                elif signal_kind.startswith("rel"):
                    sig_v = env.own_sig[w][t, s_arr] - env.sec_sig[w][t, s_arr]
                else:
                    raise ValueError(f"Unknown signal_kind={signal_kind!r}")
                if signal_kind.endswith("-"):
                    sig_v = -sig_v
                z = _rank_01(sc_arr) + lam * _rank_01(sig_v)
                # Deterministic tie-break by original C1_POS rank
                order = np.lexsort((np.arange(len(s_arr)), -z))

            # Sleeve open NAV budget per slot = sleeve_nav_open / 50
            eq_open = sum(p["qty"] * (env.open[t, sym] * env.factor[t, sym] if math.isfinite(env.open[t, sym]) else env.last_adj_close[t, sym]) for sym, p in sl["pos"].items())
            slot_budget = (sl["cash"] + eq_open) / float(n_buy)
            filled_n = 0
            coh_rets: list[float] = []

            for idx_o in order:
                if filled_n >= n_buy:
                    break
                s = int(s_arr[idx_o])
                if s in sl["pos"]:
                    continue
                if not env.fill_ok[w][t, s]:
                    total_unfillable += 1
                    continue
                px_e = env.fill_vwap[w][t, s]
                fac = env.factor[t, s]
                if not (math.isfinite(px_e) and px_e > 0.0 and math.isfinite(fac) and fac > 0.0):
                    total_unfillable += 1
                    continue
                sig = env.vol20[t - 1, s] if t > 0 else 0.02
                adv = env.size_proxy[t - 1, s] if t > 0 else 1e7
                avail = min(slot_budget, sl["cash"])
                bv = p0_buy_value(avail, sig, adv, px_e)
                raw_q, val = lot_round_buy(bv, px_e, bool(env.is_star[s]))
                if raw_q <= 0:
                    continue
                fee = p0_tick_fee(val, sig, adv, False, d_cur, px_e)
                if val + fee > sl["cash"] + 1e-7:
                    continue
                sl["cash"] = max(0.0, sl["cash"] - val - fee)
                sl["pos"][s] = {"qty": val / (px_e * fac), "due": t + 5, "pending": False}
                turnover_day += val
                filled_n += 1
                total_buys += 1
                # Trade-level net 5d return to t+6 open (for matched EW_univ(w) excess check)
                if t + 5 < T and math.isfinite(env.open[t + 5, s]) and env.open[t + 5, s] > 0.0 and math.isfinite(env.factor[t + 5, s]):
                    ex_val = (val / (px_e * fac)) * env.open[t + 5, s] * env.factor[t + 5, s]
                    ex_fee = p0_tick_fee(ex_val, env.vol20[t + 4, s], env.size_proxy[t + 4, s], True, env.dates[t + 5], env.open[t + 5, s])
                    coh_rets.append((ex_val - ex_fee) / (val + fee) - 1.0)

            total_cash_slots += max(0, n_buy - filled_n)
            if coh_rets:
                # Include unfilled cash slots at 0% return
                c_ret = float(np.sum(coh_rets) / float(n_buy))
                cohort_net_5d[t] = c_ret
                if np.isfinite(env.ew_univ_5d[w][t]):
                    cohort_exc_5d[t] = c_ret - env.ew_univ_5d[w][t]

        # 3. End-of-day mark-to-market across all 5 sleeves
        tot_cash = 0.0
        tot_eq = 0.0
        for c in range(n_coh):
            tot_cash += sleeves[c]["cash"]
            for s, pos in sleeves[c]["pos"].items():
                tot_eq += pos["qty"] * env.last_adj_close[t, s]
        nav = tot_cash + tot_eq
        nav_arr[t] = nav
        ret_arr[t] = nav / prev_nav - 1.0 if prev_nav > 0.0 else 0.0
        to_arr[t] = turnover_day
        cash_frac_arr[t] = tot_cash / nav if nav > 0.0 else 1.0
        prev_nav = nav

    sl_slice = slice(first, T)
    daily_df = pd.DataFrame(
        {
            "date": pd.to_datetime(env.dates[sl_slice]),
            "nav": nav_arr[sl_slice],
            "return_": ret_arr[sl_slice],
            "turnover_notional": to_arr[sl_slice],
            "cash_frac": cash_frac_arr[sl_slice],
            "cohort_net_5d": cohort_net_5d[sl_slice],
            "cohort_exc_5d": cohort_exc_5d[sl_slice],
        }
    )
    prev_navs = daily_df["nav"].shift(1, fill_value=capital).to_numpy(dtype=np.float64)
    ann_to = float((0.5 * daily_df["turnover_notional"].to_numpy(dtype=np.float64) / prev_navs).mean() * 252.0)
    return {
        "daily_df": daily_df,
        "unfillable_skips": int(total_unfillable),
        "total_buys": int(total_buys),
        "cash_slots": int(total_cash_slots),
        "mean_cash_frac": float(daily_df["cash_frac"].mean()),
        "ann_turnover": ann_to,
        "mean_cohort_exc_5d_bp": float(np.nanmean(cohort_exc_5d[sl_slice]) * 1e4),
    }


def simulate_rdip_rule(
    env: OMarketEnv,
    *,
    level_kind: str,        # 'MA5', 'MA10', 'VWAP'
    unfilled_mode: str,     # 'cash', 'buy_1030'
    n_buy: int = 50,
    capital: float = 1e6,
) -> dict[str, Any]:
    """Exact 5-sleeve R-dip pull-back simulation ending at t+6 open + required 4-part decomposition."""
    lvl_mat = {"MA5": env.L_ma5, "MA10": env.L_ma10, "VWAP": env.L_vwap}[level_kind]
    T = env.n_days
    first = env.entry_days[0]
    n_coh = 5
    sleeves: list[dict[str, Any]] = [{"cash": capital / n_coh, "pos": {}} for _ in range(n_coh)]

    nav_arr = np.full(T, np.nan, dtype=np.float64)
    ret_arr = np.full(T, np.nan, dtype=np.float64)
    to_arr = np.zeros(T, dtype=np.float64)
    cash_frac_arr = np.full(T, np.nan, dtype=np.float64)

    # Decomposition accumulators (per trade, gross & net to t+6 open)
    decomp = {
        "n_total_orders": 0,
        "n_gap_below": 0,
        "n_trade_through": 0,
        "n_unfilled": 0,
        "n_unfilled_1030_filled": 0,
        "gap_below_rets": [],
        "tt_fill_rets": [],
        "tt_open_rets": [],       # matched unconditional open control on trade-through filled names!
        "tt_price_imp_bp": [],    # (open - L) / open * 1e4
        "unfilled_open_rets": [], # missed return on unfilled names (from open -> t+6 open)
        "unfilled_1030_rets": [],
        "matched_all_open_rets": [],  # matched unconditional open control on ALL filled names (gap_below + trade_through)
        "matched_all_fill_rets": [],
    }
    prev_nav = capital
    total_unfillable = 0

    for t in range(first, T):
        d_cur = env.dates[t]
        turnover_day = 0.0
        # 1. Exits at t open (identical t+6 open exit for every variant!)
        for c in range(n_coh):
            sl = sleeves[c]
            to_del = []
            for s, pos in sl["pos"].items():
                if t < pos["due"] and not pos["pending"]:
                    continue
                op = env.open[t, s]
                fac = env.factor[t, s]
                trad = math.isfinite(op) and op > 0.0 and math.isfinite(fac) and fac > 0.0 and env.amount[t, s] > 0.0
                if not trad or env.suspect[t, s] == 1:
                    pos["pending"] = True
                    continue
                onep = math.isfinite(env.high[t, s]) and env.high[t, s] == env.low[t, s]
                if onep and _at_limit_price(op, env.ref_close[t, s], _rates_for_symbol(env.symbols[s], d_cur), up=False):
                    pos["pending"] = True
                    continue
                val = pos["qty"] * op * fac
                sig = env.vol20[t - 1, s] if t > 0 else 0.02
                adv = env.size_proxy[t - 1, s] if t > 0 else 1e7
                fee = p0_tick_fee(val, sig, adv, True, d_cur, op)
                sl["cash"] += val - fee
                turnover_day += val
                to_del.append(s)
            for s in to_del:
                del sl["pos"][s]

        # 2. R-dip entry on top N=50 C1_POS names
        if t in env.cands_by_day:
            c_act = (t - first) % n_coh
            sl = sleeves[c_act]
            s_arr, _ = env.cands_by_day[t]
            top50 = s_arr[:n_buy]
            eq_open = sum(p["qty"] * (env.open[t, sym] * env.factor[t, sym] if math.isfinite(env.open[t, sym]) else env.last_adj_close[t, sym]) for sym, p in sl["pos"].items())
            slot_budget = (sl["cash"] + eq_open) / float(n_buy)

            for s in top50:
                s = int(s)
                if s in sl["pos"]:
                    continue
                decomp["n_total_orders"] += 1
                op = env.open[t, s]
                fac = env.factor[t, s]
                L = lvl_mat[t, s]
                if not (math.isfinite(op) and op > 0.0 and math.isfinite(fac) and fac > 0.0 and math.isfinite(L) and L > 0.0):
                    total_unfillable += 1
                    decomp["n_unfilled"] += 1
                    continue

                has_exit = t + 5 < T and math.isfinite(env.open[t + 5, s]) and env.open[t + 5, s] > 0.0 and math.isfinite(env.factor[t + 5, s])
                r_open_5d = ((env.open[t + 5, s] * env.factor[t + 5, s]) / (op * fac) - 1.0) if has_exit else np.nan

                fill_px = np.nan
                fill_tag = "unfilled"

                if op <= L:
                    # Gap-below: bought at open if not buy-blocked
                    if env.fill_ok[0][t, s]:
                        fill_px = op
                        fill_tag = "gap_below"
                    else:
                        total_unfillable += 1
                else:
                    # Check 09:31..10:30 minute bars for trade-through low <= L - 0.01 (1 tick)
                    bars = env.rdip_bars.get((t, s), None)
                    if bars is not None:
                        lo_b, hi_b, cl_b, vo_b = bars
                        rates = _rates_for_symbol(env.symbols[s], d_cur)
                        ref_c = env.ref_close[t, s]
                        for k_b in range(len(lo_b)):
                            if vo_b[k_b] <= 0.0 or not math.isfinite(lo_b[k_b]):
                                continue
                            if lo_b[k_b] <= L - 0.01 + 1e-9:
                                onep = (hi_b[k_b] == lo_b[k_b])
                                if onep and (_at_limit_price(cl_b[k_b], ref_c, rates, True) or _at_limit_price(cl_b[k_b], ref_c, rates, False)):
                                    continue
                                if env.suspect[t, s] == 1:
                                    continue
                                fill_px = min(L, hi_b[k_b]) if math.isfinite(hi_b[k_b]) else L
                                fill_tag = "trade_through"
                                break

                if fill_tag == "gap_below":
                    decomp["n_gap_below"] += 1
                    if math.isfinite(r_open_5d):
                        decomp["gap_below_rets"].append(r_open_5d)
                        decomp["matched_all_open_rets"].append(r_open_5d)
                        decomp["matched_all_fill_rets"].append(r_open_5d)
                elif fill_tag == "trade_through":
                    decomp["n_trade_through"] += 1
                    decomp["tt_price_imp_bp"].append((op - fill_px) / op * 1e4)
                    if has_exit:
                        r_tt = (env.open[t + 5, s] * env.factor[t + 5, s]) / (fill_px * fac) - 1.0
                        decomp["tt_fill_rets"].append(r_tt)
                        decomp["tt_open_rets"].append(r_open_5d)
                        decomp["matched_all_open_rets"].append(r_open_5d)
                        decomp["matched_all_fill_rets"].append(r_tt)
                else:
                    decomp["n_unfilled"] += 1
                    if math.isfinite(r_open_5d):
                        decomp["unfilled_open_rets"].append(r_open_5d)
                    if unfilled_mode == "buy_1030":
                        if env.fallback_1031_ok[t, s]:
                            fill_px = env.fallback_1031_vwap[t, s]
                            decomp["n_unfilled_1030_filled"] += 1
                            if has_exit:
                                decomp["unfilled_1030_rets"].append((env.open[t + 5, s] * env.factor[t + 5, s]) / (fill_px * fac) - 1.0)
                        else:
                            total_unfillable += 1

                if math.isfinite(fill_px) and fill_px > 0.0:
                    sig = env.vol20[t - 1, s] if t > 0 else 0.02
                    adv = env.size_proxy[t - 1, s] if t > 0 else 1e7
                    avail = min(slot_budget, sl["cash"])
                    bv = p0_buy_value(avail, sig, adv, fill_px)
                    raw_q, val = lot_round_buy(bv, fill_px, bool(env.is_star[s]))
                    if raw_q > 0:
                        fee = p0_tick_fee(val, sig, adv, False, d_cur, fill_px)
                        if val + fee <= sl["cash"] + 1e-7:
                            sl["cash"] = max(0.0, sl["cash"] - val - fee)
                            sl["pos"][s] = {"qty": val / (fill_px * fac), "due": t + 5, "pending": False}
                            turnover_day += val

        tot_cash = sum(sl["cash"] for sl in sleeves)
        tot_eq = sum(pos["qty"] * env.last_adj_close[t, s] for sl in sleeves for s, pos in sl["pos"].items())
        nav = tot_cash + tot_eq
        nav_arr[t] = nav
        ret_arr[t] = nav / prev_nav - 1.0 if prev_nav > 0.0 else 0.0
        to_arr[t] = turnover_day
        cash_frac_arr[t] = tot_cash / nav if nav > 0.0 else 1.0
        prev_nav = nav

    sl_slice = slice(first, T)
    daily_df = pd.DataFrame(
        {
            "date": pd.to_datetime(env.dates[sl_slice]),
            "nav": nav_arr[sl_slice],
            "return_": ret_arr[sl_slice],
            "turnover_notional": to_arr[sl_slice],
            "cash_frac": cash_frac_arr[sl_slice],
        }
    )
    prev_navs = daily_df["nav"].shift(1, fill_value=capital).to_numpy(dtype=np.float64)
    ann_to = float((0.5 * daily_df["turnover_notional"].to_numpy(dtype=np.float64) / prev_navs).mean() * 252.0)
    n_tot = max(decomp["n_total_orders"], 1)
    decomp_summary = {
        "level": level_kind,
        "unfilled_mode": unfilled_mode,
        "n_total_orders": decomp["n_total_orders"],
        "gap_below_share": decomp["n_gap_below"] / n_tot,
        "trade_through_share": decomp["n_trade_through"] / n_tot,
        "unfilled_share": decomp["n_unfilled"] / n_tot,
        "gap_below_5d_bp": float(np.mean(decomp["gap_below_rets"]) * 1e4) if decomp["gap_below_rets"] else np.nan,
        "tt_price_imp_bp": float(np.mean(decomp["tt_price_imp_bp"])) if decomp["tt_price_imp_bp"] else np.nan,
        "tt_fill_5d_bp": float(np.mean(decomp["tt_fill_rets"]) * 1e4) if decomp["tt_fill_rets"] else np.nan,
        "tt_matched_open_5d_bp": float(np.mean(decomp["tt_open_rets"]) * 1e4) if decomp["tt_open_rets"] else np.nan,
        "unfilled_missed_5d_bp": float(np.mean(decomp["unfilled_open_rets"]) * 1e4) if decomp["unfilled_open_rets"] else np.nan,
        "unfilled_1030_5d_bp": float(np.mean(decomp["unfilled_1030_rets"]) * 1e4) if decomp["unfilled_1030_rets"] else np.nan,
        "matched_all_open_5d_bp": float(np.mean(decomp["matched_all_open_rets"]) * 1e4) if decomp["matched_all_open_rets"] else np.nan,
        "matched_all_fill_5d_bp": float(np.mean(decomp["matched_all_fill_rets"]) * 1e4) if decomp["matched_all_fill_rets"] else np.nan,
        "mean_cash_frac": float(daily_df["cash_frac"].mean()),
    }
    return {
        "daily_df": daily_df,
        "unfillable_skips": int(total_unfillable),
        "mean_cash_frac": float(daily_df["cash_frac"].mean()),
        "ann_turnover": ann_to,
        "decomposition": decomp_summary,
    }

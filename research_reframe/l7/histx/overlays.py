"""Overlays, entry-only filters, placebos, trade-level co-primary, and stats for L7 HISTX (v0.2).

Authoritative spec: `research_reframe/l7_design/L7_HISTX_SYNTHESIS_v0.2.md`.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from research_reframe.common.exec_v2 import (
    EXEC_V2_DEFAULT,
    ExecV2Config,
    is_sell_blocked_exec_v2,
    run_exec_v2_ledger,
)
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.common.report import TRADING_DAYS_PER_YEAR_CN
from research_reframe.common.stats import holm_adjust, newey_west_mean
from research_reframe.decision_v3 import compute_fees

# ---------------------------------------------------------------------------
# P1 Overlay Hook Factories (strictly adjusted prices raw * factor, causal)
# ---------------------------------------------------------------------------

def _is_tradable_close(i: int, sym: int, a: dict[str, np.ndarray]) -> tuple[bool, float]:
    amt = float(a["amount"][i, sym])
    if not np.isfinite(amt) or amt <= 0.0:
        return False, float("nan")
    c = float(a["close"][i, sym])
    fac = float(a["factor"][i, sym])
    if not (np.isfinite(c) and np.isfinite(fac) and c > 0.0 and fac > 0.0):
        return False, float("nan")
    return True, c * fac


def _age_bucket(age_days: int) -> int:
    if age_days <= 0:
        return 0
    if age_days == 1:
        return 1
    if age_days == 2:
        return 2
    if age_days <= 5:
        return 3
    return 4


def make_p1a_hooks(
    *,
    b1_filter: int | None = None,  # None=all, 1=B1-like only (C_b_QuietPullbackJ13==1), 0=non-B1 only
    breakeven_a: float | None = None,  # None | 0.0 (0+) | 0.5 | 1.0
    fixed_stop_pct: float | None = None,  # e.g. 0.03 for fixed -3% control
    wiki_entry_candle_mult: float | None = None,  # e.g. 0.98 for low(t+1)*0.98 unclamped
    shuffled_rel_dist_map: dict[tuple[int, int], float] | None = None,  # (sym, entry_occ_idx) -> rel_dist
    occ_counter: dict[int, int] | None = None,
    record_trigger_cells: dict[int, dict[tuple[int, int], int]] | None = None,
) -> tuple[Callable[..., None], Callable[..., bool | str | None]]:
    """Create `(overlay_init_fn, overlay_exit_fn)` for P1a and its close-confirmed variants."""

    def _init(i: int, sym: int, pos: dict[str, Any], a: dict[str, np.ndarray], aux: dict[str, np.ndarray]) -> None:
        if b1_filter is not None:
            cb_arr = aux.get("cb_quiet_pullback_j13")
            flag = int(cb_arr[i - 1, sym]) if (cb_arr is not None and i > 0) else 0
            if flag != b1_filter:
                pos["overlay_active"] = False
                return

        entry_adj = float(pos["entry_fill_adj"])
        if shuffled_rel_dist_map is not None and occ_counter is not None:
            k_occ = occ_counter.get(sym, 0)
            occ_counter[sym] = k_occ + 1
            rel_d = shuffled_rel_dist_map.get((sym, k_occ), None)
            if rel_d is not None and np.isfinite(rel_d):
                s_adj = entry_adj * (1.0 - float(rel_d))
            else:
                s_adj = float(aux["S_p1a_adj"][i - 1, sym]) if i > 0 else float("nan")
        elif fixed_stop_pct is not None:
            s_adj = entry_adj * (1.0 - float(fixed_stop_pct))
        elif wiki_entry_candle_mult is not None:
            # Lazily initialized at close of t+1 (entry_i) to ensure zero look-ahead
            s_adj = float("nan")
        else:
            # Primary P1a: S = min(5-day low up to t, white line EMA(EMA(C,10),10) at t) on adjusted prices
            s_adj = float(aux["S_p1a_adj"][i - 1, sym]) if i > 0 else float("nan")

        pos["overlay_state"]["S_adj"] = s_adj
        pos["overlay_state"]["mfe_adj"] = 0.0
        pos["overlay_state"]["be_armed"] = False

    def _exit(i: int, sym: int, pos: dict[str, Any], a: dict[str, np.ndarray], aux: dict[str, np.ndarray]) -> bool | str | None:
        ok, c_adj = _is_tradable_close(i, sym, a)
        if not ok:
            return False

        st = pos["overlay_state"]
        # Lazy init for wiki entry-candle stop at close of entry day t+1
        if wiki_entry_candle_mult is not None and not np.isfinite(st.get("S_adj", float("nan"))):
            if i == int(pos["entry_i"]):
                lo = float(a["low"][i, sym])
                fac = float(a["factor"][i, sym])
                if np.isfinite(lo) and np.isfinite(fac) and lo > 0.0:
                    st["S_adj"] = lo * fac * float(wiki_entry_candle_mult)

        s_adj = float(st.get("S_adj", float("nan")))
        entry_adj = float(pos["entry_fill_adj"])
        eff_stop = s_adj
        if breakeven_a is not None and st.get("be_armed", False):
            eff_stop = max(s_adj, entry_adj) if np.isfinite(s_adj) else entry_adj

        triggered = np.isfinite(eff_stop) and (c_adj < eff_stop)

        # Causal end-of-day breakeven arming for d+1 onward (never same-day arm+stop)
        if breakeven_a is not None and (not triggered) and (not st.get("be_armed", False)):
            hi = float(a["high"][i, sym])
            fac = float(a["factor"][i, sym])
            if np.isfinite(hi) and np.isfinite(fac) and hi > 0.0:
                mfe_now = hi * fac - entry_adj
                if mfe_now > st.get("mfe_adj", 0.0):
                    st["mfe_adj"] = mfe_now
                r_risk = max(entry_adj - s_adj, 1e-6) if np.isfinite(s_adj) else entry_adj * 0.05
                if (breakeven_a == 0.0 and st["mfe_adj"] > 0.0) or (breakeven_a > 0.0 and st["mfe_adj"] >= breakeven_a * r_risk):
                    st["be_armed"] = True

        if triggered:
            if record_trigger_cells is not None:
                ab = _age_bucket(i - int(pos["entry_i"]))
                vt_arr = aux.get("vol20_tercile")
                vt = int(vt_arr[i, sym]) if (vt_arr is not None and int(vt_arr[i, sym]) in (0, 1, 2)) else 1
                day_d = record_trigger_cells.setdefault(i, {})
                day_d[(ab, vt)] = day_d.get((ab, vt), 0) + 1
            return "p1a_be" if (breakeven_a is not None and st.get("be_armed", False) and c_adj >= s_adj) else "p1a_stop"
        return False

    return _init, _exit


def make_p1b_hooks(
    *,
    m_days: int = 3,
    b1_filter: int | None = None,
    record_trigger_cells: dict[int, dict[tuple[int, int], int]] | None = None,
) -> tuple[Callable[..., None], Callable[..., bool | str | None]]:
    """Create `(overlay_init_fn, overlay_exit_fn)` for P1b no-rise exit (`m = 3`, or `{2, 4}`).

    Entry day `t+1` (`entry_i`) counts as day 1. Target check day is `entry_i + (m_days - 1)`
    (e.g., `t+3 = entry_i + 2` for `m = 3`). If suspended on target day, checks on the FIRST
    tradable day strictly after it (once only). Sells at next open (`t+4` for `m = 3`).
    """
    check_offset = int(m_days) - 1
    assert check_offset >= 1

    def _init(i: int, sym: int, pos: dict[str, Any], a: dict[str, np.ndarray], aux: dict[str, np.ndarray]) -> None:
        if b1_filter is not None:
            cb_arr = aux.get("cb_quiet_pullback_j13")
            flag = int(cb_arr[i - 1, sym]) if (cb_arr is not None and i > 0) else 0
            if flag != b1_filter:
                pos["overlay_active"] = False
                return
        pos["overlay_state"]["p1b_checked"] = False

    def _exit(i: int, sym: int, pos: dict[str, Any], a: dict[str, np.ndarray], aux: dict[str, np.ndarray]) -> bool | str | None:
        st = pos["overlay_state"]
        if st.get("p1b_checked", False):
            return False
        if i < int(pos["entry_i"]) + check_offset:
            return False
        ok, c_adj = _is_tradable_close(i, sym, a)
        if not ok:
            return False  # Suspended: defer to first tradable day after target day
        st["p1b_checked"] = True
        if c_adj <= float(pos["entry_fill_adj"]):
            if record_trigger_cells is not None:
                ab = _age_bucket(i - int(pos["entry_i"]))
                vt_arr = aux.get("vol20_tercile")
                vt = int(vt_arr[i, sym]) if (vt_arr is not None and int(vt_arr[i, sym]) in (0, 1, 2)) else 1
                day_d = record_trigger_cells.setdefault(i, {})
                day_d[(ab, vt)] = day_d.get((ab, vt), 0) + 1
            return f"p1b_m{m_days}"
        return False

    return _init, _exit


def make_p1ab_combined_hooks(
    *,
    m_days: int = 3,
) -> tuple[Callable[..., None], Callable[..., bool | str | None]]:
    """Combined P1a + P1b hooks (§3 secondary)."""
    init_a, exit_a = make_p1a_hooks()
    init_b, exit_b = make_p1b_hooks(m_days=m_days)

    def _init(i: int, sym: int, pos: dict[str, Any], a: dict[str, np.ndarray], aux: dict[str, np.ndarray]) -> None:
        init_a(i, sym, pos, a, aux)
        init_b(i, sym, pos, a, aux)

    def _exit(i: int, sym: int, pos: dict[str, Any], a: dict[str, np.ndarray], aux: dict[str, np.ndarray]) -> bool | str | None:
        ra = exit_a(i, sym, pos, a, aux)
        if ra:
            return ra
        return exit_b(i, sym, pos, a, aux)

    return _init, _exit


def make_p1a_intraday_hooks() -> tuple[Callable[..., None], Callable[..., tuple[str, float] | None]]:
    """Secondary §3: P1a with intraday trigger from t+2 (`i >= entry_i + 1`), fill at
    `min(S_raw, open) - 0.01` (1-tick stop slippage, floored at low), using adjusted `S_adj`.
    """
    init_a, _ = make_p1a_hooks()

    def _intraday(i: int, sym: int, pos: dict[str, Any], a: dict[str, np.ndarray], aux: dict[str, np.ndarray]) -> tuple[str, float] | None:
        s_adj = float(pos["overlay_state"].get("S_adj", float("nan")))
        if not np.isfinite(s_adj):
            return None
        amt = float(a["amount"][i, sym])
        op = float(a["open"][i, sym])
        lo = float(a["low"][i, sym])
        fac = float(a["factor"][i, sym])
        if not (np.isfinite(amt) and amt > 0.0 and np.isfinite(op) and np.isfinite(lo) and np.isfinite(fac) and fac > 0.0):
            return None
        if lo * fac <= s_adj:
            s_raw = s_adj / fac
            base_fill = min(s_raw, op)
            # 1-tick stop slippage on non-gap touch (floored at bar low)
            fill_raw = max(lo, base_fill - 0.01) if op > s_raw else op
            return ("p1a_intraday", float(fill_raw))
        return None

    return init_a, _intraday


def make_p1a_1455_hooks() -> tuple[Callable[..., None], Callable[..., tuple[str, float] | None]]:
    """Secondary §3: P1a 14:55 check filled at 14:55-15:00 VWAP from minute data (from t+2)."""
    init_a, _ = make_p1a_hooks()

    def _intraday_1455(i: int, sym: int, pos: dict[str, Any], a: dict[str, np.ndarray], aux: dict[str, np.ndarray]) -> tuple[str, float] | None:
        s_adj = float(pos["overlay_state"].get("S_adj", float("nan")))
        px1455_arr = aux.get("px_1455")
        vw1455_arr = aux.get("vwap_1455_1500")
        if not np.isfinite(s_adj) or px1455_arr is None or vw1455_arr is None:
            return None
        p14 = float(px1455_arr[i, sym])
        w14 = float(vw1455_arr[i, sym])
        fac = float(a["factor"][i, sym])
        amt = float(a["amount"][i, sym])
        if not (np.isfinite(amt) and amt > 0.0 and np.isfinite(p14) and np.isfinite(w14) and np.isfinite(fac) and fac > 0.0):
            return None
        if p14 * fac < s_adj:
            return ("p1a_1455", float(w14))
        return None

    return init_a, _intraday_1455


# ---------------------------------------------------------------------------
# Entry-Only Filter Masks (P2 / P3 & Secondary Variants)
# ---------------------------------------------------------------------------

def build_price_floor_mask(arrays: dict[str, np.ndarray], threshold: float = 2.0) -> np.ndarray:
    """Entry-only mask: True where raw `close(t) < threshold` (finite positive close)."""
    c = arrays["close"]
    return (np.isfinite(c) & (c > 0.0) & (c < float(threshold))).astype(np.uint8)


def build_liquidity_floor_mask(aux: dict[str, np.ndarray], *, quintile: bool = False) -> np.ndarray:
    """Entry-only mask: True for bottom decile (or quintile) of causal amt20 within eligible universe."""
    arr = aux["elig_amt_quintile"] if quintile else aux["elig_amt_decile"]
    return (arr == 0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Placebos (§4): P1 Matched / Loser-Matched & P2/P3 Persistent Markov
# ---------------------------------------------------------------------------

def make_p1_placebo_day_end_fn(
    trigger_cells: dict[int, dict[tuple[int, int], int]],
    *,
    seed: int,
    losers_only: bool = False,
) -> Callable[[int, dict[int, dict[str, Any]], dict[str, np.ndarray], dict[str, np.ndarray]], list[tuple[int, str]]]:
    """Build dynamic end-of-day P1 placebo hook matching daily `(age_bucket, vol20_tercile)` counts."""
    rng = np.random.default_rng(int(seed))

    def _day_end(
        i: int,
        pos_map: dict[int, dict[str, Any]],
        a: dict[str, np.ndarray],
        aux: dict[str, np.ndarray],
    ) -> list[tuple[int, str]]:
        cells = trigger_cells.get(i)
        if not cells or not pos_map:
            return []
        vt_arr = aux.get("vol20_tercile")

        # Gather eligible live positions
        by_cell: dict[tuple[int, int], list[int]] = {}
        by_age: dict[int, list[int]] = {}
        by_vol: dict[int, list[int]] = {}
        all_pool: list[int] = []
        for sym, pos in pos_map.items():
            if (
                not pos.get("overlay_active", False)
                or pos.get("overlay_pending_exit", False)
                or pos.get("pending_exit", False)
            ):
                continue
            ok, c_adj = _is_tradable_close(i, sym, a)
            if not ok:
                continue
            if losers_only and c_adj >= float(pos["entry_fill_adj"]):
                continue
            ab = _age_bucket(i - int(pos["entry_i"]))
            vt = int(vt_arr[i, sym]) if (vt_arr is not None and int(vt_arr[i, sym]) in (0, 1, 2)) else 1
            by_cell.setdefault((ab, vt), []).append(sym)
            by_age.setdefault(ab, []).append(sym)
            by_vol.setdefault(vt, []).append(sym)
            all_pool.append(sym)

        if not all_pool:
            return []
        chosen: set[int] = set()
        out: list[tuple[int, str]] = []
        reason = "placebo_loser" if losers_only else "placebo_matched"
        for (ab, vt), k_need in cells.items():
            rem = int(k_need)
            for pool in (by_cell.get((ab, vt), ()), by_age.get(ab, ()), by_vol.get(vt, ()), all_pool):
                if rem <= 0:
                    break
                avail = [s for s in pool if s not in chosen]
                if not avail:
                    continue
                take = min(rem, len(avail))
                picked = rng.choice(avail, size=take, replace=False).tolist()
                for s in picked:
                    chosen.add(int(s))
                    out.append((int(s), reason))
                rem -= take
        return out

    return _day_end


def fit_markov_mask_params(
    real_mask: np.ndarray,
    signals: dict[pd.Timestamp, list[int]],
    dates: pd.DatetimeIndex,
    aux: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Fit 2-state persistent Markov parameters `(pi_1, p_01, p_10)` per `(mcap_decile, vol_tercile)` cell
    over top-30% ranked candidates so the P2/P3 placebo matches BOTH prevalence AND day-to-day persistence!
    """
    T, S = real_mask.shape
    mc = aux["mcap_proxy_decile"]
    vt = aux["vol20_tercile"]
    did = {d: i for i, d in enumerate(dates)}

    # Build top-30% candidate indicator per day
    top30 = np.zeros((T, S), dtype=bool)
    for ts, ranked in signals.items():
        idx = did.get(ts)
        if idx is None or not ranked:
            continue
        k30 = max(1, int(math.ceil(0.30 * len(ranked))))
        top30[idx, ranked[:k30]] = True

    cell_stats: dict[tuple[int, int], tuple[float, float, float]] = {}
    # Global fallback transition rates
    m_bool = real_mask.astype(bool)
    g_n0 = g_01 = g_n1 = g_10 = 0
    for d_c in range(10):
        for v_c in range(3):
            in_cell = top30 & (mc == d_c) & (vt == v_c)
            n_tot = int(in_cell.sum())
            if n_tot < 20:
                continue
            n1 = int((in_cell & m_bool).sum())
            pi1 = n1 / float(n_tot)
            # Adjacent-day transitions within same cell
            prev_c = in_cell[:-1] & in_cell[1:]
            s0 = prev_c & (~m_bool[:-1])
            s1 = prev_c & m_bool[:-1]
            c_n0 = int(s0.sum())
            c_01 = int((s0 & m_bool[1:]).sum())
            c_n1 = int(s1.sum())
            c_10 = int((s1 & (~m_bool[1:])).sum())
            g_n0 += c_n0
            g_01 += c_01
            g_n1 += c_n1
            g_10 += c_10
            p01 = (c_01 + 0.01) / (c_n0 + 1.0) if c_n0 > 0 else pi1 * 0.02
            p10 = (c_10 + 0.01) / (c_n1 + 1.0) if c_n1 > 0 else 0.02
            # Clamp to stationary consistency
            p01 = float(np.clip(p01, 0.0, 0.5))
            p10 = float(np.clip(p10, 0.002, 0.5))
            cell_stats[(d_c, v_c)] = (float(pi1), p01, p10)

    g_p10 = float(np.clip((g_10 + 0.01) / max(g_n1 + 1.0, 1.0), 0.002, 0.5))
    return {
        "top30": top30,
        "cell_stats": cell_stats,
        "global_p10": g_p10,
        "shape": (T, S),
    }


def simulate_persistent_markov_mask(
    params: dict[str, Any],
    aux: dict[str, np.ndarray],
    seed: int,
) -> np.ndarray:
    """Simulate one persistent Markov entry-only exclusion mask matched on `(mcap_decile x vol20_tercile)`
    among top-30% ranked candidates (§4 P2/P3 placebo).
    """
    rng = np.random.default_rng(int(seed))
    T, S = params["shape"]
    top30 = params["top30"]
    cell_stats = params["cell_stats"]
    mc = aux["mcap_proxy_decile"]
    vt = aux["vol20_tercile"]

    # Pre-map cell lookup tables (10 x 3)
    pi1_lut = np.zeros((11, 4), dtype=np.float64)
    p01_lut = np.zeros((11, 4), dtype=np.float64)
    p10_lut = np.full((11, 4), params["global_p10"], dtype=np.float64)
    for (d_c, v_c), (pi1, p01, p10) in cell_stats.items():
        pi1_lut[d_c, v_c] = pi1
        p01_lut[d_c, v_c] = p01
        p10_lut[d_c, v_c] = p10

    mask = np.zeros((T, S), dtype=np.uint8)
    state = np.zeros(S, dtype=bool)
    initialized = np.zeros(S, dtype=bool)

    for t in range(T):
        active = top30[t]
        if not np.any(active):
            continue
        idx = np.flatnonzero(active)
        d_c = np.where((mc[t, idx] >= 0) & (mc[t, idx] < 10), mc[t, idx], 10)
        v_c = np.where((vt[t, idx] >= 0) & (vt[t, idx] < 3), vt[t, idx], 3)
        u = rng.random(len(idx))

        # Newly seen symbols initialize at stationary prevalence pi1
        is_new = ~initialized[idx]
        if np.any(is_new):
            ni = idx[is_new]
            state[ni] = u[is_new] < pi1_lut[d_c[is_new], v_c[is_new]]
            initialized[ni] = True

        # Existing symbols evolve via 2-state Markov kernel (p01, p10)
        is_old = ~is_new
        if np.any(is_old):
            oi = idx[is_old]
            u_o = u[is_old]
            st_o = state[oi]
            p01_o = p01_lut[d_c[is_old], v_c[is_old]]
            p10_o = p10_lut[d_c[is_old], v_c[is_old]]
            # If currently 0 -> flip to 1 with p01; if currently 1 -> stay 1 with 1 - p10
            state[oi] = np.where(st_o, u_o >= p10_o, u_o < p01_o)

        mask[t, idx] = state[idx].astype(np.uint8)
    return mask


# ---------------------------------------------------------------------------
# P1 Trade-Level Co-Primary (§2, Clustered by Entry Week)
# ---------------------------------------------------------------------------

def _simulate_counterfactual_hold_ret(
    sym: int,
    entry_i: int,
    entry_fill_adj: float,
    entry_value: float,
    entry_fee: float,
    dates: pd.DatetimeIndex,
    symbols: np.ndarray,
    a: dict[str, np.ndarray],
    aux: dict[str, np.ndarray],
    signals: dict[pd.Timestamp, list[int]],
    policy: LoserExitPolicy,
    cfg: ExecV2Config,
) -> float:
    """Simulate exact counterfactual Module B hold net log return from `entry_i` to Module B exit."""
    T = len(dates)
    first_sig = int(dates.get_indexer([min(signals)])[0])
    due = entry_i + int(policy.h)
    qty = entry_value / max(entry_fill_adj, 1e-12)
    pending = False
    seen_i = entry_i
    last_mark = entry_fill_adj
    st_arr = aux.get("st_proxy")
    ipo_age = aux.get("ipo_age_days")
    ipo_pre = aux.get("ipo_pre_2020")
    vwap5 = aux.get("vwap_5m")

    for i in range(entry_i + 1, T):
        dt_ts = dates[i]
        prior = dates[i - 1]
        ranking = signals.get(prior, [])
        review = i > first_sig and (i - first_sig - 1) % policy.h == 0 and bool(ranking)

        op = float(a["open"][i, sym])
        fac = float(a["factor"][i, sym])
        amt = float(a["amount"][i, sym])
        trad = np.isfinite(op) and np.isfinite(fac) and np.isfinite(amt) and amt > 0.0

        # Stale check
        if not trad and cfg.stale_days is not None and (i - seen_i >= cfg.stale_days):
            rec = qty * last_mark * (1.0 - float(cfg.stale_haircut))
            return math.log(max(rec, 1e-12) / max(entry_value + entry_fee, 1e-12))

        if review and (not pending) and i >= due:
            n_sc = len(ranking)
            rank_cut = (1.0 - policy.exit_q) * n_sc
            try:
                rv = ranking.index(sym) + 1
            except ValueError:
                rv = None
            if rv is None or rv > rank_cut:
                pending = True
            else:
                due = i + int(policy.h)

        if pending and i >= due:
            if trad:
                blk, _ = is_sell_blocked_exec_v2(
                    str(symbols[sym]),
                    dt_ts,
                    op,
                    float(a["high"][i, sym]),
                    float(a["low"][i, sym]),
                    float(a["reference_close"][i, sym]),
                    amt,
                    suspect_action=(a["suspect_action"][i, sym] == 1),
                    is_st=bool(st_arr[i, sym]) if st_arr is not None else False,
                    ipo_age_days=float(ipo_age[i, sym]) if ipo_age is not None else 999.0,
                    ipo_pre_2020=bool(ipo_pre[sym]) if ipo_pre is not None else True,
                    block_opening_limit_sell=cfg.block_opening_limit_sell,
                )
                if not blk:
                    fill_px = op
                    if cfg.use_vwap5_fill and vwap5 is not None and np.isfinite(vwap5[i, sym]) and vwap5[i, sym] > 0.0:
                        fill_px = float(vwap5[i, sym])
                    val = qty * fill_px * fac
                    sig_v = float(a["vol20"][i - 1, sym]) if np.isfinite(a["vol20"][i - 1, sym]) else 0.02
                    amt_v = float(a["size_proxy"][i - 1, sym]) if np.isfinite(a["size_proxy"][i - 1, sym]) else 1e7
                    fee = 0.0 if policy.costfree else sum(compute_fees(val, sig_v, amt_v, True, dt_ts, fill_px, policy.spread_mode).values())
                    return math.log(max(val - fee, 1e-12) / max(entry_value + entry_fee, 1e-12))

        c_v = float(a["close"][i, sym])
        if np.isfinite(c_v) and np.isfinite(fac) and c_v > 0.0 and fac > 0.0:
            last_mark = c_v * fac
            if trad:
                seen_i = i

    # Still open at span end: mark to final close
    val_end = qty * last_mark
    return math.log(max(val_end, 1e-12) / max(entry_value + entry_fee, 1e-12))


def compute_p1_trade_level_coprimary(
    ov_pos_df: pd.DataFrame,
    base_pos_df: pd.DataFrame,
    score_start_date: dt.date,
    dates: pd.DatetimeIndex,
    symbols: np.ndarray,
    a: dict[str, np.ndarray],
    aux: dict[str, np.ndarray],
    signals: dict[pd.Timestamp, list[int]],
    policy: LoserExitPolicy,
    cfg: ExecV2Config,
) -> dict[str, Any]:
    """Compute P1 trade-level co-primary (§2): overlay net log ret minus counterfactual Module B
    hold net log ret for every touched position entered `>= score_start_date`, clustered by entry week.
    """
    if len(ov_pos_df) == 0:
        return {"n_touched": 0, "n_clusters": 0, "mean_diff_bp": None, "t_cluster": None, "p_1sided": 1.0}

    ov = ov_pos_df.copy()
    ov["entry_dt"] = pd.to_datetime(ov["entry_date"]).dt.date
    ov = ov[(ov["entry_dt"] >= score_start_date) & (ov["touched_by_overlay"])].copy()
    if len(ov) < 10:
        return {"n_touched": int(len(ov)), "n_clusters": 0, "mean_diff_bp": None, "t_cluster": None, "p_1sided": 1.0}

    base_map: dict[tuple[int, int], float] = {}
    if len(base_pos_df) > 0:
        for r in base_pos_df.itertuples(index=False):
            base_map[(int(r.sym_idx), int(r.entry_i))] = float(r.net_log_ret)

    diffs: list[float] = []
    weeks: list[int] = []
    matched_base = 0
    for r in ov.itertuples(index=False):
        key = (int(r.sym_idx), int(r.entry_i))
        if key in base_map:
            r_cf = base_map[key]
            matched_base += 1
        else:
            r_cf = _simulate_counterfactual_hold_ret(
                int(r.sym_idx), int(r.entry_i), float(r.entry_fill_adj),
                float(r.entry_value), float(r.entry_fee),
                dates, symbols, a, aux, signals, policy, cfg,
            )
        diffs.append(float(r.net_log_ret) - r_cf)
        iso = r.entry_dt.isocalendar()
        weeks.append(int(iso.year) * 100 + int(iso.week))

    d_arr = np.asarray(diffs, dtype=np.float64)
    w_arr = np.asarray(weeks, dtype=np.int64)
    mu = float(np.mean(d_arr))
    # One-way cluster-robust variance of the mean across entry weeks (Liang-Zeger small-sample adj)
    uniq_w = np.unique(w_arr)
    G = len(uniq_w)
    n = len(d_arr)
    if G < 5:
        return {"n_touched": n, "n_clusters": G, "mean_diff_bp": round(mu * 1e4, 2), "t_cluster": None, "p_1sided": 1.0}
    cl_sums = np.array([np.sum(d_arr[w_arr == w] - mu) for w in uniq_w], dtype=np.float64)
    var_mu = (G / max(G - 1, 1)) * float(np.sum(cl_sums ** 2)) / float(n * n)
    se = math.sqrt(max(var_mu, 1e-18))
    t_val = mu / se
    p_1s = float(sp_stats.t.sf(t_val, df=max(G - 1, 1)))
    return {
        "n_touched": int(n),
        "matched_in_base": int(matched_base),
        "n_clusters": int(G),
        "mean_diff_bp": round(mu * 1e4, 2),
        "se_bp": round(se * 1e4, 2),
        "t_cluster": round(float(t_val), 3),
        "p_1sided": round(float(p_1s), 6),
    }


# ---------------------------------------------------------------------------
# Statistical Inference (§2 & §5): HAC + Stationary Boot + MDE + Factor Alpha
# ---------------------------------------------------------------------------

def paired_daily_logret_test(
    dates: list[dt.date],
    ret_treat: np.ndarray,
    ret_base: np.ndarray,
    *,
    lag: int = 10,
    mean_block: float = 20.0,
    B: int = 5000,
    seed: int = 2026120861,
    drop_year_2015: bool = False,
) -> dict[str, Any]:
    """One-sided paired daily net log-return difference test (`log1p(r_treat) - log1p(r_base)`).

    Returns `p_joint = max(p_HAC_1s, p_boot_1s)`. When `drop_year_2015=True`, computes HAC
    separately on 2013-2014 and 2016-2021 segments so blocks never bridge the 2014-12/2016-01 seam.
    """
    d_all = np.log1p(np.asarray(ret_treat, dtype=np.float64)) - np.log1p(np.asarray(ret_base, dtype=np.float64))
    if drop_year_2015:
        m_keep = np.array([d.year != 2015 for d in dates], dtype=bool)
        m_pre = np.array([d.year < 2015 for d in dates], dtype=bool)
        m_post = np.array([d.year > 2015 for d in dates], dtype=bool)
        arr = d_all[m_keep]
        n = len(arr)
        if n < 30:
            return {"n_days": n, "delta_logg_pp": None, "hac_t": None, "p_hac_1s": 1.0, "p_boot_1s": 1.0, "p_joint": 1.0}
        mu = float(np.mean(arr))
        # Seam-respecting HAC variance: sum of within-segment LRV * n_seg / n^2
        lrv_num = 0.0
        for seg_m in (m_pre, m_post):
            seg = d_all[seg_m]
            if len(seg) >= 20:
                nw_s = newey_west_mean(seg - mu, lag=min(lag, len(seg) // 5))
                lrv_num += (float(nw_s["se"]) ** 2) * (len(seg) ** 2)
        se = math.sqrt(max(lrv_num / (n * n), 1e-24))
        t_hac = mu / se
        p_hac_1s = float(sp_stats.norm.sf(t_hac))
    else:
        arr = d_all[np.isfinite(d_all)]
        n = len(arr)
        if n < 30:
            return {"n_days": n, "delta_logg_pp": None, "hac_t": None, "p_hac_1s": 1.0, "p_boot_1s": 1.0, "p_joint": 1.0}
        nw = newey_west_mean(arr, lag=min(lag, max(1, n // 5)))
        mu = float(nw["mean"])
        se = float(nw["se"])
        t_hac = float(nw["t"])
        p_hac_1s = float(sp_stats.norm.sf(t_hac)) if np.isfinite(t_hac) else 1.0

    # One-sided Politis-Romano stationary bootstrap (mean_block=20, B=5000)
    std_obs = float(np.std(arr, ddof=1))
    if std_obs <= 1e-15:
        p_boot_1s = 0.0 if mu > 0.0 else 1.0
    else:
        obs_t = mu / (std_obs / math.sqrt(n))
        centered = arr - mu
        rng = np.random.default_rng(int(seed))
        p_res = 1.0 / max(float(mean_block), 1.0)
        boot_t = np.empty(B, dtype=np.float64)
        batch = 500
        for b0 in range(0, B, batch):
            bs = min(batch, B - b0)
            starts = rng.integers(0, n, size=(bs, n))
            restarts = rng.random(size=(bs, n)) < p_res
            idx = np.empty((bs, n), dtype=np.int64)
            idx[:, 0] = starts[:, 0]
            for j in range(1, n):
                idx[:, j] = np.where(restarts[:, j], starts[:, j], (idx[:, j - 1] + 1) % n)
            samp = centered[idx]
            sm = samp.mean(axis=1)
            ss = samp.std(axis=1, ddof=1)
            boot_t[b0 : b0 + bs] = np.where(ss > 1e-15, sm / (ss / math.sqrt(n)), 0.0)
        p_boot_1s = float((1 + np.sum(boot_t >= obs_t)) / (B + 1))

    p_joint = max(p_hac_1s, p_boot_1s)
    ann_te = float(np.std(arr, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR_CN) * 100.0)
    delta_pp = float(mu * TRADING_DAYS_PER_YEAR_CN * 100.0)
    return {
        "n_days": int(n),
        "n_active_days": int(np.sum(np.abs(arr) > 1e-12)),
        "mean_bp_d": round(mu * 1e4, 3),
        "delta_logg_pp": round(delta_pp, 3),
        "te_pct_yr": round(ann_te, 3),
        "ir": round(delta_pp / ann_te, 3) if ann_te > 1e-9 else None,
        "hac_t": round(float(t_hac), 3) if np.isfinite(t_hac) else None,
        "p_hac_1s": round(float(p_hac_1s), 6),
        "p_boot_1s": round(float(p_boot_1s), 6),
        "p_joint": round(float(p_joint), 6),
    }


def estimate_blinded_mde80(
    diff_draws: list[np.ndarray],
    *,
    alpha_holm_first: float = 0.05 / 4.0,  # Holm m=4 strictest bar, one-sided
    lag: int = 10,
) -> dict[str, Any]:
    """Estimate treatment-blind MDE80 (pp/yr and IR) strictly from zero-mean dispersion across draws."""
    z_a = float(sp_stats.norm.ppf(1.0 - alpha_holm_first))
    z_b = float(sp_stats.norm.ppf(0.80))
    ses: list[float] = []
    sds: list[float] = []
    n_days = 0
    for d in diff_draws:
        arr = np.asarray(d, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if len(arr) < 30:
            continue
        n_days = len(arr)
        # Strictly demeaned — NO means ever used!
        dm = arr - float(np.mean(arr))
        nw = newey_west_mean(dm, lag=min(lag, len(dm) // 5))
        if np.isfinite(nw["se"]) and nw["se"] > 0.0:
            ses.append(float(nw["se"]))
            sds.append(float(np.std(dm, ddof=1)))
    if not ses:
        return {"mde80_pp_yr": None, "mde80_ir": None, "descriptive_only": True}
    med_se = float(np.median(ses))
    med_sd = float(np.median(sds))
    mde_daily = (z_a + z_b) * med_se
    mde_pp_yr = mde_daily * TRADING_DAYS_PER_YEAR_CN * 100.0
    ann_sd_pp = med_sd * math.sqrt(TRADING_DAYS_PER_YEAR_CN) * 100.0
    mde_ir = mde_pp_yr / ann_sd_pp if ann_sd_pp > 1e-9 else float("nan")
    return {
        "n_draws_used": len(ses),
        "n_days": int(n_days),
        "alpha_1s": round(alpha_holm_first, 5),
        "median_te_pct_yr": round(ann_sd_pp, 3),
        "mde80_pp_yr": round(float(mde_pp_yr), 3),
        "mde80_ir": round(float(mde_ir), 3) if np.isfinite(mde_ir) else None,
        "descriptive_only_daily_gt_2p5pp": bool(mde_pp_yr > 2.5),
    }


def compute_size_vol_adjusted_alpha(
    dates: list[dt.date],
    diff_logret: np.ndarray,
    mc_minus_univ: pd.Series,
    vol_low_minus_high: pd.Series,
    *,
    lag: int = 10,
) -> dict[str, Any]:
    """§5 Size- and vol-adjusted alpha regression:
    `diff_t = alpha + beta_mc * (EW_MicroCap_Q1 - EW_Univ)_t + beta_vol * (Vol_T0 - Vol_T2)_t + eps_t`
    with Newey-West HAC (`lag=10`) SE on `alpha`.
    """
    y = np.asarray(diff_logret, dtype=np.float64)
    f1 = np.array([mc_minus_univ.get(d, np.nan) for d in dates], dtype=np.float64)
    f2 = np.array([vol_low_minus_high.get(d, np.nan) for d in dates], dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(f1) & np.isfinite(f2)
    n = int(ok.sum())
    if n < 30:
        return {"n_days": n, "alpha_pp_yr": None, "alpha_hac_t": None}
    y_o = y[ok]
    X = np.column_stack([np.ones(n, dtype=np.float64), f1[ok], f2[ok]])
    beta, _, _, _ = np.linalg.lstsq(X, y_o, rcond=None)
    resid = y_o - X @ beta

    # Newey-West HAC covariance matrix for OLS (Bartlett weights up to lag)
    XtX_inv = np.linalg.inv(X.T @ X)
    xe = X * resid[:, None]
    S_hat = xe.T @ xe
    eff_lag = min(lag, max(1, n // 5))
    for L in range(1, eff_lag + 1):
        w = 1.0 - L / (eff_lag + 1.0)
        G_L = xe[L:].T @ xe[:-L]
        S_hat += w * (G_L + G_L.T)
    cov = XtX_inv @ S_hat @ XtX_inv
    se_a = math.sqrt(max(float(cov[0, 0]), 1e-24))
    t_a = float(beta[0] / se_a)
    r2 = 1.0 - float(np.sum(resid ** 2)) / max(float(np.sum((y_o - y_o.mean()) ** 2)), 1e-24)
    return {
        "n_days": n,
        "alpha_pp_yr": round(float(beta[0] * TRADING_DAYS_PER_YEAR_CN * 100.0), 3),
        "alpha_hac_t": round(t_a, 3),
        "beta_microcap_minus_univ": round(float(beta[1]), 4),
        "beta_vol_low_minus_high": round(float(beta[2]), 4),
        "r2": round(float(r2), 4),
    }


def summarize_nav_curve(
    dates: list[dt.date],
    daily_ret: np.ndarray,
    *,
    score_start: dt.date | None = None,
) -> dict[str, Any]:
    """Summarize LogG (%/yr), MDD (%), Calmar, Sharpe over `[score_start, end]`."""
    r = np.asarray(daily_ret, dtype=np.float64)
    if score_start is not None:
        m = np.array([d >= score_start for d in dates], dtype=bool)
        r = r[m]
        dates = [d for d, keep in zip(dates, m) if keep]
    n = len(r)
    if n < 5:
        return {"n_days": n}
    lr = np.log1p(r)
    logg = float(np.mean(lr) * TRADING_DAYS_PER_YEAR_CN * 100.0)
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / peak - 1.0) * 100.0)
    calmar = (logg / abs(mdd)) if abs(mdd) > 1e-9 else None
    sd = float(np.std(r, ddof=1))
    sharpe = (float(np.mean(r)) / sd * math.sqrt(TRADING_DAYS_PER_YEAR_CN)) if sd > 1e-12 else None
    return {
        "n_days": int(n),
        "log_growth_pct": round(logg, 3),
        "mdd_pct": round(mdd, 3),
        "calmar": round(float(calmar), 3) if calmar is not None else None,
        "sharpe": round(float(sharpe), 3) if sharpe is not None else None,
    }

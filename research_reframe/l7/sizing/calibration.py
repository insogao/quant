"""Step 1 & Step 2 for L7 SIZING v0.2 (I070 / E060):
1. V0 trade ledger on Discovery (2013–2021) & Replication (2022–2024) under user fee schedule (`EXEC_V2_USER_FEE`).
2. Strictly causal walk-forward quarterly `p/b` calibration on 10 raw-score deciles × 3 vol20 terciles (30 cells),
   with 1/99% gross return winsorisation, `k = 50` shrinkage toward the all-cell pool, and strict exit-date purge.
3. Causal stock-specific costs (`c_buy + c_sell` for new entries; `c_sell` for held positions), Leg A cap/floor
   weight projection, and causal `O_t` driver construction.

STRICT NO-PEEKING GUARANTEE:
- Hard date cap `<= 2024-12-31` asserted on every input and output.
- NEVER computes any Leg A or Leg B evaluation portfolio returns here.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE, assert_max_date_le_2024
from research_reframe.common.exec_v2 import (
    EXEC_V2_USER_FEE,
    compute_user_fees,
    run_exec_v2_ledger,
)
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.l7.histx.data_histx import load_histx_span, resolve_histx_paths

DISC_CAL_START: dt.date = dt.date(2013, 1, 4)
DISC_EVAL_START: dt.date = dt.date(2014, 1, 2)
DISC_MAX_DATE: dt.date = dt.date(2021, 12, 31)
REP_START: dt.date = dt.date(2022, 1, 4)
REP_MAX_DATE: dt.date = dt.date(2024, 12, 31)

DEFAULT_POLICY = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1_000_000.0)


@dataclass(frozen=True)
class PBCellModel:
    """Frozen quarterly walk-forward `p/b` cell calibration model (`exit_date < refit_date`)."""

    refit_date: dt.date
    n_trades: int
    max_train_exit_date: dt.date
    winsor_lo: float
    winsor_hi: float
    score_edges: np.ndarray  # shape (n_deciles - 1,) raw L1 score cutoffs
    k_shrink: float
    p_pool: float
    w_pool: float
    l_pool: float
    b_pool: float
    f_star_pool: float
    # Per-cell arrays of shape (n_deciles, 3)
    n_cell: np.ndarray
    p_cell: np.ndarray
    w_cell: np.ndarray
    l_cell: np.ndarray
    b_cell: np.ndarray
    f_star_cell: np.ndarray

    def lookup(
        self,
        raw_scores: np.ndarray,
        vol_terciles: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Map arrays of `(raw_scores, vol_terciles)` -> `(decile, p, w_win, l_loss, b, f_star)`."""
        sc = np.asarray(raw_scores, dtype=np.float64)
        vt = np.asarray(vol_terciles, dtype=np.int32)
        dec = np.searchsorted(self.score_edges, sc, side="right").astype(np.int32)
        n_d = self.p_cell.shape[0]
        dec = np.clip(dec, 0, n_d - 1)
        vt_c = np.clip(vt, 0, 2)
        bad = (~np.isfinite(sc)) | (vt < 0) | (vt > 2)

        p = self.p_cell[dec, vt_c].copy()
        w = self.w_cell[dec, vt_c].copy()
        l = self.l_cell[dec, vt_c].copy()
        b = self.b_cell[dec, vt_c].copy()
        f = self.f_star_cell[dec, vt_c].copy()

        if np.any(bad):
            p[bad] = self.p_pool
            w[bad] = self.w_pool
            l[bad] = self.l_pool
            b[bad] = self.b_pool
            f[bad] = self.f_star_pool

        return {"decile": dec, "p": p, "w_win": w, "l_loss": l, "b": b, "f_star": f}


def fit_pb_cells(
    trades_df: pd.DataFrame,
    refit_date: dt.date,
    *,
    k_shrink: float = 50.0,
    n_score_deciles: int = 10,
    winsor_q: tuple[float, float] = (0.01, 0.99),
) -> PBCellModel:
    """Fit 10×3 discrete Kelly `(p, b, f*)` cells with STRICT exit-date purge (`exit_date < refit_date`)."""
    if len(trades_df) == 0:
        raise ValueError(f"Empty trades_df at refit_date={refit_date}")

    exit_dates = pd.to_datetime(trades_df["exit_date"]).dt.date
    sub = trades_df.loc[exit_dates < refit_date].copy()
    sub = sub[np.isfinite(sub["gross_ret"]) & np.isfinite(sub["raw_l1_score"]) & sub["vol20_tercile"].isin([0, 1, 2])]
    if len(sub) < 20:
        raise ValueError(f"Insufficient purged trades ({len(sub)}) strictly before {refit_date}")

    max_ex = max(pd.to_datetime(sub["exit_date"]).dt.date)
    assert max_ex < refit_date, f"PURGE VIOLATION: max_train_exit_date={max_ex} >= refit_date={refit_date}"

    r_raw = sub["gross_ret"].to_numpy(dtype=np.float64)
    lo, hi = np.quantile(r_raw, [winsor_q[0], winsor_q[1]])
    r_w = np.clip(r_raw, lo, hi)

    scores = sub["raw_l1_score"].to_numpy(dtype=np.float64)
    vt = sub["vol20_tercile"].to_numpy(dtype=np.int32)

    q_grid = np.linspace(1.0 / n_score_deciles, 1.0 - 1.0 / n_score_deciles, n_score_deciles - 1)
    score_edges = np.quantile(scores, q_grid).astype(np.float64)
    dec = np.clip(np.searchsorted(score_edges, scores, side="right"), 0, n_score_deciles - 1)

    wins = r_w > 0.0
    n_tot = len(r_w)
    n_win_tot = int(wins.sum())
    n_loss_tot = n_tot - n_win_tot
    p_pool = float(n_win_tot / n_tot)
    w_pool = float(r_w[wins].mean()) if n_win_tot > 0 else 1e-4
    l_pool = float(np.abs(r_w[~wins]).mean()) if n_loss_tot > 0 else 1e-4
    w_pool = max(w_pool, 1e-6)
    l_pool = max(l_pool, 1e-6)
    b_pool = w_pool / l_pool
    f_star_pool = p_pool - (1.0 - p_pool) / b_pool

    n_cell = np.zeros((n_score_deciles, 3), dtype=np.int32)
    p_cell = np.full((n_score_deciles, 3), p_pool, dtype=np.float64)
    w_cell = np.full((n_score_deciles, 3), w_pool, dtype=np.float64)
    l_cell = np.full((n_score_deciles, 3), l_pool, dtype=np.float64)
    b_cell = np.full((n_score_deciles, 3), b_pool, dtype=np.float64)
    f_star_cell = np.full((n_score_deciles, 3), f_star_pool, dtype=np.float64)

    k = float(k_shrink)
    k_win = k * p_pool
    k_loss = k * (1.0 - p_pool)

    for d_idx in range(n_score_deciles):
        for v_idx in range(3):
            m = (dec == d_idx) & (vt == v_idx)
            nc = int(m.sum())
            n_cell[d_idx, v_idx] = nc
            if nc == 0:
                continue
            rc = r_w[m]
            wc = rc > 0.0
            nw = int(wc.sum())
            nl = nc - nw
            sw = float(rc[wc].sum()) if nw > 0 else 0.0
            sl = float(np.abs(rc[~wc]).sum()) if nl > 0 else 0.0

            pc = (nw + k_win) / (nc + k)
            w_mean = (sw + k_win * w_pool) / max(nw + k_win, 1e-9)
            l_mean = (sl + k_loss * l_pool) / max(nl + k_loss, 1e-9)
            bc = max(w_mean, 1e-6) / max(l_mean, 1e-6)
            fc = pc - (1.0 - pc) / bc

            p_cell[d_idx, v_idx] = pc
            w_cell[d_idx, v_idx] = w_mean
            l_cell[d_idx, v_idx] = l_mean
            b_cell[d_idx, v_idx] = bc
            f_star_cell[d_idx, v_idx] = fc

    return PBCellModel(
        refit_date=refit_date,
        n_trades=n_tot,
        max_train_exit_date=max_ex,
        winsor_lo=float(lo),
        winsor_hi=float(hi),
        score_edges=score_edges,
        k_shrink=k,
        p_pool=p_pool,
        w_pool=w_pool,
        l_pool=l_pool,
        b_pool=b_pool,
        f_star_pool=f_star_pool,
        n_cell=n_cell,
        p_cell=p_cell,
        w_cell=w_cell,
        l_cell=l_cell,
        b_cell=b_cell,
        f_star_cell=f_star_cell,
    )


def compute_cost_adjusted_fstar(
    p: np.ndarray,
    w_win: np.ndarray,
    l_loss: np.ndarray,
    b: np.ndarray,
    c_i: np.ndarray,
    *,
    mode: str = "exact_net_payoff",
) -> np.ndarray:
    """Apply stock-specific causal cost `c_i` outside calibration.

    Modes
    -----
    - `exact_net_payoff`: exact net discrete Kelly `p - (1 - p) * (l + c) / max(w - c, 1e-6)`.
      Crosses zero iff `E[r_gross] = p*w - (1-p)*l == c_i` (unit-consistent!).
    - `literal_minus_c`: literal shorthand `(p - (1 - p) / b) - c_i`.
    """
    p = np.asarray(p, dtype=np.float64)
    w = np.asarray(w_win, dtype=np.float64)
    l = np.asarray(l_loss, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c_i, dtype=np.float64)
    if mode == "exact_net_payoff":
        w_net = np.maximum(w - c, 1e-6)
        l_net = l + c
        b_net = w_net / l_net
        # If c >= w, net win is non-positive -> strictly negative edge
        out = p - (1.0 - p) / b_net
        out = np.where(c >= w, -1.0, out)
        return out
    if mode == "literal_minus_c":
        return (p - (1.0 - p) / np.maximum(b, 1e-6)) - c
    raise ValueError(f"Unknown cost adjustment mode: {mode!r}")


def project_kelly_weights(
    f_net: np.ndarray,
    *,
    cap: float = 0.03,
    floor: float = 0.0025,
    max_iter: int = 50,
) -> tuple[np.ndarray, dict[str, float]]:
    """Project `w_i ∝ max(0, f_net_i)` onto `Σw = 1`, `w_i ∈ [floor, cap]` for active names (`f_net > 0`),
    with `w_i = 0` for `f_net <= 0` (§2).

    Returns `(weights, diag)` where `diag` has `frac_wt_at_cap`, `frac_names_at_zero`, `frac_names_at_cap`,
    `hhi`, `n_active`, `n_total`.
    """
    f = np.asarray(f_net, dtype=np.float64)
    n = len(f)
    w = np.zeros(n, dtype=np.float64)
    if n == 0:
        return w, {"frac_wt_at_cap": 0.0, "frac_names_at_zero": 1.0, "frac_names_at_cap": 0.0, "hhi": 0.0, "n_active": 0, "n_total": 0}

    pos = np.isfinite(f) & (f > 0.0)
    n_pos = int(pos.sum())
    if n_pos == 0:
        return w, {"frac_wt_at_cap": 0.0, "frac_names_at_zero": 1.0, "frac_names_at_cap": 0.0, "hhi": 0.0, "n_active": 0, "n_total": n}

    # If cap * n_pos < 1.0, every positive name hits the cap (cannot reach sum=1 without breaching cap)
    if n_pos * cap <= 1.0 + 1e-12:
        w[pos] = cap
        wt_sum = float(w.sum())
        w_norm = w / wt_sum if wt_sum > 0 else w
        return w, {
            "frac_wt_at_cap": 1.0,
            "frac_names_at_zero": float((n - n_pos) / n),
            "frac_names_at_cap": float(n_pos / n),
            "hhi": float(np.sum(w_norm * w_norm)),
            "n_active": n_pos,
            "n_total": n,
        }

    # Iterative water-filling projection respecting [floor, cap] and sum(w) == 1.0
    eff_floor = min(floor, 1.0 / n_pos)
    raw = f[pos].copy()
    raw_sum = float(raw.sum())
    wp = raw / raw_sum if raw_sum > 0 else np.full(n_pos, 1.0 / n_pos)

    fixed_hi = np.zeros(n_pos, dtype=bool)
    fixed_lo = np.zeros(n_pos, dtype=bool)

    for _ in range(max_iter):
        free = ~(fixed_hi | fixed_lo)
        rem = 1.0 - float(fixed_hi.sum()) * cap - float(fixed_lo.sum()) * eff_floor
        if not np.any(free) or rem <= 0.0:
            break
        rf = raw[free]
        rfs = float(rf.sum())
        wp[free] = (rf / rfs * rem) if rfs > 0 else (rem / int(free.sum()))
        wp[fixed_hi] = cap
        wp[fixed_lo] = eff_floor

        new_hi = free & (wp > cap + 1e-12)
        new_lo = free & (wp < eff_floor - 1e-12)
        if not np.any(new_hi) and not np.any(new_lo):
            break
        fixed_hi |= new_hi
        fixed_lo |= new_lo
        wp[fixed_hi] = cap
        wp[fixed_lo] = eff_floor

    w[pos] = wp
    at_cap = pos & (w >= cap - 1e-9)
    w_sum = float(w.sum())
    frac_wt_cap = float(w[at_cap].sum() / w_sum) if w_sum > 0 else 0.0
    return w, {
        "frac_wt_at_cap": frac_wt_cap,
        "frac_names_at_zero": float((n - n_pos) / n),
        "frac_names_at_cap": float(at_cap.sum() / n),
        "hhi": float(np.sum(w * w)),
        "n_active": n_pos,
        "n_total": n,
    }


def compute_causal_stock_costs(
    close_px: np.ndarray,
    vol20: np.ndarray,
    size_proxy: np.ndarray,
    date_val: dt.date,
    *,
    slot_value: float = 10_000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return causal fractional one-way `(c_buy, c_sell)` under the user fee schedule at `date_val`."""
    n = len(close_px)
    c_buy = np.zeros(n, dtype=np.float64)
    c_sell = np.zeros(n, dtype=np.float64)
    ts = pd.Timestamp(date_val)
    for k in range(n):
        px = float(close_px[k]) if (np.isfinite(close_px[k]) and close_px[k] > 0) else 10.0
        sig = float(vol20[k]) if (np.isfinite(vol20[k]) and vol20[k] >= 0) else 0.02
        amt = float(size_proxy[k]) if (np.isfinite(size_proxy[k]) and size_proxy[k] > 0) else 1e7
        fb = sum(compute_user_fees(slot_value, sig, amt, False, ts, price=px, spread_mode="tick").values())
        fs = sum(compute_user_fees(slot_value, sig, amt, True, ts, price=px, spread_mode="tick").values())
        c_buy[k] = fb / slot_value
        c_sell[k] = fs / slot_value
    return c_buy, c_sell


def _build_score_and_vol_tercile_arrays(
    pred_path: Path,
    dates: pd.DatetimeIndex,
    sid: dict[str, int],
    vol20_arr: np.ndarray,
    max_date: dt.date,
) -> tuple[np.ndarray, np.ndarray]:
    """Build dense `(T, N)` `raw_score` and causal daily cross-sectional `vol20_tercile` (`{0, 1, 2}`, `-1` missing)."""
    pred = (
        pl.scan_parquet(pred_path)
        .select(pl.col("symbol").cast(pl.Utf8), pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float64))
        .filter((pl.col("date") <= pl.lit(max_date)) & pl.col("prediction").is_finite())
        .collect(engine="streaming")
    )
    assert_max_date_le_2024(pred, f"sizing_preds:{pred_path.name}", "date", max_date=max_date)

    did = {d.date(): idx for idx, d in enumerate(dates)}
    T, N = len(dates), len(sid)
    raw_score = np.full((T, N), np.nan, dtype=np.float64)

    d_list = pred["date"].to_list()
    s_list = pred["symbol"].to_list()
    p_vals = pred["prediction"].to_numpy()
    for dv, sv, pv in zip(d_list, s_list, p_vals):
        di = did.get(dv)
        si = sid.get(sv)
        if di is not None and si is not None:
            raw_score[di, si] = pv

    # Causal daily cross-sectional vol20 tercile among scored stocks on each day t
    vol_terc = np.full((T, N), -1, dtype=np.int8)
    for ti in range(T):
        ok = np.isfinite(raw_score[ti]) & np.isfinite(vol20_arr[ti])
        if ok.sum() < 6:
            continue
        v_ok = vol20_arr[ti, ok]
        q1, q2 = np.quantile(v_ok, [1.0 / 3.0, 2.0 / 3.0])
        vt = np.where(v_ok <= q1, 0, np.where(v_ok <= q2, 1, 2)).astype(np.int8)
        vol_terc[ti, ok] = vt
    return raw_score, vol_terc


def build_v0_span_artifacts(
    span: str,
    data_root: Path | None = None,
    *,
    policy: LoserExitPolicy = DEFAULT_POLICY,
) -> dict[str, Any]:
    """Run V0 under `EXEC_V2_USER_FEE` on `span` ('discovery' or 'replication') and produce:
    - `trades_df`: exact closed V0 trade ledger with strictly causal entry-time `raw_l1_score`, `vol20`, `vol20_tercile`, `gross_ret`.
    - `daily_v0_df`: daily V0 returns & NAV (`date`, `return_`, `nav`, `n_pos`, `turnover`).
    - `daily_book_rows`: strictly causal close-of-`t` base-book composition (`date`, `sym_idx`, `symbol`, `is_held`,
      `raw_l1_score`, `vol20`, `vol20_tercile`, `c_buy`, `c_sell`, `c_applied`) for Gate 2 degeneracy & `O_t`!
    - `score_diag`: raw score distribution summary (for 2013-2021 vs 2022-2024 scale continuity audit).
    """
    hpaths = resolve_histx_paths(data_root)
    max_date = DISC_MAX_DATE if span == "discovery" else REP_MAX_DATE
    pred_path = hpaths["preds_13_21"] if span == "discovery" else hpaths["preds_22_24"]

    span_data = load_histx_span(span, hpaths, include_secondaries_aux=False)
    prepared = span_data["prepared"]
    dates, sid, arrays = prepared
    signals = span_data["signals"]
    sg_map = span_data["sg_map"]
    aux = span_data["aux"]
    symbols = np.array(list(sid.keys()))

    raw_score, vol_terc = _build_score_and_vol_tercile_arrays(pred_path, dates, sid, arrays["vol20"], max_date)

    # Read-only end-of-day observer: captures exact held positions & their `due` at close of every day i
    # without modifying V0 in any way (returns []).
    eod_held: dict[int, list[tuple[int, int]]] = {}

    def _observe_eod(i_day: int, pos_dict: dict[int, dict[str, Any]], _arrs: dict, _aux: dict) -> list[tuple[int, str]]:
        eod_held[i_day] = [(int(s_idx), int(p["due"])) for s_idx, p in pos_dict.items()]
        return []

    cfg_v0 = replace(EXEC_V2_USER_FEE, record_positions=True)
    df_v0, st_v0 = run_exec_v2_ledger(
        prepared,
        signals,
        sg_map,
        policy,
        cfg=cfg_v0,
        aux=aux,
        max_allowed_date=max_date,
        overlay_day_end_fn=_observe_eod,
    )
    assert st_v0["max_identity"] < 1e-5, f"V0 identity drift: {st_v0['max_identity']}"

    # 1. Enrich closed V0 trades with strictly causal signal-day (entry_i - 1) features
    pos_df = st_v0["positions_df"].copy()
    sig_i = np.maximum(pos_df["entry_i"].to_numpy(dtype=np.int32) - 1, 0)
    sym_i = pos_df["sym_idx"].to_numpy(dtype=np.int32)
    pos_df["signal_i"] = sig_i
    pos_df["signal_date"] = [dates[idx].date().isoformat() for idx in sig_i]
    pos_df["raw_l1_score"] = raw_score[sig_i, sym_i]
    pos_df["vol20"] = arrays["vol20"][sig_i, sym_i]
    pos_df["vol20_tercile"] = vol_terc[sig_i, sym_i].astype(np.int32)
    pos_df["gross_ret"] = pos_df["exit_value"].to_numpy(dtype=np.float64) / np.maximum(pos_df["entry_value"].to_numpy(dtype=np.float64), 1e-9) - 1.0
    pos_df["hold_days"] = pos_df["exit_i"].to_numpy(dtype=np.int32) - pos_df["entry_i"].to_numpy(dtype=np.int32)
    pos_df["span"] = span

    # 2. Build strictly causal close-of-`t` base-book decision table (ZERO t+1 data!)
    # At close of day t:
    # - Held positions that are NOT due at t+1, OR whose rank at close(t) is within exit_q=0.30, survive -> is_held=True (sunk entry -> c_sell only)
    # - Remaining slots up to m=100 (respecting tercile caps 33/33/34 from sg_map[t]) are filled by top signals[t] -> is_held=False (c_buy + c_sell)
    caps = cfg_v0.tercile_caps  # (33, 33, 34)
    m_target = int(policy.m)
    exit_q = float(policy.exit_q)
    nav_by_date = dict(zip(pd.to_datetime(df_v0["date"]).dt.date, df_v0["nav"].to_numpy(dtype=np.float64)))

    book_rows: list[dict[str, Any]] = []
    # Also compute daily cross-sectional score dispersion (for Stage 0 non-gating diagnostic table)
    diag_daily_rows: list[dict[str, Any]] = []

    for i_day, ts in enumerate(dates):
        d_val = ts.date()
        if ts not in signals:
            continue
        ranking = signals[ts]
        if not ranking:
            continue

        # Score dispersion across eligible scored names & top-100 on day t
        sc_day = raw_score[i_day, ranking]
        sc_fin = sc_day[np.isfinite(sc_day)]
        if len(sc_fin) >= 20:
            q90, q10 = np.quantile(sc_fin, [0.90, 0.10])
            top100_sc = sc_fin[: min(100, len(sc_fin))]
            diag_daily_rows.append(
                {
                    "date": d_val,
                    "l1_cs_std": float(np.std(sc_fin)),
                    "l1_d10_minus_d1": float(q90 - q10),
                    "l1_top100_mean": float(np.mean(top100_sc)),
                    "l1_top100_median": float(np.median(top100_sc)),
                    "n_scored": int(len(sc_fin)),
                }
            )

        rank_pos = {s: r + 1 for r, s in enumerate(ranking)}
        rank_cut = (1.0 - exit_q) * len(ranking)
        sg_today = sg_map.get(ts.normalize(), {})

        # Identify survivors among positions held at close of i_day
        kept: list[int] = []
        held_counts = [0, 0, 0]
        for s_idx, due_i in eod_held.get(i_day, []):
            # Due for review tomorrow (i_day + 1 >= due_i)?
            if (i_day + 1) >= due_i:
                rp = rank_pos.get(s_idx, None)
                if rp is None or rp > rank_cut:
                    continue  # scheduled to exit tomorrow -> NOT in next-day base book
            kept.append(s_idx)
            g = sg_today.get(s_idx, -1)
            if g in (0, 1, 2):
                held_counts[int(g)] += 1

        kept_set = set(kept)
        entries: list[int] = []
        for s_idx in ranking:
            if len(kept) + len(entries) >= m_target:
                break
            if s_idx in kept_set:
                continue
            g = sg_today.get(s_idx, None)
            if caps is not None:
                if g not in (0, 1, 2):
                    continue
                if held_counts[int(g)] >= caps[int(g)]:
                    continue
                held_counts[int(g)] += 1
            entries.append(s_idx)

        book_syms = kept + entries
        is_held_flags = [True] * len(kept) + [False] * len(entries)
        if not book_syms:
            continue

        b_idx = np.array(book_syms, dtype=np.int32)
        nav_t = float(nav_by_date.get(d_val, policy.capital))
        slot_val = max(nav_t / max(len(book_syms), 1), 1000.0)
        c_buy, c_sell = compute_causal_stock_costs(
            arrays["close"][i_day, b_idx],
            arrays["vol20"][i_day, b_idx],
            arrays["size_proxy"][i_day, b_idx],
            d_val,
            slot_value=slot_val,
        )
        sc_b = raw_score[i_day, b_idx]
        v20_b = arrays["vol20"][i_day, b_idx]
        vt_b = vol_terc[i_day, b_idx]

        for k in range(len(book_syms)):
            ih = is_held_flags[k]
            book_rows.append(
                {
                    "date": d_val,
                    "sym_idx": int(b_idx[k]),
                    "symbol": str(symbols[b_idx[k]]),
                    "is_held": ih,
                    "raw_l1_score": float(sc_b[k]),
                    "vol20": float(v20_b[k]),
                    "vol20_tercile": int(vt_b[k]),
                    "c_buy": float(c_buy[k]),
                    "c_sell": float(c_sell[k]),
                    "c_applied": float(c_sell[k] if ih else (c_buy[k] + c_sell[k])),
                }
            )

    daily_book_df = pd.DataFrame(book_rows)
    diag_daily_df = pd.DataFrame(diag_daily_rows)

    # Raw score distribution summary across V0 trades (for cross-span scale continuity audit)
    sc_tr = pos_df["raw_l1_score"].to_numpy(dtype=np.float64)
    sc_tr = sc_tr[np.isfinite(sc_tr)]
    score_diag = {
        "span": span,
        "n_closed_trades": int(len(pos_df)),
        "mean_hold_days": round(float(pos_df["hold_days"].mean()), 2),
        "median_hold_days": round(float(pos_df["hold_days"].median()), 2),
        "gross_win_rate": round(float((pos_df["gross_ret"] > 0).mean()), 4),
        "raw_score_mean": round(float(np.mean(sc_tr)), 5),
        "raw_score_std": round(float(np.std(sc_tr)), 5),
        "raw_score_q10_q50_q90": [round(float(x), 5) for x in np.quantile(sc_tr, [0.10, 0.50, 0.90])],
        "v0_annual_turnover": round(float(st_v0["annual_turnover"]), 3),
        "v0_total_fee_user": round(float(st_v0["total_fee"]), 2),
        "v0_max_identity": float(st_v0["max_identity"]),
    }

    return {
        "trades_df": pos_df,
        "daily_v0_df": df_v0,
        "daily_book_df": daily_book_df,
        "diag_daily_df": diag_daily_df,
        "score_diag": score_diag,
    }


def build_quarterly_refit_dates(dates_seq: list[dt.date], start_date: dt.date, end_date: dt.date) -> list[dt.date]:
    """First trading day in `dates_seq` of each calendar quarter in `[start_date, end_date]`."""
    dts = sorted(d for d in set(dates_seq) if start_date <= d <= end_date)
    refits: list[dt.date] = []
    seen_q: set[tuple[int, int]] = set()
    for d in dts:
        q = (d.year, (d.month - 1) // 3 + 1)
        if q not in seen_q:
            seen_q.add(q)
            refits.append(d)
    return refits


def apply_walkforward_pb_to_daily_book(
    trades_all: pd.DataFrame,
    daily_book: pd.DataFrame,
    refit_dates: list[dt.date],
    *,
    k_shrink: float = 50.0,
    cap: float = 0.03,
    floor: float = 0.0025,
    cost_mode: str = "exact_net_payoff",
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate quarterly walk-forward `p/b` models on `daily_book` (strictly causal, ZERO evaluation portfolio returns!).

    Returns
    -------
    daily_ot_df : DataFrame per trading day `t` with:
      `date`, `refit_date`, `O_t`, `O_t_ew`, `mean_f_star`, `mean_c_applied`, `n_total`, `n_active`,
      `frac_wt_at_cap`, `frac_names_at_zero`, `frac_names_at_cap`, `hhi`, `e_t`, `O_ref`.
    refit_summaries : list of per-quarter calibration metadata dicts.
    """
    if len(refit_dates) == 0:
        raise ValueError("Empty refit_dates")

    refit_sorted = sorted(refit_dates)
    models: list[PBCellModel] = []
    refit_summaries: list[dict[str, Any]] = []
    for rd in refit_sorted:
        mod = fit_pb_cells(trades_all, rd, k_shrink=k_shrink)
        models.append(mod)
        refit_summaries.append(
            {
                "refit_date": rd.isoformat(),
                "n_trades_purged": mod.n_trades,
                "max_train_exit_date": mod.max_train_exit_date.isoformat(),
                "p_pool": round(mod.p_pool, 5),
                "w_pool": round(mod.w_pool, 5),
                "l_pool": round(mod.l_pool, 5),
                "b_pool": round(mod.b_pool, 4),
                "f_star_pool": round(mod.f_star_pool, 5),
                "min_cell_n": int(mod.n_cell.min()),
                "median_cell_n": float(np.median(mod.n_cell)),
                "n_neg_fstar_cells": int((mod.f_star_cell <= 0.0).sum()),
            }
        )

    # Assign each trading day in daily_book to its active quarterly refit model
    book_dates = daily_book["date"].to_numpy()
    rd_arr = np.array(refit_sorted, dtype=object)

    daily_rows: list[dict[str, Any]] = []
    for d_val, grp in daily_book.groupby("date", sort=True):
        if d_val < refit_sorted[0]:
            continue
        q_idx = int(np.searchsorted(rd_arr, d_val, side="right")) - 1
        mod = models[q_idx]

        lu = mod.lookup(grp["raw_l1_score"].to_numpy(), grp["vol20_tercile"].to_numpy())
        c_app = grp["c_applied"].to_numpy(dtype=np.float64)
        f_net = compute_cost_adjusted_fstar(
            lu["p"], lu["w_win"], lu["l_loss"], lu["b"], c_app, mode=cost_mode
        )
        w_kelly, w_diag = project_kelly_weights(f_net, cap=cap, floor=floor)

        # O_t (§3): weighted mean of (f*_cell - c) across the base book's names on day t
        # Note: if all f_net <= 0 (sum(w_kelly)==0), fall back to equal-weighted mean (which is <= 0).
        w_sum = float(w_kelly.sum())
        o_t_wt = float(np.dot(w_kelly, f_net) / w_sum) if w_sum > 1e-12 else float(np.mean(f_net))
        o_t_ew = float(np.mean(f_net))
        o_t_pos_ew = float(np.mean(np.maximum(0.0, f_net)))

        daily_rows.append(
            {
                "date": d_val,
                "refit_date": mod.refit_date,
                "O_t": o_t_wt,
                "O_t_ew": o_t_ew,
                "O_t_pos_ew": o_t_pos_ew,
                "mean_f_star_gross": float(np.mean(lu["f_star"])),
                "mean_c_applied": float(np.mean(c_app)),
                "frac_held": float(grp["is_held"].mean()),
                **w_diag,
            }
        )

    out_df = pd.DataFrame(daily_rows).sort_values("date").reset_index(drop=True)
    # Causal trailing 250-day 80th percentile O_ref and exposure e_t = clip(O_t / O_ref, 0.3, 1.0)
    ot = out_df["O_t"].to_numpy(dtype=np.float64)
    o_ref = np.full(len(ot), np.nan, dtype=np.float64)
    e_t = np.full(len(ot), np.nan, dtype=np.float64)
    for k in range(len(ot)):
        lo_k = max(0, k - 249)
        hist = ot[lo_k : k + 1]
        hist = hist[np.isfinite(hist)]
        if len(hist) >= 20:
            q80 = float(np.quantile(hist, 0.80))
            o_ref[k] = q80
            if q80 > 1e-9:
                e_t[k] = float(np.clip(ot[k] / q80, 0.30, 1.00))
            else:
                e_t[k] = 0.30 if ot[k] <= 0.0 else 1.00
    out_df["O_ref"] = o_ref
    out_df["e_t"] = e_t
    return out_df, refit_summaries

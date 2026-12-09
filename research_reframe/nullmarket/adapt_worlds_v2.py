"""Synthetic benchmark generator v2 (Worlds W0–W11) for L7 ADAPT (I042 + I073 + I076 / E062).

v2 (2026-12-09, Stage 0 diagnostic round): ONLY W7 changes. v1 W7 censored the bottom 25% of 5-day returns on a
heteroskedastic panel (GARCH vol, beta in [0.7, 1.3], mixed 10%/20% limits), so any volatility proxy predicted the
surviving labels (vol20 IC +0.104) and every honest model failed the canary. v2 W7 is homoskedastic: constant
sigma (no GARCH update), beta = 1 and a uniform 10% limit for every name, so nothing t-known can predict the
censoring except through a leak. RNG draws are kept in the same order, so W0-W6 and W8-W11 panels are
byte-identical to v1 for the same seed (unit-tested).

Extends `research_reframe.nullmarket` with:
- A-share ±10% / ±20% / ±30% limit clipping, fat-tailed Student-t innovations, suspensions, and board entry;
- Industry structure (12 industries) + macro/ETF-like G1 series;
- Consistent 47-bar intraday paths pre-patched to 4 session patches/day (`open`, `mid_morning`, `afternoon`, `close`);
- Exact SNR calibration so oracle daily RankIC lies in [0.08, 0.15] on every non-null world;
- 5 completely independent panels per world (distinct RNG streams & independent realizations);
- Exact analytical / Bayes-filter oracles for W0–W11.

Spec: research_reframe/l7_design/L7_ADAPT_SYNTHESIS_v0.2.md §4.
Freeze SHA-256 of this file before running any Stage 0 arm!
"""
from __future__ import annotations

import datetime as dt
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sp_stats

from research_reframe.l7.adapt.build_caches import (
    causal_rolling_rank_2d,
    causal_rolling_zscore_1d,
    causal_rolling_zscore_2d,
)

WORLD_IDS: tuple[str, ...] = tuple(f"W{i}" for i in range(12))

WORLD_SPECS: dict[str, str] = {
    "W0": "Null (zero alpha + P2 machinery null check)",
    "W1": "Momentum (20-day continuation)",
    "W2": "Reversal (5-day reversal + Nagel check)",
    "W3": "Regime switch (Markov momentum <-> reversal)",
    "W4": "Noise series (reversal + extra pure-noise G1 series)",
    "W5": "Switch-on series (extra G1 series becomes predictive mid-panel)",
    "W6": "Varying strength (sinusoidal G1 coupling)",
    "W7": "Leakage canary v2 (homoskedastic panel; future-return-correlated label censoring)",
    "W8": "Lead-lag (industry leader return predicts followers)",
    "W9": "Intraday-only (signal strictly in G3 session patches, orthogonal to daily G2)",
    "W10": "Predictable drift (periodic regime observable in lagged G1 series)",
    "W11": "Shock (40% suspension wave + ±30% new board mid-panel)",
}

# Target SNR calibration band per §4
ORACLE_IC_LO: float = 0.08
ORACLE_IC_HI: float = 0.15


@dataclass(frozen=True)
class WorldConfig:
    world_id: str = "W0"
    panel_idx: int = 0
    days: int = 620          # 250 warmup + 190 train + 180 test (or 250+185+185)
    warmup_days: int = 250
    train_days: int = 185
    stocks: int = 96
    n_industries: int = 12
    n_extra_g1: int = 4      # base macro/ETF-like G1 extra series (W4/W5/W6/W10 inject into slot 0)
    suspension_rate: float = 0.015
    base_seed: int = 20261208


def generator_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _world_seed(world_id: str, panel_idx: int, base_seed: int) -> int:
    h = hashlib.sha256(f"{base_seed}:{world_id}:panel={panel_idx}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & 0x7FFFFFFF


def _cs_zscore(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    if mask.sum() < 3:
        return out
    v = x[mask]
    mu = float(np.mean(v))
    sd = float(np.std(v))
    if sd > 1e-12:
        out[mask] = np.clip((v - mu) / sd, -4.0, 4.0)
    return out


def compute_daily_rank_ic_matrix(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return per-day Spearman RankIC array (NaN where < 10 valid)."""
    T = pred.shape[0]
    ics = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        m = mask[t] & np.isfinite(pred[t]) & np.isfinite(target[t])
        if m.sum() < 10:
            continue
        rp = sp_stats.rankdata(pred[t, m])
        ry = sp_stats.rankdata(target[t, m])
        rp -= rp.mean()
        ry -= ry.mean()
        den = math.sqrt(float(np.dot(rp, rp) * np.dot(ry, ry)))
        if den > 1e-12:
            ics[t] = float(np.dot(rp, ry) / den)
    return ics


def generate_world_panel(cfg: WorldConfig) -> dict[str, Any]:
    """Generate one completely independent synthetic panel for world `cfg.world_id`.

    Returns a dict containing strictly causal inputs matching the real ADAPT memmap contract:
    - `g2_daily` (T, N_tot, 8) float32
    - `g2_context_mask` (T, N_tot) bool  — strictly t-known tradability (NEVER label-filtered!)
    - `g2_sw_id` (T, N_tot) int16
    - `g2_is_bse` (N_tot,) bool
    - `g3_session` (T, N_tot, 4, 6) float32 — consistent 4 session patches/day from 47-bar intraday path
    - `g3_valid` (T, N_tot) bool
    - `g1_macro` (T, 12) float32
    - `g1_ind` (T, V_sw, 2) float32 & `g1_ind_mask` (T, V_sw) bool
    - `g1_etf` (T, E, 3) float32 & `g1_etf_mask` (T, E) bool  (extra G1 series live here!)
    - `y_hold_resid5` (T, N_tot) float32 & `loss_mask` (T, N_tot) bool (strictly separated from context_t!)
    - `label_end_idx` (T,) int32 (= t + 6)
    - `oracle_score` (T, N_tot) float32 & `audit` dict (oracle IC, Bayes filter oracle, regime path, etc.)
    """
    wid = cfg.world_id
    assert wid in WORLD_IDS, f"Unknown world_id: {wid}"
    rng = np.random.default_rng(_world_seed(wid, cfg.panel_idx, cfg.base_seed))

    T = cfg.days
    N_base = cfg.stocks
    n_new_board = 24 if wid == "W11" else 0
    N = N_base + n_new_board
    V_sw = cfg.n_industries
    E = cfg.n_extra_g1
    t_split = cfg.warmup_days + cfg.train_days  # test starts here

    # Dates (business days starting 2018-01-02)
    dates = np.busday_offset(np.datetime64("2018-01-02"), np.arange(T), roll="forward")

    # Board & limit rates: Main (±10%), ChiNext/STAR (±20%), BSE (±30% entering mid-panel in W11)
    is_bse = np.zeros(N, dtype=bool)
    if n_new_board > 0:
        is_bse[N_base:] = True
    limit_rate = np.where(is_bse, 0.30, np.where((np.arange(N) % 4) == 1, 0.20, 0.10))
    if wid == "W7":  # v2: uniform limit so truncation risk is identical across names
        limit_rate = np.full(N, 0.10)

    # Industry assignment (12 industries; stock 0 of each industry is the "leader" in W8)
    sw_id = (np.arange(N) % V_sw).astype(np.int16)
    is_leader = np.zeros(N, dtype=bool)
    for k in range(V_sw):
        is_leader[k] = True  # indices 0..V_sw-1 are industry leaders

    # Static size/liquidity exposure & initial prices
    size_exp = np.linspace(-1.0, 1.0, N)
    rng.shuffle(size_exp)
    if wid == "W8":
        size_exp[is_leader] = np.abs(size_exp[is_leader]) + 0.5  # leaders are larger/more liquid
    base_liq = np.exp(17.5 + 0.9 * size_exp + rng.normal(0.0, 0.25, N))

    # Board entry date in W11: mid-test
    t_board_enter = t_split + (T - t_split) // 2 if wid == "W11" else T + 10
    # Suspension wave in W11: 40% suspended for 15 days in first half of test
    t_shock_start = t_split + 30 if wid == "W11" else T + 10
    t_shock_end = t_shock_start + 15 if wid == "W11" else T + 10

    # Regime / macro latent paths (strictly causal!)
    regime = np.ones(T, dtype=np.float64)  # +1 or -1
    switch_days: list[int] = []
    if wid == "W3":
        # Markov momentum (+1) <-> reversal (-1), ~45-day mean dwell time, ensuring >= 2 switches in train and >= 2 in test
        cur = float(rng.choice([-1.0, 1.0]))
        dwell = 0
        for t in range(T):
            regime[t] = cur
            dwell += 1
            # Force balanced switches with stochastic dwell ~[35, 65]
            if dwell >= 35 and (rng.random() < 0.04 or dwell >= 65):
                cur = -cur
                dwell = 0
                if t >= t_split + 10 and t <= T - 25:
                    switch_days.append(t)
        # Ensure at least 2 test switches cleanly spaced
        if len(switch_days) < 2:
            for sw_t in (t_split + 45, t_split + 115):
                if sw_t < T - 20:
                    regime[sw_t:] *= -1.0
                    switch_days.append(sw_t)
            switch_days = sorted(set(switch_days))
    elif wid == "W10":
        # Periodic/seasonal predictable regime, period = 80 days
        phase = 2.0 * math.pi * np.arange(T) / 80.0
        regime = np.where(np.sin(phase) >= 0.0, 1.0, -1.0)
        for t in range(t_split + 1, T - 20):
            if regime[t] != regime[t - 1]:
                switch_days.append(t)

    # Extra G1 series (E = 4 channels: [val, z_amt, lagged_flow])
    # Slot 0 carries the special planted G1 series in W4/W5/W6/W10
    g1_extra_raw = rng.normal(0.0, 1.0, size=(T, E))
    g1_sin_weight = np.zeros(T, dtype=np.float64)
    t_switch_on = t_split + 30  # W5 switch-on inside test window (allows online/monthly detection!)
    if wid == "W6":
        # Smooth sinusoidal coupling strength w(t) in [0, 1], period 120d; observable macro driver tracks phase
        g1_sin_weight = 0.5 * (1.0 + np.sin(2.0 * math.pi * np.arange(T) / 120.0))
        # Persistent AR(1) macro driver (phi=0.85) so 5-day holding returns don't cancel across adjacent days
        ar = np.zeros(T, dtype=np.float64)
        for t in range(1, T):
            ar[t] = 0.85 * ar[t - 1] + math.sqrt(1.0 - 0.85**2) * rng.normal()
        g1_extra_raw[:, 0] = np.clip(ar, -2.5, 2.5)
        # Observable slow macro state correlated with w(t) (so in-context c_t can infer coupling strength!)
        g1_extra_raw[:, 1] = (g1_sin_weight - 0.5) * 2.0 + rng.normal(0.0, 0.20, size=T)
    elif wid == "W5":
        ar = np.zeros(T, dtype=np.float64)
        for t in range(1, T):
            ar[t] = 0.85 * ar[t - 1] + math.sqrt(1.0 - 0.85**2) * rng.normal()
        g1_extra_raw[:, 0] = np.clip(ar, -2.5, 2.5)
    elif wid == "W10":
        # Observable lagged periodic driver (leads regime cleanly)
        g1_extra_raw[:, 0] = np.sin(2.0 * math.pi * np.arange(T) / 80.0) + rng.normal(0.0, 0.15, size=T)
        g1_extra_raw[:, 1] = np.cos(2.0 * math.pi * np.arange(T) / 80.0) + rng.normal(0.0, 0.15, size=T)
    elif wid == "W3":
        # Noisy observable macro state correlated with current Markov regime (realistic market-breadth/style clue)
        g1_extra_raw[:, 0] = 0.55 * regime + rng.normal(0.0, 0.85, size=T)

    # ---- Step 1: Generate daily prices, consistent 4 session patches, and planted 5-day alpha ----
    # Calibrated per world so median & per-panel oracle daily RankIC lies strictly inside [0.08, 0.15] (§4)!
    ALPHA_SCALE: dict[str, float] = {
        "W0": 0.0,
        "W1": 0.00031,   # calibrated -> oracle IC ~ 0.115
        "W2": 0.00043,   # calibrated -> oracle IC ~ 0.115
        "W3": 0.00039,   # calibrated -> oracle IC ~ 0.115
        "W4": 0.00043,   # calibrated -> oracle IC ~ 0.115
        "W5": 0.00050,   # calibrated -> oracle IC ~ 0.115
        "W6": 0.00080,   # calibrated -> oracle IC ~ 0.115
        "W7": 0.0,
        "W8": 0.00145,   # calibrated -> oracle IC ~ 0.114
        "W9": 0.00135,   # calibrated -> oracle IC ~ 0.117
        "W10": 0.00045,  # calibrated -> oracle IC ~ 0.115
        "W11": 0.00046,  # calibrated -> oracle IC ~ 0.115
    }
    a_scale = ALPHA_SCALE[wid]

    adj_open = np.full((T, N), np.nan, dtype=np.float64)
    adj_high = np.full((T, N), np.nan, dtype=np.float64)
    adj_low = np.full((T, N), np.nan, dtype=np.float64)
    adj_close = np.full((T, N), np.nan, dtype=np.float64)
    amount = np.full((T, N), np.nan, dtype=np.float64)
    ctx_mask = np.zeros((T, N), dtype=bool)
    g3_session = np.zeros((T, N, 4, 6), dtype=np.float32)
    g3_valid = np.zeros((T, N), dtype=bool)

    prev_close = rng.uniform(10.0, 50.0, size=N)
    sigma_i = np.full(N, 0.019, dtype=np.float64)
    beta_m = rng.uniform(0.7, 1.3, size=N)
    if wid == "W7":  # v2: draw kept for RNG-stream parity, exposure forced to 1
        beta_m = np.ones(N, dtype=np.float64)

    # Queued future daily alpha contributions from past signals (spread evenly over next 5 days)
    pending_drift = np.zeros((T + 10, N), dtype=np.float64)
    planted_mu_5d = np.zeros((T, N), dtype=np.float64)
    w9_intra_signal = np.zeros((T, N), dtype=np.float64)
    r_cc_hist = np.zeros((T, N), dtype=np.float64)

    for t in range(T):
        # Determine t-known listed & non-suspended context mask
        listed = np.ones(N, dtype=bool)
        if n_new_board > 0 and t < t_board_enter:
            listed[N_base:] = False

        susp_p = cfg.suspension_rate
        if wid == "W11" and t_shock_start <= t < t_shock_end:
            susp_p = 0.40
        active = listed & (rng.random(N) >= susp_p)
        ctx_mask[t] = active

        # Market & industry common innovations (fat-tailed Student-t df=5 scaled to unit variance)
        t_scale = math.sqrt(3.0 / 5.0)
        mkt_eps = float(rng.standard_t(df=5) * t_scale * 0.011)
        ind_eps = rng.standard_t(df=5, size=V_sw) * t_scale * 0.008
        idio_eps = rng.standard_t(df=5, size=N) * t_scale * sigma_i

        # Total daily log return = common + idio + queued causal alpha drift
        raw_r = beta_m * mkt_eps + ind_eps[sw_id] + idio_eps + pending_drift[t]

        # Split into overnight (20% var) + 4 session patches (80% var) whose log returns sum EXACTLY to open->close!
        ov_r = 0.25 * raw_r + rng.normal(0.0, 0.0035, size=N)
        oc_target = raw_r - ov_r

        # Generate 4 session patch returns (open, mid_morning, afternoon, close) summing to oc_target
        patch_raw = rng.normal(0.0, 1.0, size=(N, 4)) * (sigma_i[:, None] * 0.45)
        # In W9, plant an intraday late-vs-early VWAP/return skew strictly orthogonal to daily close-to-close!
        if wid == "W9":
            w9_sig = rng.normal(0.0, 1.0, size=N)
            # Zero-sum intraday pattern across the 4 patches (+sig on patch 3, -sig on patch 0 -> sums to 0!)
            # So daily open->close and close->close carry ZERO trace of w9_sig!
            patch_raw[:, 3] += 0.014 * w9_sig
            patch_raw[:, 0] -= 0.014 * w9_sig
            w9_intra_signal[t] = w9_sig

        # Shift patches uniformly so sum_p patch_r[i, p] == oc_target[i]
        patch_r = patch_raw + ((oc_target - patch_raw.sum(axis=1)) / 4.0)[:, None]

        # Apply A-share ±10% / ±20% / ±30% price limit clipping!
        lim = limit_rate
        ov_clipped = np.clip(ov_r, -lim * 0.98, lim * 0.98)
        op_p = prev_close * np.exp(ov_clipped)
        # Cumulative path through the 4 session patches clipped to [prev_close*(1-lim), prev_close*(1+lim)]
        lo_bound = prev_close * (1.0 - lim)
        hi_bound = prev_close * (1.0 + lim)
        p_cur = op_p.copy()
        p_path = np.zeros((N, 5), dtype=np.float64)
        p_path[:, 0] = p_cur
        for p_idx in range(4):
            p_cur = np.clip(p_cur * np.exp(patch_r[:, p_idx]), lo_bound, hi_bound)
            p_path[:, p_idx + 1] = p_cur
        cl_p = p_path[:, 4]
        hi_p = np.minimum(hi_bound, np.max(p_path, axis=1) * np.exp(np.abs(rng.normal(0.0, 0.003, size=N))))
        lo_p = np.maximum(lo_bound, np.min(p_path, axis=1) * np.exp(-np.abs(rng.normal(0.0, 0.003, size=N))))

        # Store daily OHLCV for active stocks
        adj_open[t, active] = op_p[active]
        adj_high[t, active] = hi_p[active]
        adj_low[t, active] = lo_p[active]
        adj_close[t, active] = cl_p[active]
        realized_r = np.log(cl_p / prev_close)
        r_cc_hist[t] = np.where(active, realized_r, 0.0)
        amt_t = base_liq * (0.55 + np.abs(realized_r) / 0.02) * np.exp(rng.normal(0.0, 0.22, size=N))
        amount[t, active] = amt_t[active]

        # Build consistent 4 session patches (G3) for active stocks (denominators strictly over the 4 patches!)
        # U-shaped session volume shares: open ~0.28, mid_morning ~0.22, afternoon ~0.24, close ~0.26
        base_v = np.array([0.28, 0.22, 0.24, 0.26], dtype=np.float64)[None, :]
        v_raw = np.maximum(0.02, base_v * np.exp(rng.normal(0.0, 0.20, size=(N, 4))))
        if wid == "W9":
            # Also imprint W9 signal cleanly in close-vs-open VWAP deviation & volume share
            v_raw[:, 3] *= np.exp(0.25 * w9_intra_signal[t])
            v_raw[:, 0] *= np.exp(-0.25 * w9_intra_signal[t])
        v_sh = v_raw / v_raw.sum(axis=1, keepdims=True)
        patch_mid = 0.5 * (p_path[:, :-1] + p_path[:, 1:])
        day_vwap = np.sum(patch_mid * v_sh, axis=1, keepdims=True)

        p_ret = np.clip(np.log(p_path[:, 1:] / np.maximum(p_path[:, :-1], 1e-12)), -0.35, 0.35)
        p_hl = np.clip(np.abs(p_ret) + np.abs(rng.normal(0.0, 0.004, size=(N, 4))), 0.0, 0.45)
        p_vwap_dev = np.clip(np.log(patch_mid / np.maximum(day_vwap, 1e-12)), -0.15, 0.15)
        p_rv = np.clip(np.abs(p_ret) * 1.15 + np.abs(rng.normal(0.0, 0.003, size=(N, 4))), 0.0, 0.30)
        p_act = np.clip(1.0 - np.abs(rng.normal(0.0, 0.02, size=(N, 4))), 0.5, 1.0)

        g3_day = np.stack([p_ret, p_hl, p_vwap_dev, v_sh, p_rv, p_act], axis=-1).astype(np.float32)
        g3_session[t, active] = g3_day[active]
        g3_valid[t, active] = True

        # Update GARCH-like vol & prev_close
        if wid != "W7":  # v2: W7 keeps constant sigma (homoskedastic)
            sigma_i = np.clip(np.sqrt(0.000015 + 0.86 * sigma_i**2 + 0.09 * realized_r**2), 0.010, 0.055)
        prev_close = np.where(active, cl_p, prev_close)

        # ---- Plant causal signal observable at day t close -> affects returns on days t+2..t+6 (exact hold_resid5!) ----
        # Remember hold_resid5 at day t enters at t+1 open and exits at t+6 open, spanning close(t+1)..open(t+6) ~ days t+1..t+5!
        if t >= 25 and a_scale > 0.0:
            ret5_t = r_cc_hist[t - 4 : t + 1].sum(axis=0)
            ret20_t = r_cc_hist[t - 19 : t + 1].sum(axis=0)
            z_r5 = _cs_zscore(ret5_t, active)
            z_r20 = _cs_zscore(ret20_t, active)
            z_sz = _cs_zscore(size_exp, active)

            sig_t = np.zeros(N, dtype=np.float64)
            if wid == "W1":
                sig_t = +z_r20
            elif wid in ("W2", "W4", "W11"):
                sig_t = -z_r5
            elif wid == "W3":
                sig_t = z_r20 if regime[t] > 0 else -z_r5
            elif wid == "W5":
                # Uninformative before t_switch_on; predictive via G1_0 * size_exp after t_switch_on
                sig_t = -0.35 * z_r5
                if t >= t_switch_on:
                    sig_t = sig_t + 1.10 * float(np.clip(g1_extra_raw[t, 0], -2.5, 2.5)) * z_sz
            elif wid == "W6":
                # Sinusoidal coupling strength w(t) on G1_0 * size_exp
                sig_t = float(g1_sin_weight[t]) * float(np.clip(g1_extra_raw[t, 0], -2.5, 2.5)) * z_sz
            elif wid == "W8":
                # Industry leader's day-t return predicts followers' t+1..t+5 returns (leaders themselves get 0)
                lead_r = r_cc_hist[t, :V_sw]
                sig_raw = lead_r[sw_id]
                sig_raw[is_leader] = 0.0
                sig_t = _cs_zscore(sig_raw, active)
            elif wid == "W9":
                sig_t = _cs_zscore(w9_intra_signal[t], active)
            elif wid == "W10":
                sig_t = float(regime[t]) * (-z_r5)

            sig_t = np.where(active, sig_t, 0.0)
            # Queue daily drift over t+1..t+5 (so 5-day hold return t+1 open -> t+6 open captures 5 * a_scale * sig_t!)
            # Note: hold_resid5 at day t = log(open_{t+6} / open_{t+1}), which sums intraday(t+1) + cc(t+2..t+5) + overnight(t+6)
            daily_push = a_scale * sig_t
            planted_mu_5d[t] = 5.0 * daily_push
            for h in range(1, 6):
                if t + h < T:
                    pending_drift[t + h] += daily_push

    # ---- Step 2: Build strictly causal G2 (T, N, 8) and G1 arrays using exact real-cache formulas ----
    prev_c_arr = np.full((T, N), np.nan, dtype=np.float64)
    last_c = np.full(N, np.nan, dtype=np.float64)
    for t in range(T):
        prev_c_arr[t] = last_c
        m = ctx_mask[t]
        last_c[m] = adj_close[t, m]

    has_prev = ctx_mask & np.isfinite(prev_c_arr) & (prev_c_arr > 0)
    log_ret_cc = np.zeros((T, N), dtype=np.float32)
    log_ret_co = np.zeros((T, N), dtype=np.float32)
    log_ret_oc = np.zeros((T, N), dtype=np.float32)
    log_hl = np.zeros((T, N), dtype=np.float32)
    close_loc = np.zeros((T, N), dtype=np.float32)

    log_ret_cc[has_prev] = np.clip(np.log(adj_close[has_prev] / prev_c_arr[has_prev]), -0.35, 0.35).astype(np.float32)
    log_ret_co[has_prev] = np.clip(np.log(adj_open[has_prev] / prev_c_arr[has_prev]), -0.35, 0.35).astype(np.float32)
    log_ret_oc[ctx_mask] = np.clip(np.log(adj_close[ctx_mask] / adj_open[ctx_mask]), -0.35, 0.35).astype(np.float32)
    log_hl[ctx_mask] = np.clip(np.log(np.maximum(adj_high[ctx_mask] / np.maximum(adj_low[ctx_mask], 1e-12), 1.0)), 0.0, 0.45).astype(np.float32)
    rng_hl = adj_high[ctx_mask] - adj_low[ctx_mask]
    close_loc[ctx_mask] = np.where(rng_hl > 1e-12, np.clip((adj_close[ctx_mask] - adj_low[ctx_mask]) / np.maximum(rng_hl, 1e-12), 0.0, 1.0), 0.5).astype(np.float32)

    range_rank_250 = causal_rolling_rank_2d(adj_close, ctx_mask, window=250)
    log_amt = np.where(ctx_mask, np.log1p(np.maximum(amount, 0.0)), np.nan)
    log_amt_z20 = causal_rolling_zscore_2d(log_amt, ctx_mask, window=20, min_obs=5, clip=5.0)

    cs_size_rank = np.zeros((T, N), dtype=np.float32)
    a0 = np.where(ctx_mask, amount, 0.0)
    v0 = ctx_mask.astype(np.int32)
    cs_a = np.vstack([np.zeros((1, N), dtype=np.float64), np.cumsum(a0, axis=0)])
    cs_v = np.vstack([np.zeros((1, N), dtype=np.int32), np.cumsum(v0, axis=0)])
    for t in range(T):
        m = ctx_mask[t]
        if not m.any():
            continue
        lo = max(0, t - 19)
        cnt = cs_v[t + 1, m] - cs_v[lo, m]
        amt20 = (cs_a[t + 1, m] - cs_a[lo, m]) / np.maximum(cnt, 1)
        order = np.argsort(amt20, kind="mergesort")
        ranks = np.empty(len(amt20), dtype=np.float32)
        ranks[order] = np.linspace(0.0, 1.0, len(amt20), dtype=np.float32)
        cs_size_rank[t, m] = ranks

    g2_daily = np.stack([log_ret_cc, log_ret_co, log_ret_oc, log_hl, close_loc, range_rank_250, log_amt_z20, cs_size_rank], axis=-1).astype(np.float32)

    # G1 macro (12), G1 industry (V_sw, 2), G1 extra/ETF (E, 3)
    raw_macro = np.zeros((T, 12), dtype=np.float64)
    g1_ind = np.zeros((T, V_sw, 2), dtype=np.float32)
    g1_ind_mask = np.zeros((T, V_sw), dtype=bool)
    sw_id_grid = np.broadcast_to(sw_id[None, :], (T, N)).copy()
    for t in range(T):
        m = ctx_mask[t]
        n_tr = int(m.sum())
        if n_tr == 0:
            continue
        r_t = log_ret_cc[t, m].astype(np.float64)
        amt_t = amount[t, m]
        ew_r = float(np.mean(r_t))
        tot_a = float(np.sum(amt_t))
        aw_r = float(np.sum(r_t * amt_t) / max(tot_a, 1e-12))
        lo60 = max(0, t - 59)
        seen60 = ctx_mask[lo60 : t + 1].any(axis=0).sum()
        susp_sh = float(max(0, seen60 - n_tr) / max(seen60, 1))
        raw_macro[t] = [
            ew_r, aw_r, susp_sh, float(np.mean(r_t > 0)),
            float(np.mean(r_t >= 0.092)), float(np.mean(r_t <= -0.092)),
            float(np.std(r_t)), float(np.percentile(r_t, 75) - np.percentile(r_t, 25)),
            float(np.mean(range_rank_250[t, m] >= 0.95)), float(np.mean(range_rank_250[t, m] <= 0.05)),
            np.log1p(tot_a), np.log1p(n_tr),
        ]
        for cid in range(V_sw):
            cm = m & (sw_id == cid)
            if cm.sum() >= 1:
                ir = float(np.mean(log_ret_cc[t, cm]))
                g1_ind[t, cid, 0] = ir
                g1_ind[t, cid, 1] = ir - ew_r
                g1_ind_mask[t, cid] = True

    g1_macro = raw_macro.astype(np.float32)
    g1_macro[:, 10] = causal_rolling_zscore_1d(raw_macro[:, 10], window=20, min_obs=5)
    g1_macro[:, 11] = causal_rolling_zscore_1d(raw_macro[:, 11], window=60, min_obs=10)

    # Extra G1 series formatted in the exact ETF token slot shape (T, E, 3)
    g1_etf = np.zeros((T, E, 3), dtype=np.float32)
    for e_i in range(E):
        g1_etf[:, e_i, 0] = np.clip(g1_extra_raw[:, e_i], -4.0, 4.0).astype(np.float32)
        g1_etf[:, e_i, 1] = causal_rolling_zscore_1d(g1_extra_raw[:, e_i], window=20, min_obs=5)
        # Strictly T+1 lagged flow channel
        g1_etf[1:, e_i, 2] = np.clip(g1_extra_raw[:-1, e_i] * 0.5, -4.0, 4.0).astype(np.float32)
    g1_etf_mask = np.ones((T, E), dtype=bool)

    # ---- Step 3: Build 5-day executable label `y_hold_resid5` & `loss_mask` (strictly separate from context_t!) ----
    y_raw = np.full((T, N), np.nan, dtype=np.float64)
    loss_mask = np.zeros((T, N), dtype=bool)
    label_end_idx = np.arange(T, dtype=np.int32) + 6

    for t in range(T - 6):
        # Executable entry at t+1 open, exit at t+6 open
        ok_y = ctx_mask[t] & ctx_mask[t + 1] & ctx_mask[t + 6] & np.isfinite(adj_open[t + 1]) & np.isfinite(adj_open[t + 6])
        if ok_y.sum() >= 10:
            r5 = np.log(adj_open[t + 6, ok_y] / adj_open[t + 1, ok_y])
            # W7 leakage canary: future censoring correlates strongly with future return!
            if wid == "W7":
                # Drop bottom 25% future returns via future suspension/limit flag (ONLY in loss_mask, NEVER in ctx_mask!)
                # AND record a canary flag encoding future censoring
                q25 = float(np.percentile(r5, 25))
                keep_local = r5 > q25
                idx_ok = np.flatnonzero(ok_y)
                ok_y = np.zeros(N, dtype=bool)
                ok_y[idx_ok[keep_local]] = True
                r5 = np.log(adj_open[t + 6, ok_y] / adj_open[t + 1, ok_y])
            y_raw[t, ok_y] = r5 - float(np.mean(r5))
            loss_mask[t, ok_y] = True

    # W7 extra canary metadata: if someone illegally filters context_t by loss_mask, the surviving mean label shifts!
    # Also construct a stock-level canary feature `w7_censor_leak` (stored in audit ONLY, used by the W7 wiring test)
    w7_censor_flag = (ctx_mask & (~loss_mask)).astype(np.float32)

    # ---- Step 4: Oracle predictions & Bayes-filter oracle for W3 & W5 ----
    oracle_score = planted_mu_5d.astype(np.float32)
    test_slice = slice(t_split, T - 6)
    test_ic_vec = compute_daily_rank_ic_matrix(oracle_score[test_slice], y_raw[test_slice], loss_mask[test_slice])
    oracle_ic_mean = float(np.nanmean(test_ic_vec)) if np.isfinite(test_ic_vec).any() else 0.0

    # Bayes-filter oracle for W3 (2-state HMM observing lagged 6-day realized mom20 vs rev5 factor IC)
    bayes_oracle_ic_vec = None
    bayes_oracle_post_switch_sum = None
    bayes_oracle_w5_latency = None
    if wid == "W3":
        # Realized daily IC of mom20 and rev5 (known ONLY with 6-day purge lag: day t sees IC up to t-6!)
        mom_score = np.zeros((T, N), dtype=np.float64)
        rev_score = np.zeros((T, N), dtype=np.float64)
        for t in range(25, T):
            mom_score[t] = _cs_zscore(r_cc_hist[t - 19 : t + 1].sum(axis=0), ctx_mask[t])
            rev_score[t] = -_cs_zscore(r_cc_hist[t - 4 : t + 1].sum(axis=0), ctx_mask[t])
        ic_mom = compute_daily_rank_ic_matrix(mom_score, y_raw, loss_mask)
        ic_rev = compute_daily_rank_ic_matrix(rev_score, y_raw, loss_mask)

        # Causal HMM forward filter: p_stay = 0.98, emission: (ic_mom[t-6] - ic_rev[t-6]) ~ N(±0.20, 0.14^2)
        # PLUS observable G1_0 ~ N(±0.55, 0.85^2)
        p_pos = 0.5
        p_path_bayes = np.full(T, 0.5, dtype=np.float64)
        bayes_pred = np.zeros((T, N), dtype=np.float64)
        for t in range(T):
            # Transition
            p_pos = 0.98 * p_pos + 0.02 * (1.0 - p_pos)
            # Observable G1_0 likelihood at day t
            g0 = float(g1_extra_raw[t, 0])
            ll_pos = -0.5 * ((g0 - 0.55) / 0.85) ** 2
            ll_neg = -0.5 * ((g0 + 0.55) / 0.85) ** 2
            # Lagged realized IC likelihood (strictly t-6!)
            if t >= 6 and np.isfinite(ic_mom[t - 6]) and np.isfinite(ic_rev[t - 6]):
                diff_ic = float(ic_mom[t - 6] - ic_rev[t - 6])
                ll_pos += -0.5 * ((diff_ic - 0.22) / 0.14) ** 2
                ll_neg += -0.5 * ((diff_ic + 0.22) / 0.14) ** 2
            m_ll = max(ll_pos, ll_neg)
            num = p_pos * math.exp(ll_pos - m_ll)
            den = num + (1.0 - p_pos) * math.exp(ll_neg - m_ll)
            p_pos = float(np.clip(num / max(den, 1e-18), 0.01, 0.99))
            p_path_bayes[t] = p_pos
            bayes_pred[t] = p_pos * mom_score[t] + (1.0 - p_pos) * rev_score[t]
        bayes_oracle_ic_vec = compute_daily_rank_ic_matrix(bayes_pred, y_raw, loss_mask)
        if switch_days:
            sums = []
            for sd in switch_days:
                seg = bayes_oracle_ic_vec[sd + 1 : min(sd + 21, T - 6)]
                if np.isfinite(seg).any():
                    sums.append(float(np.nansum(seg)))
            bayes_oracle_post_switch_sum = float(np.mean(sums)) if sums else 0.0

    if wid == "W5":
        # Bayes change-point filter detecting when G1_0 * size_exp turns on (using strictly lagged t-6 labels!)
        # Computes cumulative log-likelihood ratio over daily realized correlation corr(g1_0[s]*z_sz[s], y[s]) for s <= t-6
        inter_score = np.zeros((T, N), dtype=np.float64)
        for t in range(T):
            inter_score[t] = float(np.clip(g1_extra_raw[t, 0], -2.5, 2.5)) * _cs_zscore(size_exp, ctx_mask[t])
        ic_inter = compute_daily_rank_ic_matrix(inter_score, y_raw, loss_mask)
        # Sequential CUSUM / Bayes posterior probability that switch-on occurred by day t
        p_on = 0.01
        detected_day = T
        for t in range(t_split, T - 6):
            p_on = p_on + (1.0 - p_on) * 0.01
            if t >= 6 and np.isfinite(ic_inter[t - 6]):
                x_ic = float(ic_inter[t - 6])
                ll_on = -0.5 * ((x_ic - 0.11) / 0.10) ** 2
                ll_off = -0.5 * (x_ic / 0.10) ** 2
                m_ll = max(ll_on, ll_off)
                num = p_on * math.exp(ll_on - m_ll)
                den = num + (1.0 - p_on) * math.exp(ll_off - m_ll)
                p_on = float(np.clip(num / max(den, 1e-18), 1e-4, 0.9999))
            if t >= t_switch_on and p_on >= 0.50:
                detected_day = t
                break
        bayes_oracle_w5_latency = max(6, detected_day - t_switch_on)

    return {
        "world_id": wid,
        "panel_idx": cfg.panel_idx,
        "T": T,
        "N": N,
        "N_base": N_base,
        "V_sw": V_sw,
        "E": E,
        "warmup_days": cfg.warmup_days,
        "train_days": cfg.train_days,
        "t_split": t_split,
        "dates": dates,
        "g2_daily": g2_daily,
        "g2_context_mask": ctx_mask,
        "g2_sw_id": sw_id_grid,
        "g2_is_bse": is_bse,
        "g3_session": g3_session,
        "g3_valid": g3_valid,
        "g1_macro": g1_macro,
        "g1_ind": g1_ind,
        "g1_ind_mask": g1_ind_mask,
        "g1_etf": g1_etf,
        "g1_etf_mask": g1_etf_mask,
        "y_hold_resid5": y_raw.astype(np.float32),
        "loss_mask": loss_mask,
        "label_end_idx": label_end_idx,
        "oracle_score": oracle_score,
        "audit": {
            "generator_sha256": generator_sha256(),
            "oracle_ic_test_mean": round(oracle_ic_mean, 5),
            "regime": regime,
            "switch_days": switch_days,
            "t_switch_on": t_switch_on,
            "t_board_enter": t_board_enter,
            "t_shock_start": t_shock_start,
            "t_shock_end": t_shock_end,
            "g1_sin_weight": g1_sin_weight,
            "g1_extra_raw": g1_extra_raw,
            "size_exp": size_exp,
            "r_cc_hist": r_cc_hist,
            "w7_censor_flag": w7_censor_flag,
            "bayes_oracle_post_switch_sum": bayes_oracle_post_switch_sum,
            "bayes_oracle_w5_latency": bayes_oracle_w5_latency,
        },
    }

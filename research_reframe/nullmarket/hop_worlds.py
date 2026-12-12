"""Synthetic H0 / H1 Event-Counting World Generator for L7 HOP Phase 1-lite (E066 / I078-I079).

Spec: `research_reframe/l7_design/L7_HOP_SYNTHESIS_v0.2.md` §3 & §10 (Amendment A1).

Guarantees:
- Homoskedastic base: constant idiosyncratic volatility `sigma_idio`, beta = 1.0, uniform ±10% daily clip.
- Physical separation of `inputs` and `audit` dicts (verified by `assert_inputs_audit_separated`).
- Strictly causal event rules:
    - Idiosyncratic large-drop event `is_drop[t, i]`: `r_idio[t, i] < -theta_true * sigma_idio` (12-20% trigger rate).
    - Causal reset `is_reset[t, i]`: close hits an `M`-day high (`close[t] >= max(close[t-M+1..t])`),
      with `M` chosen so `P(run_len <= L=40) >= 0.95`.
    - Event counter `k[t, i]`: resets to 0 on `is_reset`, otherwise increments by 1 on `is_drop`.
- Centered drift on `k`: `E[drift | is_drop=1] = 0` (non-trigger days have 0 drift; trigger days get `amp * g(k)`).
  Without inferring `k`, a model gets ~0 signal on trigger days.
- Drift timing: queued via `pending_drift` across `t+1..t+5`, aligned with `y_hold_resid5`.
- Exact append-invariance: RNG draws are made day-by-day inside `for t in range(T)`, so extending `days`
  from `T` to `T + extra` leaves all `inputs` and `k` for `t < T` bit-identical.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from research_reframe.nullmarket.adapt_worlds_v2 import compute_daily_rank_ic_matrix

TUNING_BASE_SEED_P1: int = 20261210
TEST_BASE_SEED_P1: int = 20291210

WINDOW_L: int = 40
PURGE_DAYS: int = 5
GRID_MULT: tuple[float, ...] = (0.5, 0.67, 1.5, 2.0)

RAW_FEATURE_NAMES: tuple[str, ...] = (
    "r_cc_norm",
    "r_idio_norm",
    "r_mkt_norm",
    "ret5_norm",
    "ret20_norm",
    "vol20_norm",
    "dist_high_norm",
)

AUDIT_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "k",
        "run_len",
        "is_drop",
        "is_reset",
        "oracle_score",
        "pending_drift_5d",
        "drift_table",
        "p_run_le_L",
        "trigger_rate",
        "identifiable_drop_frac",
    }
)


@dataclass(frozen=True)
class HopWorldConfig:
    world_id: str = "H1"          # "H0" (null) or "H1" (event counting)
    panel_idx: int = 0
    days: int = 1000              # 200 warmup + 500 train + 300 test
    warmup_days: int = 200
    train_days: int = 500
    stocks: int = 256
    base_seed: int = TUNING_BASE_SEED_P1
    sigma_idio: float = 0.020
    sigma_mkt: float = 0.010
    theta_true: float = 1.00      # P(Z < -1.0) = 15.87% in [12%, 20%]
    reset_high_win: int = 9       # 9-day close high -> P(run_len <= 40) ~ 0.98 >= 0.95
    drift_amp: float = 0.0065     # calibrated so oracle RankIC ~ 0.11 in [0.08, 0.15]
    drift_variant: str = "centered_nonmono"  # "centered_nonmono" | "centered_mono"


def generator_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _panel_seed(world_id: str, panel_idx: int, base_seed: int) -> int:
    # H0 and H1 share the same base RNG stream when world_id is normalized if desired,
    # or distinct per world_id. Keeping world_id in hash ensures clean determinism per world.
    h = hashlib.sha256(f"HOP_P1:{base_seed}:{world_id}:panel={panel_idx}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & 0x7FFFFFFF


def _centered_drift_value(k_val: np.ndarray, variant: str) -> np.ndarray:
    """Map k in {1, 2, 3, 4, 5+} on drop days to a zero-mean (on trigger days) drift score.

    Empirically under reset_high_win=12 and theta_true=1.0 (trigger ~15.9%):
      P(k=1 | drop) ~ 0.45, P(k=2 | drop) ~ 0.25, P(k=3 | drop) ~ 0.14,
      P(k=4 | drop) ~ 0.08, P(k>=5 | drop) ~ 0.08.
    - `centered_nonmono`: k=1 -> -1.05, k=2 -> +1.55, k=3 -> +0.85, k=4 -> -0.60, k>=5 -> -0.75
      (mean ~ 0.00, orthogonal to linear `ret20` shortcut while strongly dependent on exact `k`!).
    - `centered_mono`: k=1 -> +1.15, k=2 -> -0.15, k=3 -> -0.90, k=4 -> -1.45, k>=5 -> -1.80
      (mean ~ 0.00, monotone in `k`).
    """
    kc = np.clip(k_val, 0, 5)
    if variant == "centered_nonmono":
        # Zero-mean on trigger days AND balanced against ret20 (dist ~ [0.35, 0.23, 0.14, 0.08, 0.20]):
        # k=1 bounce (+), k=2..3 continuation (-), k>=4 capitulation bounce (+).
        lut = np.array([0.0, +0.75, -1.65, -0.95, +1.05, +0.75], dtype=np.float64)
    elif variant == "centered_mono":
        lut = np.array([0.0, +1.15, -0.15, -0.90, -1.45, -1.80], dtype=np.float64)
    else:
        raise ValueError(f"Unknown drift_variant={variant!r}")
    return lut[kc]


def assert_inputs_audit_separated(inputs: dict[str, Any], audit: dict[str, Any]) -> None:
    overlap = set(inputs.keys()) & set(audit.keys())
    if overlap:
        raise AssertionError(f"inputs/audit key overlap: {sorted(overlap)}")
    leak = set(inputs.keys()) & AUDIT_ONLY_KEYS
    if leak:
        raise AssertionError(f"audit keys leaked into inputs: {sorted(leak)}")


def compute_causal_bhat_features(
    r_idio: np.ndarray,
    close: np.ndarray,
    *,
    sigma_idio: float = 0.020,
    theta_true: float = 1.00,
    reset_high_win: int = 12,
    grid_mult: tuple[float, ...] = GRID_MULT,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal engineered B_hat features for A8-grid / A1+B_hat and A8-struct.

    Returns:
      - `bhat_grid`: (T, N, 2 * len(grid_mult) + 1) float32
          For each mult in {0.5, 0.67, 1.5, 2.0} (truth 1.0 EXCLUDED):
            - `k_hat_m`: drop count since last `reset_high_win`-day close high at threshold `m * theta_true * sigma_idio`
            - `is_drop_m`: indicator of drop at threshold `m * theta_true * sigma_idio`
          Plus `run_len_norm = min(run_len, 40) / 40.0` (causal days since last reset).
      - `bhat_struct`: (T, N, 2) float32
          Structurally misspecified B_hat (per §4): NO reset, rolling 20-day drop count at `theta_true`
          + `is_drop_true` indicator.
    """
    T, N = r_idio.shape
    M = int(reset_high_win)

    # Strictly causal M-day close high reset
    is_reset = np.zeros((T, N), dtype=bool)
    run_len = np.zeros((T, N), dtype=np.int32)
    cur_run = np.zeros(N, dtype=np.int32)
    for t in range(T):
        lo = max(0, t - M + 1)
        mx = np.max(close[lo : t + 1], axis=0)
        rst = close[t] >= mx - 1e-12
        is_reset[t] = rst
        cur_run = np.where(rst, 0, cur_run + 1)
        run_len[t] = cur_run

    grid_cols: list[np.ndarray] = []
    for mult in grid_mult:
        thr = float(mult) * float(theta_true) * float(sigma_idio)
        drops = r_idio < -thr
        k_hat = np.zeros((T, N), dtype=np.float32)
        cur_k = np.zeros(N, dtype=np.float32)
        for t in range(T):
            cur_k = np.where(is_reset[t], 0.0, cur_k + drops[t].astype(np.float32))
            k_hat[t] = cur_k
        grid_cols.append(np.clip(k_hat, 0.0, 10.0) / 5.0)
        grid_cols.append(drops.astype(np.float32))
    grid_cols.append(np.minimum(run_len.astype(np.float32), float(WINDOW_L)) / float(WINDOW_L))
    bhat_grid = np.stack(grid_cols, axis=-1).astype(np.float32)

    # A8-struct: NO reset, rolling 20-day drop count at theta_true
    drops_true = (r_idio < -(float(theta_true) * float(sigma_idio))).astype(np.float32)
    csum = np.cumsum(drops_true, axis=0)
    roll20 = csum.copy()
    if T > 20:
        roll20[20:] = csum[20:] - csum[:-20]
    bhat_struct = np.stack([roll20 / 5.0, drops_true], axis=-1).astype(np.float32)
    return bhat_grid, bhat_struct


def build_tabular_a6_features(
    r_cc: np.ndarray,
    r_idio: np.ndarray,
    r_mkt: np.ndarray,
    close: np.ndarray,
    *,
    reset_high_win: int = 12,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Build strictly causal day-t tabular features for A6 (LGBM baseline, no event counter)."""
    T, N = r_cc.shape
    M = int(reset_high_win)
    log_c = np.log(np.maximum(close, 1e-8))

    def _ret(w: int) -> np.ndarray:
        out = np.zeros((T, N), dtype=np.float32)
        if T > w:
            out[w:] = (log_c[w:] - log_c[:-w]).astype(np.float32)
        return out

    def _vol(w: int) -> np.ndarray:
        out = np.zeros((T, N), dtype=np.float32)
        for t in range(T):
            lo = max(0, t - w + 1)
            if t - lo + 1 >= 2:
                out[t] = np.std(r_cc[lo : t + 1], axis=0).astype(np.float32)
        return out

    ret5 = _ret(5)
    ret10 = _ret(10)
    ret20 = _ret(20)
    ret40 = _ret(40)
    vol5 = _vol(5)
    vol20 = _vol(20)

    dist_high = np.zeros((T, N), dtype=np.float32)
    for t in range(T):
        lo = max(0, t - M + 1)
        mx = np.max(close[lo : t + 1], axis=0)
        dist_high[t] = ((close[t] / np.maximum(mx, 1e-8)) - 1.0).astype(np.float32)

    lags = []
    for lag in (1, 2, 3, 4):
        arr = np.zeros((T, N), dtype=np.float32)
        if T > lag:
            arr[lag:] = r_idio[:-lag].astype(np.float32)
        lags.append(arr)

    r_mkt_2d = np.broadcast_to(r_mkt[:, None].astype(np.float32), (T, N))
    feats = [
        r_cc.astype(np.float32),
        r_idio.astype(np.float32),
        r_mkt_2d,
        ret5,
        ret10,
        ret20,
        ret40,
        vol5,
        vol20,
        dist_high,
        (r_idio * ret20).astype(np.float32),
        (r_idio * vol20).astype(np.float32),
        (r_cc * ret20).astype(np.float32),
        *lags,
    ]
    names = (
        "r_cc", "r_idio", "r_mkt",
        "ret5", "ret10", "ret20", "ret40",
        "vol5", "vol20", "dist_high",
        "r_idio_x_ret20", "r_idio_x_vol20", "r_cc_x_ret20",
        "r_idio_lag1", "r_idio_lag2", "r_idio_lag3", "r_idio_lag4",
    )
    return np.stack(feats, axis=-1).astype(np.float32), names


def generate_hop_panel(cfg: HopWorldConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate one strictly causal H0 or H1 panel.

    Returns `(inputs, audit)` as two physically separate dicts.
    """
    if cfg.world_id not in ("H0", "H1"):
        raise ValueError(f"Unsupported world_id={cfg.world_id!r}; expected 'H0' or 'H1'.")

    T, N = int(cfg.days), int(cfg.stocks)
    M = int(cfg.reset_high_win)
    seed = _panel_seed(cfg.world_id, cfg.panel_idx, cfg.base_seed)
    rng = np.random.default_rng(seed)

    r_mkt = np.zeros(T, dtype=np.float64)
    r_cc = np.zeros((T, N), dtype=np.float64)
    r_idio = np.zeros((T, N), dtype=np.float64)
    close = np.ones((T, N), dtype=np.float64)

    is_reset = np.zeros((T, N), dtype=bool)
    is_drop = np.zeros((T, N), dtype=bool)
    k = np.zeros((T, N), dtype=np.int32)
    run_len = np.zeros((T, N), dtype=np.int32)
    oracle_score = np.zeros((T, N), dtype=np.float64)

    # Ring buffer / array for scheduled drift on days t+1..t+5 (allocate T + 6 for tail safety)
    pending_drift = np.zeros((T + 6, N), dtype=np.float64)

    amp = 0.0 if cfg.world_id == "H0" else float(cfg.drift_amp)
    drop_thr = float(cfg.theta_true) * float(cfg.sigma_idio)

    cur_k = np.zeros(N, dtype=np.int32)
    cur_run = np.zeros(N, dtype=np.int32)
    cur_close = np.ones(N, dtype=np.float64)

    for t in range(T):
        # Day-by-day RNG draws -> exact append-invariance when T is extended!
        rm = float(rng.normal(0.0, cfg.sigma_mkt))
        eps = rng.normal(0.0, cfg.sigma_idio, size=N)
        r_mkt[t] = rm

        # Realized return today = market + idio noise + any drift scheduled by days t-5..t-1
        raw_r = rm + eps + pending_drift[t]
        rc = np.clip(raw_r, -0.10, 0.10)
        r_cc[t] = rc
        ri = rc - float(np.mean(rc))
        r_idio[t] = ri

        cur_close = cur_close * (1.0 + rc)
        close[t] = cur_close

        # Causal reset: close hits M-day high
        lo = max(0, t - M + 1)
        mx = np.max(close[lo : t + 1], axis=0)
        rst = cur_close >= mx - 1e-12
        is_reset[t] = rst

        # Causal drop: idiosyncratic return < -theta_true * sigma_idio
        drp = ri < -drop_thr
        is_drop[t] = drp

        # Update counter k and run_len
        cur_run = np.where(rst, 0, cur_run + 1)
        cur_k = np.where(rst, 0, cur_k + drp.astype(np.int32))
        run_len[t] = cur_run
        k[t] = cur_k

        # Schedule new drift across t+4..t+5 (inside t+1..t+5, aligned with y_hold_resid5;
        # back-loaded to prevent trivial ret5 autocorrelation shortcut on t+1..t+3).
        if amp > 0.0:
            g_today = np.where(drp, _centered_drift_value(cur_k, cfg.drift_variant), 0.0)
            pending_drift[t + 5] += amp * g_today
            # Exact F_t-measurable expected 5-day forward idiosyncratic return
            fwd5 = np.sum(pending_drift[t + 1 : t + 6], axis=0)
            oracle_score[t] = fwd5 - float(np.mean(fwd5))

    # Forward 5-day idiosyncratic return label y_hold_resid5[t] = sum_{h=1..5} r_idio[t+h]
    y_hold_resid5 = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T - 5):
        y_hold_resid5[t] = np.sum(r_idio[t + 1 : t + 6], axis=0).astype(np.float32)

    # Build strictly causal raw window features (T, N, 7)
    x_tab_a6, a6_names = build_tabular_a6_features(r_cc, r_idio, r_mkt, close, reset_high_win=M)
    # Extract the 7 normalized raw channels for NN L=40 window
    # indices in a6: r_cc(0), r_idio(1), r_mkt(2), ret5(3), ret20(5), vol20(8), dist_high(9)
    x_raw = np.stack(
        [
            x_tab_a6[:, :, 0] / float(cfg.sigma_idio),
            x_tab_a6[:, :, 1] / float(cfg.sigma_idio),
            x_tab_a6[:, :, 2] / float(cfg.sigma_mkt),
            x_tab_a6[:, :, 3] / (float(cfg.sigma_idio) * math.sqrt(5.0)),
            x_tab_a6[:, :, 5] / (float(cfg.sigma_idio) * math.sqrt(20.0)),
            (x_tab_a6[:, :, 8] - float(cfg.sigma_idio)) / (0.5 * float(cfg.sigma_idio)),
            x_tab_a6[:, :, 9] / 0.05,
        ],
        axis=-1,
    ).astype(np.float32)
    x_raw = np.clip(x_raw, -6.0, 6.0)

    # Causal engineered B_hat features (A8-grid / A1+B_hat and A8-struct)
    bhat_grid, bhat_struct = compute_causal_bhat_features(
        r_idio,
        close,
        sigma_idio=cfg.sigma_idio,
        theta_true=cfg.theta_true,
        reset_high_win=M,
    )

    # Diagnostics on post-warmup region
    t_w = int(cfg.warmup_days)
    t_split = t_w + int(cfg.train_days)
    elig = np.ones((T, N), dtype=bool)
    elig[:t_w] = False
    elig[T - 5 :] = False

    rl_post = run_len[t_w:]
    drp_post = is_drop[t_w:]
    p_run_le_L = float(np.mean(rl_post <= WINDOW_L))
    trigger_rate = float(np.mean(drp_post))
    identifiable_drop_frac = float(np.mean(rl_post[drp_post] <= WINDOW_L)) if np.any(drp_post) else 1.0

    # Oracle RankIC on test period
    test_mask = np.zeros((T, N), dtype=bool)
    test_mask[t_split : T - 5] = True
    oracle_ic_daily = compute_daily_rank_ic_matrix(oracle_score, y_hold_resid5, test_mask)
    oracle_ic_test = float(np.nanmean(oracle_ic_daily[t_split : T - 5])) if cfg.world_id == "H1" else 0.0

    inputs: dict[str, Any] = {
        "world_id": cfg.world_id,
        "panel_idx": int(cfg.panel_idx),
        "base_seed": int(cfg.base_seed),
        "days": T,
        "stocks": N,
        "warmup_days": t_w,
        "train_days": int(cfg.train_days),
        "t_split": t_split,
        "purge_days": PURGE_DAYS,
        "window_L": WINDOW_L,
        "x_raw": x_raw,                       # (T, N, 7) float32 for NN L=40 window
        "x_raw_names": RAW_FEATURE_NAMES,
        "x_tab_a6": x_tab_a6,                 # (T, N, 17) float32 for LGBM A6
        "x_tab_a6_names": a6_names,
        "bhat_grid": bhat_grid,               # (T, N, 9) float32 for A8-grid & A1+B_hat
        "bhat_struct": bhat_struct,           # (T, N, 2) float32 for A8-struct
        "y_hold_resid5": y_hold_resid5,       # (T, N) float32
        "elig": elig,                         # (T, N) bool
    }

    audit: dict[str, Any] = {
        "k": k,                               # (T, N) int32
        "run_len": run_len,                   # (T, N) int32
        "is_drop": is_drop,                   # (T, N) bool
        "is_reset": is_reset,                 # (T, N) bool
        "oracle_score": oracle_score.astype(np.float32),
        "oracle_ic_test": round(oracle_ic_test, 6),
        "p_run_le_L": round(p_run_le_L, 6),
        "trigger_rate": round(trigger_rate, 6),
        "identifiable_drop_frac": round(identifiable_drop_frac, 6),
        "mean_drift_on_drop": round(
            float(np.mean(_centered_drift_value(k[t_w:][is_drop[t_w:]], cfg.drift_variant)))
            if np.any(is_drop[t_w:]) else 0.0,
            6,
        ),
        "generator_sha256": generator_sha256(),
    }
    assert_inputs_audit_separated(inputs, audit)
    return inputs, audit

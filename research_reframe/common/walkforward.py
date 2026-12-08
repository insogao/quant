"""Shared walk-forward scheduling, strict `label_end_date < t_k` purging, and windowing engine.

Implements `L7_NNOPT_SYNTHESIS_v0.2.md` §0–§1:
- Exact `label_end_date(d) < t_k` training cutoff (never a hardcoded `t - 6` constant).
- Causal prediction-time universe (`eligible = quality <= t`, never conditioned on `isfinite(label)`).
- Pre-declared window specs (`3m`, `6m`, `12m`, `expanding`, `exp_hl3`, `exp_hl6`, `exp_hl12`,
  `stale_3m_12m` exact equal-rows stale control) and step specs (`monthly`, `weekly`, `annual`).
- Built-in poisoned-future leakage verifier asserting bit-identical predictions when all rows
  with `label_end_date >= t_k` are corrupted.
"""
from __future__ import annotations

import calendar
import datetime as dt
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .config import MAX_ALLOWED_DATE

FC_START_DEFAULT: dt.date = dt.date(2020, 4, 10)
SENTINEL_FUTURE_DATE: dt.date = dt.date(9999, 12, 31)

WINDOW_NAMES: tuple[str, ...] = (
    "3m",
    "6m",
    "12m",
    "expanding",
    "exp_hl3",
    "exp_hl6",
    "exp_hl12",
    "stale_3m_12m",
)
STEP_NAMES: tuple[str, ...] = ("monthly", "weekly", "annual", "quarterly")


def add_calendar_months(d: dt.date, months: int) -> dt.date:
    """Shift a `datetime.date` by `months` calendar months (clamping day to month end)."""
    y = d.year + (d.month - 1 + months) // 12
    m = (d.month - 1 + months) % 12 + 1
    day = min(d.day, calendar.monthrange(y, m)[1])
    return dt.date(y, m, day)


def _to_date_array(dates: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Convert a sequence/array of dates/timestamps into `datetime64[D]`."""
    arr = np.asarray(dates)
    if np.issubdtype(arr.dtype, np.datetime64):
        return arr.astype("datetime64[D]")
    return np.array([d.date() if isinstance(d, dt.datetime) else d for d in arr], dtype="datetime64[D]")


def _to_d64(d: dt.date | np.datetime64) -> np.datetime64:
    if isinstance(d, np.datetime64):
        return d.astype("datetime64[D]")
    if isinstance(d, dt.datetime):
        return np.datetime64(d.date(), "D")
    return np.datetime64(d, "D")


def compute_label_end_dates(
    row_dates: np.ndarray,
    trading_calendar: Sequence[dt.date] | np.ndarray,
    horizon_trading_days: int = 6,
) -> np.ndarray:
    """Map each row's signal date `d` to exact `label_end_date(d) = calendar[idx(d) + horizon_trading_days]`.

    For `hold_resid5` (entry `t+1` open -> exit `t+6` open), `horizon_trading_days = 6`.
    For `hold_resid10` (entry `t+1` open -> exit `t+11` open), `horizon_trading_days = 11`.
    Rows whose exit falls past the end of `trading_calendar` receive `9999-12-31` so they can
    NEVER enter any training window.
    """
    cal = np.unique(_to_date_array(trading_calendar))
    rd = _to_date_array(row_dates)
    pos = np.searchsorted(cal, rd)
    if np.any((pos >= len(cal)) | (cal[np.minimum(pos, len(cal) - 1)] != rd)):
        raise ValueError("row_dates contains dates absent from trading_calendar")
    end_pos = pos + int(horizon_trading_days)
    out = np.full(len(rd), np.datetime64(SENTINEL_FUTURE_DATE, "D"), dtype="datetime64[D]")
    ok = end_pos < len(cal)
    out[ok] = cal[end_pos[ok]]
    return out


@dataclass(frozen=True)
class WindowSpec:
    """Pre-declared walk-forward training window specification."""

    name: str
    kind: str  # 'rolling', 'expanding', 'exp_weighted', 'stale_equal_rows'
    months: int | None = None
    half_life_months: float | None = None
    stale_lag_months: int | None = None
    fc_start: dt.date = FC_START_DEFAULT


def make_window_spec(name: str, fc_start: dt.date = FC_START_DEFAULT) -> WindowSpec:
    """Construct a canonical `WindowSpec` from its pre-declared name."""
    if name == "3m":
        return WindowSpec(name="3m", kind="rolling", months=3, fc_start=fc_start)
    if name == "6m":
        return WindowSpec(name="6m", kind="rolling", months=6, fc_start=fc_start)
    if name == "12m":
        return WindowSpec(name="12m", kind="rolling", months=12, fc_start=fc_start)
    if name == "expanding":
        return WindowSpec(name="expanding", kind="expanding", fc_start=fc_start)
    if name == "exp_hl3":
        return WindowSpec(name="exp_hl3", kind="exp_weighted", half_life_months=3.0, fc_start=fc_start)
    if name == "exp_hl6":
        return WindowSpec(name="exp_hl6", kind="exp_weighted", half_life_months=6.0, fc_start=fc_start)
    if name == "exp_hl12":
        return WindowSpec(name="exp_hl12", kind="exp_weighted", half_life_months=12.0, fc_start=fc_start)
    if name == "stale_3m_12m":
        return WindowSpec(name="stale_3m_12m", kind="stale_equal_rows", months=3, stale_lag_months=12, fc_start=fc_start)
    raise ValueError(f"Unknown window spec name={name!r}; expected one of {WINDOW_NAMES}")


@dataclass(frozen=True)
class RefitFold:
    """Single walk-forward refit step: train strictly on `label_end_date < t_k`, score `[t_k, t_next)`."""

    step_idx: int
    t_k: dt.date
    t_next: dt.date  # exclusive upper bound for prediction span (sentinel > end_date on final step)
    label: str


def build_refit_schedule(
    trading_calendar: Sequence[dt.date] | np.ndarray,
    start_date: dt.date,
    end_date: dt.date,
    step: str = "monthly",
) -> list[RefitFold]:
    """Generate deterministic `(t_k, t_next)` refit schedule on `[start_date, end_date]`."""
    if end_date > MAX_ALLOWED_DATE:
        raise ValueError(f"Walk-forward end_date {end_date} exceeds MAX_ALLOWED_DATE={MAX_ALLOWED_DATE}")
    if step not in STEP_NAMES:
        raise ValueError(f"Unknown step={step!r}; expected one of {STEP_NAMES}")

    cal = [d.item() if isinstance(d, np.datetime64) else d for d in np.unique(_to_date_array(trading_calendar))]
    span = [d for d in cal if start_date <= d <= end_date]
    if not span:
        raise ValueError(f"No trading dates in [{start_date}, {end_date}]")

    refit_dates: list[dt.date] = []
    prev_bucket: tuple[int, int] | int | None = None
    for d in span:
        if step == "monthly":
            b: tuple[int, int] | int = (d.year, d.month)
        elif step == "quarterly":
            b = (d.year, (d.month - 1) // 3)
        elif step == "weekly":
            iso = d.isocalendar()
            b = (iso.year, iso.week)
        else:  # annual
            b = d.year
        if b != prev_bucket:
            refit_dates.append(d)
            prev_bucket = b

    end_exclusive = span[-1] + dt.timedelta(days=1)
    folds: list[RefitFold] = []
    for i, tk in enumerate(refit_dates):
        tn = refit_dates[i + 1] if i + 1 < len(refit_dates) else end_exclusive
        lbl = f"{step}_{i:03d}_{tk.isoformat()}"
        folds.append(RefitFold(step_idx=i, t_k=tk, t_next=tn, label=lbl))
    return folds


def select_train_indices(
    row_dates: np.ndarray,
    label_end_dates: np.ndarray,
    eligible_mask: np.ndarray,
    valid_label_mask: np.ndarray,
    t_k: dt.date,
    window: WindowSpec | str,
    *,
    fc_start: dt.date | None = None,
    subsample_per_day: int | None = None,
    row_hashes: np.ndarray | None = None,
    even_day_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select strictly causal training indices & sample weights for refit date `t_k`.

    Hard invariants enforced by assertion:
    1. Every returned row has `label_end_date < t_k` (strict inequality).
    2. Every returned row has `row_date <= MAX_ALLOWED_DATE`.
    3. Every returned row has `eligible_mask == True` and `valid_label_mask == True`.
    4. For `stale_3m_12m`, matches the EXACT row count of the contemporaneous `3m` window
       by anchoring the stale window end at `label_end_date < t_k - 12m` and taking the
       most recent `N_3m` valid rows (separating recency from sample size).
    """
    spec = make_window_spec(window, fc_start or FC_START_DEFAULT) if isinstance(window, str) else window
    fc_d = fc_start if fc_start is not None else spec.fc_start

    rd = _to_date_array(row_dates)
    led = _to_date_array(label_end_dates)
    tk_64 = _to_d64(t_k)
    fc_64 = _to_d64(fc_d)
    max_64 = _to_d64(MAX_ALLOWED_DATE)

    if tk_64 > max_64 + np.timedelta64(1, "D"):
        raise ValueError(f"t_k={t_k} exceeds MAX_ALLOWED_DATE={MAX_ALLOWED_DATE}")

    base_ok = eligible_mask & valid_label_mask & (rd >= fc_64) & (rd <= max_64) & (led < tk_64)
    if even_day_ids is not None:
        base_ok = base_ok & ((even_day_ids % 2) == 0)

    if spec.kind == "rolling":
        assert spec.months is not None
        win_start = max(fc_d, add_calendar_months(t_k, -spec.months))
        mask = base_ok & (rd >= _to_d64(win_start))
        idx = np.flatnonzero(mask)
        weights = np.ones(len(idx), dtype=np.float32)

    elif spec.kind == "expanding":
        idx = np.flatnonzero(base_ok)
        weights = np.ones(len(idx), dtype=np.float32)

    elif spec.kind == "exp_weighted":
        assert spec.half_life_months is not None and spec.half_life_months > 0.0
        idx = np.flatnonzero(base_ok)
        if len(idx) > 0:
            age_days = (tk_64 - rd[idx]).astype("timedelta64[D]").astype(np.float64)
            hl_days = float(spec.half_life_months) * 30.4375
            w = np.power(0.5, np.maximum(age_days, 0.0) / hl_days)
            w = w / np.mean(w)
            weights = w.astype(np.float32)
        else:
            weights = np.empty(0, dtype=np.float32)

    elif spec.kind == "stale_equal_rows":
        assert spec.months is not None and spec.stale_lag_months is not None
        # Reference count = contemporaneous 3m window rows
        ref_start = max(fc_d, add_calendar_months(t_k, -spec.months))
        n_ref = int(np.sum(base_ok & (rd >= _to_d64(ref_start))))
        stale_end_tk = add_calendar_months(t_k, -spec.stale_lag_months)
        stale_pool_mask = base_ok & (led < _to_d64(stale_end_tk))
        pool_idx = np.flatnonzero(stale_pool_mask)
        if len(pool_idx) == 0 or n_ref == 0:
            idx = np.empty(0, dtype=np.int64)
            weights = np.empty(0, dtype=np.float32)
        else:
            # Sort pool by date ascending (stable) and take the most recent `n_ref` rows
            # so row count matches 3m exactly (up to available pool size)
            order = np.argsort(rd[pool_idx], kind="mergesort")
            sorted_pool = pool_idx[order]
            take = min(n_ref, len(sorted_pool))
            idx = np.sort(sorted_pool[-take:])
            weights = np.ones(len(idx), dtype=np.float32)
    else:
        raise ValueError(f"Unsupported WindowSpec kind={spec.kind!r}")

    # Optional deterministic per-day cap subsample (e.g., 1024/day lever)
    if subsample_per_day is not None and len(idx) > 0:
        if row_hashes is None:
            raise ValueError("row_hashes must be provided when subsample_per_day is set")
        sub_d = rd[idx]
        sub_h = row_hashes[idx]
        ord_dh = np.lexsort((sub_h, sub_d))
        s_idx = idx[ord_dh]
        s_w = weights[ord_dh]
        s_d = sub_d[ord_dh]
        # Keep first `subsample_per_day` rows per day
        starts = np.r_[0, np.flatnonzero(s_d[1:] != s_d[:-1]) + 1]
        ends = np.r_[starts[1:], len(s_d)]
        keep_parts = [np.arange(st, min(en, st + int(subsample_per_day))) for st, en in zip(starts, ends)]
        keep = np.concatenate(keep_parts) if keep_parts else np.empty(0, dtype=np.int64)
        idx = s_idx[keep]
        weights = s_w[keep]
        if len(weights) > 0:
            weights = (weights / np.mean(weights)).astype(np.float32)

    # Hard causal assertions
    if len(idx) > 0:
        assert np.all(led[idx] < tk_64), "CAUSALITY VIOLATION: training row has label_end_date >= t_k!"
        assert np.all(rd[idx] <= max_64), "BOUNDARY VIOLATION: training row exceeds MAX_ALLOWED_DATE!"
        assert np.all(eligible_mask[idx]), "ELIGIBILITY VIOLATION: non-eligible row in training set!"
        assert np.all(valid_label_mask[idx]), "LABEL VIOLATION: invalid label in training set!"
    return idx.astype(np.int64, copy=False), weights


def select_pred_indices(
    row_dates: np.ndarray,
    eligible_mask: np.ndarray,
    t_k: dt.date,
    t_next: dt.date,
) -> np.ndarray:
    """Select prediction-time rows on `[t_k, t_next)` using ONLY `eligible_mask` (`<= t`).

    NEVER conditions on label finiteness (Step 0d).
    """
    rd = _to_date_array(row_dates)
    tk_64 = _to_d64(t_k)
    tn_64 = _to_d64(t_next)
    max_64 = _to_d64(MAX_ALLOWED_DATE)
    mask = eligible_mask & (rd >= tk_64) & (rd < tn_64) & (rd <= max_64)
    idx = np.flatnonzero(mask).astype(np.int64, copy=False)
    if len(idx) > 0:
        assert np.all(rd[idx] <= max_64), "BOUNDARY VIOLATION: pred row exceeds MAX_ALLOWED_DATE!"
    return idx


def verify_poisoned_future_invariance(
    row_dates: np.ndarray,
    label_end_dates: np.ndarray,
    eligible_mask: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    t_k: dt.date,
    t_next: dt.date,
    window: WindowSpec | str,
    fit_predict_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    *,
    fc_start: dt.date | None = None,
    seed: int = 20261205,
    atol: float = 0.0,
) -> dict[str, Any]:
    """Poisoned-future unit check (Step 0c):

    1. Runs `fit_predict_fn(train_idx, train_w, pred_idx, X, y)` on clean data.
    2. Creates poisoned copies `X_bad`, `y_bad` where:
       - EVERY row with `label_end_date >= t_k` has its label `y` massively corrupted;
       - EVERY row with `label_end_date >= t_k` AND `date < t_k` (embargo zone) has BOTH `X` and `y` corrupted;
       - EVERY row with `date >= t_next` (future span) has BOTH `X` and `y` corrupted.
    3. Re-runs `fit_predict_fn` and asserts predictions on `[t_k, t_next)` are bit-identical (`max |diff| <= atol`).
    """
    rd = _to_date_array(row_dates)
    led = _to_date_array(label_end_dates)
    tk_64 = _to_d64(t_k)
    tn_64 = _to_d64(t_next)

    valid_y_clean = np.isfinite(y)
    tr_clean, w_clean = select_train_indices(rd, led, eligible_mask, valid_y_clean, t_k, window, fc_start=fc_start)
    pr_clean = select_pred_indices(rd, eligible_mask, t_k, t_next)
    pred_clean = np.asarray(fit_predict_fn(tr_clean, w_clean, pr_clean, X, y), dtype=np.float64)

    rng = np.random.default_rng(seed)
    X_bad = X.copy()
    y_bad = y.copy()

    poison_y_mask = led >= tk_64
    poison_x_mask = ((led >= tk_64) & (rd < tk_64)) | (rd >= tn_64)

    y_bad[poison_y_mask] = rng.normal(0.0, 1e6, size=int(np.sum(poison_y_mask))).astype(y.dtype)
    if np.any(poison_x_mask):
        X_bad[poison_x_mask] = rng.normal(0.0, 1e6, size=(int(np.sum(poison_x_mask)), X.shape[1])).astype(X.dtype)

    valid_y_bad = np.isfinite(y_bad)
    tr_bad, w_bad = select_train_indices(rd, led, eligible_mask, valid_y_bad, t_k, window, fc_start=fc_start)
    pr_bad = select_pred_indices(rd, eligible_mask, t_k, t_next)
    assert np.array_equal(tr_clean, tr_bad), "Poisoning future rows altered selected training indices!"
    assert np.array_equal(pr_clean, pr_bad), "Poisoning future rows altered selected prediction indices!"

    pred_bad = np.asarray(fit_predict_fn(tr_bad, w_bad, pr_bad, X_bad, y_bad), dtype=np.float64)
    max_diff = float(np.max(np.abs(pred_clean - pred_bad))) if len(pred_clean) else 0.0
    bit_identical = bool(np.array_equal(pred_clean, pred_bad))
    if max_diff > atol:
        raise AssertionError(
            f"POISONED-FUTURE LEAK DETECTED at t_k={t_k}: max |pred_clean - pred_bad| = {max_diff:.3e} > {atol}"
        )
    return {
        "t_k": t_k.isoformat(),
        "t_next": t_next.isoformat(),
        "n_train": int(len(tr_clean)),
        "n_pred": int(len(pr_clean)),
        "n_poisoned_y": int(np.sum(poison_y_mask)),
        "n_poisoned_x": int(np.sum(poison_x_mask)),
        "max_abs_diff": max_diff,
        "bit_identical": bit_identical,
    }


def daily_signal_turnover(
    dates: np.ndarray,
    symbols: np.ndarray,
    preds: np.ndarray,
) -> dict[str, float]:
    """Compute day-to-day cross-sectional rank autocorrelation (1 - autocorr = signal turnover)."""
    import pandas as pd
    from scipy import stats as sp_stats

    df = pd.DataFrame({"date": dates, "symbol": symbols, "pred": preds})
    df = df[np.isfinite(df["pred"].to_numpy())]
    if df.empty:
        return {"rank_autocorr": float("nan"), "rank_turnover": float("nan"), "n_pairs": 0}

    # Compute per-day percentile rank
    df["rk"] = df.groupby("date")["pred"].rank(pct=True)
    u_dates = np.sort(df["date"].unique())
    by_d = {d: grp.set_index("symbol")["rk"] for d, grp in df.groupby("date", sort=False)}
    corrs: list[float] = []
    for d0, d1 in zip(u_dates[:-1], u_dates[1:]):
        s0, s1 = by_d[d0], by_d[d1]
        common = s0.index.intersection(s1.index)
        if len(common) < 20:
            continue
        c = float(sp_stats.pearsonr(s0.loc[common].to_numpy(), s1.loc[common].to_numpy()).statistic)
        if np.isfinite(c):
            corrs.append(c)
    ac = float(np.mean(corrs)) if corrs else float("nan")
    return {"rank_autocorr": ac, "rank_turnover": 1.0 - ac if np.isfinite(ac) else float("nan"), "n_pairs": len(corrs)}

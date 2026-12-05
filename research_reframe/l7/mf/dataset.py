"""Module MF (`l7/mf`) factorized memmap loader, stratified subsampler, and per-tau RankIC evaluator."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as scipy_stats

from research_reframe.common.config import EX_EPISODE_END, EX_EPISODE_START
from research_reframe.common.stats import DEFAULT_LAGS, hac_stats, paired_ic_comparison
from research_reframe.l7.mf.data_build import CACHE_DIR, N_LIQ_Q, N_SW_CANON

MAX_TRAIN_ROWS_PER_FOLD: int = 8_000_000


def load_mf_group_tables() -> dict[str, Any]:
    meta = json.loads((CACHE_DIR / "mf_meta.json").read_text(encoding="utf-8"))
    assert meta["max_date"] <= "2024-12-31", f"Forbidden max_date in MF cache: {meta['max_date']}"
    return {
        "meta": meta,
        "G_mkt": np.load(CACHE_DIR / "G_mkt.npy"),
        "G_sw": np.load(CACHE_DIR / "G_sw.npy"),
        "G_placebo": np.load(CACHE_DIR / "G_placebo.npy"),
        "G_liqq": np.load(CACHE_DIR / "G_liqq.npy"),
        "dtau_dates": np.load(CACHE_DIR / "dtau_dates.npy"),
        "dtau_year": np.load(CACHE_DIR / "dtau_year.npy"),
        "dtau_day_idx": np.load(CACHE_DIR / "dtau_day_idx.npy"),
        "dtau_tau_idx": np.load(CACHE_DIR / "dtau_tau_idx.npy"),
    }


def standardize_group_tables_on_train(
    G_mkt: np.ndarray,
    G_sw: np.ndarray,
    G_placebo: np.ndarray,
    train_dtau_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale `G_mkt`, `G_sw`, `G_placebo` strictly using training-fold std (zero leakage)."""
    def _scale(arr: np.ndarray) -> np.ndarray:
        tr = arr[train_dtau_mask]
        sd = np.std(tr, axis=0, keepdims=True)
        sd = np.where(sd > 1e-6, sd, 1.0)
        return np.clip(arr / sd, -6.0, 6.0).astype(np.float32)

    return _scale(G_mkt), _scale(G_sw), _scale(G_placebo)


def load_mf_years_concat(
    years: tuple[int, ...],
    *,
    only_tradeable: bool = True,
    max_rows: int | None = None,
    subsample_seed: int = 20261204,
) -> dict[str, np.ndarray]:
    """Load one or more years from `l7/mf/cache/y{yr}/` with optional deterministic stratified
    subsampling by `(day x liq_q)` to `<= max_rows` (e.g. `<= 8M` training rows per fold)."""
    keys = (
        "f_own", "f_desc", "f_lat", "f_cl", "y_rg", "y_raw",
        "dtau_idx", "sw_idx", "sym_idx", "liq_q", "tradeable", "is_bse", "is_sw_leader",
    )
    parts: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for yr in years:
        yd = CACHE_DIR / f"y{yr}"
        trd = np.load(yd / "tradeable.npy")
        yrg = np.load(yd / "y_rg.npy")
        keep = (trd == 1) & np.isfinite(yrg) if only_tradeable else np.isfinite(yrg)
        idx = np.flatnonzero(keep)
        for k in keys:
            arr = np.load(yd / f"{k}.npy", mmap_mode="r")
            parts[k].append(np.array(arr[idx]))

    out = {k: np.concatenate(parts[k], axis=0) for k in keys}
    n_tot = len(out["y_rg"])
    if max_rows is not None and n_tot > max_rows:
        # Deterministic stratified subsampling by (day x liq_q)
        rng = np.random.default_rng(subsample_seed)
        day_id = out["dtau_idx"] // 6
        strata = day_id.astype(np.int64) * 8 + out["liq_q"].astype(np.int64)
        frac = float(max_rows) / float(n_tot)
        # Fast stratified draw: uniform hash per row + keep bottom `frac` within each stratum
        u = rng.random(n_tot)
        order = np.lexsort((u, strata))
        s_sorted = strata[order]
        splits = np.flatnonzero(s_sorted[1:] != s_sorted[:-1]) + 1
        starts = np.r_[0, splits]
        ends = np.r_[splits, n_tot]
        sel_chunks = []
        for st_i, en_i in zip(starts, ends):
            k_take = max(1, int(round((en_i - st_i) * frac)))
            sel_chunks.append(order[st_i : st_i + k_take])
        sel = np.sort(np.concatenate(sel_chunks))
        if len(sel) > max_rows:
            sel = sel[:max_rows]
        out = {k: v[sel] for k, v in out.items()}
    return out


def compute_per_dtau_rank_ic(
    dtau_idx: np.ndarray,
    preds: np.ndarray,
    truth: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    min_n: int = 30,
) -> pl.DataFrame:
    """Fast vectorized per-`(day, tau)` Spearman RankIC on finite (and optionally masked) rows."""
    m = np.isfinite(preds) & np.isfinite(truth)
    if mask is not None:
        m = m & mask
    dt_v = dtau_idx[m]
    p_v = preds[m].astype(np.float64)
    t_v = truth[m].astype(np.float64)
    if len(dt_v) == 0:
        return pl.DataFrame({"dtau": pl.Series([], dtype=pl.Int32), "day": pl.Series([], dtype=pl.Int32), "tau": pl.Series([], dtype=pl.Int8), "ic": pl.Series([], dtype=pl.Float64), "n": pl.Series([], dtype=pl.Int32)})

    order = np.argsort(dt_v, kind="mergesort")
    dt_s = dt_v[order]
    p_s = p_v[order]
    t_s = t_v[order]
    splits = np.flatnonzero(dt_s[1:] != dt_s[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(dt_s)]

    out_dt = []
    out_ic = []
    out_n = []
    for st_i, en_i in zip(starts, ends):
        n_g = int(en_i - st_i)
        if n_g < min_n:
            continue
        ps = p_s[st_i:en_i]
        ts = t_s[st_i:en_i]
        rp = scipy_stats.rankdata(ps)
        rt = scipy_stats.rankdata(ts)
        rp -= rp.mean()
        rt -= rt.mean()
        den = float(np.sqrt(np.dot(rp, rp) * np.dot(rt, rt)))
        if den > 1e-12:
            out_dt.append(int(dt_s[st_i]))
            out_ic.append(float(np.dot(rp, rt) / den))
            out_n.append(n_g)

    dt_arr = np.asarray(out_dt, dtype=np.int32)
    return pl.DataFrame(
        {
            "dtau": dt_arr,
            "day": (dt_arr // 6).astype(np.int32),
            "tau": (dt_arr % 6).astype(np.int8),
            "ic": np.asarray(out_ic, dtype=np.float64),
            "n": np.asarray(out_n, dtype=np.int32),
        }
    )


def daily_mean_ic_from_dtau(dtau_ic_df: pl.DataFrame, dtau_dates: np.ndarray) -> pl.DataFrame:
    """Aggregate per-`(day, tau)` RankIC to daily mean RankIC across the 6 `tau` per day (primary metric!)."""
    if len(dtau_ic_df) == 0:
        return pl.DataFrame({"day": pl.Series([], dtype=pl.Int32), "date": pl.Series([], dtype=pl.Date), "ic": pl.Series([], dtype=pl.Float64)})
    day_df = dtau_ic_df.group_by("day").agg(pl.col("ic").mean().alias("ic")).sort("day")
    ymds = dtau_dates[day_df["day"].to_numpy() * 6]
    dates = [dt.date(int(y // 10000), int((y // 100) % 100), int(y % 100)) for y in ymds]
    return day_df.with_columns(pl.Series("date", dates, dtype=pl.Date))


def paired_daily_tau_ic_stats(
    daily_a: pl.DataFrame,
    daily_b: pl.DataFrame,
    *,
    eq_bound: float = 0.002,
    lags: int = DEFAULT_LAGS,
) -> dict[str, Any]:
    """Paired daily mean per-tau RankIC comparison (HAC6 + TOST with recalibrated eq_bound)."""
    return paired_ic_comparison(daily_a, daily_b, key_col="day", lags=lags, eq_bound=eq_bound)


def make_other_day_swap_map(dtau_day_idx: np.ndarray, dtau_tau_idx: np.ndarray, seed: int = 20261204) -> np.ndarray:
    """Build deterministic permutation mapping each `(day, tau)` to a random OTHER day at the SAME `tau`
    (Amendment v0.2a #4 NegCtrl-swap)."""
    rng = np.random.default_rng(seed)
    n = len(dtau_day_idx)
    swap_map = np.arange(n, dtype=np.int64)
    for t_i in range(6):
        idx = np.flatnonzero(dtau_tau_idx == t_i)
        if len(idx) <= 1:
            continue
        # Derangement: circular shift by a random offset in [30, len-30] + random permutation guaranteeing no fixed points
        perm = rng.permutation(idx)
        fixed = perm == idx
        if np.any(fixed):
            perm = np.roll(idx, int(rng.integers(30, max(31, len(idx) - 30))))
        swap_map[idx] = perm
    assert np.all(dtau_tau_idx[swap_map] == dtau_tau_idx)
    assert np.all(dtau_day_idx[swap_map] != dtau_day_idx)
    return swap_map

"""L7 STALE (I068 / E057): Model Staleness Curve — Descriptive Only.

Implements `L7_STALE_SYNTHESIS_v0.2.md` (supersedes v0.1):
- 3 arms x 28 quarterly anchors (2013-01..2019-10, folds fi=0..27):
  1. `expanding`   : frozen L1_expanding_M (raw x_raw, expanding from 2011-03-01) vs fresh
                     quarterly `L1_expanding_M_hist.parquet` (q=0 bit-equality asserted).
  2. `roll24m`     : Control A (equal-data arm) — fixed 24-month rolling window, frozen & fresh.
  3. `rank_gauss`  : Control B (input-drift arm) — expanding window on strictly within-day
                     cross-sectional rank-gauss features, frozen & fresh.
- Primary unit      : quarterly buckets q = 0..7 (8 quarters = 24 months <= 2021-12-31).
- Secondary view    : monthly buckets k = 1..24.
- Primary estimand  : paired daily DeltaIC(q) = IC_frozen(q) - IC_fresh(q), with anchor-bootstrap
                      95% CIs (B = 2,000 draws over the 28 anchors; no daily HAC across gaps).
- Decay summaries   : linear slope per quarter, crossings at -0.005 and -0.01, covariate
                      regression on log(N_fresh / N_frozen), and 3 anchor splits:
                      (a) pre-2016 vs 2016+,
                      (b) crosses pipeline break (2018-08-20 SH close / 2020-01-01 minute) vs clean,
                      (c) window contains 2015 vs ex-2015.

Hard guards:
- Descriptive only. NO portfolio returns. NO selection for other studies.
- Hard date cap <= 2021-12-31 asserted on every input, fold, prediction slice, and output.
- Portable: resolves all inputs via `research_reframe.common.paths.quant_root()` (`QUANT_DATA_ROOT`).
- Memory-maps `x_raw_2011_2021.npy` and streams per-day rank-gauss into a disk-backed memmap.
- Checkpoints every fold to `--output-dir/ckpts/<arm>/fold_{fi:02d}.json` for safe cloud resume.
"""
from __future__ import annotations

import os


def _configure_thread_env(n_threads: int | None = None) -> int:
    raw = os.environ.get("STALE_THREADS") or os.environ.get("POLARS_MAX_THREADS") or "4"
    val = int(n_threads) if n_threads is not None else max(1, int(raw))
    os.environ.setdefault("POLARS_MAX_THREADS", str(val))
    os.environ.setdefault("OMP_NUM_THREADS", str(val))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(val))
    os.environ.setdefault("MKL_NUM_THREADS", str(val))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(val))
    return val


_DEFAULT_THREADS = _configure_thread_env()

import argparse
import datetime as dt
import gc
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl
from scipy import special as sp_special
from scipy import stats as sp_stats

from research_reframe.common.paths import quant_root
from research_reframe.common.walkforward import (
    RefitFold,
    WindowSpec,
    build_refit_schedule,
    select_pred_indices,
    select_train_indices,
)

# Frozen L1_expanding_M configuration (exact parity with `data/hist_oos/hist_l1.py`)
L1_PARAMS: dict[str, Any] = {
    "num_leaves": 63,
    "min_child_frac": 0.001,
    "colsample_bytree": 0.7,
    "reg_lambda": 20.0,
}
L1_N_EST: int = 100
L1_LR: float = 0.05
L1_SEED: int = 20261128

CAP: dt.date = dt.date(2021, 12, 31)
SPAN: tuple[dt.date, dt.date] = (dt.date(2013, 1, 1), CAP)
FC_START: dt.date = dt.date(2011, 3, 1)

N_ANCHORS_FULL: int = 28  # fi = 0..27 (2013-01-04 .. 2019-10-08)
N_QUARTERS_FULL: int = 8  # q = 0..7 (24 months; max fi = 27 + 7 = 34 <= 2021-09-30)
N_MONTHS_FULL: int = 24  # k = 1..24 (secondary view)
BOOT_DRAWS: int = 2000
BOOT_SEED: int = 20261208
MIN_DAILY_STOCKS: int = 20
Q0_TOL: float = 1e-6

# Pipeline break dates for Split B
BREAK_SH_CLOSE: dt.date = dt.date(2018, 8, 20)
BREAK_MIN_PIPE: dt.date = dt.date(2020, 1, 1)
SPLIT_2016_DATE: dt.date = dt.date(2016, 1, 1)

ARMS: tuple[str, ...] = ("expanding", "roll24m", "rank_gauss")


@dataclass(frozen=True)
class StalePaths:
    root: Path
    meta_path: Path
    x_raw_path: Path
    hist_pred_path: Path
    hist_folds_path: Path


def resolve_stale_paths(data_root: Path | None = None) -> StalePaths:
    """Resolve all STALE input paths strictly through `common.paths.quant_root()`."""
    root = Path(data_root) if data_root is not None else quant_root()
    hist_dir = root / "research_reframe" / "data" / "hist_oos"
    return StalePaths(
        root=root,
        meta_path=hist_dir / "cache" / "meta_2011_2021.parquet",
        x_raw_path=hist_dir / "cache" / "x_raw_2011_2021.npy",
        hist_pred_path=hist_dir / "preds" / "L1_expanding_M_hist.parquet",
        hist_folds_path=hist_dir / "preds" / "L1_folds.json",
    )


def assert_date_cap(dates: Any, label: str, cap: dt.date = CAP) -> None:
    """Hard date-cap guard: fail immediately if any date exceeds `2021-12-31`."""
    if isinstance(dates, dt.datetime):
        d_max = dates.date()
    elif isinstance(dates, dt.date):
        d_max = dates
    elif isinstance(dates, pl.Series):
        if dates.len() == 0:
            return
        d_max = dates.max()
        if isinstance(d_max, dt.datetime):
            d_max = d_max.date()
    else:
        arr = np.asarray(dates)
        if arr.size == 0:
            return
        if np.issubdtype(arr.dtype, np.datetime64):
            d_max = arr.astype("datetime64[D]").max().item()
        else:
            d_max = max(d.date() if isinstance(d, dt.datetime) else dt.date.fromisoformat(str(d)[:10]) for d in arr)
    if d_max > cap:
        raise AssertionError(f"DATE CAP VIOLATION in {label}: max date {d_max} > {cap}")


def make_arm_window(arm: str) -> WindowSpec:
    if arm in ("expanding", "rank_gauss"):
        return WindowSpec(name="expanding", kind="expanding", fc_start=FC_START)
    if arm == "roll24m":
        return WindowSpec(name="roll24m", kind="rolling", months=24, fc_start=FC_START)
    raise ValueError(f"Unknown arm={arm!r}; expected one of {ARMS}")


def compute_day_rank_gauss(day_X: np.ndarray, day_eligible: np.ndarray) -> np.ndarray:
    """Strictly within-day cross-sectional rank-gauss transform (NaN-preserving, zero cross-day leak).

    For each feature column j, computes average-tie ranks across eligible rows with finite values
    on this single day:
        u = (rank - 0.5) / n
        z = Phi^{-1}(u)
    Non-eligible or non-finite entries remain NaN. Single finite value maps to 0.0.
    """
    n_rows, n_cols = day_X.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
    elig_idx = np.flatnonzero(day_eligible)
    if elig_idx.size == 0:
        return out

    sub = np.asarray(day_X[elig_idx], dtype=np.float64)
    finite = np.isfinite(sub)
    counts = finite.sum(axis=0)  # (n_cols,)

    # Fast vectorized path via scipy.stats.rankdata(nan_policy='omit')
    # Only run on columns with >= 2 finite values
    ge2 = counts >= 2
    if np.any(ge2):
        sub_ge2 = np.where(finite[:, ge2], sub[:, ge2], np.nan)
        ranks = sp_stats.rankdata(sub_ge2, method="average", axis=0, nan_policy="omit")
        u = (ranks - 0.5) / counts[ge2][None, :]
        # Numerical safety clamp strictly inside (0, 1)
        u = np.clip(u, 1e-7, 1.0 - 1e-7)
        z = sp_special.ndtri(u).astype(np.float32)
        z = np.where(finite[:, ge2], z, np.nan)
        out[np.ix_(elig_idx, np.flatnonzero(ge2))] = z

    eq1 = counts == 1
    if np.any(eq1):
        for j in np.flatnonzero(eq1):
            r_pos = np.flatnonzero(finite[:, j])
            out[elig_idx[r_pos], j] = 0.0

    return out


def ensure_rank_gauss_memmap(
    X_raw: np.ndarray,
    rd: np.ndarray,
    el: np.ndarray,
    cache_path: Path,
    *,
    max_date_needed: dt.date | None = None,
) -> np.ndarray:
    """Build (once) or open a disk-backed float32 memmap of per-day cross-sectional rank-gauss features."""
    assert_date_cap(rd, "rank_gauss_input_dates")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta_sidecar = cache_path.with_suffix(".done.json")
    scope_tag = "full" if max_date_needed is None else f"upto_{max_date_needed.isoformat()}"

    if cache_path.exists() and meta_sidecar.exists():
        info = json.loads(meta_sidecar.read_text(encoding="utf-8"))
        if (
            info.get("shape") == list(X_raw.shape)
            and info.get("cap") == CAP.isoformat()
            and (info.get("scope") == "full" or info.get("scope") == scope_tag)
        ):
            print(f"[rank_gauss] Reusing existing memmap {cache_path} ({info['scope']})", flush=True)
            return np.load(cache_path, mmap_mode="r")

    t0 = time.perf_counter()
    tmp_path = cache_path.with_suffix(".tmp.npy")
    if tmp_path.exists():
        tmp_path.unlink()

    mm = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float32, shape=X_raw.shape)
    # Process strictly day-by-day (meta is date-sorted; support arbitrary order via argsort if needed)
    is_sorted = bool(np.all(rd[1:] >= rd[:-1])) if len(rd) > 1 else True
    max_d64 = np.datetime64(max_date_needed, "D") if max_date_needed is not None else np.datetime64(CAP, "D")

    if is_sorted:
        starts = np.r_[0, np.flatnonzero(rd[1:] != rd[:-1]) + 1]
        ends = np.r_[starts[1:], len(rd)]
        n_days_done = 0
        for st, en in zip(starts, ends):
            d_cur = rd[st]
            if d_cur > max_d64:
                mm[st:en] = np.nan
                continue
            mm[st:en] = compute_day_rank_gauss(X_raw[st:en], el[st:en])
            n_days_done += 1
            if n_days_done % 500 == 0:
                mm.flush()
                print(f"[rank_gauss] transformed {n_days_done} days ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        order = np.argsort(rd, kind="mergesort")
        rd_s = rd[order]
        starts = np.r_[0, np.flatnonzero(rd_s[1:] != rd_s[:-1]) + 1]
        ends = np.r_[starts[1:], len(rd_s)]
        n_days_done = 0
        for st, en in zip(starts, ends):
            idx = order[st:en]
            if rd_s[st] > max_d64:
                mm[idx] = np.nan
                continue
            mm[idx] = compute_day_rank_gauss(X_raw[idx], el[idx])
            n_days_done += 1

    mm.flush()
    del mm
    gc.collect()
    os.replace(tmp_path, cache_path)
    meta_sidecar.write_text(
        json.dumps(
            {
                "shape": list(X_raw.shape),
                "dtype": "float32",
                "cap": CAP.isoformat(),
                "scope": scope_tag,
                "days_transformed": int(n_days_done),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[rank_gauss] Built memmap {cache_path} ({n_days_done} days, {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return np.load(cache_path, mmap_mode="r")


def compute_daily_rank_ic(
    dates: np.ndarray,
    preds: np.ndarray,
    labels: np.ndarray,
    *,
    min_stocks: int = MIN_DAILY_STOCKS,
) -> dict[str, dict[str, Any]]:
    """Compute daily cross-sectional Spearman RankIC against `hold_resid5`."""
    assert_date_cap(dates, "daily_rank_ic_dates")
    valid = np.isfinite(preds) & np.isfinite(labels)
    if not np.any(valid):
        return {}
    d_v = dates[valid]
    p_v = preds[valid]
    y_v = labels[valid]

    if len(d_v) > 1 and not bool(np.all(d_v[1:] >= d_v[:-1])):
        ord_i = np.argsort(d_v, kind="mergesort")
        d_v, p_v, y_v = d_v[ord_i], p_v[ord_i], y_v[ord_i]

    starts = np.r_[0, np.flatnonzero(d_v[1:] != d_v[:-1]) + 1]
    ends = np.r_[starts[1:], len(d_v)]
    out: dict[str, dict[str, Any]] = {}
    for st, en in zip(starts, ends):
        n = int(en - st)
        if n < min_stocks:
            continue
        p_d = p_v[st:en]
        y_d = y_v[st:en]
        # Skip constant prediction or label vector
        if np.all(p_d == p_d[0]) or np.all(y_d == y_d[0]):
            continue
        r = float(sp_stats.spearmanr(p_d, y_d).statistic)
        if np.isfinite(r):
            d_iso = d_v[st].item().isoformat()
            out[d_iso] = {"ic": r, "n": n}
    return out


def align_hist_predictions(meta: pl.DataFrame, hist_pred_path: Path) -> np.ndarray:
    """Align `L1_expanding_M_hist.parquet` onto `meta` row indices, asserting <= CAP."""
    hp = pl.read_parquet(hist_pred_path, columns=["symbol", "date", "prediction"])
    assert_date_cap(hp["date"], "L1_expanding_M_hist.parquet")
    joined = (
        meta.select("symbol", "date")
        .with_row_index("_row_idx")
        .join(hp, on=["symbol", "date"], how="left")
        .sort("_row_idx")
    )
    arr = joined["prediction"].to_numpy().astype(np.float32, copy=True)
    return arr


def fit_l1_model(X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, n_jobs: int) -> Any:
    """Fit frozen L1 LightGBM regressor with exact `hist_l1.py` parity."""
    from lightgbm import LGBMRegressor

    mcs = max(200, int(round(L1_PARAMS["min_child_frac"] * len(y_tr))))
    model = LGBMRegressor(
        n_estimators=L1_N_EST,
        num_leaves=L1_PARAMS["num_leaves"],
        min_child_samples=mcs,
        learning_rate=L1_LR,
        colsample_bytree=L1_PARAMS["colsample_bytree"],
        reg_lambda=L1_PARAMS["reg_lambda"],
        n_jobs=n_jobs,
        random_state=L1_SEED,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    model.fit(X_tr, y_tr, sample_weight=w_tr)
    return model


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def run_arm_folds(
    arm: str,
    X_src: np.ndarray,
    rd: np.ndarray,
    led: np.ndarray,
    el: np.ndarray,
    y_train: np.ndarray,
    y_ok: np.ndarray,
    hold_resid5: np.ndarray,
    folds: list[RefitFold],
    *,
    anchor_fis: list[int],
    max_quarters: int,
    out_dir: Path,
    n_jobs: int,
    hist_preds: np.ndarray | None = None,
) -> dict[int, dict[str, Any]]:
    """Train & evaluate all required folds for `arm`, checkpointing every fold atomically."""
    arm_dir = out_dir / "ckpts" / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    win_spec = make_arm_window(arm)

    anchor_set = set(anchor_fis)
    if arm == "expanding":
        needed_fis = sorted(anchor_set)
    else:
        needed = set(anchor_set)
        for a in anchor_fis:
            for q in range(max_quarters):
                needed.add(a + q)
        needed_fis = sorted(needed)

    results: dict[int, dict[str, Any]] = {}
    for fi in needed_fis:
        f = folds[fi]
        assert_date_cap(f.t_k, f"{arm}_fold_{fi}_t_k")
        req_qs = list(range(max_quarters)) if fi in anchor_set else [0]
        ckpt_path = arm_dir / f"fold_{fi:02d}.json"

        if ckpt_path.exists():
            cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
            cached_qs = {int(k) for k in cached.get("daily_ic_by_q", {}).keys()}
            if set(req_qs).issubset(cached_qs):
                results[fi] = cached
                print(
                    f"[{arm}] fold {fi:02d} ({f.t_k}) loaded from checkpoint "
                    f"(n_train={cached['n_train']:,}, qs={sorted(cached_qs)})",
                    flush=True,
                )
                continue

        tf = time.perf_counter()
        tr, w = select_train_indices(rd, led, el, y_ok, f.t_k, win_spec, fc_start=FC_START)
        if len(tr) == 0:
            raise RuntimeError(f"[{arm}] fold {fi} ({f.t_k}) produced zero training rows")
        # Direct causal purge assertions
        tk_64 = np.datetime64(f.t_k, "D")
        assert np.all(led[tr] < tk_64), f"PURGE VIOLATION in {arm} fold {fi}: label_end_h5 >= {f.t_k}"
        assert_date_cap(rd[tr], f"{arm}_fold_{fi}_train_dates")

        X_tr = np.asarray(X_src[tr], dtype=np.float32)
        model = fit_l1_model(X_tr, y_train[tr], w, n_jobs=n_jobs)
        del X_tr
        gc.collect()
        fit_sec = time.perf_counter() - tf

        daily_ic_by_q: dict[str, dict[str, dict[str, Any]]] = {}
        q0_check: dict[str, Any] | None = None

        for q in req_qs:
            tf_idx = fi + q
            fq = folds[tf_idx]
            pr = select_pred_indices(rd, el, fq.t_k, fq.t_next)
            assert_date_cap(rd[pr], f"{arm}_fold_{fi}_q{q}_pred_dates")
            X_pr = np.asarray(X_src[pr], dtype=np.float32)
            pred_q = model.predict(X_pr).astype(np.float32)
            del X_pr

            if arm == "expanding" and q == 0:
                assert hist_preds is not None
                ref_q0 = hist_preds[pr]
                assert np.all(np.isfinite(ref_q0)), (
                    f"Missing hist_oos predictions at fold {fi} ({fq.t_k}): "
                    f"{int(np.sum(~np.isfinite(ref_q0)))} NaNs"
                )
                diff = np.abs(pred_q.astype(np.float64) - ref_q0.astype(np.float64))
                max_diff = float(np.max(diff))
                mean_diff = float(np.mean(diff))
                bit_eq_frac = float(np.mean(pred_q == ref_q0))
                sp_r = float(sp_stats.spearmanr(pred_q, ref_q0).statistic)
                q0_check = {
                    "n_pred": int(len(pr)),
                    "max_abs_diff": max_diff,
                    "mean_abs_diff": mean_diff,
                    "bit_equal_frac": bit_eq_frac,
                    "spearman_r": sp_r,
                    "tol": Q0_TOL,
                    "passed": bool(max_diff <= Q0_TOL),
                }
                if max_diff > Q0_TOL:
                    raise AssertionError(
                        f"q=0 BIT-EQUALITY CHECK FAILED at fold {fi} ({fq.t_k}): "
                        f"max |diff| = {max_diff:.3e} > {Q0_TOL:.1e} (spearman={sp_r:.8f})"
                    )

            daily_ic_by_q[str(q)] = compute_daily_rank_ic(rd[pr], pred_q, hold_resid5[pr])
            del pred_q

        del model
        gc.collect()
        total_sec = time.perf_counter() - tf

        payload: dict[str, Any] = {
            "arm": arm,
            "fi": int(fi),
            "t_k": f.t_k.isoformat(),
            "t_next": f.t_next.isoformat(),
            "n_train": int(len(tr)),
            "max_train_date": rd[tr].max().item().isoformat(),
            "max_train_label_end": led[tr].max().item().isoformat(),
            "fit_sec": round(fit_sec, 2),
            "total_sec": round(total_sec, 2),
            "q0_check": q0_check,
            "daily_ic_by_q": daily_ic_by_q,
        }
        _write_json_atomic(ckpt_path, payload)
        results[fi] = payload
        q0_msg = (
            f" q0_max_diff={q0_check['max_abs_diff']:.2e} bit_eq={q0_check['bit_equal_frac']:.4f}"
            if q0_check is not None
            else ""
        )
        print(
            f"[{arm}] fold {fi:02d} ({f.t_k}) n_train={len(tr):,} fit={fit_sec:.1f}s "
            f"tot={total_sec:.1f}s qs={req_qs}{q0_msg}",
            flush=True,
        )

    return results


def build_expanding_fresh_reference(
    rd: np.ndarray,
    led: np.ndarray,
    el: np.ndarray,
    y_ok: np.ndarray,
    hold_resid5: np.ndarray,
    hist_preds: np.ndarray,
    folds: list[RefitFold],
    *,
    needed_fresh_fis: list[int],
    out_dir: Path,
) -> dict[int, dict[str, Any]]:
    """Compute (or load cached) fresh daily RankIC & `n_train` for `L1_expanding_M_hist.parquet`."""
    ckpt_path = out_dir / "ckpts" / "expanding" / "hist_fresh_ref.json"
    existing: dict[str, Any] = {}
    if ckpt_path.exists():
        existing = json.loads(ckpt_path.read_text(encoding="utf-8"))

    changed = False
    for fi in needed_fresh_fis:
        key = str(fi)
        if key in existing:
            continue
        f = folds[fi]
        assert_date_cap(f.t_k, f"hist_fresh_fold_{fi}_t_k")
        tr, _ = select_train_indices(rd, led, el, y_ok, f.t_k, "expanding", fc_start=FC_START)
        pr = select_pred_indices(rd, el, f.t_k, f.t_next)
        assert_date_cap(rd[pr], f"hist_fresh_fold_{fi}_pred_dates")
        p = hist_preds[pr]
        assert np.all(np.isfinite(p)), f"Missing hist_oos predictions on fold {fi}"
        existing[key] = {
            "fi": int(fi),
            "t_k": f.t_k.isoformat(),
            "t_next": f.t_next.isoformat(),
            "n_train": int(len(tr)),
            "daily_ic": compute_daily_rank_ic(rd[pr], p, hold_resid5[pr]),
        }
        changed = True

    if changed:
        _write_json_atomic(ckpt_path, existing)
    return {int(k): v for k, v in existing.items()}


def _interp_crossing(vals: np.ndarray, threshold: float) -> float | None:
    """First q in [0, len-1] where curve crosses <= threshold via linear interpolation."""
    for q in range(1, len(vals)):
        v_prev = vals[q - 1]
        v_curr = vals[q]
        if not (np.isfinite(v_prev) and np.isfinite(v_curr)):
            continue
        if v_curr <= threshold:
            if v_prev <= threshold:
                return float(q - 1)
            denom = v_prev - v_curr
            if abs(denom) < 1e-15:
                return float(q)
            frac = (v_prev - threshold) / denom
            return float((q - 1) + np.clip(frac, 0.0, 1.0))
    return None


def _ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if np.sum(mask) < 2:
        return float("nan")
    xm = x[mask] - np.mean(x[mask])
    ym = y[mask] - np.mean(y[mask])
    denom = float(np.dot(xm, xm))
    return float(np.dot(xm, ym) / denom) if denom > 0 else float("nan")


def _origin_slope(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if np.sum(mask) < 1:
        return float("nan")
    denom = float(np.dot(x[mask], x[mask]))
    return float(np.dot(x[mask], y[mask]) / denom) if denom > 0 else float("nan")


def _covariate_ols(delta_mat: np.ndarray, log_ratio_mat: np.ndarray) -> tuple[float, float]:
    """OLS of `DeltaIC_{a,q} = b0 + b_q * q + b_N * log(N_fresh/N_frozen)` on q >= 1."""
    n_a, n_q = delta_mat.shape
    if n_q <= 1:
        return float("nan"), float("nan")
    qs = np.broadcast_to(np.arange(1, n_q, dtype=np.float64)[None, :], (n_a, n_q - 1)).ravel()
    y = delta_mat[:, 1:].ravel()
    lr = log_ratio_mat[:, 1:].ravel()
    ok = np.isfinite(y) & np.isfinite(lr)
    if int(np.sum(ok)) < 4:
        return float("nan"), float("nan")
    X = np.column_stack([np.ones(int(np.sum(ok))), qs[ok], lr[ok]])
    # Check rank (for roll24m, log_ratio may be nearly constant)
    if np.linalg.matrix_rank(X) < 3:
        return _ols_slope(qs[ok], y[ok]), float("nan")
    beta, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
    return float(beta[1]), float(beta[2])


def summarize_anchor_subset(
    delta_aq: np.ndarray,
    ic_froz_aq: np.ndarray,
    ic_fresh_aq: np.ndarray,
    ratio_aq: np.ndarray,
    anchor_indices: Sequence[int],
    *,
    boot_draws: int = BOOT_DRAWS,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Summarize ΔIC(q), context IC levels, decay slopes, crossings, and covariate OLS via anchor bootstrap."""
    idx = np.asarray(anchor_indices, dtype=np.int64)
    n_a = len(idx)
    n_q = delta_aq.shape[1]
    if n_a == 0:
        return {"n_anchors": 0, "quarters": [], "decay": {}}

    D = delta_aq[idx]  # (n_a, n_q)
    F = ic_froz_aq[idx]
    R = ic_fresh_aq[idx]
    Nrat = ratio_aq[idx]
    log_Nrat = np.log(np.maximum(Nrat, 1e-12))

    mean_d = np.nanmean(D, axis=0)
    mean_f = np.nanmean(F, axis=0)
    mean_r = np.nanmean(R, axis=0)
    mean_nrat = np.nanmean(Nrat, axis=0)

    q_all = np.arange(n_q, dtype=np.float64)
    q_pos = np.arange(1, n_q, dtype=np.float64)

    slope_q1_7 = _ols_slope(q_pos, mean_d[1:]) if n_q >= 3 else float("nan")
    slope_q0_7_origin = _origin_slope(q_all, mean_d) if n_q >= 2 else float("nan")
    cross_m005 = _interp_crossing(mean_d, -0.005)
    cross_m010 = _interp_crossing(mean_d, -0.010)
    cov_bq, cov_bn = _covariate_ols(D, log_Nrat)

    # Anchor bootstrap (B draws over the n_a anchors; never daily HAC across stitched gaps)
    rng = np.random.default_rng(seed)
    boot_d = np.empty((boot_draws, n_q), dtype=np.float64)
    boot_f = np.empty((boot_draws, n_q), dtype=np.float64)
    boot_slope_q1_7 = np.full(boot_draws, np.nan, dtype=np.float64)
    boot_slope_origin = np.full(boot_draws, np.nan, dtype=np.float64)
    boot_cross_005: list[float] = []
    boot_cross_010: list[float] = []
    boot_cov_bq = np.full(boot_draws, np.nan, dtype=np.float64)
    boot_cov_bn = np.full(boot_draws, np.nan, dtype=np.float64)

    for b in range(boot_draws):
        draw = rng.integers(0, n_a, size=n_a)
        Db = D[draw]
        Fb = F[draw]
        mb = np.nanmean(Db, axis=0)
        boot_d[b] = mb
        boot_f[b] = np.nanmean(Fb, axis=0)
        if n_q >= 3:
            boot_slope_q1_7[b] = _ols_slope(q_pos, mb[1:])
        if n_q >= 2:
            boot_slope_origin[b] = _origin_slope(q_all, mb)
        c05 = _interp_crossing(mb, -0.005)
        if c05 is not None:
            boot_cross_005.append(c05)
        c10 = _interp_crossing(mb, -0.010)
        if c10 is not None:
            boot_cross_010.append(c10)
        bq_b, bn_b = _covariate_ols(Db, log_Nrat[draw])
        boot_cov_bq[b] = bq_b
        boot_cov_bn[b] = bn_b

    def _ci(arr: np.ndarray) -> tuple[float | None, float | None, float | None]:
        fin = arr[np.isfinite(arr)]
        if fin.size == 0:
            return None, None, None
        return (
            float(np.percentile(fin, 2.5)),
            float(np.percentile(fin, 97.5)),
            float(np.std(fin, ddof=1)) if fin.size > 1 else 0.0,
        )

    quarters: list[dict[str, Any]] = []
    for q in range(n_q):
        lo, hi, se = _ci(boot_d[:, q])
        flo, fhi, _ = _ci(boot_f[:, q])
        quarters.append(
            {
                "q": int(q),
                "stale_months": int(3 * q),
                "n_anchors": int(np.sum(np.isfinite(D[:, q]))),
                "delta_ic": float(mean_d[q]) if np.isfinite(mean_d[q]) else None,
                "delta_ic_se": se,
                "delta_ic_ci95": [lo, hi],
                "ic_frozen": float(mean_f[q]) if np.isfinite(mean_f[q]) else None,
                "ic_frozen_ci95": [flo, fhi],
                "ic_fresh": float(mean_r[q]) if np.isfinite(mean_r[q]) else None,
                "n_train_ratio_mean": float(mean_nrat[q]) if np.isfinite(mean_nrat[q]) else None,
            }
        )

    s17_lo, s17_hi, s17_se = _ci(boot_slope_q1_7)
    s07_lo, s07_hi, s07_se = _ci(boot_slope_origin)
    cbq_lo, cbq_hi, _ = _ci(boot_cov_bq)
    cbn_lo, cbn_hi, _ = _ci(boot_cov_bn)

    def _cross_stats(point: float | None, draws: list[float]) -> dict[str, Any]:
        rate = len(draws) / float(boot_draws)
        arr = np.asarray(draws, dtype=np.float64)
        return {
            "q_point": round(point, 3) if point is not None else None,
            "months_point": round(point * 3.0, 2) if point is not None else None,
            "boot_cross_rate": round(rate, 4),
            "boot_q_median_if_crossed": round(float(np.median(arr)), 3) if arr.size else None,
            "boot_q_ci95_if_crossed": (
                [round(float(np.percentile(arr, 2.5)), 3), round(float(np.percentile(arr, 97.5)), 3)]
                if arr.size >= 2
                else [None, None]
            ),
        }

    return {
        "n_anchors": int(n_a),
        "boot_draws": int(boot_draws),
        "quarters": quarters,
        "decay": {
            "slope_per_q_q1_7": float(slope_q1_7) if np.isfinite(slope_q1_7) else None,
            "slope_per_q_q1_7_se": s17_se,
            "slope_per_q_q1_7_ci95": [s17_lo, s17_hi],
            "slope_per_q_origin_q0_7": float(slope_q0_7_origin) if np.isfinite(slope_q0_7_origin) else None,
            "slope_per_q_origin_q0_7_se": s07_se,
            "slope_per_q_origin_q0_7_ci95": [s07_lo, s07_hi],
            "cross_m005": _cross_stats(cross_m005, boot_cross_005),
            "cross_m010": _cross_stats(cross_m010, boot_cross_010),
            "covariate_ols_q1_7": {
                "beta_q": float(cov_bq) if np.isfinite(cov_bq) else None,
                "beta_q_ci95": [cbq_lo, cbq_hi],
                "beta_log_n_ratio": float(cov_bn) if np.isfinite(cov_bn) else None,
                "beta_log_n_ratio_ci95": [cbn_lo, cbn_hi],
            },
        },
    }


def summarize_monthly_secondary(
    delta_ak: np.ndarray,
    *,
    boot_draws: int = BOOT_DRAWS,
    seed: int = BOOT_SEED + 17,
) -> list[dict[str, Any]]:
    """Secondary monthly view k = 1..max_k with anchor-bootstrap 95% CIs."""
    n_a, n_k = delta_ak.shape
    if n_a == 0 or n_k == 0:
        return []
    rng = np.random.default_rng(seed)
    boot_m = np.empty((boot_draws, n_k), dtype=np.float64)
    for b in range(boot_draws):
        draw = rng.integers(0, n_a, size=n_a)
        boot_m[b] = np.nanmean(delta_ak[draw], axis=0)

    out: list[dict[str, Any]] = []
    for k0 in range(n_k):
        col = delta_ak[:, k0]
        fin = col[np.isfinite(col)]
        bm = boot_m[:, k0]
        bm_fin = bm[np.isfinite(bm)]
        out.append(
            {
                "k": int(k0 + 1),
                "q_bucket": int(k0 // 3),
                "n_anchors": int(fin.size),
                "delta_ic": float(np.mean(fin)) if fin.size else None,
                "delta_ic_ci95": (
                    [float(np.percentile(bm_fin, 2.5)), float(np.percentile(bm_fin, 97.5))]
                    if bm_fin.size
                    else [None, None]
                ),
            }
        )
    return out


def classify_anchor_splits(
    folds: list[RefitFold],
    anchor_fis: list[int],
    max_quarters: int,
    eval_dates_by_anchor: dict[int, list[dt.date]],
) -> dict[str, dict[str, list[int]]]:
    """Compute the 3 pre-declared anchor splits (returns local positions 0..len(anchor_fis)-1)."""
    pre_2016: list[int] = []
    post_2016: list[int] = []
    no_break: list[int] = []
    crosses_break: list[int] = []
    contains_2015: list[int] = []
    ex_2015: list[int] = []

    for pos, a in enumerate(anchor_fis):
        t_a = folds[a].t_k
        t_end_excl = folds[a + max_quarters - 1].t_next
        dates_a = eval_dates_by_anchor.get(a, [])

        # Split A: pre-2016 vs 2016+
        if t_a < SPLIT_2016_DATE:
            pre_2016.append(pos)
        else:
            post_2016.append(pos)

        # Split B: 24m window crosses 2018-08-20 (SH close) or 2020-01-01 (minute pipeline)
        crosses_sh = t_a < BREAK_SH_CLOSE < t_end_excl
        crosses_min = t_a < BREAK_MIN_PIPE < t_end_excl
        if crosses_sh or crosses_min:
            crosses_break.append(pos)
        else:
            no_break.append(pos)

        # Split C: evaluation window contains any 2015 trading day vs none
        if any(d.year == 2015 for d in dates_a):
            contains_2015.append(pos)
        else:
            ex_2015.append(pos)

    return {
        "regime_2016": {"pre_2016": pre_2016, "2016_plus": post_2016},
        "pipeline_break": {"no_break": no_break, "crosses_break": crosses_break},
        "contains_2015": {"contains_2015": contains_2015, "ex_2015": ex_2015},
    }


def assemble_arm_summary(
    arm: str,
    fold_ckpts: dict[int, dict[str, Any]],
    fresh_ref: dict[int, dict[str, Any]],
    folds: list[RefitFold],
    anchor_fis: list[int],
    max_quarters: int,
    boot_draws: int,
) -> dict[str, Any]:
    """Build anchor x quarter & anchor x month panels and compute all descriptive summaries."""
    n_a = len(anchor_fis)
    n_q = max_quarters
    n_k = 3 * max_quarters

    delta_aq = np.full((n_a, n_q), np.nan, dtype=np.float64)
    ic_froz_aq = np.full((n_a, n_q), np.nan, dtype=np.float64)
    ic_fresh_aq = np.full((n_a, n_q), np.nan, dtype=np.float64)
    ratio_aq = np.full((n_a, n_q), np.nan, dtype=np.float64)
    delta_ak = np.full((n_a, n_k), np.nan, dtype=np.float64)

    eval_dates_by_anchor: dict[int, list[dt.date]] = {}
    q0_checks: list[dict[str, Any]] = []

    for pos, a in enumerate(anchor_fis):
        ck_a = fold_ckpts[a]
        t_a = folds[a].t_k
        n_train_frozen = int(ck_a["n_train"])
        if ck_a.get("q0_check") is not None:
            q0_checks.append({"fi": int(a), "t_k": t_a.isoformat(), **ck_a["q0_check"]})

        anchor_dates: list[dt.date] = []
        month_buckets: dict[int, list[float]] = {}

        for q in range(n_q):
            fq_idx = a + q
            froz_daily = ck_a["daily_ic_by_q"][str(q)]
            if arm == "expanding":
                fresh_daily = fresh_ref[fq_idx]["daily_ic"]
                n_train_fresh = int(fresh_ref[fq_idx]["n_train"])
            else:
                fresh_daily = fold_ckpts[fq_idx]["daily_ic_by_q"]["0"]
                n_train_fresh = int(fold_ckpts[fq_idx]["n_train"])

            common_dates = sorted(set(froz_daily.keys()) & set(fresh_daily.keys()))
            if not common_dates:
                continue

            d_vals: list[float] = []
            f_vals: list[float] = []
            r_vals: list[float] = []
            for d_iso in common_dates:
                d_obj = dt.date.fromisoformat(d_iso)
                assert_date_cap(d_obj, f"{arm}_summary_date")
                anchor_dates.append(d_obj)
                ic_f = float(froz_daily[d_iso]["ic"])
                ic_r = float(fresh_daily[d_iso]["ic"])
                dif = ic_f - ic_r
                f_vals.append(ic_f)
                r_vals.append(ic_r)
                d_vals.append(dif)
                # Calendar month offset since anchor month (1-indexed: k = 1..24)
                k = (d_obj.year - t_a.year) * 12 + (d_obj.month - t_a.month) + 1
                if 1 <= k <= n_k:
                    month_buckets.setdefault(k, []).append(dif)

            delta_aq[pos, q] = float(np.mean(d_vals))
            ic_froz_aq[pos, q] = float(np.mean(f_vals))
            ic_fresh_aq[pos, q] = float(np.mean(r_vals))
            ratio_aq[pos, q] = float(n_train_fresh) / float(n_train_frozen)

        eval_dates_by_anchor[a] = anchor_dates
        for k, vals in month_buckets.items():
            delta_ak[pos, k - 1] = float(np.mean(vals))

    splits_def = classify_anchor_splits(folds, anchor_fis, max_quarters, eval_dates_by_anchor)
    full_summary = summarize_anchor_subset(
        delta_aq, ic_froz_aq, ic_fresh_aq, ratio_aq, list(range(n_a)), boot_draws=boot_draws, seed=BOOT_SEED
    )

    splits_summary: dict[str, dict[str, Any]] = {}
    for split_name, groups in splits_def.items():
        splits_summary[split_name] = {}
        for g_name, g_pos in groups.items():
            splits_summary[split_name][g_name] = {
                "anchor_fis": [int(anchor_fis[p]) for p in g_pos],
                "anchor_dates": [folds[anchor_fis[p]].t_k.isoformat() for p in g_pos],
                **summarize_anchor_subset(
                    delta_aq,
                    ic_froz_aq,
                    ic_fresh_aq,
                    ratio_aq,
                    g_pos,
                    boot_draws=boot_draws,
                    seed=BOOT_SEED + abs(hash((arm, split_name, g_name))) % 10000,
                ),
            }

    monthly_sec = summarize_monthly_secondary(delta_ak, boot_draws=boot_draws, seed=BOOT_SEED + 99)

    return {
        "arm": arm,
        "window_spec": make_arm_window(arm).name,
        "n_anchors": n_a,
        "max_quarters": n_q,
        "full": full_summary,
        "splits": splits_summary,
        "monthly_secondary": monthly_sec,
        "q0_bit_equality_checks": q0_checks,
    }


def _fmt(v: float | None, nd: int = 5, signed: bool = True) -> str:
    if v is None or not np.isfinite(v):
        return "n/a"
    return f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"


def render_report(summary: dict[str, Any]) -> str:
    """Render descriptive Markdown report `REPORT_STALE.md` (leads with ΔIC; zero portfolio returns)."""
    meta_info = summary["meta"]
    is_smoke = bool(meta_info["is_smoke"])
    lines: list[str] = [
        "# L7 STALE (I068 / E057): Model Staleness Curve — Descriptive Report"
        + (" [SMOKE RUN]" if is_smoke else ""),
        "",
        f"- **Generated:** `{meta_info['generated_at']}`",
        f"- **Spec:** `L7_STALE_SYNTHESIS_v0.2.md` (supersedes v0.1); **Descriptive only** (no pass/fail gate, no portfolio returns, no selection for other studies).",
        f"- **Hard date cap:** `<= {CAP.isoformat()}` (asserted on every input, fold, prediction slice, and daily IC).",
        f"- **Refit cadence confirmed (v0.2 item 6):** `L1_expanding_M_hist.parquet` is strictly **quarterly** (`step=\"quarterly\"`, `{meta_info['hist_folds_count']}` folds `2013-01-04..2021-10-08`, `fc_start=2011-03-01`, `L1` frozen LightGBM).",
        f"- **Anchors & horizon:** `{meta_info['n_anchors']}` quarterly anchors (`{meta_info['anchor_span']}`), `{meta_info['max_quarters']}` quarterly buckets `q = 0..{meta_info['max_quarters'] - 1}`, anchor bootstrap `B = {meta_info['boot_draws']}`.",
        "",
        "## 1. q = 0 Bit-Equality Verification (`expanding` vs `L1_expanding_M_hist.parquet`)",
        "",
    ]

    q0_list = summary["arms"].get("expanding", {}).get("q0_bit_equality_checks", [])
    if q0_list:
        max_all = max(c["max_abs_diff"] for c in q0_list)
        min_bit = min(c["bit_equal_frac"] for c in q0_list)
        min_sp = min(c["spearman_r"] for c in q0_list)
        n_pass = sum(1 for c in q0_list if c["passed"])
        lines.append(
            f"- Checked `{len(q0_list)}` anchors: **{n_pass}/{len(q0_list)} passed** (`tol = {Q0_TOL:.1e}`), "
            f"`max |diff| = {max_all:.3e}`, `min bit_equal_frac = {min_bit:.6f}`, `min spearman_r = {min_sp:.8f}`."
        )
    else:
        lines.append("- `expanding` arm not run in this invocation.")
    lines.append("")

    lines.extend(
        [
            "## 2. Primary Estimand: Quarterly Staleness Curves `ΔIC(q) = IC_frozen(q) - IC_fresh(q)`",
            "",
            "> Primary estimand is paired daily `ΔIC(q)` with anchor-bootstrap 95% CIs (`B = 2,000` draws over anchors). "
            "`IC_frozen(q)` and `IC_fresh(q)` levels are shown only as context (regime-mixed); per-year IC tables are intentionally omitted.",
            "",
        ]
    )

    for arm in ARMS:
        if arm not in summary["arms"]:
            continue
        a_res = summary["arms"][arm]
        lines.extend(
            [
                f"### 2.{ARMS.index(arm) + 1} Arm: `{arm}`",
                "",
                "| q | Stale (m) | Anchors | ΔIC(q) | Boot SE | 95% CI | N_fresh / N_frozen | IC_frozen (ctx) | IC_fresh (ctx) |",
                "|---:|---:|---:|---:|---:|---|---:|---:|---:|",
            ]
        )
        for row in a_res["full"]["quarters"]:
            lo, hi = row["delta_ic_ci95"]
            ci_s = f"[{_fmt(lo)}, {_fmt(hi)}]" if lo is not None else "n/a"
            lines.append(
                f"| {row['q']} | {row['stale_months']} | {row['n_anchors']} | "
                f"{_fmt(row['delta_ic'])} | {_fmt(row['delta_ic_se'], signed=False)} | {ci_s} | "
                f"{_fmt(row['n_train_ratio_mean'], nd=3, signed=False)} | "
                f"{_fmt(row['ic_frozen'], signed=False)} | {_fmt(row['ic_fresh'], signed=False)} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 3. Decay Summaries & Sample-Size Covariate Decomposition",
            "",
            "| Arm | Slope/q (q=1..7) | 95% CI | Origin Slope/q (q=0..7) | Cross -0.005 (q / boot%) | Cross -0.010 (q / boot%) | Cov OLS β_q | Cov OLS β_log(N_r) |",
            "|---|---:|---|---:|---|---|---:|---:|",
        ]
    )
    for arm in ARMS:
        if arm not in summary["arms"]:
            continue
        dec = summary["arms"][arm]["full"]["decay"]
        s17_lo, s17_hi = dec["slope_per_q_q1_7_ci95"]
        s17_ci = f"[{_fmt(s17_lo)}, {_fmt(s17_hi)}]" if s17_lo is not None else "n/a"
        c05 = dec["cross_m005"]
        c10 = dec["cross_m010"]
        c05_s = f"{'>7' if c05['q_point'] is None else c05['q_point']} ({c05['boot_cross_rate']*100:.1f}%)"
        c10_s = f"{'>7' if c10['q_point'] is None else c10['q_point']} ({c10['boot_cross_rate']*100:.1f}%)"
        cov = dec["covariate_ols_q1_7"]
        lines.append(
            f"| `{arm}` | {_fmt(dec['slope_per_q_q1_7'])} | {s17_ci} | "
            f"{_fmt(dec['slope_per_q_origin_q0_7'])} | {c05_s} | {c10_s} | "
            f"{_fmt(cov['beta_q'])} | {_fmt(cov['beta_log_n_ratio'])} |"
        )
    lines.append("")

    lines.extend(["## 4. Three Pre-Declared Anchor Splits", ""])
    split_titles = {
        "regime_2016": "Split A: Pre-2016 vs 2016+",
        "pipeline_break": "Split B: Pipeline-Break Crossing (2018-08-20 SH Close / 2020-01-01 Minute) vs Clean",
        "contains_2015": "Split C: Evaluation Window Contains 2015 vs Ex-2015",
    }
    for sp_key, sp_title in split_titles.items():
        lines.extend(
            [
                f"### {sp_title}",
                "",
                "| Arm | Group | Anchors | ΔIC(q=1) | ΔIC(q=4, 12m) | ΔIC(q=7, 21m) | Slope/q (q=1..7) | Cross -0.005 | Cross -0.010 |",
                "|---|---|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for arm in ARMS:
            if arm not in summary["arms"]:
                continue
            sp = summary["arms"][arm]["splits"].get(sp_key, {})
            for g_name, g_res in sp.items():
                qs = {r["q"]: r["delta_ic"] for r in g_res.get("quarters", [])}
                dec = g_res.get("decay", {})
                c05 = dec.get("cross_m005", {}).get("q_point")
                c10 = dec.get("cross_m010", {}).get("q_point")
                lines.append(
                    f"| `{arm}` | `{g_name}` | {g_res['n_anchors']} | "
                    f"{_fmt(qs.get(1))} | {_fmt(qs.get(4))} | {_fmt(qs.get(7))} | "
                    f"{_fmt(dec.get('slope_per_q_q1_7'))} | "
                    f"{'>7' if c05 is None else c05} | {'>7' if c10 is None else c10} |"
                )
        lines.append("")

    lines.extend(
        [
            "## 5. Secondary View: Monthly Buckets `k = 1..24`",
            "",
            "> Secondary descriptive view only. Against a quarterly fresh reference, `k = 1..3` has age gap `0` by construction "
            "and monthly buckets alias the 3-month calendar cycle; use Section 2 (`q = 0..7`) for inference.",
            "",
            "| k (m) | q | expanding ΔIC(k) | roll24m ΔIC(k) | rank_gauss ΔIC(k) |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    max_k = max(
        (len(summary["arms"][arm]["monthly_secondary"]) for arm in ARMS if arm in summary["arms"]),
        default=0,
    )
    for k0 in range(max_k):
        vals = []
        for arm in ARMS:
            if arm in summary["arms"] and k0 < len(summary["arms"][arm]["monthly_secondary"]):
                vals.append(_fmt(summary["arms"][arm]["monthly_secondary"][k0]["delta_ic"]))
            else:
                vals.append("n/a")
        lines.append(f"| {k0 + 1} | {k0 // 3} | {vals[0]} | {vals[1]} | {vals[2]} |")
    lines.append("")
    return "\n".join(lines)


def parse_anchors(spec: str | None) -> list[int]:
    if not spec:
        return list(range(N_ANCHORS_FULL))
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    uniq = sorted(set(out))
    if any(a < 0 or a >= N_ANCHORS_FULL for a in uniq):
        raise ValueError(f"Anchor indices must be in [0, {N_ANCHORS_FULL - 1}], got {uniq}")
    return uniq


def run_study(
    *,
    output_dir: Path,
    data_root: Path | None = None,
    arms: Sequence[str] = ARMS,
    anchor_fis: list[int] | None = None,
    max_quarters: int = N_QUARTERS_FULL,
    n_jobs: int = _DEFAULT_THREADS,
    boot_draws: int = BOOT_DRAWS,
) -> dict[str, Any]:
    """Execute the portable STALE study end-to-end with per-fold checkpointing."""
    t_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = resolve_stale_paths(data_root)
    anchor_list = anchor_fis if anchor_fis is not None else list(range(N_ANCHORS_FULL))
    if max_quarters < 1 or max_quarters > N_QUARTERS_FULL:
        raise ValueError(f"max_quarters must be in [1, {N_QUARTERS_FULL}], got {max_quarters}")

    # Verify refit cadence metadata from L1_folds.json (spec item 6)
    hist_folds_meta = json.loads(paths.hist_folds_path.read_text(encoding="utf-8"))
    assert hist_folds_meta.get("step") == "quarterly", (
        f"Expected quarterly step in L1_folds.json, got {hist_folds_meta.get('step')!r}"
    )

    # Load compact meta columns only & assert hard date cap <= 2021-12-31
    meta = pl.read_parquet(
        paths.meta_path,
        columns=["symbol", "date", "eligible", "hold_resid5", "y_rank5", "label_end_h5"],
    )
    assert_date_cap(meta["date"], "meta_2011_2021.parquet")

    X_raw = np.load(paths.x_raw_path, mmap_mode="r")
    assert X_raw.shape == (meta.height, 89), f"Unexpected x_raw shape {X_raw.shape} vs meta height {meta.height}"

    rd = meta["date"].to_numpy().astype("datetime64[D]")
    led = meta["label_end_h5"].to_numpy().astype("datetime64[D]")
    el = meta["eligible"].to_numpy().astype(bool)
    y_train = meta["y_rank5"].to_numpy().astype(np.float32)
    hold_resid5 = meta["hold_resid5"].to_numpy().astype(np.float32)
    y_ok = np.isfinite(y_train) & np.isfinite(hold_resid5)

    folds = build_refit_schedule(np.unique(rd), *SPAN, step="quarterly")
    assert len(folds) == len(hist_folds_meta["folds"]), (
        f"Fold count mismatch: {len(folds)} vs {len(hist_folds_meta['folds'])}"
    )
    for f, hf in zip(folds, hist_folds_meta["folds"]):
        assert f.t_k.isoformat() == hf["t_k"], f"Fold boundary mismatch at {f.step_idx}: {f.t_k} vs {hf['t_k']}"
    assert_date_cap([f.t_k for f in folds], "refit_schedule_t_k")

    # Align L1_expanding_M_hist predictions only if expanding arm requested
    hist_preds: np.ndarray | None = None
    expanding_fresh_ref: dict[int, dict[str, Any]] = {}
    if "expanding" in arms:
        hist_preds = align_hist_predictions(meta, paths.hist_pred_path)
        needed_fresh = sorted({a + q for a in anchor_list for q in range(max_quarters)})
        expanding_fresh_ref = build_expanding_fresh_reference(
            rd,
            led,
            el,
            y_ok,
            hold_resid5,
            hist_preds,
            folds,
            needed_fresh_fis=needed_fresh,
            out_dir=output_dir,
        )

    del meta
    gc.collect()

    arm_summaries: dict[str, Any] = {}
    for arm in arms:
        if arm == "rank_gauss":
            is_partial = len(anchor_list) < N_ANCHORS_FULL or max_quarters < N_QUARTERS_FULL
            max_fi_needed = max(a + max_quarters - 1 for a in anchor_list)
            max_date_needed = (
                min(CAP, folds[max_fi_needed].t_next - dt.timedelta(days=1)) if is_partial else None
            )
            X_src = ensure_rank_gauss_memmap(
                X_raw,
                rd,
                el,
                output_dir / "_cache" / "x_rankgauss_2011_2021.npy",
                max_date_needed=max_date_needed,
            )
        else:
            X_src = X_raw

        ckpts = run_arm_folds(
            arm,
            X_src,
            rd,
            led,
            el,
            y_train,
            y_ok,
            hold_resid5,
            folds,
            anchor_fis=anchor_list,
            max_quarters=max_quarters,
            out_dir=output_dir,
            n_jobs=n_jobs,
            hist_preds=hist_preds if arm == "expanding" else None,
        )
        arm_summaries[arm] = assemble_arm_summary(
            arm,
            ckpts,
            expanding_fresh_ref if arm == "expanding" else {},
            folds,
            anchor_list,
            max_quarters,
            boot_draws=boot_draws,
        )
        if arm == "rank_gauss":
            del X_src
            gc.collect()

    is_smoke = len(anchor_list) < N_ANCHORS_FULL or max_quarters < N_QUARTERS_FULL
    summary: dict[str, Any] = {
        "meta": {
            "experiment_id": "E057",
            "idea_id": "I068",
            "descriptive_only": True,
            "portfolio_returns_computed": False,
            "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "cap_date": CAP.isoformat(),
            "fc_start": FC_START.isoformat(),
            "hist_folds_step": hist_folds_meta["step"],
            "hist_folds_count": len(folds),
            "n_anchors": len(anchor_list),
            "anchor_fis": anchor_list,
            "anchor_span": f"{folds[anchor_list[0]].t_k.isoformat()}..{folds[anchor_list[-1]].t_k.isoformat()}",
            "max_quarters": max_quarters,
            "boot_draws": boot_draws,
            "n_jobs": n_jobs,
            "is_smoke": is_smoke,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        },
        "arms": arm_summaries,
    }

    _write_json_atomic(output_dir / "stale_summary.json", summary)
    report_md = render_report(summary)
    (output_dir / "REPORT_STALE.md").write_text(report_md, encoding="utf-8")
    print(
        f"[STALE] DONE in {summary['meta']['elapsed_sec']:.1f}s -> {output_dir / 'REPORT_STALE.md'}",
        flush=True,
    )
    return summary


def _discover_arm_ckpts(
    output_dir: Path,
    arm: str,
    shard_dirs: Sequence[Path] = (),
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    """Discover all `ckpts/<arm>/fold_*.json` (and `hist_fresh_ref.json` for expanding) across
    `output_dir`, any collected `output_dir/_kaggle/**` shard trees, and explicit `shard_dirs`."""
    roots: list[Path] = [output_dir, *[Path(d) for d in shard_dirs]]
    arm_dirs: list[Path] = []
    seen_dirs: set[Path] = set()
    for r in roots:
        if not r.exists():
            continue
        direct = r / "ckpts" / arm
        if direct.is_dir() and direct.resolve() not in seen_dirs:
            seen_dirs.add(direct.resolve())
            arm_dirs.append(direct)
        for cand in sorted(r.rglob(f"ckpts/{arm}")):
            if cand.is_dir() and cand.resolve() not in seen_dirs:
                seen_dirs.add(cand.resolve())
                arm_dirs.append(cand)

    fold_ckpts: dict[int, dict[str, Any]] = {}
    fresh_ref: dict[int, dict[str, Any]] = {}
    for ad in arm_dirs:
        for fp in sorted(ad.glob("fold_*.json")):
            payload = json.loads(fp.read_text(encoding="utf-8"))
            fi = int(payload["fi"])
            prev = fold_ckpts.get(fi)
            if prev is None or len(payload.get("daily_ic_by_q", {})) >= len(prev.get("daily_ic_by_q", {})):
                fold_ckpts[fi] = payload
        hp = ad / "hist_fresh_ref.json"
        if hp.exists():
            raw_h = json.loads(hp.read_text(encoding="utf-8"))
            for k, v in raw_h.items():
                fresh_ref[int(k)] = v
    return fold_ckpts, fresh_ref


def aggregate_from_checkpoints(
    *,
    output_dir: Path,
    data_root: Path | None = None,
    arms: Sequence[str] = ARMS,
    anchor_fis: list[int] | None = None,
    max_quarters: int = N_QUARTERS_FULL,
    boot_draws: int = BOOT_DRAWS,
    shard_dirs: Sequence[Path] = (),
) -> dict[str, Any]:
    """Build `stale_summary.json` and `REPORT_STALE.md` purely from existing `ckpts/<arm>/` without fitting."""
    t_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = resolve_stale_paths(data_root)
    anchor_list = anchor_fis if anchor_fis is not None else list(range(N_ANCHORS_FULL))
    if max_quarters < 1 or max_quarters > N_QUARTERS_FULL:
        raise ValueError(f"max_quarters must be in [1, {N_QUARTERS_FULL}], got {max_quarters}")

    # Load fold schedule from lightweight L1_folds.json (5 KB) if present, else reconstruct from ckpts
    folds: list[RefitFold] = []
    hist_folds_step = "quarterly"
    if paths.hist_folds_path.exists():
        hist_folds_meta = json.loads(paths.hist_folds_path.read_text(encoding="utf-8"))
        hist_folds_step = str(hist_folds_meta.get("step", "quarterly"))
        assert hist_folds_step == "quarterly", f"Expected quarterly step in L1_folds.json, got {hist_folds_step!r}"
        for hf in hist_folds_meta["folds"]:
            fi = int(hf["fi"])
            tk = dt.date.fromisoformat(hf["t_k"])
            tn = dt.date.fromisoformat(hf["t_next"])
            assert_date_cap(tk, f"agg_fold_{fi}_t_k")
            folds.append(RefitFold(step_idx=fi, t_k=tk, t_next=tn, label=f"quarterly_{fi:03d}_{tk.isoformat()}"))

    # Discover checkpoints for each requested arm
    discovered_ckpts: dict[str, dict[int, dict[str, Any]]] = {}
    expanding_fresh_ref: dict[int, dict[str, Any]] = {}
    for arm in arms:
        ckpts, fresh = _discover_arm_ckpts(output_dir, arm, shard_dirs=shard_dirs)
        discovered_ckpts[arm] = ckpts
        if arm == "expanding":
            expanding_fresh_ref = fresh

    if not folds:
        # Reconstruct minimal RefitFold map from checkpoints (used in synthetic unit tests without L1_folds.json)
        by_fi: dict[int, tuple[dt.date, dt.date]] = {}
        for ckpts in discovered_ckpts.values():
            for fi, pay in ckpts.items():
                by_fi[fi] = (dt.date.fromisoformat(pay["t_k"]), dt.date.fromisoformat(pay["t_next"]))
        for fi, pay in expanding_fresh_ref.items():
            by_fi[fi] = (dt.date.fromisoformat(pay["t_k"]), dt.date.fromisoformat(pay["t_next"]))
        if not by_fi:
            raise FileNotFoundError(f"No fold checkpoints found under {output_dir}")
        max_fi = max(by_fi)
        for fi in range(max_fi + 1):
            if fi not in by_fi:
                raise FileNotFoundError(f"Missing fold {fi} metadata across checkpoints under {output_dir}")
            tk, tn = by_fi[fi]
            assert_date_cap(tk, f"agg_ckpt_fold_{fi}_t_k")
            folds.append(RefitFold(step_idx=fi, t_k=tk, t_next=tn, label=f"quarterly_{fi:03d}_{tk.isoformat()}"))

    # Verify completeness and assemble each arm
    arm_summaries: dict[str, Any] = {}
    for arm in arms:
        ckpts = discovered_ckpts[arm]
        missing_anchors = [a for a in anchor_list if a not in ckpts]
        if missing_anchors:
            raise FileNotFoundError(f"[{arm}] Missing anchor fold checkpoints: {missing_anchors}")
        if arm == "expanding":
            need_fresh = sorted({a + q for a in anchor_list for q in range(max_quarters)})
            missing_fresh = [fi for fi in need_fresh if fi not in expanding_fresh_ref]
            if missing_fresh:
                raise FileNotFoundError(f"[expanding] Missing hist_fresh_ref entries for folds: {missing_fresh}")
        else:
            need_all = sorted({a + q for a in anchor_list for q in range(max_quarters)})
            missing_all = [fi for fi in need_all if fi not in ckpts]
            if missing_all:
                raise FileNotFoundError(f"[{arm}] Missing fold checkpoints: {missing_all}")

        arm_summaries[arm] = assemble_arm_summary(
            arm,
            ckpts,
            expanding_fresh_ref if arm == "expanding" else {},
            folds,
            anchor_list,
            max_quarters,
            boot_draws=boot_draws,
        )

    is_smoke = len(anchor_list) < N_ANCHORS_FULL or max_quarters < N_QUARTERS_FULL
    summary: dict[str, Any] = {
        "meta": {
            "experiment_id": "E057",
            "idea_id": "I068",
            "descriptive_only": True,
            "portfolio_returns_computed": False,
            "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "cap_date": CAP.isoformat(),
            "fc_start": FC_START.isoformat(),
            "hist_folds_step": hist_folds_step,
            "hist_folds_count": len(folds),
            "n_anchors": len(anchor_list),
            "anchor_fis": anchor_list,
            "anchor_span": f"{folds[anchor_list[0]].t_k.isoformat()}..{folds[anchor_list[-1]].t_k.isoformat()}",
            "max_quarters": max_quarters,
            "boot_draws": boot_draws,
            "n_jobs": 0,
            "is_smoke": is_smoke,
            "aggregate_only": True,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        },
        "arms": arm_summaries,
    }
    _write_json_atomic(output_dir / "stale_summary.json", summary)
    report_md = render_report(summary)
    (output_dir / "REPORT_STALE.md").write_text(report_md, encoding="utf-8")
    print(
        f"[STALE aggregate-only] DONE in {summary['meta']['elapsed_sec']:.2f}s -> {output_dir / 'REPORT_STALE.md'}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="L7 STALE (I068 / E057): Model Staleness Curve (Descriptive Only)")
    ap.add_argument("--output-dir", type=Path, required=True, help="Directory for checkpoints, summary JSON, and report")
    ap.add_argument("--data-root", type=Path, default=None, help="Override QUANT_DATA_ROOT")
    ap.add_argument(
        "--arms",
        type=str,
        default="expanding,roll24m,rank_gauss",
        help="Comma-separated arms from {expanding,roll24m,rank_gauss}",
    )
    ap.add_argument("--anchors", type=str, default=None, help="Anchor fold indices (e.g. '0' or '0-27'); default all 28")
    ap.add_argument("--max-quarters", type=int, default=N_QUARTERS_FULL, help="Quarters per anchor (1..8, default 8)")
    ap.add_argument("--n-jobs", type=int, default=_DEFAULT_THREADS, help="LightGBM/CPU thread cap")
    ap.add_argument("--boot-draws", type=int, default=BOOT_DRAWS, help="Anchor bootstrap draws (default 2000)")
    ap.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Build stale_summary.json and REPORT_STALE.md from existing ckpts/<arm>/ without fitting.",
    )
    ap.add_argument(
        "--shard-dirs",
        type=Path,
        nargs="*",
        default=(),
        help="Optional extra shard directories containing ckpts/<arm>/ (in addition to --output-dir).",
    )
    args = ap.parse_args()

    _configure_thread_env(args.n_jobs)
    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    for a in arms:
        if a not in ARMS:
            raise ValueError(f"Unknown arm {a!r}; expected subset of {ARMS}")

    if args.aggregate_only:
        aggregate_from_checkpoints(
            output_dir=args.output_dir,
            data_root=args.data_root,
            arms=arms,
            anchor_fis=parse_anchors(args.anchors),
            max_quarters=args.max_quarters,
            boot_draws=args.boot_draws,
            shard_dirs=args.shard_dirs,
        )
        return

    run_study(
        output_dir=args.output_dir,
        data_root=args.data_root,
        arms=arms,
        anchor_fis=parse_anchors(args.anchors),
        max_quarters=args.max_quarters,
        n_jobs=args.n_jobs,
        boot_draws=args.boot_draws,
    )


if __name__ == "__main__":
    main()

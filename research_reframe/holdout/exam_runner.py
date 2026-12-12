"""One-use, frozen-protocol exam runner for the 2025-01-01..2026-09-30 V1 exam.

Spec: `research_reframe/l7_design/L7_V1_CONVERGE_SYNTHESIS_v0.2.md` §5.
- Strictly scoped to `[2025-01-01, 2026-10-01)` in `--exam` mode (leaves `gatekeeper.py`
  untouched for `>= 2026-10-01`).
- Refuses to read or score any date `>= 2025-01-01` unless BOTH:
    1. `--exam` is explicitly passed; AND
    2. `--prereg-sha256` matches an architect-signed frozen registration in `attempts.jsonl`
       whose `runner_sha256` matches `file_sha256(__file__)` and `prereg_sha256` matches the
       frozen prereg file.
- Dry-run mode (`--dry-run`) is strictly capped at `<= 2024-12-31` and exercises the exact same
  monthly refit-inside-run, `exec_v2` uniform V1 lenses (`canonical`, `vwap5`, `nearlimit50`),
  `common.stats` metrics, SHA-256 input manifests, one-use lock, and `ledger.core.Chain`
  machinery on 2022–2024.
- Import performs no I/O.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as sp_stats

from research_reframe.common.config import (
    HARD_CUTOFF_DATE,
    HOLDOUT_CUTOFF_DATE,
    MAX_ALLOWED_DATE,
    RESEARCH_POLICY,
    WindowPolicy,
    assert_policy_date,
)
from research_reframe.common.exec_v2 import (
    ExecV2Config,
    make_v1_lens_configs,
    run_exec_v2_ledger,
)
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.common.matched_null import (
    MIN_EXAM_NULL_DRAWS,
    build_ew_size_matched_net,
    build_pit_float_mcap_array,
    compute_a3_power_statement,
    matched_null_sha256,
    precompute_strata_plan,
    run_matched_random_null,
)
from research_reframe.common.report import TRADING_DAYS_PER_YEAR_CN
from research_reframe.common.stats import (
    cdar_95,
    mde_80,
    newey_west_mean,
    top_decile_ic,
    topM_book_excess,
    ulcer_index,
)
from research_reframe.common.walkforward import (
    RefitFold,
    build_refit_schedule,
    select_pred_indices,
    select_train_indices,
)
from research_reframe.ledger.core import Chain, canonical, exclusive, file_sha256

EXAM_START: dt.date = dt.date(2025, 1, 1)
EXAM_END_EXCL: dt.date = dt.date(2026, 10, 1)
DRY_RUN_MAX_DATE: dt.date = dt.date(2024, 12, 31)
ROOT: Path = Path(__file__).resolve().parents[2]

# Row & byte budgets large enough for ~2.5M daily rows + 1m VWAP5 inputs (Opus 1, Gemini 2)
MAX_DAILY_ROWS_EXAM: int = 5_000_000
MAX_INPUT_BYTES_EXAM: int = 8 * 1024**3  # 8 GiB total across daily + 1m VWAP5 inputs


def runner_sha256() -> str:
    """Return SHA-256 hex digest of this exam_runner.py source file."""
    return file_sha256(Path(__file__).resolve())


def build_input_manifest(paths: Sequence[Path], *, root: Path = ROOT) -> dict[str, dict[str, Any]]:
    """Compute SHA-256 + byte-size manifest of input files (reads raw bytes/metadata only, never parses values)."""
    root_r = Path(root).resolve()
    manifest: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for p in paths:
        rp = Path(p).resolve()
        if not rp.exists():
            raise FileNotFoundError(f"Missing manifest input: {rp}")
        size = int(rp.stat().st_size)
        total_bytes += size
        if total_bytes > MAX_INPUT_BYTES_EXAM:
            raise ValueError(f"Input byte budget exceeded: {total_bytes} > {MAX_INPUT_BYTES_EXAM}")
        rel = str(rp.relative_to(root_r)).replace("\\", "/") if rp.is_relative_to(root_r) else str(rp)
        manifest[rel] = {
            "sha256": file_sha256(rp),
            "size_bytes": size,
        }
    return manifest


def verify_exam_authorization(
    *,
    exam_flag: bool,
    prereg_sha256: str | None,
    prereg_file: Path | None,
    protocol_id: str,
    attempts_path: Path,
) -> dict[str, Any]:
    """Fail-closed authorization gate for any date >= 2025-01-01."""
    if not exam_flag:
        raise PermissionError("Refusing to run on >= 2025-01-01 without explicit --exam flag")
    if not prereg_sha256 or len(prereg_sha256) != 64 or any(c not in "0123456789abcdef" for c in prereg_sha256):
        raise PermissionError("Refusing to run --exam without valid 64-hex architect-signed --prereg-sha256")
    if prereg_file is None or not Path(prereg_file).exists():
        raise PermissionError("Refusing to run --exam without existing frozen prereg file")
    actual_prereg_sha = file_sha256(Path(prereg_file).resolve())
    if actual_prereg_sha != prereg_sha256:
        raise PermissionError(f"Prereg SHA-256 mismatch: file={actual_prereg_sha} != arg={prereg_sha256}")
    if not attempts_path.exists():
        raise PermissionError(f"Missing attempts ledger: {attempts_path}")

    my_sha = runner_sha256()
    regs = [
        json.loads(line)
        for line in attempts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    matches = [
        r
        for r in regs
        if r.get("status") == "frozen"
        and r.get("architect_signed") is True
        and r.get("protocol_id") == protocol_id
        and r.get("prereg_sha256") == prereg_sha256
        and r.get("runner_sha256") == my_sha
    ]
    if len(matches) != 1:
        raise PermissionError(
            f"Exam authorization failed: expected exactly 1 architect-signed frozen registration "
            f"for protocol_id={protocol_id!r}, prereg_sha256={prereg_sha256[:12]}..., "
            f"runner_sha256={my_sha[:12]}... (found {len(matches)})"
        )
    return matches[0]


def validate_date_window(
    dates: Sequence[dt.date] | np.ndarray,
    *,
    exam_mode: bool,
) -> tuple[dt.date, dt.date]:
    """Enforce strict date boundaries for dry-run (`<= 2024-12-31`) vs exam (`[2025-01-01, 2026-10-01)`)."""
    if len(dates) == 0:
        raise ValueError("Empty date array")
    d_py = [
        d.date() if isinstance(d, dt.datetime) else (pd.Timestamp(d).date() if not isinstance(d, dt.date) else d)
        for d in dates
    ]
    d_min, d_max = min(d_py), max(d_py)
    if not exam_mode:
        if d_max > DRY_RUN_MAX_DATE:
            raise PermissionError(
                f"Dry-run date boundary violation: max date {d_max} > {DRY_RUN_MAX_DATE}. "
                f"Use --exam with an architect-signed prereg hash for 2025-01..2026-09."
            )
    else:
        if d_max >= EXAM_END_EXCL:
            raise PermissionError(
                f"Exam date boundary violation: max date {d_max} >= {EXAM_END_EXCL} (use gatekeeper.py for >= 2026-10-01)."
            )
        if d_min < EXAM_START:
            raise ValueError(f"Exam scored window starts before {EXAM_START}: {d_min}")
    return d_min, d_max


def compute_target_vol_overlay(
    daily_returns: np.ndarray,
    *,
    vol_window: int = 20,
    target_window: int = 726,  # ~3 trading years
) -> dict[str, Any]:
    """Pre-declared descriptive Target-Vol overlay (§5 item 1):
    `exposure_t = min(1.0, sigma_target / sigma_hat_{t-1})`, compared against `Const(e_bar)`.
    """
    r = np.asarray(daily_returns, dtype=np.float64)
    n = len(r)
    if n < vol_window + 5:
        return {"n_days": int(n), "mean_exposure": float("nan")}
    # Causal 20d realized vol using returns strictly up to t-1
    s = pd.Series(r)
    sig_hat = s.rolling(vol_window, min_periods=vol_window).std(ddof=1).shift(1).to_numpy()
    sig_tgt = (
        pd.Series(sig_hat)
        .rolling(target_window, min_periods=max(vol_window, 60))
        .median()
        .to_numpy()
    )
    exp = np.ones(n, dtype=np.float64)
    valid = np.isfinite(sig_hat) & np.isfinite(sig_tgt) & (sig_hat > 1e-12)
    exp[valid] = np.minimum(1.0, sig_tgt[valid] / sig_hat[valid])
    r_dyn = exp * r
    e_bar = float(np.mean(exp))
    r_const = e_bar * r
    ex = topM_book_excess(r_dyn, r_const, lag=10)
    return {
        "n_days": int(n),
        "mean_exposure": round(e_bar, 4),
        "ann_logg_dyn": round(ex["ann_logg_book"], 6),
        "ann_logg_const_ebar": round(ex["ann_logg_bench"], 6),
        "ann_delta_logg": round(ex["ann_delta_logg"], 6),
        "hac_t": round(ex["hac_t"], 4),
        "ulcer_dyn": round(ex["ulcer_book"], 5),
        "ulcer_const_ebar": round(ex["ulcer_bench"], 5),
        "cdar95_dyn": round(ex["cdar95_book"], 5),
    }


def compute_adaptivity_metrics(
    book_returns: np.ndarray,
    q1_returns: np.ndarray,
    csi300_returns: np.ndarray,
) -> dict[str, Any]:
    """Pre-declared descriptive adaptivity metrics (§5 item 2):
    - Post-switch curve (d1-5, d6-20, d21-60) after Q1-vs-CSI300 20d excess crosses -1.5 sigma;
    - Worst-quadrant floor over ex-ante (micro-cap strong/weak x vol high/low).
    """
    rb = np.asarray(book_returns, dtype=np.float64)
    rq = np.asarray(q1_returns, dtype=np.float64)
    rc = np.asarray(csi300_returns, dtype=np.float64)
    n = min(len(rb), len(rq), len(rc))
    if n < 80:
        return {"n_days": int(n), "n_switches": 0}
    rb, rq, rc = rb[:n], rq[:n], rc[:n]
    ex20 = pd.Series(rq - rc).rolling(20, min_periods=20).sum().to_numpy()
    mu_ex = pd.Series(ex20).expanding(min_periods=40).mean().shift(1).to_numpy()
    sd_ex = pd.Series(ex20).expanding(min_periods=40).std(ddof=1).shift(1).to_numpy()
    z_ex = np.where(np.isfinite(sd_ex) & (sd_ex > 1e-12), (ex20 - mu_ex) / sd_ex, np.nan)

    switches: list[int] = []
    for t in range(41, n - 5):
        if np.isfinite(z_ex[t]) and np.isfinite(z_ex[t - 1]) and z_ex[t] <= -1.5 and z_ex[t - 1] > -1.5:
            if not switches or (t - switches[-1]) >= 20:
                switches.append(t)

    def _window_mean(lo: int, hi: int) -> float:
        vals = [float(np.mean(rb[t + lo : min(n, t + hi)])) for t in switches if t + lo < n]
        return round(float(np.mean(vals)) * TRADING_DAYS_PER_YEAR_CN, 6) if vals else float("nan")

    # Ex-ante 2x2 quadrants using lagged 20d Q1-CSI300 sign & lagged 20d market vol median
    vol20 = pd.Series(rc).rolling(20, min_periods=20).std(ddof=1).shift(1).to_numpy()
    vol_med = pd.Series(vol20).expanding(min_periods=40).median().shift(1).to_numpy()
    ex_lag = pd.Series(ex20).shift(1).to_numpy()
    quads: dict[str, float] = {}
    for q_hi, q_name in ((True, "micro_strong"), (False, "micro_weak")):
        for v_hi, v_name in ((True, "vol_high"), (False, "vol_low")):
            m = (
                np.isfinite(ex_lag)
                & np.isfinite(vol20)
                & np.isfinite(vol_med)
                & ((ex_lag >= 0.0) if q_hi else (ex_lag < 0.0))
                & ((vol20 >= vol_med) if v_hi else (vol20 < vol_med))
            )
            if int(m.sum()) >= 5:
                quads[f"{q_name}__{v_name}"] = round(
                    float(np.mean(np.log1p(np.clip(rb[m], -0.999999, None))) * TRADING_DAYS_PER_YEAR_CN),
                    6,
                )
    worst_q = min(quads.values()) if quads else float("nan")
    return {
        "n_days": int(n),
        "n_switches": int(len(switches)),
        "post_switch_ann_d1_5": _window_mean(1, 6),
        "post_switch_ann_d6_20": _window_mean(6, 21),
        "post_switch_ann_d21_60": _window_mean(21, 61),
        "quadrants_ann_logg": quads,
        "worst_quadrant_ann_logg": worst_q,
    }


def summarize_book_metrics(
    df_ledger: pd.DataFrame,
    *,
    score_start: dt.date,
    score_end: dt.date,
    bench_returns: dict[str, pd.Series] | None = None,
) -> dict[str, Any]:
    """Compute standardized §5 `exec_v2` book metrics on `[score_start, score_end]`."""
    sub = df_ledger.loc[
        (df_ledger["date"] >= pd.Timestamp(score_start))
        & (df_ledger["date"] <= pd.Timestamp(score_end))
    ].reset_index(drop=True)
    r = sub["return_"].to_numpy(dtype=np.float64)
    n = len(r)
    if n < 3:
        return {"n_days": int(n)}
    lr = np.log1p(np.clip(r, -0.999999, None))
    logg = float(np.mean(lr) * TRADING_DAYS_PER_YEAR_CN)
    vol = float(np.std(r, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR_CN))
    sharpe = float(np.mean(r) * TRADING_DAYS_PER_YEAR_CN / vol) if vol > 1e-12 else 0.0
    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
    mdd = float(np.min(nav / peak - 1.0))
    calmar = float(math.expm1(logg) / abs(mdd)) if abs(mdd) > 1e-12 else float("nan")
    out: dict[str, Any] = {
        "n_days": int(n),
        "ann_logg": round(logg, 6),
        "ann_cagr": round(math.expm1(logg), 6),
        "mdd": round(mdd, 6),
        "calmar": round(calmar, 4),
        "sharpe": round(sharpe, 4),
        "ulcer": round(ulcer_index(r), 6),
        "cdar95": round(cdar_95(r), 6),
    }
    if bench_returns:
        sub_dates = pd.to_datetime(sub["date"])
        excess: dict[str, Any] = {}
        for bname, bser in bench_returns.items():
            aligned = bser.reindex(sub_dates).to_numpy(dtype=np.float64)
            ex = topM_book_excess(r, aligned, lag=10)
            excess[bname] = {
                "ann_delta_logg": round(ex["ann_delta_logg"], 6),
                "hac_t": round(ex["hac_t"], 4),
                "hac_p": round(ex["hac_p"], 6),
                "mde80_ann": round(ex["mde80_ann"], 6),
            }
        out["excess"] = excess
    return out


def run_exam_protocol(
    *,
    protocol_id: str,
    exam_mode: bool,
    score_start: dt.date,
    score_end: dt.date,
    input_files: Sequence[Path],
    eval_fn: Callable[[], dict[str, Any]],
    prereg_sha256: str | None = None,
    prereg_file: Path | None = None,
    root: Path = ROOT,
    attempts_path: Path | None = None,
    ledger_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute a one-use gated exam (or 2022–24 dry-run) with exclusive lock + `ledger.core.Chain`.

    - Refuses any date `>= 2025-01-01` unless `exam_mode=True` AND architect-signed prereg verifies.
    - Records `reserved` -> `completed` (or `failed`) in `access.jsonl`, and final output in `results.jsonl`.
    - Refuses a second run of the same `protocol_id` (one-use lock + ledger).
    """
    validate_date_window([score_start, score_end], exam_mode=exam_mode)
    root_r = Path(root).resolve()
    att_p = Path(attempts_path or root_r / "research_reframe/research_log/attempts.jsonl")
    if exam_mode:
        verify_exam_authorization(
            exam_flag=True,
            prereg_sha256=prereg_sha256,
            prereg_file=prereg_file,
            protocol_id=protocol_id,
            attempts_path=att_p,
        )
        canonical_exam_dir = (root_r / "research_reframe/ledger/exam_2025_2026").resolve()
        if ledger_dir is not None and Path(ledger_dir).resolve() != canonical_exam_dir:
            raise PermissionError(
                f"F12: exam mode refuses custom ledger_dir override ({ledger_dir}); "
                f"must use canonical {canonical_exam_dir}."
            )
        eff_ledger_dir = canonical_exam_dir
    else:
        eff_ledger_dir = Path(ledger_dir or root_r / "research_reframe/ledger/exam_dry_run")

    eff_ledger_dir.mkdir(parents=True, exist_ok=True)
    access = Chain(eff_ledger_dir / "access.jsonl")
    results = Chain(eff_ledger_dir / "results.jsonl")
    manifest = build_input_manifest(input_files, root=root_r)
    manifest_sha = hashlib.sha256(canonical(manifest)).hexdigest()

    meta = {
        "protocol_id": str(protocol_id),
        "mode": "exam" if exam_mode else "dry_run",
        "runner_sha256": runner_sha256(),
        "matched_null_sha256": matched_null_sha256(),
        "prereg_sha256": prereg_sha256 or "dry_run_unfrozen",
        "score_start": str(score_start),
        "score_end": str(score_end),
        "manifest_sha256": manifest_sha,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    with exclusive(eff_ledger_dir / "exam.lock"):
        history = access.read()
        if exam_mode and any(r.get("mode") == "exam" for r in history):
            raise PermissionError(
                "F12: one-use exam ledger already contains a mode='exam' entry; "
                "refusing any second exam run regardless of protocol_id."
            )
        if any(r.get("protocol_id") == protocol_id for r in history):
            raise PermissionError(f"Protocol {protocol_id!r} already consumed (one-use ledger)")
        results.read()
        access.append({**meta, "event": "reserved", "input_files": list(manifest.keys())})
        try:
            payload = eval_fn()
            # Re-verify no out-of-scope dates leaked into scored output
            if "scored_date_min" in payload and "scored_date_max" in payload:
                validate_date_window(
                    [dt.date.fromisoformat(payload["scored_date_min"]), dt.date.fromisoformat(payload["scored_date_max"])],
                    exam_mode=exam_mode,
                )
            res_row = results.append({**meta, "metrics": payload}, unique=("protocol_id",))
            access.append({**meta, "event": "completed", "result_hash": res_row["hash"]})
            return {
                "meta": meta,
                "manifest": manifest,
                "result_hash": res_row["hash"],
                "metrics": payload,
            }
        except Exception as exc:
            access.append({**meta, "event": "failed", "error_type": type(exc).__name__})
            raise


def evaluate_a3_go_decision(
    *,
    lenses_out: dict[str, dict[str, Any]],
    null_by_lens: dict[str, dict[str, Any]],
    q1_mdd: float,
    rank_ic_hac_t: float,
    required_lenses: tuple[str, ...] = ("vwap5", "nearlimit50"),
    min_null_draws: int = MIN_EXAM_NULL_DRAWS,
) -> dict[str, Any]:
    """Evaluate V1 Amendment A3 (§11) GO criteria:
    1. Primary GO: under BOTH `vwap5` and `nearlimit50`, P_A book LogG > matched-random-30 null median
       AND percentile >= 80.0% (built with >= 250 draws).
    2. Risk GO: under BOTH `vwap5` and `nearlimit50`, |book MDD| <= |null median MDD| (book_mdd >= null_mdd_median)
       AND |book MDD| <= |EW_MicroCap_Q1_Net MDD| (book_mdd >= q1_mdd).
    3. Sanity only (NOT a GO condition): RankIC HAC t >= 2.0.
    """
    per_lens: dict[str, dict[str, Any]] = {}
    primary_ok = True
    risk_ok = True
    for lname in required_lenses:
        if lname not in lenses_out or lname not in null_by_lens:
            raise KeyError(f"Missing required A3 lens {lname!r}")
        nl = null_by_lens[lname]
        if int(nl["n_draws"]) < min_null_draws:
            raise ValueError(f"Lens {lname!r} null n_draws={nl['n_draws']} < required {min_null_draws}")
        b_mdd = float(lenses_out[lname]["mdd"])
        n_mdd = float(nl["null_mdd_median"])
        p_med = bool(nl["pass_logg_gt_median"])
        p_80 = bool(nl["pass_pctile_ge_80"])
        r_null = bool(b_mdd >= n_mdd)
        r_q1 = bool(b_mdd >= float(q1_mdd))
        per_lens[lname] = {
            "book_ann_logg": nl["book_ann_logg"],
            "null_ann_logg_median": nl["null_ann_logg_median"],
            "null_ann_logg_p80": nl["null_ann_logg_p80"],
            "book_null_percentile": nl["book_null_percentile"],
            "pass_logg_gt_median": p_med,
            "pass_pctile_ge_80": p_80,
            "book_mdd": round(b_mdd, 6),
            "null_mdd_median": round(n_mdd, 6),
            "q1_mdd": round(float(q1_mdd), 6),
            "pass_mdd_le_null_median": r_null,
            "pass_mdd_le_q1": r_q1,
        }
        primary_ok = primary_ok and p_med and p_80
        risk_ok = risk_ok and r_null and r_q1

    sanity_ic_pass = bool(math.isfinite(rank_ic_hac_t) and rank_ic_hac_t >= 2.0)
    verdict = "GO" if (primary_ok and risk_ok) else "NO_GO"
    return {
        "verdict": verdict,
        "primary_pass": primary_ok,
        "risk_pass": risk_ok,
        "sanity_rank_ic_hac_t": round(float(rank_ic_hac_t), 4) if math.isfinite(rank_ic_hac_t) else None,
        "sanity_rank_ic_t_ge_2": sanity_ic_pass,
        "sanity_note": "RankIC HAC t >= 2 is a sanity check only per Amendment A3; not a GO condition.",
        "per_lens": per_lens,
    }



def _verify_l_v1_monthly_refits(
    *,
    score_start: dt.date,
    score_end: dt.date,
    window_policy: WindowPolicy,
    wf_l_v1_s28_path: Path | None,
    n_refits: int = 3,
    n_jobs: int = 12,
) -> dict[str, Any]:
    """Run `n_refits` real monthly L_V1 refits (107f, y_rank5, FC_START=2011, 100 trees, sub=0.8)
    and compare against archived walk-forward `L_V1` on daily rank corr & RankIC (F02)."""
    import lightgbm as lgb
    from research_reframe.l7.noise.study_noise import FC_START, L1_N_EST, L1_PARAMS
    from research_reframe.l7.v1_converge.n_v1 import assert_rank_target, load_2011_2024_107_matrix

    assert_policy_date(score_end, "exam_runner.l_v1_refits", window_policy)
    meta, x_all, y_rank5, row_dates, led, elig = load_2011_2024_107_matrix()
    y_raw5 = meta["hold_resid5"].to_numpy().astype(np.float32)
    assert_rank_target(y_rank5[elig], "exam_runner.l_v1_refits", row_dates=row_dates[elig])

    cal = [dt.date.fromisoformat(str(d)) for d in np.unique(row_dates)]
    folds = build_refit_schedule(cal, start_date=score_start, end_date=score_end, step="monthly")
    use_folds = folds[: max(1, int(n_refits))]

    wf_df = (
        pl.read_parquet(wf_l_v1_s28_path).select(["symbol", pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float64).alias("p_wf")])
        if (wf_l_v1_s28_path is not None and wf_l_v1_s28_path.exists())
        else None
    )

    refit_ics: list[float] = []
    wf_corrs: list[float] = []
    wf_ic_diffs: list[float] = []
    for f in use_folds:
        tr_idx, tr_w = select_train_indices(
            row_dates, led, elig, np.isfinite(y_rank5), f.t_k, "expanding", fc_start=FC_START
        )
        pr_idx = select_pred_indices(row_dates, elig, f.t_k, f.t_next)
        assert np.all(led[tr_idx] < np.datetime64(f.t_k, "D"))
        assert_rank_target(y_rank5[tr_idx], f"exam_runner.l_v1({f.t_k})")
        mcs = max(200, int(round(L1_PARAMS["min_child_frac"] * len(tr_idx))))
        mdl = lgb.LGBMRegressor(
            n_estimators=L1_N_EST,
            num_leaves=L1_PARAMS["num_leaves"],
            min_child_samples=mcs,
            learning_rate=0.05,
            colsample_bytree=L1_PARAMS["colsample_bytree"],
            subsample=0.8,
            subsample_freq=1,
            reg_lambda=L1_PARAMS["reg_lambda"],
            n_jobs=int(n_jobs),
            random_state=20261128,
            feature_fraction_seed=20261128,
            bagging_seed=20261128,
            data_random_seed=20261128,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        mdl.fit(np.asarray(x_all[tr_idx], dtype=np.float32), y_rank5[tr_idx], sample_weight=tr_w)
        p_f = mdl.predict(np.asarray(x_all[pr_idx], dtype=np.float32)).astype(np.float64)
        ok = np.isfinite(p_f) & np.isfinite(y_raw5[pr_idx])
        if int(ok.sum()) >= 30:
            refit_ics.append(float(sp_stats.spearmanr(p_f[ok], y_raw5[pr_idx][ok]).statistic))

        if wf_df is not None:
            f_df = pl.DataFrame({
                "symbol": meta["symbol"].gather(pr_idx.tolist()),
                "date": meta["date"].gather(pr_idx.tolist()),
                "p_new": p_f,
                "y_raw5": y_raw5[pr_idx],
            }).join(wf_df, on=["symbol", "date"], how="inner")
            for _, g in f_df.group_by("date"):
                pn = g["p_new"].to_numpy()
                pw = g["p_wf"].to_numpy()
                yr = g["y_raw5"].to_numpy()
                m_ok = np.isfinite(pn) & np.isfinite(pw)
                if int(m_ok.sum()) >= 30:
                    wf_corrs.append(float(sp_stats.spearmanr(pn[m_ok], pw[m_ok]).statistic))
                m_y = m_ok & np.isfinite(yr)
                if int(m_y.sum()) >= 30:
                    ic_n = float(sp_stats.spearmanr(pn[m_y], yr[m_y]).statistic)
                    ic_w = float(sp_stats.spearmanr(pw[m_y], yr[m_y]).statistic)
                    wf_ic_diffs.append(abs(ic_n - ic_w))

    return {
        "n_folds_checked": int(len(use_folds)),
        "mean_ic": round(float(np.mean(refit_ics)), 5) if refit_ics else float("nan"),
        "wf_mean_daily_rank_corr": round(float(np.mean(wf_corrs)), 6) if wf_corrs else None,
        "wf_mean_abs_ic_diff": round(float(np.mean(wf_ic_diffs)), 6) if wf_ic_diffs else None,
    }


def _verify_n_v1_quarterly_refits(
    *,
    n_v1_refit_ckpt_dir: Path | None,
    n_v1_compute_target: str,
    min_folds: int = 2,
) -> dict[str, Any]:
    """Verify `min_folds` real quarterly N_V1 refit checkpoints (y_rank5, finite preds) from
    the configured compute target (`external_ckpt` | `colab` | `local`) (F01/F02)."""
    from research_reframe.l7.v1_converge.run_preds import _load_verified_ckpt

    if n_v1_refit_ckpt_dir is None or not Path(n_v1_refit_ckpt_dir).exists():
        return {
            "status": "pending_external_ops_ticket",
            "compute_target": str(n_v1_compute_target),
            "n_folds_verified": 0,
        }
    ckpts = sorted(Path(n_v1_refit_ckpt_dir).glob("*.npz"))[: max(min_folds, 2)]
    verified = 0
    finite_all = True
    for fp in ckpts:
        _, preds = _load_verified_ckpt(fp)
        if not bool(np.isfinite(preds).all()):
            finite_all = False
        verified += 1
    return {
        "status": "verified" if (verified >= min_folds and finite_all) else "incomplete",
        "compute_target": str(n_v1_compute_target),
        "n_folds_verified": int(verified),
        "all_finite": bool(finite_all),
    }


def _run_v1_end_to_end(
    *,
    window_policy: WindowPolicy,
    protocol_id: str,
    score_start: dt.date,
    score_end: dt.date,
    root: Path = ROOT,
    ledger_dir: Path | None = None,
    prereg_sha256: str | None = None,
    prereg_file: Path | None = None,
    n_l_refits: int = 3,
    n_n_refits: int = 2,
    n_v1_compute_target: str = "external_ckpt",
    n_v1_refit_ckpt_dir: Path | None = None,
    l_v1_preds_path: Path | None = None,
    n_v1_preds_path: Path | None = None,
    n_null_draws: int = MIN_EXAM_NULL_DRAWS,
    null_seed: int = 202612110,
) -> dict[str, Any]:
    """Unified V1 end-to-end protocol runner shared identically by `--dry-run` (2022–24) and `--exam` (2025–26).

    The ONLY differences between dry-run and exam are `window_policy` (date bound + auth_token) and
    `score_start..score_end`. Enforces F01/F02/F05/F11/F12/F19.
    """
    from research_reframe.l7.histx.data_histx import build_span_benchmarks, load_histx_span, resolve_histx_paths
    from research_reframe.l7.noise.study_noise import resolve_study_paths
    from research_reframe.l7.v1_converge.blend import blend_b_v1
    from research_reframe.l7.v1_converge.study_s0b import _signals_from_pred_parquet

    assert_policy_date(score_end, "exam_runner._run_v1_end_to_end", window_policy)
    exam_mode = window_policy.mode == "exam"
    paths_h = resolve_histx_paths(root)
    paths_n = resolve_study_paths(root)
    preds_dir = root / "research_reframe/l7/v1_converge/results/preds"
    l_path = l_v1_preds_path or (preds_dir / "L_V1.parquet")
    l_s28_path = preds_dir / "L_V1_s20261128.parquet"
    n_path = n_v1_preds_path or (preds_dir / "N_V1.parquet")

    if not l_path.exists():
        l_path = paths_h["preds_22_24"]
    input_files = [l_path, paths_n["meta_20_24"]]
    if n_path.exists():
        input_files.append(n_path)

    def _eval() -> dict[str, Any]:
        # Part A: Real L_V1 monthly refits + N_V1 quarterly refit verification (F02)
        l_refit_info = _verify_l_v1_monthly_refits(
            score_start=score_start,
            score_end=score_end,
            window_policy=window_policy,
            wf_l_v1_s28_path=l_s28_path if l_s28_path.exists() else None,
            n_refits=n_l_refits,
        )
        n_refit_info = _verify_n_v1_quarterly_refits(
            n_v1_refit_ckpt_dir=n_v1_refit_ckpt_dir,
            n_v1_compute_target=n_v1_compute_target,
            min_folds=n_n_refits,
        )

        # Part B: Build B_V1 50/50 daily rank blend (F03) when both L_V1 & N_V1 exist
        l_df = pl.read_parquet(l_path).filter(
            (pl.col("date").cast(pl.Date) >= score_start) & (pl.col("date").cast(pl.Date) <= score_end)
        )
        blend_info: dict[str, Any]
        if n_path.exists():
            n_df = pl.read_parquet(n_path).filter(
                (pl.col("date").cast(pl.Date) >= score_start) & (pl.col("date").cast(pl.Date) <= score_end)
            )
            eval_pred_df, blend_info = blend_b_v1(l_df, n_df, max_date=window_policy.max_date)
            book_arm = "B_V1"
        else:
            eval_pred_df = l_df.select(["symbol", pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float32)])
            blend_info = {"status": "n_v1_pending_using_l_v1_for_dryrun", "n_rows": int(eval_pred_df.height)}
            book_arm = "L_V1_dryrun_pre_nv1"

        # Part C: Full exec_v2 M=30 q=30% LOT across all 3 uniform V1 lenses (F05 PIT st_history)
        span = load_histx_span("replication", paths_h)
        tmp_pred = root / "research_reframe/l7/v1_converge/results/_exam_runner_active_pred.parquet"
        eval_pred_df.write_parquet(tmp_pred)
        try:
            active_signals = _signals_from_pred_parquet(tmp_pred, span, score_end)
        finally:
            tmp_pred.unlink(missing_ok=True)

        eval_dates = [d.date() for d in span["prepared"][0] if score_start <= d.date() <= score_end]
        validate_date_window(eval_dates, exam_mode=exam_mode)
        benches = build_span_benchmarks(
            span["prepared"],
            span["aux"],
            span["elig_by_date"],
            paths_h,
            eval_dates,
            max_date=score_end,
        )
        bench_sers = {
            k: pd.Series(s.to_numpy(dtype=np.float64), index=pd.to_datetime(s.index))
            for k, s in benches.items()
            if isinstance(s, pd.Series)
        }

        pol = LoserExitPolicy(m=30, h=5, exit_mode="percentile", exit_q=0.30, capital=300_000.0, lots=True)
        lenses = make_v1_lens_configs(tercile_caps=None)  # F05: st_source="pit_st_history"
        lens_out: dict[str, Any] = {}
        held_by_lens: dict[str, dict[int, list[int]]] = {}
        df_canon: pd.DataFrame | None = None
        for lname, lcfg in lenses.items():
            held_l: dict[int, list[int]] = {}

            def _rec(ti: int, pos: dict[int, dict[str, Any]], _a: Any, _aux: Any, _h: dict[int, list[int]] = held_l) -> list[tuple[int, str]]:
                _h[ti] = list(pos.keys())
                return []

            df_l, st_l = run_exec_v2_ledger(
                span["prepared"],
                active_signals,
                span["sg_map"],
                pol,
                cfg=lcfg,
                aux=span["aux"],
                max_allowed_date=score_end,
                window_policy=window_policy,
                overlay_day_end_fn=_rec,
            )
            assert st_l["max_identity"] < 1e-5
            held_by_lens[lname] = held_l
            if lname == "canonical":
                df_canon = df_l
            lens_out[lname] = summarize_book_metrics(
                df_l,
                score_start=score_start,
                score_end=score_end,
                bench_returns=bench_sers,
            )

        # Part D: PIT float-mcap, EW_SizeMatched_Net, F19 NaN-aligned Q1 MDD, and A3 Matched-Random-30 Null
        pit_mcap, mcap_cov = build_pit_float_mcap_array(span["prepared"], span["elig_by_date"], score_end)
        r_sm = build_ew_size_matched_net(
            span["prepared"], active_signals, held_by_lens["canonical"], pit_mcap, eval_dates, top_m=30
        )
        sm_ser = pd.Series(r_sm, index=pd.to_datetime(eval_dates))

        # F19: Never fillna(0.0) on missing Q1 dates; drop NaN synchronously and report missing count
        q1_s = bench_sers["EW_MicroCap_Q1_Net"]
        q1_aligned = q1_s.reindex(pd.to_datetime(eval_dates))
        q1_missing_days = int(q1_aligned.isna().sum())
        q1_arr = q1_aligned.dropna().to_numpy(dtype=np.float64)
        q1_nav = np.cumprod(1.0 + q1_arr)
        q1_mdd = float(np.min(q1_nav / np.maximum.accumulate(np.r_[1.0, q1_nav])[1:] - 1.0))

        null_by_lens: dict[str, Any] = {}
        for idx_l, lname in enumerate(("vwap5", "nearlimit50")):
            plan_l = precompute_strata_plan(
                span["prepared"][0],
                active_signals,
                pit_mcap,
                span["aux"]["amt20_causal"],
                held_by_lens[lname],
                top_m=30,
            )
            null_by_lens[lname] = run_matched_random_null(
                span["prepared"],
                plan_l,
                span["sg_map"],
                pol,
                lenses[lname],
                span["aux"],
                score_start=score_start,
                score_end=score_end,
                max_allowed_date=score_end,
                book_ann_logg=float(lens_out[lname]["ann_logg"]),
                book_mdd=float(lens_out[lname]["mdd"]),
                n_draws=n_null_draws,
                seed=null_seed + idx_l * 1000,
                window_policy=window_policy,
            )

        # Daily RankIC HAC t (sanity check only per A3)
        m20 = pl.read_parquet(paths_n["meta_20_24"], columns=["symbol", "date", "eligible", "hold_resid5"])
        m_ic = (
            m20.filter((pl.col("date") >= score_start) & (pl.col("date") <= score_end) & pl.col("eligible"))
            .join(eval_pred_df.select(["symbol", pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float64)]), on=["symbol", "date"], how="inner")
        )
        daily_ics = []
        for _d, g in m_ic.group_by("date", maintain_order=False):
            pv = g["prediction"].to_numpy()
            yv = g["hold_resid5"].to_numpy()
            ok = np.isfinite(pv) & np.isfinite(yv)
            if ok.sum() >= 30:
                r_ic = float(sp_stats.spearmanr(pv[ok], yv[ok]).statistic)
                if np.isfinite(r_ic):
                    daily_ics.append(r_ic)
        ic_hac = newey_west_mean(np.asarray(daily_ics, dtype=np.float64), lag=10) if len(daily_ics) >= 10 else {"mean": float("nan"), "t": float("nan")}

        a3_go = evaluate_a3_go_decision(
            lenses_out=lens_out,
            null_by_lens=null_by_lens,
            q1_mdd=q1_mdd,
            rank_ic_hac_t=float(ic_hac["t"]),
            min_null_draws=n_null_draws,
        )

        assert df_canon is not None
        sub_c = df_canon.loc[
            (df_canon["date"] >= pd.Timestamp(score_start))
            & (df_canon["date"] <= pd.Timestamp(score_end))
        ].reset_index(drop=True)
        r_c = sub_c["return_"].to_numpy(dtype=np.float64)
        tv = compute_target_vol_overlay(r_c)
        c300_s = bench_sers.get("CSI300")
        adapt = (
            compute_adaptivity_metrics(
                r_c,
                q1_s.reindex(pd.to_datetime(sub_c["date"])).fillna(0.0).to_numpy(),
                c300_s.reindex(pd.to_datetime(sub_c["date"])).fillna(0.0).to_numpy(),
            )
            if (q1_s is not None and c300_s is not None)
            else {}
        )
        return {
            "scored_date_min": str(score_start),
            "scored_date_max": str(score_end),
            "book_arm": book_arm,
            "st_source": lenses["canonical"].st_source,
            "matched_null_sha256": matched_null_sha256(),
            "mcap_coverage": mcap_cov,
            "l_v1_refit_check": l_refit_info,
            "n_v1_refit_check": n_refit_info,
            "blend_b_v1_info": blend_info,
            "rank_ic_sanity": {"n_days": len(daily_ics), "mean": round(float(ic_hac["mean"]), 5), "hac_t": round(float(ic_hac["t"]), 4)},
            "lenses": lens_out,
            "matched_random_null": null_by_lens,
            "descriptive_benchmarks": {
                "EW_MicroCap_Q1_Net_mdd": round(q1_mdd, 6),
                "EW_MicroCap_Q1_Net_missing_days": q1_missing_days,
                "EW_SizeMatched_Net_ann_logg": round(float(np.mean(np.log1p(np.clip(sm_ser.to_numpy(), -0.999999, None))) * TRADING_DAYS_PER_YEAR_CN), 6),
            },
            "a3_go_decision": a3_go,
            "a3_power_statement_420d": compute_a3_power_statement(),
            "target_vol_overlay": tv,
            "adaptivity": adapt,
        }

    return run_exam_protocol(
        protocol_id=protocol_id,
        exam_mode=exam_mode,
        score_start=score_start,
        score_end=score_end,
        input_files=input_files,
        eval_fn=_eval,
        root=root,
        prereg_sha256=prereg_sha256,
        prereg_file=prereg_file,
        ledger_dir=ledger_dir,
    )


def run_dry_run_2022_2024(
    *,
    protocol_id: str = "DRY_RUN_V1_2022_2024_AUDIT",
    ledger_dir: Path | None = None,
    root: Path = ROOT,
    n_refit_folds_smoke: int = 3,
    n_n_refits: int = 2,
    n_v1_compute_target: str = "colab",
    n_v1_refit_ckpt_dir: Path | None = None,
    n_null_draws: int = MIN_EXAM_NULL_DRAWS,
    null_seed: int = 202612110,
) -> dict[str, Any]:
    """Dry-run `exam_runner.py` strictly on 2022–2024 (`<= 2024-12-31`) via unified `_run_v1_end_to_end`."""
    return _run_v1_end_to_end(
        window_policy=RESEARCH_POLICY,
        protocol_id=protocol_id,
        score_start=dt.date(2022, 1, 4),
        score_end=DRY_RUN_MAX_DATE,
        root=root,
        ledger_dir=ledger_dir,
        n_l_refits=n_refit_folds_smoke,
        n_n_refits=n_n_refits,
        n_v1_compute_target=n_v1_compute_target,
        n_v1_refit_ckpt_dir=n_v1_refit_ckpt_dir,
        n_null_draws=n_null_draws,
        null_seed=null_seed,
    )


def run_exam_2025_2026(
    *,
    protocol_id: str,
    prereg_sha256: str,
    prereg_file: Path | None,
    root: Path = ROOT,
    n_v1_compute_target: str = "external_ckpt",
    n_v1_refit_ckpt_dir: Path | None = None,
    l_v1_preds_path: Path | None = None,
    n_v1_preds_path: Path | None = None,
    n_null_draws: int = MIN_EXAM_NULL_DRAWS,
    null_seed: int = 202612110,
) -> dict[str, Any]:
    """One-use gated V1 exam (`2025-01-02..2026-09-30`) via identical `_run_v1_end_to_end` code path (F01)."""
    reg = verify_exam_authorization(
        exam_flag=True,
        prereg_sha256=prereg_sha256,
        prereg_file=prereg_file,
        protocol_id=protocol_id,
        attempts_path=root / "research_reframe/research_log/attempts.jsonl",
    )
    exam_policy = WindowPolicy(
        mode="exam",
        max_date=EXAM_END,
        auth_token=f"{protocol_id}:{reg['prereg_sha256'][:16]}",
    )
    return _run_v1_end_to_end(
        window_policy=exam_policy,
        protocol_id=protocol_id,
        score_start=EXAM_START,
        score_end=EXAM_END,
        root=root,
        prereg_sha256=prereg_sha256,
        prereg_file=prereg_file,
        n_v1_compute_target=n_v1_compute_target,
        n_v1_refit_ckpt_dir=n_v1_refit_ckpt_dir,
        l_v1_preds_path=l_v1_preds_path,
        n_v1_preds_path=n_v1_preds_path,
        n_null_draws=n_null_draws,
        null_seed=null_seed,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="One-use V1 Exam Runner (2025-01..2026-09; dry-run on 2022-24).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Dry-run on 2022-2024 only (<= 2024-12-31).")
    mode.add_argument("--exam", action="store_true", help="Run one-shot 2025-01..2026-09 exam (requires --prereg-sha256).")
    parser.add_argument("--protocol-id", type=str, required=True)
    parser.add_argument("--prereg-sha256", type=str, default=None)
    parser.add_argument("--prereg-file", type=str, default=None)
    parser.add_argument("--ledger-dir", type=str, default=None)
    parser.add_argument("--n-v1-compute-target", type=str, default="external_ckpt", choices=["external_ckpt", "colab", "local"])
    parser.add_argument("--n-v1-refit-dir", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    if args.exam:
        res = run_exam_2025_2026(
            protocol_id=args.protocol_id,
            prereg_sha256=str(args.prereg_sha256 or ""),
            prereg_file=Path(args.prereg_file) if args.prereg_file else None,
            n_v1_compute_target=args.n_v1_compute_target,
            n_v1_refit_ckpt_dir=Path(args.n_v1_refit_dir) if args.n_v1_refit_dir else None,
        )
    else:
        res = run_dry_run_2022_2024(
            protocol_id=args.protocol_id,
            ledger_dir=Path(args.ledger_dir) if args.ledger_dir else None,
            n_v1_compute_target=args.n_v1_compute_target,
            n_v1_refit_ckpt_dir=Path(args.n_v1_refit_dir) if args.n_v1_refit_dir else None,
        )
    txt = json.dumps(res, indent=2, default=str)
    print(txt)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()

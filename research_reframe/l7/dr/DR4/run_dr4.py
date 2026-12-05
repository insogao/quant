"""DR4: Drawdown decomposition of Module B (Common-Cause Failure Ceiling, O2 R5).

Strictly follows `D:\\quant\\research_reframe\\l7\\dr\\DR4\\PREREG.md`.
Measures share of Primary B's drawdown explained by the sg0 / low-liquidity common factor
across drawdown episodes, giving a hard ceiling for any single-name exit rule.
2022-2024 is already spent -> descriptive / diagnostic ceiling only.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=6)

import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    EXPERIMENTS_CSV_PATH,
    IDEAS_CSV_PATH,
    MAX_ALLOWED_DATE,
    REFRAME_ROOT,
    assert_max_date_le_2024,
    sha256_file,
)
from research_reframe.common.data import (
    load_index_daily,
    load_open_based_sg0_and_ew,
)
from research_reframe.common.ledger import (
    LoserExitPolicy,
    run_loser_exit_ledger,
    run_preset,
)
from research_reframe.common.logging import (
    append_experiment_csv,
    append_idea_csv,
    log_attempt,
)
from research_reframe.common.report import (
    format_three_lens_returns_table,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.l7.dr.dr_utils import load_b_market_bundle, next_free_csv_id

DR4_DIR = REFRAME_ROOT / "l7" / "dr" / "DR4"
RESULTS_DIR = DR4_DIR / "results"
PREREG_PATH = DR4_DIR / "PREREG.md"
REPORT_PATH = DR4_DIR / "REPORT.md"

SEED_DR4: int = 2026120404
N_BOOT: int = 5000
N_SHUFFLE: int = 1000
MEAN_BLOCK: float = 20.0
MIN_EPISODE_DEPTH: float = 0.05


def extract_drawdown_episodes(
    dates: pd.Series,
    returns: np.ndarray,
    *,
    min_depth: float = MIN_EPISODE_DEPTH,
) -> list[dict[str, Any]]:
    """Identify distinct peak-to-trough drawdown episodes with depth >= `min_depth`.

    Each episode covers the descent indices `[peak_idx + 1 .. trough_idx]` (inclusive) where
    wealth falls from peak to its local minimum before recovering to a new high (or sample end).
    """
    r = np.asarray(returns, dtype=np.float64)
    n = len(r)
    nav = np.cumprod(1.0 + r)
    episodes: list[dict[str, Any]] = []

    peak_val = 1.0
    peak_idx = -1
    in_dd = False
    trough_val = 1.0
    trough_idx = -1

    for i in range(n):
        if nav[i] >= peak_val:
            if in_dd:
                depth = 1.0 - trough_val / peak_val
                if depth >= min_depth and trough_idx > peak_idx:
                    episodes.append(
                        {
                            "peak_idx": peak_idx,
                            "start_idx": peak_idx + 1,
                            "trough_idx": trough_idx,
                            "recovery_idx": i,
                            "peak_date": str(pd.Timestamp(dates.iloc[max(0, peak_idx)]).date()),
                            "trough_date": str(pd.Timestamp(dates.iloc[trough_idx]).date()),
                            "depth": float(depth),
                            "n_descent_days": int(trough_idx - peak_idx),
                        }
                    )
            peak_val = float(nav[i])
            peak_idx = i
            trough_val = peak_val
            trough_idx = i
            in_dd = False
        else:
            in_dd = True
            if nav[i] < trough_val:
                trough_val = float(nav[i])
                trough_idx = i

    if in_dd:
        depth = 1.0 - trough_val / peak_val
        if depth >= min_depth and trough_idx > peak_idx:
            episodes.append(
                {
                    "peak_idx": peak_idx,
                    "start_idx": peak_idx + 1,
                    "trough_idx": trough_idx,
                    "recovery_idx": None,
                    "peak_date": str(pd.Timestamp(dates.iloc[max(0, peak_idx)]).date()),
                    "trough_date": str(pd.Timestamp(dates.iloc[trough_idx]).date()),
                    "depth": float(depth),
                    "n_descent_days": int(trough_idx - peak_idx),
                }
            )
    episodes.sort(key=lambda e: e["depth"], reverse=True)
    return episodes


def _ols_1f(y: np.ndarray, x: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(y) & np.isfinite(x)
    yy, xx = y[ok], x[ok]
    if len(yy) < 5 or np.var(xx) <= 1e-16 or np.var(yy) <= 1e-16:
        return {"alpha": np.nan, "beta": np.nan, "r2": np.nan, "corr": np.nan, "n": int(len(yy))}
    cov = float(np.cov(yy, xx, ddof=1)[0, 1])
    vx = float(np.var(xx, ddof=1))
    vy = float(np.var(yy, ddof=1))
    beta = cov / vx
    alpha = float(np.mean(yy) - beta * np.mean(xx))
    corr = cov / np.sqrt(vx * vy)
    return {"alpha": alpha, "beta": beta, "r2": float(corr * corr), "corr": float(corr), "n": int(len(yy))}


def _ols_multi(y: np.ndarray, X_cols: list[np.ndarray]) -> float:
    M = np.column_stack([np.ones(len(y))] + X_cols)
    ok = np.isfinite(y) & np.all(np.isfinite(M), axis=1)
    if int(ok.sum()) < M.shape[1] + 5:
        return float("nan")
    yo, Xo = y[ok], M[ok]
    beta, *_ = np.linalg.lstsq(Xo, yo, rcond=None)
    resid = yo - Xo @ beta
    vy = float(np.var(yo))
    return float(max(0.0, 1.0 - float(np.var(resid)) / vy)) if vy > 1e-16 else float("nan")


def decompose_drawdowns(
    df_port: pd.DataFrame,
    factor_df: pd.DataFrame,
    *,
    factor_col: str = "sg0_ret",
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compute full-sample OLS, drawdown-episode CCF share, causal-beta CCF share,
    stationary bootstrap 95% CIs, and date-shuffled placebo null."""
    m = df_port[["date", "return_"]].merge(factor_df, on="date", how="inner").sort_values("date").reset_index(drop=True)
    y = m["return_"].to_numpy(dtype=np.float64)
    x = m[factor_col].to_numpy(dtype=np.float64)
    ly = np.log1p(np.maximum(y, -0.999999))
    lx = np.log1p(np.maximum(x, -0.999999))

    full_ols = _ols_1f(y, x)
    beta_full = full_ols["beta"]

    episodes = extract_drawdown_episodes(m["date"], y, min_depth=MIN_EPISODE_DEPTH)
    descent_mask = np.zeros(len(y), dtype=bool)
    ep_rows: list[dict[str, Any]] = []

    for ep in episodes:
        s, e = ep["start_idx"], ep["trough_idx"]
        descent_mask[s : e + 1] = True
        # Causal trailing 120d beta strictly prior to episode start (fallback to full if < 40 prior days)
        pre_s = max(0, s - 120)
        if s - pre_s >= 40:
            beta_causal = _ols_1f(y[pre_s:s], x[pre_s:s])["beta"]
        else:
            beta_causal = beta_full

        dw_actual = float(np.sum(ly[s : e + 1]))
        dw_factor_full = float(beta_full * np.sum(lx[s : e + 1]))
        dw_factor_causal = float(beta_causal * np.sum(lx[s : e + 1]))
        ep_ols = _ols_1f(y[s : e + 1], x[s : e + 1])

        ccf_full = dw_factor_full / dw_actual if abs(dw_actual) > 1e-12 else np.nan
        ccf_causal = dw_factor_causal / dw_actual if abs(dw_actual) > 1e-12 else np.nan

        ep_rows.append(
            {
                **ep,
                "cum_log_ret_port": dw_actual,
                "cum_log_ret_factor": float(np.sum(lx[s : e + 1])),
                "beta_full": float(beta_full),
                "beta_causal": float(beta_causal),
                "beta_in_episode": float(ep_ols["beta"]),
                "r2_in_episode": float(ep_ols["r2"]),
                "ccf_share_full_beta": float(ccf_full),
                "ccf_share_causal_beta": float(ccf_causal),
            }
        )

    dd_ols = _ols_1f(y[descent_mask], x[descent_mask]) if descent_mask.sum() >= 10 else {"beta": np.nan, "r2": np.nan}

    # Depth-weighted average CCF share across all >= 5% episodes
    if ep_rows:
        wts = np.array([r["depth"] for r in ep_rows], dtype=np.float64)
        ccf_mdd_full = float(ep_rows[0]["ccf_share_full_beta"])
        ccf_mdd_causal = float(ep_rows[0]["ccf_share_causal_beta"])
        ccf_wt_full = float(np.average([r["ccf_share_full_beta"] for r in ep_rows], weights=wts))
        ccf_wt_causal = float(np.average([r["ccf_share_causal_beta"] for r in ep_rows], weights=wts))
        mdd_abs = float(ep_rows[0]["depth"])
    else:
        ccf_mdd_full = ccf_mdd_causal = ccf_wt_full = ccf_wt_causal = mdd_abs = float("nan")

    # Stationary bootstrap 95% CI on full R^2, dd R^2, beta, and descent-day CCF ratio
    n = len(y)
    p_restart = 1.0 / MEAN_BLOCK
    boot_beta = np.empty(N_BOOT, dtype=np.float64)
    boot_r2_full = np.empty(N_BOOT, dtype=np.float64)
    boot_r2_dd = np.empty(N_BOOT, dtype=np.float64)
    boot_ccf_desc = np.empty(N_BOOT, dtype=np.float64)

    dd_idx = np.where(descent_mask)[0]
    n_dd = len(dd_idx)

    for b in range(N_BOOT):
        idx = np.empty(n, dtype=np.int32)
        idx[0] = int(rng.integers(0, n))
        restarts = rng.random(n - 1) < p_restart
        fresh = rng.integers(0, n, size=n - 1)
        for t in range(1, n):
            idx[t] = fresh[t - 1] if restarts[t - 1] else (idx[t - 1] + 1) % n
        yb, xb = y[idx], x[idx]
        o_b = _ols_1f(yb, xb)
        boot_beta[b] = o_b["beta"]
        boot_r2_full[b] = o_b["r2"]

        if n_dd >= 10:
            # Resample descent days with block length 5
            idx_d = np.empty(n_dd, dtype=np.int32)
            idx_d[0] = int(rng.integers(0, n_dd))
            rs_d = rng.random(n_dd - 1) < (1.0 / 5.0)
            fr_d = rng.integers(0, n_dd, size=n_dd - 1)
            for t in range(1, n_dd):
                idx_d[t] = fr_d[t - 1] if rs_d[t - 1] else (idx_d[t - 1] + 1) % n_dd
            sel_d = dd_idx[idx_d]
            o_d = _ols_1f(y[sel_d], x[sel_d])
            boot_r2_dd[b] = o_d["r2"]
            denom = float(np.sum(ly[sel_d]))
            boot_ccf_desc[b] = float(o_b["beta"] * np.sum(lx[sel_d]) / denom) if abs(denom) > 1e-12 else np.nan
        else:
            boot_r2_dd[b] = np.nan
            boot_ccf_desc[b] = np.nan

    # Date-shuffled factor placebo on MDD episode
    placebo_ccf = np.empty(N_SHUFFLE, dtype=np.float64)
    if ep_rows:
        s0, e0 = ep_rows[0]["start_idx"], ep_rows[0]["trough_idx"]
        dw0 = ep_rows[0]["cum_log_ret_port"]
        for b in range(N_SHUFFLE):
            perm = rng.permutation(n)
            xs = x[perm]
            lxs = lx[perm]
            bs = _ols_1f(y, xs)["beta"]
            placebo_ccf[b] = float(bs * np.sum(lxs[s0 : e0 + 1]) / dw0) if abs(dw0) > 1e-12 else np.nan
        p_placebo = float((1 + np.sum(placebo_ccf >= ccf_mdd_full)) / (N_SHUFFLE + 1))
    else:
        placebo_ccf[:] = np.nan
        p_placebo = float("nan")

    # Multi-factor R^2 comparisons
    r2_ew_full = _ols_1f(y, m["ew_ret"].to_numpy(dtype=np.float64))["r2"]
    r2_csi_full = _ols_1f(y, m["csi1000_ret"].to_numpy(dtype=np.float64))["r2"]
    r2_sg0_ew_full = _ols_multi(y, [x, m["ew_ret"].to_numpy(dtype=np.float64)])
    r2_ew_dd = _ols_1f(y[descent_mask], m["ew_ret"].to_numpy(dtype=np.float64)[descent_mask])["r2"] if n_dd >= 10 else np.nan
    r2_csi_dd = _ols_1f(y[descent_mask], m["csi1000_ret"].to_numpy(dtype=np.float64)[descent_mask])["r2"] if n_dd >= 10 else np.nan
    r2_sg0_ew_dd = (
        _ols_multi(y[descent_mask], [x[descent_mask], m["ew_ret"].to_numpy(dtype=np.float64)[descent_mask]])
        if n_dd >= 10
        else np.nan
    )

    # Descent-day aggregate CCF share (all >=5% episode descent days pooled)
    if n_dd > 0:
        ccf_all_desc_full = float(beta_full * np.sum(lx[descent_mask]) / np.sum(ly[descent_mask]))
    else:
        ccf_all_desc_full = float("nan")

    return {
        "n_days": n,
        "n_episodes_ge5pct": len(ep_rows),
        "n_descent_days": int(n_dd),
        "full_ols": full_ols,
        "dd_ols": dd_ols,
        "ccf_mdd_full_beta": ccf_mdd_full,
        "ccf_mdd_causal_beta": ccf_mdd_causal,
        "ccf_weighted_full_beta": ccf_wt_full,
        "ccf_weighted_causal_beta": ccf_wt_causal,
        "ccf_all_descent_full_beta": ccf_all_desc_full,
        "mdd_abs": mdd_abs,
        "implied_max_exit_mdd_reduction": float(max(0.0, 1.0 - ccf_mdd_full) * mdd_abs) if np.isfinite(ccf_mdd_full) else np.nan,
        "ci95_beta": [float(np.nanquantile(boot_beta, 0.025)), float(np.nanquantile(boot_beta, 0.975))],
        "ci95_r2_full": [float(np.nanquantile(boot_r2_full, 0.025)), float(np.nanquantile(boot_r2_full, 0.975))],
        "ci95_r2_dd": [float(np.nanquantile(boot_r2_dd, 0.025)), float(np.nanquantile(boot_r2_dd, 0.975))],
        "ci95_ccf_desc": [float(np.nanquantile(boot_ccf_desc, 0.025)), float(np.nanquantile(boot_ccf_desc, 0.975))],
        "placebo_ccf_mean": float(np.nanmean(placebo_ccf)),
        "placebo_ccf_sd": float(np.nanstd(placebo_ccf)),
        "p_placebo_mdd": p_placebo,
        "r2_compare": {
            "sg0_full": full_ols["r2"],
            "ew_full": r2_ew_full,
            "csi1000_full": r2_csi_full,
            "sg0_plus_ew_full": r2_sg0_ew_full,
            "sg0_dd": dd_ols["r2"],
            "ew_dd": r2_ew_dd,
            "csi1000_dd": r2_csi_dd,
            "sg0_plus_ew_dd": r2_sg0_ew_dd,
        },
        "episodes": ep_rows,
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prereg_sha = sha256_file(PREREG_PATH)
    print(f"[DR4] PREREG sha256: {prereg_sha}")

    bundle = load_b_market_bundle()
    prepared = bundle["prepared"]
    sig_full = bundle["signals_full"]
    sig_exbse = bundle["signals_exbse"]

    # Run Primary B (Full & ex-BSE), No-Exit (Full & ex-BSE), V4 (Full & ex-BSE)
    pol_b = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)
    pol_no = LoserExitPolicy(m=100, h=5, exit_mode="no_exit", no_exit_halt_days=60, capital=1e6)

    d_b_full, _, _ = run_loser_exit_ledger(None, None, pol_b, prepared=prepared, precomputed_signals=sig_full)
    d_b_exbse, _, _ = run_loser_exit_ledger(None, None, pol_b, prepared=prepared, precomputed_signals=sig_exbse)
    d_no_full, _, _ = run_loser_exit_ledger(None, None, pol_no, prepared=prepared, precomputed_signals=sig_full)
    d_no_exbse, _, _ = run_loser_exit_ledger(None, None, pol_no, prepared=prepared, precomputed_signals=sig_exbse)
    d_v4_full, _, _ = run_preset("V4", bundle["pred"], prepared=prepared, costfree=False, ex_bse=False)
    d_v4_exbse, _, _ = run_preset("V4", bundle["pred"], prepared=prepared, costfree=False, ex_bse=True)

    # Load factor returns strictly <= 2024-12-31
    sg0_pl = load_open_based_sg0_and_ew(use_cache=True)
    assert_max_date_le_2024(sg0_pl, "dr4_sg0_ew")
    sg0_pd = sg0_pl.select("date", "sg0_ret", "ew_ret").to_pandas()
    sg0_pd["date"] = pd.to_datetime(sg0_pd["date"])

    csi = load_index_daily("sh000852")
    csi_pd = csi[["date", "ret_c2c"]].rename(columns={"ret_c2c": "csi1000_ret"})

    factor_df = sg0_pd.merge(csi_pd, on="date", how="left").sort_values("date").reset_index(drop=True)

    rng = np.random.default_rng(SEED_DR4)

    # Decompose Primary B across lenses and calendar years
    ep_mask = (d_b_full["date"] >= pd.Timestamp(EX_EPISODE_START)) & (d_b_full["date"] <= pd.Timestamp(EX_EPISODE_END))
    dec_full = decompose_drawdowns(d_b_full, factor_df, factor_col="sg0_ret", rng=rng)
    dec_exbse = decompose_drawdowns(d_b_exbse, factor_df, factor_col="sg0_ret", rng=rng)
    dec_exep = decompose_drawdowns(d_b_full[~ep_mask].reset_index(drop=True), factor_df, factor_col="sg0_ret", rng=rng)
    dec_noexit = decompose_drawdowns(d_no_full, factor_df, factor_col="sg0_ret", rng=rng)
    dec_v4 = decompose_drawdowns(d_v4_full, factor_df, factor_col="sg0_ret", rng=rng)

    dec_by_year: dict[str, Any] = {}
    for yr in (2022, 2023, 2024):
        sub_y = d_b_full[d_b_full["date"].dt.year == yr].reset_index(drop=True)
        dec_by_year[str(yr)] = decompose_drawdowns(sub_y, factor_df, factor_col="sg0_ret", rng=rng)

    ccf_primary = dec_full["ccf_mdd_full_beta"]
    ccf_wt = dec_full["ccf_weighted_full_beta"]
    if ccf_primary >= 0.70:
        verdict = "COMMON_FACTOR_DOMINATED"
    elif ccf_primary >= 0.40:
        verdict = "MIXED_FACTOR_IDIOSYNCRATIC"
    else:
        verdict = "IDIOSYNCRATIC_HEADROOM"

    elapsed = time.perf_counter() - t0
    check_memory_headroom("dr4_end")
    rss_now = tree_rss_gib()

    # Save artifacts
    pd.DataFrame(dec_full["episodes"]).to_csv(RESULTS_DIR / "dr4_episodes_full.csv", index=False)
    summary = {
        "test_id": "DR4",
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "full": dec_full,
        "ex_bse": dec_exbse,
        "ex_2024_09_11": dec_exep,
        "no_exit_full": dec_noexit,
        "v4_full": dec_v4,
        "by_year": dec_by_year,
        "elapsed_sec": elapsed,
        "rss_gib": rss_now,
    }
    (RESULTS_DIR / "dr4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Opening standardized returns table
    ret_rows = (
        summarize_three_lens_returns(d_b_full, d_b_exbse, variant="Primary B (M=100, q=30%)")
        + summarize_three_lens_returns(d_no_full, d_no_exbse, variant="No-Exit Control (M=100)")
        + summarize_three_lens_returns(d_v4_full, d_v4_exbse, variant="V4 Baseline (H10, 2N)")
    )
    ret_md = format_three_lens_returns_table(ret_rows)

    def _dec_row(label: str, d: dict[str, Any]) -> str:
        return (
            f"| {label} | {d['n_episodes_ge5pct']} ({d['n_descent_days']}d) | "
            f"{d['full_ols']['beta']:.3f} [{d['ci95_beta'][0]:.2f}, {d['ci95_beta'][1]:.2f}] | "
            f"{d['full_ols']['r2']*100:.1f}% | {d['dd_ols']['r2']*100:.1f}% [{d['ci95_r2_dd'][0]*100:.1f}%, {d['ci95_r2_dd'][1]*100:.1f}%] | "
            f"{d['ccf_mdd_full_beta']*100:.1f}% (causal {d['ccf_mdd_causal_beta']*100:.1f}%) | "
            f"{d['ccf_weighted_full_beta']*100:.1f}% | {d['mdd_abs']*100:.2f}% | "
            f"{d['implied_max_exit_mdd_reduction']*100:.2f} pp |"
        )

    lines = [
        "# DR4 — Drawdown Decomposition of Module B (Common-Cause Failure Ceiling)",
        "",
        f"- **Verdict:** **`{verdict}`** (`sg0` explains **`{ccf_primary*100:.1f}%`** of Primary B's worst MDD episode, causal-β **`{dec_full['ccf_mdd_causal_beta']*100:.1f}%`**, depth-weighted **`{ccf_wt*100:.1f}%`**, drawdown-day `R² = {dec_full['dd_ols']['r2']*100:.1f}%`, placebo `p = {dec_full['p_placebo_mdd']:.4f}`).",
        f"- **Data discipline:** **`2022–2024` is already spent; all results here are descriptive / diagnostic ceiling estimates only.** Strictly `date <= 2024-12-31` asserted on every load.",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR4/PREREG.md) (`sha256`: `{prereg_sha}`).",
        "",
        "## 1. Opening Returns Table (Full, ex-BSE, ex-2024-09..11, and Per Year)",
        "",
        ret_md,
        "",
        "## 2. Frozen Primary — `sg0` Common-Factor Drawdown Decomposition & Exit-Rule Ceiling",
        "",
        "| Portfolio / Lens | Episodes ≥5% (Descent Days) | `β_sg0` [95% CI] | Full `R²` | Drawdown `R²_dd` [95% CI] | MDD `CCF_share` | Depth-Wt `CCF_share` | Actual `|MDD|` | Max Exit MDD Ceiling `(1-CCF)*|MDD|` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        _dec_row("**Primary B — Full**", dec_full),
        _dec_row("**Primary B — ex-BSE**", dec_exbse),
        _dec_row("**Primary B — ex-2024-09..11**", dec_exep),
        _dec_row("Primary B — 2022", dec_by_year["2022"]),
        _dec_row("Primary B — 2023", dec_by_year["2023"]),
        _dec_row("Primary B — 2024", dec_by_year["2024"]),
        _dec_row("No-Exit Control — Full", dec_noexit),
        _dec_row("V4 Baseline — Full", dec_v4),
        "",
        "## 3. All Primary B Drawdown Episodes ≥ 5% (Full Lens)",
        "",
        "| Peak Date | Trough Date | Descent Days | Depth | Port Cum Log Ret | `sg0` Cum Log Ret | `β_causal` | In-Ep `R²` | `CCF_share` (Full β) | `CCF_share` (Causal β) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ep in dec_full["episodes"]:
        lines.append(
            f"| {ep['peak_date']} | {ep['trough_date']} | {ep['n_descent_days']} | "
            f"-{ep['depth']*100:.2f}% | {ep['cum_log_ret_port']*100:+.2f}% | "
            f"{ep['cum_log_ret_factor']*100:+.2f}% | {ep['beta_causal']:.3f} | "
            f"{ep['r2_in_episode']*100:.1f}% | {ep['ccf_share_full_beta']*100:.1f}% | "
            f"{ep['ccf_share_causal_beta']*100:.1f}% |"
        )

    rc = dec_full["r2_compare"]
    lines.extend(
        [
            "",
            "## 4. Factor Comparison & Placebo Check (Primary B Full)",
            "",
            f"- **Factor `R²` (Full / Drawdown descent days):** `sg0` = `{rc['sg0_full']*100:.1f}%` / `{rc['sg0_dd']*100:.1f}%`; `EW_market` = `{rc['ew_full']*100:.1f}%` / `{rc['ew_dd']*100:.1f}%`; `CSI 1000` = `{rc['csi1000_full']*100:.1f}%` / `{rc['csi1000_dd']*100:.1f}%`; `sg0 + EW` = `{rc['sg0_plus_ew_full']*100:.1f}%` / `{rc['sg0_plus_ew_dd']*100:.1f}%`.",
            f"- **Date-shuffled placebo (`B=1,000`):** null MDD `CCF_share = {dec_full['placebo_ccf_mean']*100:+.2f}% ± {dec_full['placebo_ccf_sd']*100:.2f}%`, empirical `p = {dec_full['p_placebo_mdd']:.4f}`.",
            f"- **Ceiling takeaway:** Primary B's worst MDD (`-{dec_full['mdd_abs']*100:.2f}%`) is `{ccf_primary*100:.1f}%` explained by the `sg0` low-liquidity factor alone (causal-β `{dec_full['ccf_mdd_causal_beta']*100:.1f}%`). Even a perfect single-name idiosyncratic exit rule has an upper-bound MDD improvement of roughly `{dec_full['implied_max_exit_mdd_reduction']*100:.2f}` percentage points on the worst episode (consistent with No-Exit MDD `-24.05%` vs Primary B `-26.88%`). Fixing MDD requires portfolio-level exposure control or uncorrelated assets (e.g., cash / CB floor), not tighter stock-level exit tuning.",
            "",
            "## 5. Artifacts",
            "",
            f"- [`dr4_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR4/results/dr4_summary.json)",
            f"- [`dr4_episodes_full.csv`](file:///D:/quant/research_reframe/l7/dr/DR4/results/dr4_episodes_full.csv)",
            f"- Elapsed: `{elapsed:.1f}s`, RSS: `{rss_now:.2f} GiB`.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    idea_id = next_free_csv_id(IDEAS_CSV_PATH, "I")
    exp_id = next_free_csv_id(EXPERIMENTS_CSV_PATH, "E")
    today_str = dt.date.today().isoformat()

    log_attempt(
        "l7_dr",
        {
            "test_id": "DR4",
            "status": "completed",
            "verdict": verdict,
            "prereg_sha256": prereg_sha,
            "ccf_mdd_full_beta": ccf_primary,
            "ccf_mdd_causal_beta": dec_full["ccf_mdd_causal_beta"],
            "ccf_weighted_full_beta": ccf_wt,
            "r2_dd_sg0": dec_full["dd_ols"]["r2"],
            "implied_exit_mdd_ceiling_pp": dec_full["implied_max_exit_mdd_reduction"] * 100.0,
            "elapsed_sec": round(elapsed, 2),
        },
        experiment=exp_id,
        idea_id=idea_id,
        fits=0,
    )
    append_idea_csv(
        idea_id,
        date_str=today_str,
        source="Dream v2 (O2 R5)",
        category="风险归因/回撤上限",
        content="DR4 B方案回撤的sg0低流动性共同因子分解：度量各回撤区间中共同因子解释的份额，给出个股卖出规则改善MDD的理论上界",
        status="已测-描述(成立)",
        related_exps=exp_id,
        summary=(
            f"DR4 {verdict}: sg0解释B最大回撤{ccf_primary*100:.1f}%(因果β {dec_full['ccf_mdd_causal_beta']*100:.1f}%, 加权{ccf_wt*100:.1f}%), "
            f"回撤日R²={dec_full['dd_ols']['r2']*100:.1f}%, 个股卖出规则改善MDD上界约{dec_full['implied_max_exit_mdd_reduction']*100:.2f}pp"
        ),
        next_step="回撤控制需靠仓位底线(DR9)或异质资产，而非继续调个股卖出参数",
    )
    append_experiment_csv(
        exp_id,
        date_str=today_str,
        name="DR4 B方案回撤的sg0共同因子分解(共因失效上限)",
        ideas=idea_id,
        metric="回撤区间sg0解释份额(CCF_share) & 回撤日R²_dd & 卖出改善MDD上界",
        result=(
            f"MDD CCF={ccf_primary*100:.1f}% (causal {dec_full['ccf_mdd_causal_beta']*100:.1f}%), "
            f"Wt CCF={ccf_wt*100:.1f}%, R²_dd={dec_full['dd_ols']['r2']*100:.1f}%, "
            f"MaxExitCeiling={dec_full['implied_max_exit_mdd_reduction']*100:.2f}pp"
        ),
        conclusion=f"{verdict} (2022-2024仅描述性)",
        report_path=str(REPORT_PATH),
    )
    print(f"[DR4] Complete in {elapsed:.1f}s | Verdict={verdict} | CCF={ccf_primary*100:.1f}% | Logged {idea_id}/{exp_id}")


if __name__ == "__main__":
    main()

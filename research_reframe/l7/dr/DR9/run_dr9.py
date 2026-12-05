"""DR9: Grossman-Zhou Drawdown Floor on Module B (O3 1.2).

Strictly follows `D:\\quant\\research_reframe\\l7\\dr\\DR9\\PREREG.md`.
Causal exposure e_t = clip(m * (W_{t-1} - alpha * M_{t-1}) / W_{t-1}, 0, 1) with +/-0.10 no-trade band
and 25bp/|Delta e| switching cost. Compares against matched-MDD constant exposure Const(e_mdd)
and i.i.d. shuffled-returns control (B=500).
2022-2024 is already spent -> descriptive / candidate-only.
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

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    EXPERIMENTS_CSV_PATH,
    IDEAS_CSV_PATH,
    REFRAME_ROOT,
    sha256_file,
)
from research_reframe.common.ledger import LoserExitPolicy, run_loser_exit_ledger
from research_reframe.common.logging import (
    append_experiment_csv,
    append_idea_csv,
    log_attempt,
)
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    format_three_lens_returns_table,
    geometric_summary,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.common.stats import cdar_95, paired_stationary_bootstrap_mean_diff
from research_reframe.l7.dr.dr_utils import load_b_market_bundle, next_free_csv_id

DR9_DIR = REFRAME_ROOT / "l7" / "dr" / "DR9"
RESULTS_DIR = DR9_DIR / "results"
PREREG_PATH = DR9_DIR / "PREREG.md"
REPORT_PATH = DR9_DIR / "REPORT.md"

ALPHA_GRID: tuple[float, ...] = (0.75, 0.80, 0.85)
MULT_GRID: tuple[float, ...] = (1.0, 2.0, 3.0)
PEAK_GRID: tuple[str, ...] = ("all_time", "rolling_120d", "rolling_250d")
SWITCH_COST_RATE: float = 0.0025  # 25 bp one-way (matches B's ~47bp RT)
EXPOSURE_BAND: float = 0.10
N_SHUFFLE: int = 500
SEED_DR9: int = 2026120409


def run_grossman_zhou_overlay(
    returns: np.ndarray,
    *,
    alpha: float = 0.80,
    mult: float = 2.0,
    peak_mode: str = "all_time",
    band: float = EXPOSURE_BAND,
    switch_cost: float = SWITCH_COST_RATE,
) -> dict[str, Any]:
    """Causal Grossman-Zhou drawdown floor overlay on daily net returns `returns`."""
    r = np.asarray(returns, dtype=np.float64)
    n = len(r)
    w_hist = np.empty(n + 1, dtype=np.float64)
    w_hist[0] = 1.0
    e_arr = np.empty(n, dtype=np.float64)
    r_out = np.empty(n, dtype=np.float64)
    e_prev = 1.0
    total_to = 0.0
    breach_days = 0
    lock_days = 0

    for t in range(n):
        w_cur = w_hist[t]
        if peak_mode == "all_time":
            m_cur = float(np.max(w_hist[: t + 1]))
        elif peak_mode == "rolling_120d":
            m_cur = float(np.max(w_hist[max(0, t + 1 - 120) : t + 1]))
        elif peak_mode == "rolling_250d":
            m_cur = float(np.max(w_hist[max(0, t + 1 - 250) : t + 1]))
        else:
            raise ValueError(f"Unknown peak_mode={peak_mode!r}")

        cushion = max(0.0, (w_cur - alpha * m_cur) / max(w_cur, 1e-12))
        e_target = float(np.clip(mult * cushion, 0.0, 1.0))
        if abs(e_target - e_prev) > band or e_target == 0.0:
            e_t = e_target
        else:
            e_t = e_prev

        de = abs(e_t - e_prev)
        cost_t = switch_cost * de
        total_to += 0.5 * de
        r_t = e_t * r[t] - cost_t
        w_next = max(1e-9, w_cur * (1.0 + r_t))
        w_hist[t + 1] = w_next
        e_arr[t] = e_t
        r_out[t] = r_t
        e_prev = e_t

        if w_next < alpha * max(m_cur, w_next):
            breach_days += 1
        if e_t < 0.10:
            lock_days += 1

    geo = geometric_summary(r_out)
    return {
        "returns": r_out,
        "exposure": e_arr,
        "nav": w_hist[1:],
        "mean_exposure": float(np.mean(e_arr)),
        "overlay_ann_turnover": float(total_to / max(n, 1) * 252.0),
        "breach_days": int(breach_days),
        "lock_in_days": int(lock_days),
        "cdar95": float(cdar_95(r_out)),
        **geo,
    }


def solve_matched_mdd_exposure(returns: np.ndarray, target_mdd: float) -> tuple[float, np.ndarray]:
    """Find constant exposure `e in [0, 1]` whose realized MDD matches `target_mdd` (negative decimal)."""
    r = np.asarray(returns, dtype=np.float64)
    target_abs = abs(float(target_mdd))

    def _mdd_abs(e: float) -> float:
        nav = np.cumprod(1.0 + e * r)
        pk = np.maximum.accumulate(np.r_[1.0, nav])[1:]
        return float(abs(np.min(nav / pk - 1.0)))

    if _mdd_abs(1.0) <= target_abs:
        return 1.0, r.copy()
    lo, hi = 0.0, 1.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if _mdd_abs(mid) < target_abs:
            lo = mid
        else:
            hi = mid
    e_star = 0.5 * (lo + hi)
    return float(e_star), e_star * r


def _overlay_daily_df(base_df: pd.DataFrame, r_new: np.ndarray, extra_to_frac: np.ndarray | None = None) -> pd.DataFrame:
    df = base_df[["date"]].copy()
    df["return_"] = r_new
    df["nav"] = 1e6 * np.cumprod(1.0 + r_new)
    if "turnover_notional" in base_df.columns:
        prev_nav = df["nav"].shift(1, fill_value=1e6)
        base_to_frac = base_df["turnover_notional"].to_numpy() / base_df["nav"].shift(1, fill_value=1e6).to_numpy()
        ex_f = extra_to_frac if extra_to_frac is not None else np.zeros(len(df))
        df["turnover_notional"] = (base_to_frac + ex_f) * prev_nav.to_numpy()
    return df


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prereg_sha = sha256_file(PREREG_PATH)
    print(f"[DR9] PREREG sha256: {prereg_sha}")

    bundle = load_b_market_bundle()
    pol_b = LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)
    d_b_full, _, _ = run_loser_exit_ledger(None, None, pol_b, prepared=bundle["prepared"], precomputed_signals=bundle["signals_full"])
    d_b_exbse, _, _ = run_loser_exit_ledger(None, None, pol_b, prepared=bundle["prepared"], precomputed_signals=bundle["signals_exbse"])

    r_full = d_b_full["return_"].to_numpy(dtype=np.float64)
    r_exbse = d_b_exbse["return_"].to_numpy(dtype=np.float64)
    ep_mask = ((d_b_full["date"] >= pd.Timestamp(EX_EPISODE_START)) & (d_b_full["date"] <= pd.Timestamp(EX_EPISODE_END))).to_numpy()

    # Check daily lag-1 autocorrelation of Primary B (O3 1.2 H2 mechanism)
    ac1_b = float(np.corrcoef(r_full[:-1], r_full[1:])[0, 1])

    # Run full 27-cell GZ grid on Primary B Full
    grid_rows: list[dict[str, Any]] = []
    prim_gz_full: dict[str, Any] | None = None
    roll250_gz_full: dict[str, Any] | None = None

    for pm in PEAK_GRID:
        for a_val in ALPHA_GRID:
            for m_val in MULT_GRID:
                gz = run_grossman_zhou_overlay(r_full, alpha=a_val, mult=m_val, peak_mode=pm)
                e_mdd, r_cmdd = solve_matched_mdd_exposure(r_full, gz["mdd"])
                g_cmdd = geometric_summary(r_cmdd)
                r_cbar = gz["mean_exposure"] * r_full
                g_cbar = geometric_summary(r_cbar)

                # ex-2024-09..11 slice of GZ vs same-MDD constant exposure on ex-ep
                gz_exep_geo = geometric_summary(gz["returns"][~ep_mask])
                e_mdd_ex, r_cmdd_ex = solve_matched_mdd_exposure(r_full[~ep_mask], gz_exep_geo["mdd"])
                g_cmdd_ex = geometric_summary(r_cmdd_ex)

                row = {
                    "peak_mode": pm,
                    "alpha": a_val,
                    "mult": m_val,
                    "gz_full_g": gz["log_growth"],
                    "gz_full_cagr": gz["cagr"],
                    "gz_full_mdd": gz["mdd"],
                    "gz_full_calmar": gz["calmar"],
                    "gz_full_sharpe": gz["sharpe"],
                    "gz_mean_exp": gz["mean_exposure"],
                    "gz_breach_days": gz["breach_days"],
                    "gz_lock_days": gz["lock_in_days"],
                    "e_mdd_const": e_mdd,
                    "cmdd_full_g": g_cmdd["log_growth"],
                    "cmdd_full_calmar": g_cmdd["calmar"],
                    "delta_g_vs_cmdd_full": gz["log_growth"] - g_cmdd["log_growth"],
                    "cbar_full_g": g_cbar["log_growth"],
                    "delta_g_vs_cbar_full": gz["log_growth"] - g_cbar["log_growth"],
                    "gz_exep_g": gz_exep_geo["log_growth"],
                    "cmdd_exep_g": g_cmdd_ex["log_growth"],
                    "delta_g_vs_cmdd_exep": gz_exep_geo["log_growth"] - g_cmdd_ex["log_growth"],
                }
                grid_rows.append(row)
                if pm == "all_time" and a_val == 0.80 and m_val == 2.0:
                    prim_gz_full = {**gz, "e_mdd": e_mdd, "r_cmdd": r_cmdd, "e_mdd_ex": e_mdd_ex, "r_cmdd_ex": r_cmdd_ex}
                if pm == "rolling_250d" and a_val == 0.80 and m_val == 2.0:
                    roll250_gz_full = {**gz, "e_mdd": e_mdd, "r_cmdd": r_cmdd}

    assert prim_gz_full is not None and roll250_gz_full is not None
    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv(RESULTS_DIR / "dr9_grid_27.csv", index=False)

    # ex-BSE for primary GZ and its matched-MDD constant exposure
    prim_gz_exbse = run_grossman_zhou_overlay(r_exbse, alpha=0.80, mult=2.0, peak_mode="all_time")
    e_mdd_exbse, r_cmdd_exbse = solve_matched_mdd_exposure(r_exbse, prim_gz_exbse["mdd"])
    roll250_gz_exbse = run_grossman_zhou_overlay(r_exbse, alpha=0.80, mult=2.0, peak_mode="rolling_250d")

    # Paired stationary bootstrap on primary GZ vs Const(e_mdd)
    def _paired_lg(ra: np.ndarray, rb: np.ndarray) -> dict[str, Any]:
        la = np.log1p(np.maximum(ra, -0.999999)) * TRADING_DAYS_PER_YEAR_CN
        lb = np.log1p(np.maximum(rb, -0.999999)) * TRADING_DAYS_PER_YEAR_CN
        return paired_stationary_bootstrap_mean_diff(la, lb, mean_block=20.0, n_boot=5000, seed=SEED_DR9)

    p_full = _paired_lg(prim_gz_full["returns"], prim_gz_full["r_cmdd"])
    p_exbse = _paired_lg(prim_gz_exbse["returns"], r_cmdd_exbse)
    p_exep = _paired_lg(prim_gz_full["returns"][~ep_mask], prim_gz_full["r_cmdd_ex"])

    # Shuffled-returns control (B = 500 i.i.d. permutations of B's daily returns)
    rng = np.random.default_rng(SEED_DR9)
    shuf_dg = np.empty(N_SHUFFLE, dtype=np.float64)
    for b in range(N_SHUFFLE):
        rs = r_full[rng.permutation(len(r_full))]
        gz_s = run_grossman_zhou_overlay(rs, alpha=0.80, mult=2.0, peak_mode="all_time")
        _, r_cm_s = solve_matched_mdd_exposure(rs, gz_s["mdd"])
        shuf_dg[b] = gz_s["log_growth"] - geometric_summary(r_cm_s)["log_growth"]

    obs_dg = p_full["mean_diff"]
    p_shuf = float((1 + np.sum(shuf_dg >= obs_dg)) / (N_SHUFFLE + 1))

    n_grid_win = int((df_grid["delta_g_vs_cmdd_full"] > 0).sum())
    if obs_dg > 0 and p_full["p_two_sided"] < 0.05 and n_grid_win >= 18 and p_shuf < 0.05:
        verdict = "PASS_CANDIDATE"
    else:
        verdict = "FAIL_MATCHED_MDD"

    elapsed = time.perf_counter() - t0
    check_memory_headroom("dr9_end")
    rss_now = tree_rss_gib()

    summary = {
        "test_id": "DR9",
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "b_daily_ac1": ac1_b,
        "primary_full": p_full,
        "primary_exbse": p_exbse,
        "primary_exep": p_exep,
        "e_mdd_full": prim_gz_full["e_mdd"],
        "e_mdd_exbse": e_mdd_exbse,
        "e_mdd_exep": prim_gz_full["e_mdd_ex"],
        "n_grid_beat_cmdd_out_of_27": n_grid_win,
        "shuffle_control": {
            "n_reps": N_SHUFFLE,
            "mean_dg": float(np.mean(shuf_dg)),
            "sd_dg": float(np.std(shuf_dg, ddof=1)),
            "p_shuf": p_shuf,
        },
        "elapsed_sec": elapsed,
        "rss_gib": rss_now,
    }
    (RESULTS_DIR / "dr9_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Opening standardized returns table
    de_prim_f = np.abs(np.diff(np.r_[1.0, prim_gz_full["exposure"]]))
    de_prim_b = np.abs(np.diff(np.r_[1.0, prim_gz_exbse["exposure"]]))
    df_gz_prim_f = _overlay_daily_df(d_b_full, prim_gz_full["returns"], de_prim_f)
    df_gz_prim_b = _overlay_daily_df(d_b_exbse, prim_gz_exbse["returns"], de_prim_b)
    df_cmdd_f = _overlay_daily_df(d_b_full, prim_gz_full["r_cmdd"])
    df_cmdd_b = _overlay_daily_df(d_b_exbse, r_cmdd_exbse)
    df_r250_f = _overlay_daily_df(d_b_full, roll250_gz_full["returns"])
    df_r250_b = _overlay_daily_df(d_b_exbse, roll250_gz_exbse["returns"])

    ret_rows = (
        summarize_three_lens_returns(df_gz_prim_f, df_gz_prim_b, variant="GZ Primary (α=0.80, m=2, All-Time)")
        + summarize_three_lens_returns(df_cmdd_f, df_cmdd_b, variant=f"Const Matched-MDD (e={prim_gz_full['e_mdd']:.2f})")
        + summarize_three_lens_returns(df_r250_f, df_r250_b, variant="GZ Rolling-250d (α=0.80, m=2)")
        + summarize_three_lens_returns(d_b_full, d_b_exbse, variant="Unhedged Primary B (e=1.00)")
    )
    ret_md = format_three_lens_returns_table(ret_rows)

    lines = [
        "# DR9 — Grossman–Zhou Drawdown Floor on Module B Report",
        "",
        f"- **Verdict:** **`{verdict}`** (Frozen primary `α=0.80, m=2, all_time` vs Matched-MDD `Const(e={prim_gz_full['e_mdd']:.2f})`: Full `Δg = {p_full['mean_diff']:+.2%}` [`p={p_full['p_two_sided']:.4f}`], `ex-BSE Δg = {p_exbse['mean_diff']:+.2%}` [`p={p_exbse['p_two_sided']:.4f}`], `ex-2024-09..11 Δg = {p_exep['mean_diff']:+.2%}` [`p={p_exep['p_two_sided']:.4f}`]; Grid wins vs `Const(e_mdd)`: `{n_grid_win}/27`; Shuffled-returns control `p_shuf = {p_shuf:.4f}`).",
        f"- **Data discipline:** **`2022–2024` is already spent; all results here are descriptive / candidate-only.** Strictly `date <= 2024-12-31` asserted on every load.",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR9/PREREG.md) (`sha256`: `{prereg_sha}`).",
        "",
        "## 1. Opening Returns Table (Full, ex-BSE, ex-2024-09..11, and Per Year)",
        "",
        ret_md,
        "",
        "## 2. Frozen Primary Test (`GZ` vs Matched-MDD `Const(e_mdd)` & Shuffled-Returns Control)",
        "",
        "| Lens | GZ `g` | Matched-MDD `e_mdd` | `Const(e_mdd)` `g` | `Δ Log-Growth (×242)` | Boot SE | 2-sided `p` |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **Full** | {p_full['mean_a']:+.2%} | {prim_gz_full['e_mdd']:.3f} | {p_full['mean_b']:+.2%} | **{p_full['mean_diff']:+.2%}** | {p_full['boot_se']:.2%} | {p_full['p_two_sided']:.4f} |",
        f"| **ex-BSE** | {p_exbse['mean_a']:+.2%} | {e_mdd_exbse:.3f} | {p_exbse['mean_b']:+.2%} | **{p_exbse['mean_diff']:+.2%}** | {p_exbse['boot_se']:.2%} | {p_exbse['p_two_sided']:.4f} |",
        f"| **ex-2024-09..11** | {p_exep['mean_a']:+.2%} | {prim_gz_full['e_mdd_ex']:.3f} | {p_exep['mean_b']:+.2%} | **{p_exep['mean_diff']:+.2%}** | {p_exep['boot_se']:.2%} | {p_exep['p_two_sided']:.4f} |",
        "",
        f"- **Mechanism check (Shuffled-Returns Control, `B=500`):** Primary B daily return lag-1 autocorrelation `AC(1) = {ac1_b:+.4f}`. Under i.i.d. return shuffling, `Δg(GZ − Const_mdd) = {np.mean(shuf_dg):+.2%} ± {np.std(shuf_dg, ddof=1):.2%}`; observed `{obs_dg:+.2%}` → empirical `p_shuf = {p_shuf:.4f}`.",
        "",
        "## 3. Full 27-Cell Grossman–Zhou Surface (Primary B Full)",
        "",
        "| Peak Mode | `α` | `m` | Mean `e` | GZ `g` | GZ MDD | `e_mdd` | `Const(e_mdd)` `g` | `Δg` (Matched MDD) | ex-ep `Δg` | Lock-In Days | Breach Days |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in grid_rows:
        lines.append(
            f"| {r['peak_mode']} | {r['alpha']:.2f} | {r['mult']:.0f} | {r['gz_mean_exp']:.2f} | "
            f"{r['gz_full_g']:+.2%} | {r['gz_full_mdd']:+.2%} | {r['e_mdd_const']:.2f} | "
            f"{r['cmdd_full_g']:+.2%} | {r['delta_g_vs_cmdd_full']:+.2%} | {r['delta_g_vs_cmdd_exep']:+.2%} | "
            f"{r['gz_lock_days']} | {r['gz_breach_days']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Artifacts",
            "",
            f"- [`dr9_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR9/results/dr9_summary.json)",
            f"- [`dr9_grid_27.csv`](file:///D:/quant/research_reframe/l7/dr/DR9/results/dr9_grid_27.csv)",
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
            "test_id": "DR9",
            "status": "completed",
            "verdict": verdict,
            "prereg_sha256": prereg_sha,
            "delta_g_matched_mdd_full": obs_dg,
            "p_matched_mdd_full": p_full["p_two_sided"],
            "delta_g_matched_mdd_exep": p_exep["mean_diff"],
            "n_grid_beat_cmdd": n_grid_win,
            "p_shuf": p_shuf,
            "b_ac1": ac1_b,
            "elapsed_sec": round(elapsed, 2),
        },
        experiment=exp_id,
        idea_id=idea_id,
        fits=0,
    )
    append_idea_csv(
        idea_id,
        date_str=today_str,
        source="Dream v2 (O3 1.2)",
        category="风控/回撤底线",
        content="DR9 B方案Grossman-Zhou回撤底线：e=clip(m*(W-αM)/W,0,1)，对比同回撤固定仓位Const(e_mdd)及收益打乱对照",
        status="已测-有效" if verdict == "PASS_CANDIDATE" else "已测-无效",
        related_exps=exp_id,
        summary=(
            f"DR9 {verdict}: 主格(α=0.80,m=2) vs 同MDD固定仓位 Full Δg={obs_dg:+.2%}(p={p_full['p_two_sided']:.4f}), "
            f"ex-ep Δg={p_exep['mean_diff']:+.2%}; 27格中{n_grid_win}/27胜出; 打乱对照p_shuf={p_shuf:.4f}"
        ),
        next_step="若不如固定降仓，则用静态固定仓位或异质资产控回撤",
    )
    append_experiment_csv(
        exp_id,
        date_str=today_str,
        name="DR9 Grossman-Zhou回撤底线(27格 vs 同MDD固定仓位 & 打乱对照)",
        ideas=idea_id,
        metric="同MDD下 Δ对数增长(GZ - Const(e_mdd)) & 打乱对照p_shuf",
        result=(
            f"Full Δg={obs_dg:+.2%}(p={p_full['p_two_sided']:.4f}), ex-ep Δg={p_exep['mean_diff']:+.2%}, "
            f"Grid={n_grid_win}/27, p_shuf={p_shuf:.4f}"
        ),
        conclusion=f"{verdict} (2022-2024仅描述性/候选)",
        report_path=str(REPORT_PATH),
    )
    print(f"[DR9] Complete in {elapsed:.1f}s | Verdict={verdict} | Δg_mdd={obs_dg:+.2%} | Logged {idea_id}/{exp_id}")


if __name__ == "__main__":
    main()

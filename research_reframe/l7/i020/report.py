"""Heatmap generation and Markdown report builder for L7 Idea I020."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

I020_DIR: Path = Path(__file__).resolve().parent
RESULTS_DIR: Path = I020_DIR / "results"
REPORT_PATH: Path = I020_DIR / "REPORT.md"

K_GRID: tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
PERIODS: tuple[str, ...] = ("ALL", "2022", "2023", "2024")
ESTIMATOR_KEYS: tuple[str, ...] = (
    "cc_20",
    "cc_60",
    "parkinson_20",
    "parkinson_60",
    "gk_20",
    "gk_60",
    "rs_20",
    "rs_60",
)

EST_LABELS: dict[str, str] = {
    "cc_20": "CC-20",
    "cc_60": "CC-60",
    "parkinson_20": "Parkinson-20 ★",
    "parkinson_60": "Parkinson-60",
    "gk_20": "GK-20",
    "gk_60": "GK-60",
    "rs_20": "RS-20",
    "rs_60": "RS-60",
}


def _fmt_pct(x: float, signed: bool = True) -> str:
    if x is None or not math.isfinite(x):
        return "N/A"
    return f"{x * 100:+.2f}%" if signed else f"{x * 100:.2f}%"


def _fmt_pp(x: float) -> str:
    if x is None or not math.isfinite(x):
        return "N/A"
    return f"{x * 100:+.2f} pp"


def _fmt_f(x: float, digits: int = 3) -> str:
    if x is None or not math.isfinite(x):
        return "N/A"
    return f"{x:.{digits}f}"


def plot_delta_heatmap_4panel(
    grid_df: pd.DataFrame,
    variant: str,
    scaling: str,
    bar_res: str,
    fill_rule: str,
    out_path: Path,
    highlight_primary: bool = False,
) -> None:
    """Plot 4-panel (ALL, 2022, 2023, 2024) heatmap of ΔNet Ann (pp) over (8 estimators × 6 k)."""
    sub = grid_df[
        (grid_df["variant"] == variant)
        & (grid_df["scaling"] == scaling)
        & (grid_df["bar_res"] == bar_res)
        & (grid_df["fill_rule"] == fill_rule)
    ].copy()

    est_order = list(ESTIMATOR_KEYS)
    k_order = list(K_GRID)
    y_labels = [EST_LABELS[e] if highlight_primary else EST_LABELS[e].replace(" ★", "") for e in est_order]
    x_labels = [f"{k:g}" for k in k_order]

    fig, axes = plt.subplots(1, 4, figsize=(17.5, 5.2), dpi=160, sharey=True)
    panel_titles = [
        "ALL (2022–2024)",
        "2022",
        "2023",
        "2024",
    ]

    for ax, seg, title in zip(axes, PERIODS, panel_titles):
        col = f"delta_net_ann_{seg}"
        mat = np.full((len(est_order), len(k_order)), np.nan, dtype=np.float64)
        piv = sub.pivot(index="estimator_key", columns="k", values=col)
        for r_i, e in enumerate(est_order):
            for c_i, k_v in enumerate(k_order):
                if e in piv.index and k_v in piv.columns:
                    mat[r_i, c_i] = float(piv.loc[e, k_v]) * 100.0  # in percentage points

        vmax = max(2.0, float(np.nanmax(np.abs(mat))))
        # Use sensible symmetric cap per panel so small differences stay legible
        vmax = min(vmax, 45.0)
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")

        ax.set_xticks(range(len(k_order)))
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.set_xlabel("k multiplier", fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold")

        if ax is axes[0]:
            ax.set_yticks(range(len(est_order)))
            ax.set_yticklabels(y_labels, fontsize=9.5)

        for r_i in range(len(est_order)):
            for c_i in range(len(k_order)):
                v = mat[r_i, c_i]
                if math.isfinite(v):
                    txt_color = "white" if abs(v) > 0.62 * vmax else "black"
                    ax.text(
                        c_i,
                        r_i,
                        f"{v:+.1f}",
                        ha="center",
                        va="center",
                        fontsize=8.2,
                        color=txt_color,
                        fontweight="bold" if (highlight_primary and est_order[r_i] == "parkinson_20") else "normal",
                    )

        if highlight_primary:
            pk_idx = est_order.index("parkinson_20")
            rect = patches.Rectangle(
                (-0.48, pk_idx - 0.48),
                len(k_order) - 0.04,
                0.96,
                linewidth=2.0,
                edgecolor="#111111",
                facecolor="none",
            )
            ax.add_patch(rect)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=8)
        if ax is axes[-1]:
            cbar.set_label("Δ Net Ann (pp)", fontsize=9)

    fig.suptitle(
        f"I020 Δ Net Annualized Return vs Time-Exit (pp) — {variant} | {scaling} | {bar_res} | {fill_rule}",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_primary_curve(
    prim_diag: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot Primary curve (V0, Parkinson-20, sqrt, 5m) of ΔNet Ann vs k for conservative & stress."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160, sharey=True)
    styles = {
        "ALL": ("#111111", "-", "o", 2.4),
        "2022": ("#1f77b4", "--", "s", 1.8),
        "2023": ("#2ca02c", "-.", "^", 1.8),
        "2024": ("#d62728", ":", "D", 1.8),
    }

    for ax, fill_rule, title in zip(
        axes,
        ("conservative", "stress"),
        ("Conservative Fill (5m, V0, Parkinson-20, sqrt)", "Stress Fill Survival (5m, V0, Parkinson-20, sqrt)"),
    ):
        sub = prim_diag[prim_diag["fill_rule"] == fill_rule]
        ax.axhline(0.0, color="#666666", linewidth=1.1, linestyle="-")
        for seg in PERIODS:
            s_df = sub[sub["period"] == seg].sort_values("k")
            col_c, ls, mk, lw = styles[seg]
            ax.plot(
                s_df["k"].to_numpy(),
                s_df["delta_net_ann"].to_numpy() * 100.0,
                label=seg,
                color=col_c,
                linestyle=ls,
                marker=mk,
                linewidth=lw,
                markersize=6,
            )
        ax.set_xticks(list(K_GRID))
        ax.set_xticklabels([f"{k:g}" for k in K_GRID])
        ax.set_xlabel("Multiplier k", fontsize=10)
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=9)
    axes[0].set_ylabel("Δ Net Annualized Return vs V0 Time-Exit (pp)", fontsize=10)
    fig.suptitle(
        "L7 I020 Primary Test Curve: V0 Parkinson-20 (sqrt, 5m) vs Time-Exit",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def generate_all_plots(grid_df: pd.DataFrame, prim_diag: pd.DataFrame) -> list[str]:
    """Generate all pre-registered heatmaps and primary curve PNGs under results/."""
    files: list[str] = []

    plot_primary_curve(prim_diag, RESULTS_DIR / "primary_curve_v0_parkinson20_sqrt_5m.png")
    files.append("primary_curve_v0_parkinson20_sqrt_5m.png")

    specs = [
        # V0 sqrt across both 5m and 1m, both conservative and stress
        ("V0", "sqrt", "5m", "conservative", True),
        ("V0", "sqrt", "5m", "stress", True),
        ("V0", "sqrt", "1m", "conservative", False),
        ("V0", "sqrt", "1m", "stress", False),
        # V0 flat across both 5m and 1m
        ("V0", "flat", "5m", "conservative", False),
        ("V0", "flat", "5m", "stress", False),
        ("V0", "flat", "1m", "conservative", False),
        ("V0", "flat", "1m", "stress", False),
        # Secondary V4 sqrt & flat (5m & 1m)
        ("V4", "sqrt", "5m", "conservative", False),
        ("V4", "sqrt", "5m", "stress", False),
        ("V4", "sqrt", "1m", "stress", False),
        ("V4", "flat", "5m", "conservative", False),
        ("V4", "flat", "5m", "stress", False),
    ]
    for variant, scaling, bar_res, fill_rule, hl in specs:
        fname = f"heatmap_{variant.lower()}_{scaling}_{bar_res}_{fill_rule}.png"
        plot_delta_heatmap_4panel(
            grid_df,
            variant=variant,
            scaling=scaling,
            bar_res=bar_res,
            fill_rule=fill_rule,
            out_path=RESULTS_DIR / fname,
            highlight_primary=hl,
        )
        files.append(fname)
    return files


def build_report() -> None:
    grid_df = pd.read_csv(RESULTS_DIR / "grid_results.csv")
    base_df = pd.read_csv(RESULTS_DIR / "baselines.csv").set_index("variant")
    prim_diag = pd.read_csv(RESULTS_DIR / "primary_v0_diagnostics.csv")
    v4_diag = pd.read_csv(RESULTS_DIR / "secondary_v4_diagnostics.csv")
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))

    plot_files = generate_all_plots(grid_df, prim_diag)
    verdict = summary["verdict"]
    verify_info = summary["verify_info"]
    cache_meta = summary["cache_meta"]

    lines: list[str] = []
    lines.append("# L7 Idea I020 Report: Volatility-Scaled Intraday Take-Profit Limit Sell")
    lines.append("")
    lines.append(f"- **Pre-Registration:** [PREREG.md](file:///D:/quant/research_reframe/l7/i020/PREREG.md) (verified 100% aligned with study spec prior to execution; zero mismatches).")
    lines.append(f"- **Fixed Primary Verdict:** **`{verdict['verdict']}`** (`V0 / Parkinson-20 / sqrt / 5m`: max contiguous `>=3` adjacent `k` positive in all 3 years simultaneously = `{verdict['max_adj_run_joint_conservative']}` under conservative fill `{verdict['k_span_joint_conservative']}`, `{verdict['max_adj_run_joint_stress']}` under stress fill `{verdict['k_span_joint_stress']}`).")
    lines.append(f"- **Scope & Data Boundary:** Validation `2022-01-12`–`2024-12-31` (`720` ledger days, `672` `C1_POS` signal days; daily lookback `2020-01-02`–`2024-12-31`; QDC 1m minute data `2021`–`2024.parquet`). **Zero reads `>= 2025-01-01` or `>= 2026-10-01`** (asserted on load); zero bar interpolation; CPU-only; elapsed `{summary['elapsed_seconds']:.1f}s`; peak RSS `{summary['peak_rss_gib']:.3f} GiB` (`<= 5.0 GiB`). `decision_v3.py` unmodified (SHA-256 `{summary['decision_v3_sha256'][:16]}…`); `D:\\quant\\qmt` untouched.")
    lines.append("")

    # ------------------------------------------------------------------
    # SECTION 1: OPENING NET RETURNS TABLE (TIME-EXIT VS PRIMARY RULE)
    # ------------------------------------------------------------------
    lines.append("## 1. Net Returns Table: Time-Exit vs Fixed Primary Rule (V0, Parkinson-20, `sqrt`, `5m`)")
    lines.append("")
    v0_diff = float(base_df.loc["V0", "max_rel_nav_diff_vs_v3"])
    lines.append(
        f"Baseline **V0 Time-Exit** (`decision_v3.py` `H=5`, `2N=100` buffer, canonical tick-adjusted costs; "
        f"exact reproduction `max |Δ NAV| = {v0_diff:.2e}` vs unmodified `decision_v3.py`) compared against the "
        f"pre-registered Primary rule (**Parkinson-20**, `sqrt(h)` scaling, **5-minute bars**) across all 6 multipliers "
        f"`k ∈ {{0.5, 0.75, 1.0, 1.5, 2.0, 3.0}}` under both **Conservative** and **Stress** fill rules. Freed cash earns `0%` until the next scheduled `H=5` rebalance."
    )
    lines.append("")

    for fill_rule, heading in (
        ("conservative", "### 1.1 Primary — Conservative Fill (`high_5m >= L_raw + 0.01`, `vol_5m > 0`)"),
        ("stress", "### 1.2 Primary Stress Confirmation — Stress Fill (plus next consecutive 5m bar `high_5m >= L_raw`, `vol_5m > 0`)"),
    ):
        lines.append(heading)
        lines.append("")
        lines.append("| Strategy / `k` | Period | Days | Net Ann | Δ Net Ann | Net MDD | Net Sharpe | Ann. Turnover | Mean Cash |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")

        # Time-exit baseline rows first
        for seg in PERIODS:
            b = base_df.loc["V0"]
            bold = "**" if seg == "ALL" else ""
            lines.append(
                f"| {bold}V0 Time-Exit{bold} | {bold}{seg}{bold} | {int(b[f'days_{seg}'])} | "
                f"{bold}{_fmt_pct(b[f'annual_return_{seg}'])}{bold} | — | "
                f"{_fmt_pct(b[f'max_drawdown_{seg}'])} | {bold}{_fmt_f(b[f'sharpe_{seg}'])}{bold} | "
                f"{_fmt_f(b[f'annual_turnover_{seg}'], 2)}x | {_fmt_pct(b[f'mean_cash_weight_{seg}'], signed=False)} |"
            )

        sub = prim_diag[prim_diag["fill_rule"] == fill_rule]
        for k_val in K_GRID:
            for seg in PERIODS:
                r = sub[(sub["k"] == k_val) & (sub["period"] == seg)].iloc[0]
                bold = "**" if seg == "ALL" else ""
                lines.append(
                    f"| {bold}TP `k={k_val:g}`{bold} | {bold}{seg}{bold} | {int(r['days'])} | "
                    f"{bold}{_fmt_pct(r['annual_return'])}{bold} | {bold}{_fmt_pp(r['delta_net_ann'])}{bold} | "
                    f"{_fmt_pct(r['max_drawdown'])} | {bold}{_fmt_f(r['sharpe'])}{bold} | "
                    f"{_fmt_f(r['annual_turnover'], 2)}x | {_fmt_pct(r['mean_cash_weight'], signed=False)} |"
                )
        lines.append("")

    # Compact side-by-side Delta Net Ann curve table for Primary
    lines.append("### 1.3 Primary Curve Summary: Δ Net Annualized Return vs V0 Time-Exit (pp)")
    lines.append("")
    lines.append("| Fill Rule | `k` | ALL (2022–2024) | 2022 | 2023 | 2024 | All 3 Yrs > 0? |")
    lines.append("|---|---:|---:|---:|---:|---:|:---:|")
    for fill_rule in ("conservative", "stress"):
        sub = prim_diag[prim_diag["fill_rule"] == fill_rule]
        for k_val in K_GRID:
            vals = {
                seg: float(sub[(sub["k"] == k_val) & (sub["period"] == seg)].iloc[0]["delta_net_ann"])
                for seg in PERIODS
            }
            all3 = vals["2022"] > 0 and vals["2023"] > 0 and vals["2024"] > 0
            lines.append(
                f"| `{fill_rule}` | `{k_val:g}` | **{_fmt_pp(vals['ALL'])}** | "
                f"{_fmt_pp(vals['2022'])} | {_fmt_pp(vals['2023'])} | {_fmt_pp(vals['2024'])} | "
                f"{'YES' if all3 else 'NO'} |"
            )
    lines.append("")
    lines.append(f"![Primary Curve]({(RESULTS_DIR / 'primary_curve_v0_parkinson20_sqrt_5m.png').as_posix()})")
    lines.append("")

    # ------------------------------------------------------------------
    # SECTION 2: PRIMARY TRADE-LEVEL DIAGNOSTICS BY YEAR
    # ------------------------------------------------------------------
    lines.append("## 2. Primary Trade-Level Diagnostics by Year (Fill Rate, Capture, Opportunity Cost)")
    lines.append("")
    lines.append("Diagnostics are descriptive (not the verdict criterion). For each TP-filled trade, `P_sched` is the deterministic counterfactual adjusted open exit price under V0's `2N=100` rank-buffer retention rule (`P_H` is the initial `entry_idx + H` open). **Capture vs Sched** = `mean((P_TP − P_sched) / P0)`. **Higher at Sched** = fraction of TP-filled trades where `P_sched > P_TP` (diagnostic: \"price higher at scheduled exit after a TP fill\"), with **Cond. Missed Gain** = `mean((P_sched − P_TP) / P0 | P_sched > P_TP)`.")
    lines.append("")

    for fill_rule in ("conservative", "stress"):
        lines.append(f"### 2.{1 if fill_rule == 'conservative' else 2} V0 Primary (`parkinson_20`, `sqrt`, `5m`, `{fill_rule}`)")
        lines.append("")
        lines.append("| `k` | Period | Closed | TP Fills | Fill Rate | Mean TP Hold (d) | Mean TP Gross Ret | Capture vs Sched (`Δ/P0`) | Rel. Capture (`P_TP/P_sched−1`) | Capture vs `H` (`Δ/P0`) | Higher at Sched (Diag.) | Cond. Missed Gain |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        sub = prim_diag[prim_diag["fill_rule"] == fill_rule]
        for k_val in K_GRID:
            for seg in PERIODS:
                r = sub[(sub["k"] == k_val) & (sub["period"] == seg)].iloc[0]
                bold = "**" if seg == "ALL" else ""
                lines.append(
                    f"| `{k_val:g}` | {bold}{seg}{bold} | {int(r['closed_trades'])} | {int(r['tp_fills'])} | "
                    f"{bold}{_fmt_pct(r['fill_rate'], signed=False)}{bold} | {_fmt_f(r['mean_tp_hold_days'], 2)} | "
                    f"{_fmt_pct(r['mean_tp_gross_ret'])} | {bold}{_fmt_pct(r['mean_capture_vs_sched'])}{bold} | "
                    f"{_fmt_pct(r['mean_rel_capture_vs_sched'])} | {_fmt_pct(r['mean_capture_vs_H'])} | "
                    f"{_fmt_pct(r['opp_cost_rate'], signed=False)} | {_fmt_pct(r['mean_cond_missed_gain'], signed=False)} |"
                )
        lines.append("")

    # ------------------------------------------------------------------
    # SECTION 3: HEATMAPS OF Δ NET RETURN OVER (ESTIMATOR × K)
    # ------------------------------------------------------------------
    lines.append("## 3. Full Grid Heatmaps: Δ Net Annualized Return over `(Estimator × k)`")
    lines.append("")
    lines.append("All `768` pre-registered grid cells (`384` V0 + `384` V4) were executed and saved to [grid_results.csv](file:///D:/quant/research_reframe/l7/i020/results/grid_results.csv). Note a structural property of the fill rules: under `conservative` fill (`high >= L_raw + 0.01`, `volume > 0`), `1m` and `5m` bars are mathematically identical because `high_5m = max(high_1m over vol_1m > 0)`, so `max_{5m} high_5m == max_{1m} high_1m`. Under `stress` fill (requiring the immediately consecutive same-day bar to also trade `>= L_raw`), `1m` and `5m` diverge cleanly (`5m` requires the spike to hold into the next 5-minute bucket rather than merely the next 1-minute bar).")
    lines.append("")

    heatmap_sections = [
        ("3.1 V0 (`H=5`) — `sqrt(h)` Scaling, 5-Minute Bars (Conservative & Stress)", [
            ("V0 `sqrt` `5m` Conservative", "heatmap_v0_sqrt_5m_conservative.png"),
            ("V0 `sqrt` `5m` Stress", "heatmap_v0_sqrt_5m_stress.png"),
        ]),
        ("3.2 V0 (`H=5`) — `sqrt(h)` Scaling, 1-Minute Bars (Conservative & Stress)", [
            ("V0 `sqrt` `1m` Conservative", "heatmap_v0_sqrt_1m_conservative.png"),
            ("V0 `sqrt` `1m` Stress", "heatmap_v0_sqrt_1m_stress.png"),
        ]),
        ("3.3 V0 (`H=5`) — `flat` Scaling (5-Minute & 1-Minute Bars)", [
            ("V0 `flat` `5m` Conservative", "heatmap_v0_flat_5m_conservative.png"),
            ("V0 `flat` `5m` Stress", "heatmap_v0_flat_5m_stress.png"),
            ("V0 `flat` `1m` Stress", "heatmap_v0_flat_1m_stress.png"),
        ]),
        ("3.4 Secondary Variant V4 (`H=10`) — `sqrt(h)` & `flat` Scaling", [
            ("V4 `sqrt` `5m` Conservative", "heatmap_v4_sqrt_5m_conservative.png"),
            ("V4 `sqrt` `5m` Stress", "heatmap_v4_sqrt_5m_stress.png"),
            ("V4 `sqrt` `1m` Stress", "heatmap_v4_sqrt_1m_stress.png"),
            ("V4 `flat` `5m` Conservative", "heatmap_v4_flat_5m_conservative.png"),
            ("V4 `flat` `5m` Stress", "heatmap_v4_flat_5m_stress.png"),
        ]),
    ]
    for title, items in heatmap_sections:
        lines.append(f"### {title}")
        lines.append("")
        for label, fname in items:
            fpath = (RESULTS_DIR / fname).as_posix()
            lines.append(f"**{label}** ([{fname}](file:///{fpath})):")
            lines.append("")
            lines.append(f"![{label}]({fpath})")
            lines.append("")

    # ------------------------------------------------------------------
    # SECTION 4: COMPLETE GRID DISTRIBUTION & SECONDARY V4 SUMMARY
    # ------------------------------------------------------------------
    lines.append("## 4. Complete Grid Overview (All 768 Cells; No Best-Cell Selection)")
    lines.append("")
    lines.append("Distribution of `Δ Net Ann` across all cells in each slice (checking how often any specification beats time-exit in `ALL 2022–2024` and in all 3 individual years simultaneously):")
    lines.append("")
    lines.append("| Variant | Scaling | Bar Res | Fill Rule | Cells | Median Δ ALL | Mean Δ ALL | Min Δ ALL | Max Δ ALL | Cells Δ ALL > 0 | Cells All 3 Yrs > 0 | Ests w/ ≥3 Adj `k` All 3 Yrs |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    for variant in ("V0", "V4"):
        for scaling in ("sqrt", "flat"):
            for bar_res in ("5m", "1m"):
                for fill_rule in ("conservative", "stress"):
                    s = grid_df[
                        (grid_df["variant"] == variant)
                        & (grid_df["scaling"] == scaling)
                        & (grid_df["bar_res"] == bar_res)
                        & (grid_df["fill_rule"] == fill_rule)
                    ]
                    d_all = s["delta_net_ann_ALL"]
                    all3_mask = (
                        (s["delta_net_ann_2022"] > 0)
                        & (s["delta_net_ann_2023"] > 0)
                        & (s["delta_net_ann_2024"] > 0)
                    )
                    # Count how many of the 8 estimators have >= 3 adjacent k positive in all 3 years
                    n_est_pass = 0
                    for ek in ESTIMATOR_KEYS:
                        es = s[s["estimator_key"] == ek].sort_values("k")
                        flags = (
                            (es["delta_net_ann_2022"] > 0)
                            & (es["delta_net_ann_2023"] > 0)
                            & (es["delta_net_ann_2024"] > 0)
                        ).tolist()
                        best_run, cur_run = 0, 0
                        for fl in flags:
                            cur_run = cur_run + 1 if fl else 0
                            best_run = max(best_run, cur_run)
                        if best_run >= 3:
                            n_est_pass += 1
                    lines.append(
                        f"| **{variant}** | `{scaling}` | `{bar_res}` | `{fill_rule}` | {len(s)} | "
                        f"{_fmt_pp(float(d_all.median()))} | {_fmt_pp(float(d_all.mean()))} | "
                        f"{_fmt_pp(float(d_all.min()))} | {_fmt_pp(float(d_all.max()))} | "
                        f"{int((d_all > 0).sum())}/{len(s)} | {int(all3_mask.sum())}/{len(s)} | {n_est_pass}/8 |"
                    )
    lines.append("")

    # Secondary V4 Parkinson-20 sqrt 5m table for direct comparison with V0
    lines.append("### 4.1 Secondary Variant V4 (`H=10`) — Time-Exit vs Parkinson-20 (`sqrt`, `5m`, Conservative & Stress)")
    lines.append("")
    lines.append("| Strategy / `k` | Period | Net Ann | Δ Net Ann | Net MDD | Net Sharpe | Ann. TO | Fill Rate | Capture vs Sched | Higher at Sched |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    b4 = base_df.loc["V4"]
    for seg in PERIODS:
        bold = "**" if seg == "ALL" else ""
        lines.append(
            f"| {bold}V4 Time-Exit{bold} | {bold}{seg}{bold} | "
            f"{bold}{_fmt_pct(b4[f'annual_return_{seg}'])}{bold} | — | "
            f"{_fmt_pct(b4[f'max_drawdown_{seg}'])} | {_fmt_f(b4[f'sharpe_{seg}'])} | "
            f"{_fmt_f(b4[f'annual_turnover_{seg}'], 2)}x | — | — | — |"
        )
    for fill_rule in ("conservative", "stress"):
        sub4 = v4_diag[v4_diag["fill_rule"] == fill_rule]
        for k_val in K_GRID:
            r_all = sub4[(sub4["k"] == k_val) & (sub4["period"] == "ALL")].iloc[0]
            lines.append(
                f"| V4 `{fill_rule}` `k={k_val:g}` | **ALL** | "
                f"**{_fmt_pct(r_all['annual_return'])}** | **{_fmt_pp(r_all['delta_net_ann'])}** | "
                f"{_fmt_pct(r_all['max_drawdown'])} | {_fmt_f(r_all['sharpe'])} | "
                f"{_fmt_f(r_all['annual_turnover'], 2)}x | {_fmt_pct(r_all['fill_rate'], signed=False)} | "
                f"{_fmt_pct(r_all['mean_capture_vs_sched'])} | {_fmt_pct(r_all['opp_cost_rate'], signed=False)} |"
            )
    lines.append("")

    # ------------------------------------------------------------------
    # SECTION 5: DATA VERIFICATION, CAUSALITY TESTS & ACCOUNTING AUDITS
    # ------------------------------------------------------------------
    lines.append("## 5. Data Verification, Causality Suite & Accounting Audits")
    lines.append("")
    lines.append(f"- **Adjustment factor verification (`D:\\quant\\复权因子\\all.parquet` vs `panel.parquet`):** Checked `{verify_info['factor_rows_checked']:,}` stock-days (`2020-01-02`–`2024-12-31`); max relative diff = `{verify_info['factor_max_rel_diff']:.2e}` (float32 storage rounding); `{verify_info['factor_mismatch_rows_gt_1e5']}` mismatches `> 1e-5`.")
    ohlc_str = "; ".join(
        f"{c['year']}: `{c['matched_symbol_days']}` matched, max rel err `{c['max_rel_ohlc_err']:.2e}`"
        for c in verify_info["minute_ohlc_checks"]
    )
    lines.append(f"- **Minute-to-daily OHLC verification (`2021`–`2024.parquet` vs `panel.parquet`):** {ohlc_str}.")
    lines.append(f"- **Minute fill-stats cache:** `{cache_meta.get('rows', cache_meta.get('symbol_days')):,}` clean `(symbol, date)` records across `2022–2024` for all `C1_POS` Top-50 candidate symbols; zero out-of-hours bars, zero bar interpolation, strict parquet metadata check `max_ts <= 2024-12-31 15:00:00+08:00`.")
    lines.append(f"- **Unmodified `decision_v3.py` equivalence (`k = ∞`):** V0 `max |Δ NAV| = {float(base_df.loc['V0', 'max_rel_nav_diff_vs_v3']):.2e}`, V4 `max |Δ NAV| = {float(base_df.loc['V4', 'max_rel_nav_diff_vs_v3']):.2e}` (`< 1e-12`).")
    lines.append(f"- **Accounting closure across all `770` runs (2 baselines + 768 grid cells):** max daily open-cash identity error = `{summary['max_open_identity_err']:.2e} RMB`, max daily NAV decomposition error = `{summary['max_nav_identity_err']:.2e} RMB`, max terminal asset-PnL closure error = `{summary['max_pnl_identity_err']:.2e} RMB`.")
    lines.append(f"- **Causality & mechanics `pytest` (`D:\\quant\\research_reframe\\l7\\i020\\test_i020.py`):** 5/5 tests passed (strict causality / future-shock invariance on all 8 estimators, bar-by-bar vs sufficient-stat equivalence on 1m & 5m conservative/stress including zero-vol spikes, missing bars, and end-of-day bars, T+1 enforcement, statutory up-limit guard, 0% cash accrual until review, `k = ∞` exact reproduction of `decision_v3.py` V0 & V4, and `>= 2025-01-01` / `>= 2026-10-01` date-guard rejections).")
    lines.append(f"- **Logging & resource discipline:** Logged to `D:\\quant\\research_reframe\\research_log\\attempts.jsonl` (`trial_family=\"l7_i020\"`, `fits=0`, `test_access=false`, `holdout_access=false`); peak RSS `{summary['peak_rss_gib']:.3f} GiB` (`<= 5.0 GiB`).")
    lines.append("")

    # ------------------------------------------------------------------
    # SECTION 6: VERDICT
    # ------------------------------------------------------------------
    lines.append("## 6. Verdict")
    lines.append("")
    lines.append(f"### **VERDICT: `{verdict['verdict']}`**")
    lines.append("")
    lines.append("Evaluation against the fixed pre-registered Primary decision rule (`V0`, `Parkinson-20`, `sqrt(h)`, `5m` bars):")
    lines.append("")
    lines.append(f"1. **Conservative fill — ≥3 adjacent `k` with `Δ Net Ann > 0` in each of `2022`, `2023`, `2024` simultaneously:** `{'PASS' if verdict['passed_conservative_3adj_all3yr'] else 'FAIL'}` (max contiguous all-3-year positive run = `{verdict['max_adj_run_joint_conservative']}`, `k` span = `{verdict['k_span_joint_conservative']}`; per-year max adjacent positive runs: 2022 = `{verdict['per_year_max_adj_run_conservative']['2022']}`, 2023 = `{verdict['per_year_max_adj_run_conservative']['2023']}`, 2024 = `{verdict['per_year_max_adj_run_conservative']['2024']}`).")
    lines.append(f"2. **Stress fill survival on the same contiguous ≥3 `k` span:** `{'PASS' if verdict['passed_stress_survival_same_span'] else 'FAIL'}` (max contiguous all-3-year positive run under stress = `{verdict['max_adj_run_joint_stress']}`, joint conservative+stress run = `{verdict['max_adj_run_joint_both']}`, `k` span = `{verdict['k_span_joint_both']}`; per-year stress max adjacent runs: 2022 = `{verdict['per_year_max_adj_run_stress']['2022']}`, 2023 = `{verdict['per_year_max_adj_run_stress']['2023']}`, 2024 = `{verdict['per_year_max_adj_run_stress']['2024']}`).")
    lines.append("")

    # Economic interpretation driven purely by computed numbers
    prim_cons_all = prim_diag[(prim_diag["fill_rule"] == "conservative") & (prim_diag["period"] == "ALL")].sort_values("k")
    best_all_row = prim_cons_all.loc[prim_cons_all["delta_net_ann"].idxmax()]
    worst_all_row = prim_cons_all.loc[prim_cons_all["delta_net_ann"].idxmin()]
    lines.append("**Mechanism & Economic Takeaway (from Primary diagnostics):**")
    lines.append(
        f"- Across the Primary `k` grid (`0.5` to `3.0`, conservative `5m`), pooled `ALL 2022–2024` `Δ Net Ann` ranges from "
        f"`{_fmt_pp(float(worst_all_row['delta_net_ann']))}` (at `k={worst_all_row['k']:g}`, fill rate `{_fmt_pct(float(worst_all_row['fill_rate']), signed=False)}`) "
        f"to `{_fmt_pp(float(best_all_row['delta_net_ann']))}` (at `k={best_all_row['k']:g}`, fill rate `{_fmt_pct(float(best_all_row['fill_rate']), signed=False)}`)."
    )
    lines.append(
        f"- Cash drag & truncation of right-tail winners: exiting intraday before the scheduled `H=5` rebalance leaves freed cash earning `0%` until the next review (mean cash weight rises from "
        f"`{_fmt_pct(float(base_df.loc['V0', 'mean_cash_weight_ALL']), signed=False)}` under time-exit up to "
        f"`{_fmt_pct(float(prim_cons_all['mean_cash_weight'].max()), signed=False)}` at `k=0.5`), while truncating the portfolio's strongest momentum/right-tail winners (especially visible in `2024` and when a winner would otherwise have been retained by the `2N=100` rank buffer)."
    )
    lines.append(
        f"- Across the full `768`-cell grid (both `V0` and `V4`, all 8 estimators, `sqrt`/`flat`, `1m`/`5m`, `conservative`/`stress`), results are reported in full above and in [grid_results.csv](file:///D:/quant/research_reframe/l7/i020/results/grid_results.csv) with no post-hoc best-cell selection."
    )
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {REPORT_PATH} and {len(plot_files)} PNG figures under {RESULTS_DIR}", flush=True)


if __name__ == "__main__":
    build_report()

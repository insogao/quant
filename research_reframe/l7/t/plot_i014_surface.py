"""Render publication-grade PNG heatmaps and multiplicity null plots for I014 surface.

Runs in `vectorbt` Python (matplotlib 3.10.9) from the saved CSV/JSON/NPZ outputs in
`D:\\quant\\research_reframe\\l7\\t\\results\\i014_surface\\`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

SURFACE_DIR = Path(r"D:\quant\research_reframe\l7\t\results\i014_surface")

PREDICTORS = ("amt_share_z", "rs")
PRED_LABELS = {
    "amt_share_z": "Industry Amount-Share Z-Score",
    "rs": "Industry Relative Strength (RS)",
}
D_GRID = (1, 3, 5, 10)
K_GRID = (1.0, 1.5, 2.0)
L_GRID = (5, 10, 20, 60, 120)
N_GRID = (1, 2, 3, 5, 10, 20)
ERAS_ORDER = ("SW2003", "SW2014", "SW2021", "ALL_POOLED")
ERA_LABELS = {
    "SW2003": "SW2003\n(2011–2014, 23 L1)",
    "SW2014": "SW2014\n(2014–2021, 28 L1)",
    "SW2021": "SW2021\n(2021–2024, 31 L1)",
    "ALL_POOLED": "ALL POOLED\n(2011–2024)",
}


def _pivot_grid(df: pd.DataFrame, val_col: str) -> np.ndarray:
    mat = np.full((len(L_GRID), len(N_GRID)), np.nan, dtype=float)
    l_map = {L: i for i, L in enumerate(L_GRID)}
    n_map = {N: j for j, N in enumerate(N_GRID)}
    for rec in df.itertuples(index=False):
        i = l_map[int(rec.L)]
        j = n_map[int(rec.N)]
        mat[i, j] = float(getattr(rec, val_col))
    return mat


def plot_heatmap_panel(
    down_df: pd.DataFrame,
    uncond_df: pd.DataFrame,
    *,
    D: int,
    predictor: str,
    metric: str,  # "ic" or "t"
    out_path: Path,
) -> None:
    is_ic = metric == "ic"
    val_col = "mean_ic" if is_ic else "hac_t"
    vmin, vmax = (-0.20, 0.20) if is_ic else (-3.5, 3.5)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#E6E6E6")

    fig, axes = plt.subplots(
        nrows=4,
        ncols=4,
        figsize=(17.5, 13.5),
        constrained_layout=True,
    )

    col_specs = [
        ("Unconditional\n(All Days, gap >= N)", None),
        (f"Down Event (D={D}d)\nk = 1.0σ", 1.0),
        (f"Down Event (D={D}d)\nk = 1.5σ", 1.5),
        (f"Down Event (D={D}d)\nk = 2.0σ", 2.0),
    ]

    im_ref = None
    for ri, era in enumerate(ERAS_ORDER):
        for ci, (col_title, k_val) in enumerate(col_specs):
            ax = axes[ri, ci]
            if k_val is None:
                sub = uncond_df[(uncond_df["era"] == era) & (uncond_df["predictor"] == predictor)]
            else:
                sub = down_df[
                    (down_df["era"] == era)
                    & (down_df["predictor"] == predictor)
                    & (down_df["D"] == D)
                    & (np.isclose(down_df["k"], k_val))
                ]

            val_mat = _pivot_grid(sub, val_col)
            n_mat = _pivot_grid(sub, "n_events")
            t_mat = _pivot_grid(sub, "hac_t")

            im = ax.imshow(
                val_mat,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                aspect="auto",
                interpolation="nearest",
            )
            im_ref = im

            # Annotate every cell
            for i in range(len(L_GRID)):
                for j in range(len(N_GRID)):
                    v = val_mat[i, j]
                    n_ev = int(round(n_mat[i, j])) if np.isfinite(n_mat[i, j]) else 0
                    tv = t_mat[i, j]
                    if not np.isfinite(v):
                        ax.text(
                            j,
                            i,
                            f"n={n_ev}\n(<5)",
                            ha="center",
                            va="center",
                            fontsize=7.0,
                            color="#555555",
                        )
                        continue
                    thresh = 0.11 if is_ic else 2.0
                    txt_color = "white" if abs(v) >= thresh else "#111111"
                    top_txt = f"{v:+.2f}" if is_ic else f"{v:+.1f}"
                    weight = "bold" if (np.isfinite(tv) and abs(tv) > 2.0) else "normal"
                    ax.text(
                        j,
                        i - 0.12,
                        top_txt,
                        ha="center",
                        va="center",
                        fontsize=8.2,
                        fontweight=weight,
                        color=txt_color,
                    )
                    ax.text(
                        j,
                        i + 0.26,
                        f"n={n_ev}",
                        ha="center",
                        va="center",
                        fontsize=6.3,
                        color=txt_color,
                        alpha=0.88,
                    )
                    # Highlight |t| > 2 cells with crisp border
                    if np.isfinite(tv) and abs(tv) > 2.0:
                        rect = patches.Rectangle(
                            (j - 0.48, i - 0.48),
                            0.96,
                            0.96,
                            linewidth=1.35,
                            edgecolor="#111111" if abs(v) < thresh else "#FFEE66",
                            facecolor="none",
                        )
                        ax.add_patch(rect)

            ax.set_xticks(range(len(N_GRID)))
            ax.set_xticklabels([str(n) for n in N_GRID], fontsize=8.5)
            ax.set_yticks(range(len(L_GRID)))
            ax.set_yticklabels([str(L) for L in L_GRID], fontsize=8.5)

            if ri == 0:
                ax.set_title(col_title, fontsize=10.5, fontweight="bold", pad=8)
            if ci == 0:
                ax.set_ylabel(f"{ERA_LABELS[era]}\nLookback L (d)", fontsize=9.2, fontweight="bold")
            if ri == 3:
                ax.set_xlabel("Forward Horizon N (trading days)", fontsize=9.0)

            # Subtle gridlines between cells
            ax.set_xticks(np.arange(-0.5, len(N_GRID), 1), minor=True)
            ax.set_yticks(np.arange(-0.5, len(L_GRID), 1), minor=True)
            ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=0.5, alpha=0.55)
            ax.tick_params(which="minor", bottom=False, left=False)

    cbar = fig.colorbar(im_ref, ax=axes.ravel().tolist(), shrink=0.72, pad=0.015, aspect=35)
    cbar.set_label(
        "Mean Cross-Sectional Spearman Rank IC" if is_ic else "Newey-West HAC t-statistic",
        fontsize=10.5,
        fontweight="bold",
    )

    metric_label = "Mean Rank IC" if is_ic else "Newey-West HAC t-statistic"
    fig.suptitle(
        f"I014 Daily Parameter Surface — {PRED_LABELS[predictor]} | {metric_label} | Down-Window D = {D} Trading Days\n"
        "Target: Close-to-Close Forward N-Day SW-L1 Return minus Cross-Sectional Mean | De-clustered (gap >= N) | Bold/Boxed = |HAC t| > 2.0",
        fontsize=12.0,
        fontweight="bold",
    )

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_multiplicity_nulls(summary: dict, npz_path: Path, out_path: Path) -> None:
    arrs = np.load(npz_path)
    by_scope = {r["scope"]: r for r in summary["multiplicity_table"]}

    scopes = [
        ("ALL_POOLED", "ALL POOLED (720 cells)"),
        ("SW2003", "SW2003 Era (720 cells)"),
        ("SW2014", "SW2014 Era (720 cells)"),
        ("SW2021", "SW2021 Era (720 cells)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), constrained_layout=True)
    for ax, (sc, title) in zip(axes.ravel(), scopes):
        z_max = arrs[f"zero_max_{sc}"]
        r_max = arrs[f"raw_max_{sc}"]
        row = by_scope[sc]
        obs_max = row["obs_max_abs_t"]
        p95 = row["null_zero_max_p95"]
        med = row["null_zero_max_med"]
        fwer_p = row["fwer_p_zero"]
        fwer_p_raw = row["fwer_p_raw"]

        # Clip display x-axis at 99.5th percentile + margin so rare tiny-n spikes don't crush histogram
        x_hi = max(float(np.quantile(z_max, 0.99)), obs_max) * 1.15
        x_hi = min(max(x_hi, 5.5), 18.0)
        z_clip = z_max[z_max <= x_hi]
        r_clip = r_max[r_max <= x_hi]

        bins = np.linspace(1.5, x_hi, 45)
        ax.hist(z_clip, bins=bins, density=True, alpha=0.58, color="#4C78A8", edgecolor="white", label="Zero-signal perm null (demeaned IC)")
        ax.hist(r_clip, bins=bins, density=True, histtype="step", linewidth=1.6, color="#F58518", label="Raw-IC conditioning perm null")

        ax.axvline(med, color="#2C5282", linestyle=":", linewidth=1.6, label=f"Zero-null median = {med:.2f}")
        ax.axvline(p95, color="#2C5282", linestyle="--", linewidth=1.8, label=f"Zero-null 95% = {p95:.2f}")
        ax.axvline(obs_max, color="#D62728", linestyle="-", linewidth=2.4, label=f"Observed max |t| = {obs_max:.2f}")

        ax.set_title(
            f"{title}\n"
            f"|t|>2: {row['obs_gt2']}/{row['n_cells_valid']} ({row['obs_gt2_pct']:.1f}%) vs perm {row['exp_gt2_perm_zero_mean']:.1f} (norm {row['exp_gt2_normal']:.1f})\n"
            f"FWER p (zero)={fwer_p:.3f}, (raw)={fwer_p_raw:.3f}",
            fontsize=9.2,
            fontweight="bold",
        )
        ax.set_xlabel("Family-Wise max |HAC t| across 720 cells", fontsize=9.0)
        ax.set_ylabel("Density", fontsize=9.0)
        ax.legend(fontsize=7.8, loc="upper right", frameon=True, framealpha=0.9)
        ax.grid(alpha=0.25)

    n_perms = summary["permutation_config"]["n_perms"]
    blen = summary["permutation_config"]["block_len"]
    fig.suptitle(
        f"I014 Multiplicity Audit: Family-Wise Null Distribution of max |HAC t|\n"
        f"({n_perms:,} Within-Era {blen}-Day Block Permutations of Event Dates; Preserves Cross-Cell & Event-Cluster Correlation)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    down_df = pd.read_csv(SURFACE_DIR / "surface_down_events.csv")
    uncond_df = pd.read_csv(SURFACE_DIR / "surface_unconditional.csv")
    summary = json.loads((SURFACE_DIR / "multiplicity_summary.json").read_text(encoding="utf-8"))

    generated: list[str] = []
    for D in D_GRID:
        for pred in PREDICTORS:
            for metric in ("ic", "t"):
                out_path = SURFACE_DIR / f"heatmap_D{D}_{pred}_{metric}.png"
                plot_heatmap_panel(down_df, uncond_df, D=D, predictor=pred, metric=metric, out_path=out_path)
                generated.append(out_path.name)

    null_plot_path = SURFACE_DIR / "multiplicity_max_abs_t_null.png"
    plot_multiplicity_nulls(summary, SURFACE_DIR / "perm_null_distributions.npz", null_plot_path)
    generated.append(null_plot_path.name)

    print(f"[plot_i014_surface] Generated {len(generated)} PNGs in {SURFACE_DIR}")
    for name in generated:
        print(f"  - {name}")


if __name__ == "__main__":
    main()

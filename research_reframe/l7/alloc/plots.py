"""Generate publication-grade PNG heatmaps and figures for L7 Allocation v0.2.

Reads saved CSV/JSON/NPZ/parquet artifacts from `D:\\quant\\research_reframe\\l7\\alloc\\results\\`
and writes PNG figures to the same directory. Designed to run under a Python interpreter with
matplotlib (e.g., `C:\\Users\\65487\\miniconda3\\envs\\vectorbt\\python.exe`).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path(r"D:\quant\research_reframe\l7\alloc\results")
WINDOWS = (60, 120, 250)
FREQS = ("weekly", "monthly")


def _pivot_delta(surface_df: pd.DataFrame, sl: str, arm_a: str, arm_b: str, metric: str = "sharpe") -> np.ndarray:
    sub = surface_df[surface_df["slice"] == sl]
    mat = np.full((len(WINDOWS), len(FREQS)), np.nan, dtype=float)
    for i, w in enumerate(WINDOWS):
        for j, f in enumerate(FREQS):
            cell = sub[(sub["window"] == w) & (sub["freq"] == f)].set_index("arm_id")
            if arm_a in cell.index and arm_b in cell.index:
                mat[i, j] = float(cell.loc[arm_a, metric] - cell.loc[arm_b, metric])
    return mat


def plot_surface_heatmaps(surface_df: pd.DataFrame, out_path: Path) -> None:
    """2x4 heatmap grid: ALL 2015–2024 (top row) and ex-2024-09..11 (bottom row) across 4 contrasts."""
    specs = [
        ("P1: MinVar-LW − 1/N\n(Total Optimization vs 1/N)", "MINVAR_LW", "1_N"),
        ("Hedge Value: MinVar-LW − Inv-Vol\n(Off-Diagonal Corr vs 1/σ)", "MINVAR_LW", "INV_VOL"),
        ("P2: Momentum-MV − MinVar-LW\n(12-1 Rotation Value)", "MOM_MV", "MINVAR_LW"),
        ("Reversal-MV − MinVar-LW\n(1m Reversal Rotation Value)", "REV_MV", "MINVAR_LW"),
    ]
    slices = [
        ("ALL_2015_2024", "ALL 2015–2024"),
        ("EX_2024_09_11", "Ex 2024-09..11"),
    ]

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#E8E8E8")

    # Symmetric color scale capped nicely around max abs delta
    all_vals = []
    mats: dict[tuple[int, int], np.ndarray] = {}
    for ri, (sl_key, _) in enumerate(slices):
        for ci, (_, a, b) in enumerate(specs):
            m = _pivot_delta(surface_df, sl_key, a, b, "sharpe")
            mats[(ri, ci)] = m
            all_vals.extend(m[np.isfinite(m)].tolist())
    vmax = max(0.25, min(0.60, float(np.max(np.abs(all_vals))) * 1.15))

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 6.8), constrained_layout=True)
    im_ref = None
    for ri, (sl_key, sl_lbl) in enumerate(slices):
        for ci, (title, a, b) in enumerate(specs):
            ax = axes[ri, ci]
            mat = mats[(ri, ci)]
            im = ax.imshow(mat, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
            im_ref = im
            if ri == 0:
                ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
            ax.set_xticks(range(len(FREQS)))
            ax.set_xticklabels(["Weekly", "Monthly"], fontsize=9.5)
            ax.set_yticks(range(len(WINDOWS)))
            ax.set_yticklabels([f"W={w}" for w in WINDOWS], fontsize=9.5)
            if ci == 0:
                ax.set_ylabel(sl_lbl, fontsize=10.5, fontweight="bold")

            for i in range(len(WINDOWS)):
                for j in range(len(FREQS)):
                    v = mat[i, j]
                    txt = f"{v:+.3f}" if np.isfinite(v) else "N/A"
                    color = "white" if np.isfinite(v) and abs(v) > 0.55 * vmax else "#111111"
                    weight = "bold" if (WINDOWS[i] == 120 and FREQS[j] == "monthly") else "normal"
                    ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=10, fontweight=weight)

            # Highlight primary pre-registered cell (W=120 -> row 1, monthly -> col 1)
            rect = patches.Rectangle((0.5, 0.5), 1.0, 1.0, linewidth=2.4, edgecolor="#111111", facecolor="none")
            ax.add_patch(rect)

    cbar = fig.colorbar(im_ref, ax=axes, shrink=0.88, pad=0.015)
    cbar.set_label("Δ Annualized Net Sharpe", fontsize=10.5)
    fig.suptitle(
        "L7 Allocation v0.2 — Parameter Surface ΔSharpe Heatmaps (Book sg0 + SW-L1 Top-10 Sectors, Box = Primary W=120 Monthly)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_factorial_and_perm_null(surface_df: pd.DataFrame, summary: dict, perm_npz: dict, out_path: Path) -> None:
    """Left: 3x3 factorial matrix heatmap (primary cell). Middle/Right: 500-run shuffled-mu null histograms."""
    prim = surface_df[(surface_df["window"] == 120) & (surface_df["freq"] == "monthly") & (surface_df["slice"] == "ALL_2015_2024")].set_index("arm_id")

    grid_ids = [
        ["1_N", "MOM_EW", "REV_EW"],
        ["DIAG_MV", "MOM_DIAG", "REV_DIAG"],
        ["MINVAR_LW", "MOM_MV", "REV_MV"],
    ]
    sr_mat = np.zeros((3, 3), dtype=float)
    vol_mat = np.zeros((3, 3), dtype=float)
    to_mat = np.zeros((3, 3), dtype=float)
    for i in range(3):
        for j in range(3):
            aid = grid_ids[i][j]
            sr_mat[i, j] = float(prim.loc[aid, "sharpe"])
            vol_mat[i, j] = float(prim.loc[aid, "ann_vol"]) * 100.0
            to_mat[i, j] = float(prim.loc[aid, "avg_ann_turnover"]) * 100.0

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel 1: 3x3 Factorial Matrix
    ax0 = axes[0]
    vmin, vmax = float(np.min(sr_mat)) - 0.05, float(np.max(sr_mat)) + 0.05
    im = ax0.imshow(sr_mat, cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")
    ax0.set_xticks([0, 1, 2])
    ax0.set_xticklabels(["μ = None", "μ = Mom (12-1)", "μ = Rev (1m)"], fontsize=9.5)
    ax0.set_yticks([0, 1, 2])
    ax0.set_yticklabels(["Σ = None\n(1/N / I)", "Σ = Diagonal\n(Diag-MV)", "Σ = Full LW\n(Ledoit-Wolf)"], fontsize=9.5)
    ax0.set_title("3×3 Factorial Net Sharpe\n(Primary: W=120, Monthly, 2015–2024)", fontsize=10.5, fontweight="bold")
    mid = 0.5 * (vmin + vmax)
    for i in range(3):
        for j in range(3):
            col = "white" if sr_mat[i, j] > mid else "#111111"
            ax0.text(
                j, i,
                f"SR {sr_mat[i,j]:.3f}\nVol {vol_mat[i,j]:.1f}%\nTO {to_mat[i,j]:.0f}%",
                ha="center", va="center", color=col, fontsize=8.8, fontweight="bold" if (i == 2 and j <= 1) else "normal",
            )
    fig.colorbar(im, ax=ax0, shrink=0.85, pad=0.02, label="Net Sharpe")

    # Panels 2 & 3: Shuffled-mu Permutation Nulls (B=500)
    mv_sr = float(prim.loc["MINVAR_LW", "sharpe"])
    for ax, key, title, arr_key in (
        (axes[1], "mom_mv", "Shuffled-μ Null: Momentum-MV (B=500)", "mom_sharpes"),
        (axes[2], "rev_mv", "Shuffled-μ Null: Reversal-MV (B=500)", "rev_sharpes"),
    ):
        arr = perm_npz[arr_key]
        info = summary["permutation_null"][key]
        obs = info["obs_sharpe"]
        p_gt = info["p_perm_one_sided_gt"]
        ax.hist(arr, bins=28, color="#6C8EBF", alpha=0.78, edgecolor="white", label="Shuffled-μ null (B=500)")
        ax.axvline(float(np.mean(arr)), color="#333333", linestyle="--", linewidth=1.6, label=f"Null mean ({np.mean(arr):.3f})")
        ax.axvline(mv_sr, color="#2E7D32", linestyle=":", linewidth=2.0, label=f"MinVar-LW μ=0 ({mv_sr:.3f})")
        ax.axvline(obs, color="#C62828", linestyle="-", linewidth=2.4, label=f"Observed ({obs:.3f}, p={p_gt:.3f})")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Annualized Net Sharpe (2015–2024)", fontsize=9.5)
        ax.set_ylabel("Count", fontsize=9.5)
        ax.legend(fontsize=8.3, loc="upper left", frameon=True)
        ax.grid(alpha=0.25, linestyle=":")

    fig.suptitle(
        "L7 Allocation v0.2 — Factorial Mechanism Separation & Shuffled-μ Permutation Null",
        fontsize=12.2,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_equity_and_weights(daily_df: pd.DataFrame, weights_df: pd.DataFrame, out_path: Path) -> None:
    """3-panel figure: cumulative NAV (log), drawdown paths, and MinVar-LW dynamic weight composition."""
    dates = pd.to_datetime(daily_df["date"])
    curves = [
        ("BOOK_ALONE", "Book alone (sg0)", "#78909C", "--", 1.3),
        ("1_N", "1/N", "#8D6E63", "-.", 1.4),
        ("INV_VOL", "Inverse-vol", "#1E88E5", "-", 1.5),
        ("MINVAR_LW", "Min-variance LW", "#0D47A1", "-", 2.2),
        ("MOM_MV", "Momentum-MV", "#E65100", "-", 1.6),
        ("REV_MV", "Reversal-MV", "#6A1B9A", "-", 1.6),
        ("VOL_MATCHED", "Vol-matched book+cash", "#2E7D32", ":", 1.8),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(13.5, 10.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 0.9, 0.9]}, constrained_layout=True)

    for col, lbl, color, ls, lw in curves:
        r = daily_df[col].to_numpy(dtype=float)
        nav = np.cumprod(1.0 + r)
        peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
        dd = (nav / peak - 1.0) * 100.0
        axes[0].plot(dates, nav, label=lbl, color=color, linestyle=ls, linewidth=lw)
        axes[1].plot(dates, dd, label=lbl, color=color, linestyle=ls, linewidth=lw)

    axes[0].set_yscale("log")
    axes[0].set_ylabel("Cumulative Net NAV (log)", fontsize=10)
    axes[0].set_title("Primary Cell (W=120, Monthly, 2015–2024): Cumulative Net NAV, Drawdowns, & MinVar-LW Weights", fontsize=11.8, fontweight="bold")
    axes[0].legend(ncol=4, fontsize=8.8, loc="upper left", frameon=True)
    axes[0].grid(alpha=0.28, linestyle=":")

    axes[1].set_ylabel("Drawdown (%)", fontsize=10)
    axes[1].grid(alpha=0.28, linestyle=":")

    # Bottom panel: MinVar-LW monthly weight stack (sg0 + top-5 avg sectors + other sectors)
    w_df = weights_df.copy()
    w_df["date"] = pd.to_datetime(w_df["date"])
    w_df = w_df.set_index("date")
    mean_w = w_df.mean().sort_values(ascending=False)
    top_cols = ["sg0"] + [c for c in mean_w.index if c != "sg0"][:5]
    other_cols = [c for c in w_df.columns if c not in top_cols]

    code_names = {
        "sg0": "Book (sg0)",
        "110000": "Agriculture (110000)",
        "210000": "Mining (210000)",
        "220000": "Chemicals (220000)",
        "230000": "Steel (230000)",
        "240000": "Nonferrous (240000)",
        "270000": "Electronics (270000)",
        "280000": "Autos (280000)",
        "330000": "Appliances (330000)",
        "340000": "Food&Bev (340000)",
        "350000": "Textiles (350000)",
        "360000": "Light Mfg (360000)",
        "370000": "Healthcare (370000)",
        "410000": "Utilities (410000)",
        "420000": "Transport (420000)",
        "430000": "Real Estate (430000)",
        "450000": "Retail (450000)",
        "460000": "Social Svc (460000)",
        "480000": "Banks (480000)",
        "490000": "Non-Bank Fin (490000)",
        "510000": "Conglom (510000)",
        "610000": "Build Mat (610000)",
        "620000": "Construction (620000)",
        "630000": "Power Equip (630000)",
        "640000": "Machinery (640000)",
        "650000": "Defense (650000)",
        "710000": "Computers (710000)",
        "720000": "Media (720000)",
        "730000": "Telecom (730000)",
        "740000": "Coal (740000)",
        "750000": "Oil&Petro (750000)",
        "760000": "Environ (760000)",
        "770000": "Beauty (770000)",
    }
    stack_vals = [w_df[c].fillna(0.0).to_numpy() * 100.0 for c in top_cols]
    stack_vals.append(w_df[other_cols].fillna(0.0).sum(axis=1).to_numpy() * 100.0)
    stack_labels = [code_names.get(c, c) for c in top_cols] + ["Other SW-L1 Sectors"]
    stack_colors = ["#37474F", "#1565C0", "#2E7D32", "#EF6C00", "#6A1B9A", "#00838F", "#CFD8DC"]

    axes[2].stackplot(w_df.index, stack_vals, labels=stack_labels, colors=stack_colors, alpha=0.88)
    axes[2].set_ylim(0, 100)
    axes[2].set_ylabel("MinVar-LW Weight (%)", fontsize=10)
    axes[2].legend(ncol=4, fontsize=8.5, loc="upper left", frameon=True)
    axes[2].grid(alpha=0.25, linestyle=":")

    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    surface_df = pd.read_csv(RESULTS_DIR / "surface_results.csv")
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    perm_npz = np.load(RESULTS_DIR / "perm_null.npz")
    daily_df = pd.read_parquet(RESULTS_DIR / "primary_daily_returns.parquet")
    weights_df = pd.read_parquet(RESULTS_DIR / "primary_minvar_weights.parquet")

    p1 = RESULTS_DIR / "heatmap_surface_sharpe.png"
    p2 = RESULTS_DIR / "heatmap_factorial_and_null.png"
    p3 = RESULTS_DIR / "equity_and_weights_primary.png"

    plot_surface_heatmaps(surface_df, p1)
    plot_factorial_and_perm_null(surface_df, summary, perm_npz, p2)
    plot_equity_and_weights(daily_df, weights_df, p3)
    print(f"[PLOTS DONE] Saved:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()

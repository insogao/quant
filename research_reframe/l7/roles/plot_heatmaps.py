"""Matplotlib PNG heatmap & multi-window diagnostic figure generator for L7 Roles study.

Designed with minimal dependencies (stdlib + numpy + matplotlib) so it can run under any
Python interpreter that has matplotlib installed (e.g., Python 3.11 or .venv).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

# Configure clean bilingual font stack on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans SC", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

METRIC_SPEC: dict[str, dict[str, Any]] = {
    "up_beta": {
        "title": "Up-Beta (OLS on Index > 0 days)",
        "cbar_label": "Up-Beta",
        "cmap": "RdBu_r",
        "vmin": 0.0,
        "vcenter": 1.0,
        "vmax": 2.0,
        "scale": 1.0,
    },
    "down_beta": {
        "title": "Down-Beta (OLS on Index < 0 days; <0.5 blue, <0 deep blue)",
        "cbar_label": "Down-Beta",
        "cmap": "RdBu_r",
        "vmin": -0.5,
        "vcenter": 0.5,
        "vmax": 1.5,
        "scale": 1.0,
    },
    "downside_capture": {
        "title": "Downside Capture Ratio (Compounded on Index < 0 days)",
        "cbar_label": "Downside Capture",
        "cmap": "RdBu_r",
        "vmin": -0.5,
        "vcenter": 1.0,
        "vmax": 2.0,
        "scale": 1.0,
    },
    "down_day_up_share": {
        "title": "Down-Day Up-Share (Share of Index < -1% days with Group > 0)",
        "cbar_label": "Up-Share (%)",
        "cmap": "RdBu",
        "vmin": 0.0,
        "vcenter": 50.0,
        "vmax": 100.0,
        "scale": 100.0,
    },
    "down_day_excess_ret": {
        "title": "Down-Day Same-Day Excess Return (Group - Index on Index < -1% days)",
        "cbar_label": "Mean Excess Return (pp)",
        "cmap": "RdBu",
        "vmin": -1.5,
        "vcenter": 0.0,
        "vmax": 2.5,
        "scale": 100.0,
    },
}

INDEX_TITLES: dict[str, str] = {
    "sh000001": "SSE Composite (sh000001)",
    "sh000300": "CSI 300 (sh000300)",
}


def _year_tick_positions(dates_str: list[str]) -> tuple[list[int], list[str], list[int], int | None]:
    """Compute x-tick positions at mid-year, vertical boundaries at year starts, and SW2021 line."""
    years = [int(d[:4]) for d in dates_str]
    uniq_years = sorted(set(years))
    year_starts: list[int] = []
    mid_pos: list[int] = []
    mid_lbl: list[str] = []
    for y in uniq_years:
        idxs = [i for i, yr in enumerate(years) if yr == y]
        if idxs:
            year_starts.append(idxs[0])
            mid_pos.append((idxs[0] + idxs[-1]) // 2)
            mid_lbl.append(str(y))

    sw21_idx = None
    for i, d in enumerate(dates_str):
        if d >= "2021-07-30":
            sw21_idx = i
            break
    return mid_pos, mid_lbl, year_starts, sw21_idx


def _plot_single_heatmap(
    mat_g_by_t: np.ndarray,
    row_labels: list[str],
    dates_str: list[str],
    title: str,
    cbar_label: str,
    cmap_name: str,
    vmin: float,
    vcenter: float,
    vmax: float,
    out_path: Path,
    pin_first_n: int = 1,
) -> None:
    """Render a crisp group x time heatmap PNG with NaN rendered in light gray."""
    n_rows, n_cols = mat_g_by_t.shape
    fig_h = max(7.5, 0.28 * n_rows + 2.2)
    fig, ax = plt.subplots(figsize=(16.0, fig_h), dpi=160)

    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(color="#e6e6e6")
    norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)

    im = ax.imshow(
        np.ma.masked_invalid(mat_g_by_t),
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        norm=norm,
    )

    # Row labels
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(row_labels, fontsize=8.5)
    if pin_first_n > 0 and n_rows > pin_first_n:
        ax.axhline(pin_first_n - 0.5, color="#111111", linewidth=1.6, linestyle="-")

    # Subtle horizontal row gridlines
    for r in range(n_rows - 1):
        if r != pin_first_n - 1:
            ax.axhline(r + 0.5, color="#ffffff", linewidth=0.35, alpha=0.55)

    # X ticks & year separators
    mid_pos, mid_lbl, year_starts, sw21_idx = _year_tick_positions(dates_str)
    ax.set_xticks(mid_pos)
    ax.set_xticklabels(mid_lbl, fontsize=10, fontweight="bold")
    for xs in year_starts[1:]:
        ax.axvline(xs - 0.5, color="#222222", linewidth=0.9, linestyle="-", alpha=0.65)
    if sw21_idx is not None:
        ax.axvline(sw21_idx - 0.5, color="#555555", linewidth=1.1, linestyle="--", alpha=0.85)
        ax.text(
            sw21_idx + 4,
            -0.75,
            "SW2021 (2021-07-30)",
            fontsize=7.8,
            color="#333333",
            va="bottom",
            ha="left",
        )

    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_title(title, fontsize=12.0, fontweight="bold", pad=16)
    ax.set_xlabel("Trading Date (2019-01 to 2024-12; gray = missing/warmup/inactive, no interpolation)", fontsize=9.0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.015)
    cbar.set_label(cbar_label, fontsize=9.5)
    cbar.ax.tick_params(labelsize=8.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_multiwindow_timeseries(
    data: Any,
    meta: dict[str, Any],
    idx_sym: str,
    focus_gids: list[str],
    out_path: Path,
) -> None:
    """Plot 3-panel time series (down_beta, down_day_up_share, down_day_excess_ret) across W=20,60,120."""
    dates_str: list[str] = meta["dates"]
    gids: list[str] = meta["group_ids"]
    labels: dict[str, str] = meta["group_labels"]
    gid_to_i = {g: i for i, g in enumerate(gids)}

    mid_pos, mid_lbl, year_starts, _ = _year_tick_positions(dates_str)
    x = np.arange(len(dates_str))

    fig, axes = plt.subplots(3, 1, figsize=(15.5, 10.5), dpi=160, sharex=True)
    panel_cfg = [
        ("down_beta", "Down-Beta (Index < 0)", 1.0, [(0.5, "0.5 threshold", "--"), (0.0, "0.0", ":")]),
        ("down_day_up_share", "Down-Day Up-Share (% on Index < -1%)", 100.0, [(50.0, "50% threshold", "--")]),
        ("down_day_excess_ret", "Down-Day Excess Return (pp on Index < -1%)", 100.0, [(0.0, "0 pp", "--")]),
    ]

    colors = ["#0b3c5d", "#d95f02", "#1b9e77", "#7570b3", "#e7298a", "#66a61e"]

    for ax, (metric, ylabel, scale, hlines) in zip(axes, panel_cfg):
        # Show Big-6 Banks across W=20 (faint), W=60 (dashed), W=120 (solid bold)
        b6_i = gid_to_i["BIG6_BANKS"]
        y20 = data[f"{idx_sym}__W20__{metric}"][:, b6_i] * scale
        y60 = data[f"{idx_sym}__W60__{metric}"][:, b6_i] * scale
        y120 = data[f"{idx_sym}__W120__{metric}"][:, b6_i] * scale
        ax.plot(x, y20, color=colors[0], alpha=0.22, linewidth=0.9, label="Big-6 Banks (W=20)")
        ax.plot(x, y60, color=colors[0], alpha=0.58, linewidth=1.3, linestyle="--", label="Big-6 Banks (W=60)")
        ax.plot(x, y120, color=colors[0], alpha=0.98, linewidth=2.2, label="Big-6 Banks (W=120)")

        # Overlay other distinctive groups at W=120
        for j, gid in enumerate(focus_gids):
            if gid == "BIG6_BANKS" or gid not in gid_to_i:
                continue
            gi = gid_to_i[gid]
            yy = data[f"{idx_sym}__W120__{metric}"][:, gi] * scale
            ax.plot(
                x,
                yy,
                color=colors[(j + 1) % len(colors)],
                alpha=0.88,
                linewidth=1.55,
                label=f"{labels[gid]} (W=120)",
            )

        for yv, _, ls in hlines:
            ax.axhline(yv, color="#333333", linewidth=1.0, linestyle=ls, alpha=0.75)
        for xs in year_starts[1:]:
            ax.axvline(xs, color="#888888", linewidth=0.7, linestyle=":", alpha=0.6)

        ax.set_ylabel(ylabel, fontsize=9.5, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.28)
        if metric == "down_beta":
            ax.set_ylim(-0.8, 1.8)
        elif metric == "down_day_up_share":
            ax.set_ylim(-5, 105)
        elif metric == "down_day_excess_ret":
            ax.set_ylim(-2.5, 3.5)

    axes[0].legend(loc="upper left", ncol=3, fontsize=8.0, frameon=True, framealpha=0.9)
    axes[0].set_title(
        f"Rolling Role Trajectories vs {INDEX_TITLES[idx_sym]} (Big-6 Banks W=20/60/120 & Key Defensive Groups W=120)",
        fontsize=12.0,
        fontweight="bold",
    )
    axes[-1].set_xticks(mid_pos)
    axes[-1].set_xticklabels(mid_lbl, fontsize=10, fontweight="bold")
    axes[-1].set_xlabel("Trading Date (2019–2024)", fontsize=9.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(bundle_npz: Path, meta_json: Path, out_dir: Path) -> list[str]:
    """Generate all PNG heatmaps and diagnostic figures from saved bundle."""
    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    data = np.load(bundle_npz)

    dates_str: list[str] = meta["dates"]
    group_ids: list[str] = meta["group_ids"]
    group_labels: dict[str, str] = meta["group_labels"]
    sw_order: list[str] = meta["sw_codes_ordered"]  # ordered by 2022-2024 SSE down_beta ascending
    gid_to_i = {g: i for i, g in enumerate(group_ids)}

    generated: list[str] = []

    # 1. Primary heatmaps: W=120, BIG6 + 32 SW_ALL, all 5 measures x both indices (10 PNGs)
    sw_all_gids = ["BIG6_BANKS"] + [f"SW_ALL:{c}" for c in sw_order if f"SW_ALL:{c}" in gid_to_i]
    sw_all_cols = [gid_to_i[g] for g in sw_all_gids]
    sw_all_labels = [group_labels[g] for g in sw_all_gids]

    for idx_sym in ("sh000001", "sh000300"):
        for metric, spec in METRIC_SPEC.items():
            mat_t_g = data[f"{idx_sym}__W120__{metric}"][:, sw_all_cols] * spec["scale"]
            out_path = out_dir / f"heatmap_{idx_sym}_{metric}_W120_sw_all.png"
            _plot_single_heatmap(
                mat_g_by_t=mat_t_g.T,
                row_labels=sw_all_labels,
                dates_str=dates_str,
                title=f"{spec['title']} — {INDEX_TITLES[idx_sym]} (W=120, Big-6 + SW-L1 Sectors)",
                cbar_label=spec["cbar_label"],
                cmap_name=spec["cmap"],
                vmin=spec["vmin"],
                vcenter=spec["vcenter"],
                vmax=spec["vmax"],
                out_path=out_path,
                pin_first_n=1,
            )
            generated.append(str(out_path))

    # 2. Secondary W=60 heatmaps for down_beta & down_day_up_share (both indices, 4 PNGs)
    for idx_sym in ("sh000001", "sh000300"):
        for metric in ("down_beta", "down_day_up_share"):
            spec = METRIC_SPEC[metric]
            mat_t_g = data[f"{idx_sym}__W60__{metric}"][:, sw_all_cols] * spec["scale"]
            out_path = out_dir / f"heatmap_{idx_sym}_{metric}_W60_sw_all.png"
            _plot_single_heatmap(
                mat_g_by_t=mat_t_g.T,
                row_labels=sw_all_labels,
                dates_str=dates_str,
                title=f"{spec['title']} — {INDEX_TITLES[idx_sym]} (W=60, Big-6 + SW-L1 Sectors)",
                cbar_label=spec["cbar_label"],
                cmap_name=spec["cmap"],
                vmin=spec["vmin"],
                vcenter=spec["vcenter"],
                vmax=spec["vmax"],
                out_path=out_path,
                pin_first_n=1,
            )
            generated.append(str(out_path))

    # 3. Crowded Core (Top-10) heatmaps: W=120 for down_beta & down_day_up_share (both indices, 4 PNGs)
    sw_core_gids = ["BIG6_BANKS"] + [f"SW_CORE:{c}" for c in sw_order if f"SW_CORE:{c}" in gid_to_i]
    sw_core_cols = [gid_to_i[g] for g in sw_core_gids]
    sw_core_labels = [group_labels[g] for g in sw_core_gids]

    for idx_sym in ("sh000001", "sh000300"):
        for metric in ("down_beta", "down_day_up_share"):
            spec = METRIC_SPEC[metric]
            mat_t_g = data[f"{idx_sym}__W120__{metric}"][:, sw_core_cols] * spec["scale"]
            out_path = out_dir / f"heatmap_{idx_sym}_{metric}_W120_sw_core.png"
            _plot_single_heatmap(
                mat_g_by_t=mat_t_g.T,
                row_labels=sw_core_labels,
                dates_str=dates_str,
                title=f"{spec['title']} — {INDEX_TITLES[idx_sym]} (W=120, Crowded Core Top-10 per SW-L1)",
                cbar_label=spec["cbar_label"],
                cmap_name=spec["cmap"],
                vmin=spec["vmin"],
                vcenter=spec["vcenter"],
                vmax=spec["vmax"],
                out_path=out_path,
                pin_first_n=1,
            )
            generated.append(str(out_path))

    # 4. Core-10 minus Rest Down-Beta divergence heatmap (W=120, both indices, 2 PNGs)
    valid_codes = [c for c in sw_order if f"SW_CORE:{c}" in gid_to_i and f"SW_REST:{c}" in gid_to_i]
    core_cols = [gid_to_i[f"SW_CORE:{c}"] for c in valid_codes]
    rest_cols = [gid_to_i[f"SW_REST:{c}"] for c in valid_codes]
    diff_labels = [group_labels[f"SW_ALL:{c}"] for c in valid_codes]

    for idx_sym in ("sh000001", "sh000300"):
        m_core = data[f"{idx_sym}__W120__down_beta"][:, core_cols]
        m_rest = data[f"{idx_sym}__W120__down_beta"][:, rest_cols]
        m_diff = m_core - m_rest  # negative => Core-10 is MORE defensive (lower down-beta) than Rest
        out_path = out_dir / f"heatmap_{idx_sym}_core_minus_rest_down_beta_W120.png"
        _plot_single_heatmap(
            mat_g_by_t=m_diff.T,
            row_labels=diff_labels,
            dates_str=dates_str,
            title=f"Crowded Core-10 minus Rest Down-Beta — {INDEX_TITLES[idx_sym]} (W=120; blue = Core more defensive)",
            cbar_label="Down-Beta (Core-10 minus Rest)",
            cmap_name="RdBu_r",
            vmin=-0.6,
            vcenter=0.0,
            vmax=0.6,
            out_path=out_path,
            pin_first_n=0,
        )
        generated.append(str(out_path))

    # 5. Multi-window time-series trajectories for Big-6 Banks + top distinctive sectors (2 PNGs)
    focus_gids = meta.get("focus_gids", ["BIG6_BANKS", "SW_ALL:480000", "SW_ALL:740000", "SW_ALL:750000", "SW_ALL:410000"])
    for idx_sym in ("sh000001", "sh000300"):
        out_path = out_dir / f"timeseries_big6_and_distinctive_{idx_sym}.png"
        _plot_multiwindow_timeseries(data, meta, idx_sym, focus_gids, out_path)
        generated.append(str(out_path))

    return generated


def main() -> None:
    if len(sys.argv) != 4:
        print("Usage: plot_heatmaps.py <bundle.npz> <meta.json> <out_dir>", file=sys.stderr)
        sys.exit(2)
    bundle_npz = Path(sys.argv[1])
    meta_json = Path(sys.argv[2])
    out_dir = Path(sys.argv[3])
    paths = generate_all_figures(bundle_npz, meta_json, out_dir)
    print(json.dumps({"n_figures": len(paths), "figures": paths}, ensure_ascii=False))


if __name__ == "__main__":
    main()

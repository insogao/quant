"""Generate publication-grade Chinese PNG charts for CB-PREM Step 2 DESCRIPTIVE.md.

Run with an environment that has matplotlib + pyarrow + pandas (e.g., miniconda3/envs/vectorbt/python.exe).
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PREM_ROOT = Path(r"D:\quant\cb_research\prem")
PREM_OUT = PREM_ROOT / "output"
PREM_FIGURES = PREM_ROOT / "reports" / "figures"

# Configure crisp Chinese font support on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

PREM_ORDER = ["<0%", "0-10%", "10-20%", "20-30%", "30-50%", "50%+"]
MON_ORDER = ["<80", "80-100", "100-120", "120-140", "140%+"]


def plot_fig1_elasticity_daily_vs_5m() -> Path:
    """Fig 1: Daily & 5-min elasticity (median + IQR) by premium tier + up/down asymmetry."""
    d_prem = pd.read_parquet(PREM_OUT / "daily_elast_by_prem.parquet")
    m_prem = pd.read_parquet(PREM_OUT / "m5_elast_by_prem.parquet")

    d_prem = d_prem.set_index("prem_tier").reindex(PREM_ORDER).reset_index()
    m_prem = m_prem.set_index("prem_tier").reindex(PREM_ORDER).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    x = np.arange(len(PREM_ORDER))
    w = 0.36

    # Panel A: Daily vs 5-min median & IQR error bars
    ax = axes[0]
    d_med = d_prem["median"].to_numpy()
    d_err = np.vstack([d_med - d_prem["p25"].to_numpy(), d_prem["p75"].to_numpy() - d_med])
    m_med = m_prem["median"].to_numpy()
    m_err = np.vstack([m_med - m_prem["p25"].to_numpy(), m_prem["p75"].to_numpy() - m_med])

    ax.bar(x - w / 2, d_med, width=w, color="#2563eb", alpha=0.85, label="日频 (2020-2026-09, |r_s|≥1%)")
    ax.errorbar(x - w / 2, d_med, yerr=d_err, fmt="none", ecolor="#1e3a8a", elinewidth=1.3, capsize=3.5)

    ax.bar(x + w / 2, m_med, width=w, color="#f97316", alpha=0.85, label="5分钟 (2025-12..2026-09, |r_s|≥0.5%)")
    ax.errorbar(x + w / 2, m_med, yerr=m_err, fmt="none", ecolor="#9a3412", elinewidth=1.3, capsize=3.5)

    # Overlay OLS beta markers
    ax.plot(x - w / 2, d_prem["ols_beta"].to_numpy(), "o--", color="#1e3a8a", markersize=4.5, linewidth=1.1, label="日频 OLS β")
    ax.plot(x + w / 2, m_prem["dimson_beta_sum"].to_numpy(), "s--", color="#9a3412", markersize=4.5, linewidth=1.1, label="5分钟 Dimson β (lag0+1)")

    for i in range(len(x)):
        ax.text(x[i] - w / 2, d_med[i] + 0.025, f"{d_med[i]:.2f}", ha="center", va="bottom", fontsize=8, color="#1e3a8a", fontweight="bold")
        if np.isfinite(m_med[i]):
            ax.text(x[i] + w / 2, m_med[i] + 0.025, f"{m_med[i]:.2f}", ha="center", va="bottom", fontsize=8, color="#9a3412", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(PREM_ORDER)
    ax.set_xlabel("前一日转股溢价率分档 (t-1)")
    ax.set_ylabel("弹性比值：正股变动 1% 对应转债变动 % (中位数及 IQR)")
    ax.set_title("(a) 日频与 5 分钟跟涨/跟跌弹性中位数（含 P25-P75 误差棒）")
    ax.legend(fontsize=8.2, loc="upper right")
    ax.set_ylim(0, 1.35)

    # Panel B: Up vs Down move asymmetry (daily >=3% and 5m >=1%)
    ax2 = axes[1]
    ax2.plot(x, d_prem["median_up_ge3"].to_numpy(), "o-", color="#dc2626", linewidth=2.0, markersize=6, label="日频 正股大涨 (≥+3%)")
    ax2.plot(x, d_prem["median_dn_le3"].to_numpy(), "o--", color="#16a34a", linewidth=2.0, markersize=6, label="日频 正股大跌 (≤-3%)")
    ax2.plot(x, m_prem["median_up_ge10"].to_numpy(), "s-", color="#f59e0b", linewidth=1.6, markersize=5, label="5分钟 正股急涨 (≥+1%)")
    ax2.plot(x, m_prem["median_dn_le10"].to_numpy(), "s--", color="#0d9488", linewidth=1.6, markersize=5, label="5分钟 正股急跌 (≤-1%)")

    for i in range(len(x)):
        u3 = d_prem["median_up_ge3"].iloc[i]
        d3 = d_prem["median_dn_le3"].iloc[i]
        if np.isfinite(u3) and np.isfinite(d3):
            ax2.annotate(f"+{u3 - d3:.2f}" if u3 >= d3 else f"{u3 - d3:.2f}",
                         xy=(x[i], max(u3, d3) + 0.03), ha="center", fontsize=8, color="#7f1d1d")

    ax2.set_xticks(x)
    ax2.set_xticklabels(PREM_ORDER)
    ax2.set_xlabel("前一日转股溢价率分档 (t-1)")
    ax2.set_title("(b) 正股大涨 vs 大跌时的非对称弹性（涨跌差标注于上方）")
    ax2.legend(fontsize=8.5, loc="upper right")

    fig.suptitle("可转债弹性分布：正股变动 1% 对应转债变动比例（剔除前日债价 < 100 元）", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = PREM_FIGURES / "fig1_elasticity_daily_5m.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_fig2_elasticity_heatmap() -> Path:
    """Fig 2: 2D heatmaps of median daily & 5-min elasticity by (premium tier x moneyness)."""
    d2 = pd.read_parquet(PREM_OUT / "daily_elast_cross_2d.parquet")
    m2 = pd.read_parquet(PREM_OUT / "m5_elast_cross_2d.parquet")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    for ax, df, n_col, title in [
        (axes[0], d2, "n_move_ge1pct", "日频弹性中位数 (|r_s|≥1%, 2020-2026-09)"),
        (axes[1], m2, "n_move_ge05pct", "5分钟弹性中位数 (|r_s|≥0.5%, 2025-12..2026-09)"),
    ]:
        piv_val = df.pivot(index="prem_tier", columns="moneyness_tier", values="median").reindex(index=PREM_ORDER, columns=MON_ORDER)
        piv_n = df.pivot(index="prem_tier", columns="moneyness_tier", values=n_col).reindex(index=PREM_ORDER, columns=MON_ORDER)
        mat = piv_val.to_numpy(dtype=float)
        nmat = piv_n.to_numpy(dtype=float)
        # Mask cells with < 30 observations so sparse cells are clearly indicated
        mat_disp = np.where(nmat >= 30, mat, np.nan)

        im = ax.imshow(mat_disp, cmap="YlOrRd", vmin=0.05, vmax=1.0, aspect="auto")
        ax.set_xticks(np.arange(len(MON_ORDER)))
        ax.set_xticklabels(MON_ORDER)
        ax.set_yticks(np.arange(len(PREM_ORDER)))
        ax.set_yticklabels(PREM_ORDER)
        ax.set_xlabel("前一日转股价值 / 平价分档 (t-1)")
        ax.set_ylabel("前一日溢价率分档 (t-1)")
        ax.set_title(title, fontsize=11)
        ax.grid(False)

        for i in range(len(PREM_ORDER)):
            for j in range(len(MON_ORDER)):
                cnt = int(nmat[i, j]) if np.isfinite(nmat[i, j]) else 0
                val = mat[i, j]
                if cnt >= 30 and np.isfinite(val):
                    txt_color = "white" if val > 0.62 else "#111827"
                    ax.text(j, i, f"{val:.2f}\n(n={cnt:,})", ha="center", va="center", fontsize=7.6, color=txt_color, fontweight="bold")
                else:
                    ax.text(j, i, f"—\n(n={cnt})", ha="center", va="center", fontsize=7.2, color="#6b7280")

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("中位数弹性 (r_cb / r_stock)", fontsize=9)

    fig.suptitle("溢价率 × 平价 二维弹性热力图（格内样本 < 30 留空）", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = PREM_FIGURES / "fig2_elasticity_heatmap.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_fig3_trend_cycle_paths() -> Path:
    """Fig 3: Trend-cycle median paths (d=0..20) by starting premium tier + call-zone decomposition."""
    tp = pd.read_parquet(PREM_OUT / "trend_paths_prereg.parquet")
    tc = pd.read_parquet(PREM_OUT / "trend_paths_by_call_zone.parquet")

    tiers = ["0-20%", "20-40%", "40%+"]
    colors = {"0-20%": "#2563eb", "20-40%": "#f97316", "40%+": "#16a34a"}

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), sharex=True)

    # Panel A: Delta raw premium
    ax = axes[0, 0]
    for t in tiers:
        sub = tp[(tp["start_tier_prereg"] == t) & (tp["day_since_start"] <= 20)]
        ax.plot(sub["day_since_start"], sub["delta_raw_prem_med"], marker="o", markersize=3.5, linewidth=2.0, color=colors[t], label=f"起始溢价 {t} (d0 n={int(sub['n'].iloc[0]):,})")
    ax.axhline(0, color="#374151", linestyle="--", linewidth=0.9)
    ax.set_ylabel("原始溢价率变化 Δraw_prem (百分点)")
    ax.set_title("(a) 原始溢价率相对起点变化（平价上涨导致的机械压缩）")
    ax.legend(fontsize=8.5, loc="lower left")

    # Panel B: Delta abnormal premium vs frozen t0 curve (with IQR band for 0-20% and 40%+)
    ax = axes[0, 1]
    for t in tiers:
        sub = tp[(tp["start_tier_prereg"] == t) & (tp["day_since_start"] <= 20)]
        d = sub["day_since_start"].to_numpy()
        med = sub["delta_abn_frozen_med"].to_numpy()
        ax.plot(d, med, marker="o", markersize=3.5, linewidth=2.0, color=colors[t], label=f"起始溢价 {t}")
        ax.fill_between(d, sub["delta_abn_frozen_p25"].to_numpy(), sub["delta_abn_frozen_p75"].to_numpy(), color=colors[t], alpha=0.10)
    ax.axhline(0, color="#374151", linestyle="--", linewidth=0.9)
    ax.set_ylabel("异常溢价变化 Δabn_frozen (百分点, 含IQR带)")
    ax.set_title("(b) 冻结起点曲线后的异常溢价变化（= 市场曲线平移 + 个券残差变化）")
    ax.legend(fontsize=8.5, loc="lower left")

    # Panel C: Decomposition into Idiosyncratic Δε vs Market curve shift
    ax = axes[1, 0]
    for t in tiers:
        sub = tp[(tp["start_tier_prereg"] == t) & (tp["day_since_start"] <= 20)]
        d = sub["day_since_start"].to_numpy()
        ax.plot(d, sub["delta_idio_med"], "-", marker="o", markersize=3.0, linewidth=2.0, color=colors[t], label=f"个券残差 Δε ({t})")
        ax.plot(d, sub["curve_shift_med"], "--", linewidth=1.4, color=colors[t], alpha=0.8, label=f"市场曲线平移 ({t})")
    ax.axhline(0, color="#374151", linestyle="--", linewidth=0.9)
    ax.set_xlabel("趋势启动后交易日数 (day since start, d=0 为启动日)")
    ax.set_ylabel("中位数变化 (百分点)")
    ax.set_title("(c) 异常溢价拆解：个券特质残差 Δε（实线）vs 市场曲线平移（虚线）")
    ax.legend(fontsize=7.8, ncol=2, loc="lower left")

    # Panel D: Call-zone vs Non-call-zone comparison
    ax = axes[1, 1]
    for grp, lbl, col in [
        ("call_zone_ge10", "触及强赎计数预警 (max_call≥10)", "#dc2626"),
        ("non_call_lt10", "未触及强赎预警 (max_call<10)", "#2563eb"),
    ]:
        sub = tc[(tc["call_zone_group"] == grp) & (tc["day_since_start"] <= 20)]
        d = sub["day_since_start"].to_numpy()
        ax.plot(d, sub["delta_abn_frozen_med"], "-", marker="o", markersize=3.5, linewidth=2.2, color=col, label=f"{lbl}：Δabn_frozen (d0 n={int(sub['n'].iloc[0]):,})")
        ax.plot(d, sub["delta_idio_med"], ":", linewidth=1.6, color=col, label=f"{lbl}：个券 Δε")
    ax.axhline(0, color="#374151", linestyle="--", linewidth=0.9)
    ax.set_xlabel("趋势启动后交易日数 (day since start)")
    ax.set_ylabel("中位数变化 (百分点)")
    ax.set_title("(d) 按强赎机械计数分层：低溢价趋势末期异常溢价回落源于强赎压制")
    ax.legend(fontsize=8.0, loc="lower left")

    fig.suptitle("因果趋势周期内转债溢价演化路径（MA5斜率>0 & 放量>1.2启动，10日冷却，连续2日MA5≤0结束）", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = PREM_FIGURES / "fig3_trend_cycle_paths.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_fig4_market_curve_shift() -> Path:
    """Fig 4: Time series of market-wide cross-sectional premium curve f_t(m) across 2020-2026-09."""
    cc = pd.read_parquet(PREM_OUT / "trend_curve_coefs.parquet").sort_values("trading_date")
    dt = pd.to_datetime(cc["trading_date"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.2, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0]})

    for col, lbl, color in [
        ("curve_p80", "平价 = 80 元（偏债）", "#7c3aed"),
        ("curve_p100", "平价 = 100 元（平衡）", "#2563eb"),
        ("curve_p120", "平价 = 120 元（偏股）", "#f97316"),
        ("curve_p140", "平价 = 140 元（强赎区）", "#dc2626"),
    ]:
        smooth = cc[col].rolling(5, min_periods=1).mean()
        ax1.plot(dt, smooth, linewidth=1.7, color=color, label=lbl)

    # Mark structural breakpoints (S1/S2: 2022-08-01 new CB trading rules; S2/S3: 2024-01-01; minute window: 2025-12-01)
    for bdt, blbl in [
        (pd.Timestamp("2022-08-01"), "2022-08 转债新规 (S1/S2)"),
        (pd.Timestamp("2024-01-01"), "2024-01 (S2/S3)"),
        (pd.Timestamp("2025-12-01"), "2025-12 分钟样本起点"),
    ]:
        ax1.axvline(bdt, color="#4b5563", linestyle="--", linewidth=1.0, alpha=0.7)
        ax2.axvline(bdt, color="#4b5563", linestyle="--", linewidth=1.0, alpha=0.7)
        ax1.text(bdt + pd.Timedelta(days=12), ax1.get_ylim()[1] * 0.90 if ax1.get_ylim()[1] > 10 else 68, blbl, fontsize=8.3, color="#374151")

    ax1.set_ylabel("截面拟合溢价率 f_t(m) (%) [5日平滑]")
    ax1.set_title("全市场可转债溢价率曲线时序平移（2020-01 至 2026-09，限制性三次样条日截面拟合）")
    ax1.legend(loc="upper left", ncol=2, fontsize=9)

    ax2.plot(dt, cc["resid_sd"].rolling(5, min_periods=1).mean() * 100.0, color="#0f766e", linewidth=1.5, label="截面 log 残差标准差 (×100)")
    ax2.set_ylabel("残差离散度 (×100)")
    ax2.set_xlabel("交易日期")
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    out = PREM_FIGURES / "fig4_market_curve_shift.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_fig5_neg_premium_arb() -> Path:
    """Fig 5: Negative-premium conversion arbitrage yearly frequency by stratum & net T+1 PnL boxplot."""
    by_yr = pd.read_parquet(PREM_OUT / "neg_arb_by_year.parquet").sort_values("year")
    obs = pd.read_parquet(PREM_OUT / "neg_arb_neg_obs_sample.parquet")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel A: Yearly count stacked by stratum (<0%)
    yrs = by_yr["year"].astype(str).to_numpy()
    x = np.arange(len(yrs))
    reg = by_yr["n_regular_lt_0"].to_numpy()
    ex = by_yr["n_near_exit_lt_0"].to_numpy()
    ld = by_yr["n_limit_down_lt_0"].to_numpy()
    ax1.bar(x, ex, color="#93c5fd", label="临近强赎/退出")
    ax1.bar(x, reg, bottom=ex, color="#2563eb", label="常规可交易")
    ax1.bar(x, ld, bottom=ex + reg, color="#dc2626", label="正股跌停封板")

    ax1_r = ax1.twinx()
    ax1_r.plot(x, by_yr["freq_lt_0_pct"].to_numpy(), "o-", color="#f97316", linewidth=2.0, markersize=5.5, label="占转股期券日比例 (%)")
    ax1_r.set_ylabel("负溢价占比 (%)", color="#c2410c")
    ax1_r.tick_params(axis="y", labelcolor="#c2410c")
    ax1_r.grid(False)

    ax1.set_xticks(x)
    ax1.set_xticklabels(yrs)
    ax1.set_xlabel("年份（2026 截至 09-30）")
    ax1.set_ylabel("转股期内负溢价券日数 (<0%)")
    ax1.set_title("(a) 转股期内负溢价发生频次与结构拆分（按年）")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8.2, loc="upper right")

    # Panel B: Unhedged T-close -> T+1-open net PnL (bp) distribution by stratum (for prem < -0.5%)
    sub = obs[(obs["pit_premium_pct"] < -0.5) & obs["net_arb_open"].notna()].copy()
    sub["net_bp"] = sub["net_arb_open"] * 1e4
    groups = [
        ("regular_tradable", "常规可交易\n(prem<-0.5%)"),
        ("near_exit_or_call_trig", "临近强赎/退出\n(prem<-0.5%)"),
        ("stock_limit_down", "正股跌停封板\n(prem<-0.5%)"),
    ]
    data_box = []
    labels_box = []
    for key, lbl in groups:
        vals = sub.loc[sub["arb_stratum"] == key, "net_bp"].to_numpy()
        data_box.append(vals)
        labels_box.append(f"{lbl}\nn={len(vals):,}\n中位={np.median(vals):+.0f}bp")

    bp = ax2.boxplot(
        data_box,
        tick_labels=labels_box,
        whis=(5, 95),
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#111827", "linewidth": 2.0},
    )
    box_colors = ["#60a5fa", "#93c5fd", "#fca5a5"]
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.85)
    ax2.axhline(0, color="#dc2626", linestyle="--", linewidth=1.1)
    ax2.set_ylabel("无对冲转股套利次日开盘净收益 (bp，含税费，须线为 P5-P95)")
    ax2.set_title("(b) T日收盘买入转股→T+1开盘卖股 扣费后净收益分布")

    fig.suptitle("负溢价转股套利：频次、来源结构与隔夜敞口风险（2020-01 至 2026-09）", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = PREM_FIGURES / "fig5_neg_premium_arb.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def generate_all_figures() -> list[Path]:
    PREM_FIGURES.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_fig1_elasticity_daily_vs_5m(),
        plot_fig2_elasticity_heatmap(),
        plot_fig3_trend_cycle_paths(),
        plot_fig4_market_curve_shift(),
        plot_fig5_neg_premium_arb(),
    ]
    for p in paths:
        print(f"Saved figure: {p} ({p.stat().st_size:,} bytes)")
    return paths


if __name__ == "__main__":
    generate_all_figures()

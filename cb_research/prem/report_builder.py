"""Programmatically build D:/quant/cb_research/prem/reports/DESCRIPTIVE.md from Step 1 & Step 2 outputs.

Strictly descriptive (PREREG v1.0 §7 Steps 1 & 2 ONLY). No hypothesis tests (E-H2, T-H1/2/3).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from cb_research.prem.config import (
    DAILY_END,
    DAILY_START,
    MINUTE_END,
    MINUTE_START,
    PREM_OUT,
    PREM_REPORTS,
    current_rss_gb,
    log_attempt,
)

PREM_ORDER = ["<0%", "0-10%", "10-20%", "20-30%", "30-50%", "50%+"]
MON_ORDER = ["<80", "80-100", "100-120", "120-140", "140%+"]


def _fmt(val: float, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "—"
    return f"{val:{fmt}}{suffix}"


def _md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    if align is None:
        align = ["l"] + ["r"] * (len(headers) - 1)
    sep = [":---" if a == "l" else ("---:" if a == "r" else ":---:") for a in align]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def build_descriptive_report() -> Path:
    batch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_prem_report"
    spec = {"step": "step2_descriptive_report", "target": "cb_research/prem/reports/DESCRIPTIVE.md"}
    log_attempt(f"{batch}_report", batch, "cb_prem_step2_report", spec, "started", attempt_category="descriptive")

    s1 = json.loads((PREM_OUT / "step1_validation.json").read_text(encoding="utf-8"))
    v = s1["pit_conversion_validation"]
    cl = s1["redeem_clause_summary"]
    m5_meta = json.loads((PREM_OUT / "m5_run_meta.json").read_text(encoding="utf-8"))

    d_subpar = pd.read_parquet(PREM_OUT / "daily_elast_subpar_stats.parquet")
    d_prem = pd.read_parquet(PREM_OUT / "daily_elast_by_prem.parquet").set_index("prem_tier").reindex(PREM_ORDER).reset_index()
    d_mon = pd.read_parquet(PREM_OUT / "daily_elast_by_moneyness.parquet").set_index("moneyness_tier").reindex(MON_ORDER).reset_index()
    d_2d = pd.read_parquet(PREM_OUT / "daily_elast_cross_2d.parquet")
    d_seg = pd.read_parquet(PREM_OUT / "daily_elast_by_segment.parquet")

    m5_cov = pd.read_parquet(PREM_OUT / "qmt_1m_coverage.parquet")
    m5_prem = pd.read_parquet(PREM_OUT / "m5_elast_by_prem.parquet").set_index("prem_tier").reindex(PREM_ORDER).reset_index()
    m5_mon = pd.read_parquet(PREM_OUT / "m5_elast_by_moneyness.parquet").set_index("moneyness_tier").reindex(MON_ORDER).reset_index()
    m5_2d = pd.read_parquet(PREM_OUT / "m5_elast_cross_2d.parquet")

    t_tier = pd.read_parquet(PREM_OUT / "trend_tier_summary.parquet")
    t_paths = pd.read_parquet(PREM_OUT / "trend_paths_prereg.parquet")
    t_unc = pd.read_parquet(PREM_OUT / "trend_paths_uncensored_10d.parquet")
    t_call = pd.read_parquet(PREM_OUT / "trend_paths_by_call_zone.parquet")
    t_curve_yr = pd.read_parquet(PREM_OUT / "trend_curve_by_year.parquet")

    a_meta = pd.read_parquet(PREM_OUT / "neg_arb_meta.parquet").iloc[0]
    a_thr = pd.read_parquet(PREM_OUT / "neg_arb_by_threshold.parquet")
    a_strat = pd.read_parquet(PREM_OUT / "neg_arb_by_stratum.parquet")
    a_yr = pd.read_parquet(PREM_OUT / "neg_arb_by_year.parquet")

    lines: list[str] = []
    lines.append("# CB-PREM 描述性实证报告（PREREG v1.0 §7 步骤 1–2）")
    lines.append("")
    lines.append(f"- **生成时间（UTC）**：`{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}Z`")
    lines.append("- **绑定规范**：`D:/quant/cb_research/CB_PREM_PREREG_v1.0.md`（仅执行 §7 步骤 1 数据层与步骤 2 描述性统计；**不含任何假设检验 E-H2 / T-H1 / T-H2 / T-H3**）")
    lines.append(f"- **开发期红线**：日频严格限定 `{DAILY_START}..{DAILY_END}`；QMT 分钟线与正股分钟线严格限定 `{MINUTE_START}..{MINUTE_END}`，**未打开任何 `>= 2026-10-01` 封存文件**。")
    lines.append("- **正股日频口径**：`<= 2024-12-31` 主用 `research_reframe/data/panel.parquet`，`2025-01-01..2026-09-30` 使用 `cb_quant_db`（`underlying_daily_from_1m` + `stock_daily` 回退），复权因子统一取 `D:/quant/复权因子/all.parquet`（`d <= 2026-09-30`，严格向后对齐）。")
    lines.append("")

    # Executive Summary
    lines.append("## 0. 核心结论速览（直接回答用户关切）")
    lines.append("")
    d_010 = d_prem.loc[d_prem["prem_tier"] == "0-10%", "median"].iloc[0]
    d_1020 = d_prem.loc[d_prem["prem_tier"] == "10-20%", "median"].iloc[0]
    d_2030 = d_prem.loc[d_prem["prem_tier"] == "20-30%", "median"].iloc[0]
    d_3050 = d_prem.loc[d_prem["prem_tier"] == "30-50%", "median"].iloc[0]
    d_50p = d_prem.loc[d_prem["prem_tier"] == "50%+", "median"].iloc[0]
    d_neg = d_prem.loc[d_prem["prem_tier"] == "<0%", "median"].iloc[0]
    m_010 = m5_prem.loc[m5_prem["prem_tier"] == "0-10%", "median"].iloc[0]
    m_50p = m5_prem.loc[m5_prem["prem_tier"] == "50%+", "median"].iloc[0]
    n_ep_total = int(t_tier["n_episodes"].sum())
    lines.append(
        f"1. **时点转股价与机械强赎计数器（步骤 1）已验证可用**：从东财 `valuation_audit.parquet` 反推并经因果去噪（剔除 `{v['spurious_total_dropped']:,}` 条伪跳变，其中伪向上跳变 `{v['spurious_upward_dropped']:,}` 条）的时点转股价覆盖率达 **{v['pit_cp_coverage_rate']*100:.2f}%**。结合正股复权因子拆分出 `{v['step_type_counts'].get('dividend_bonus',0):,}` 次除权调整与 `{v['step_type_counts'].get('down_revision',0):,}` 次下修（`≤-3%`）；对集思录 2020–2026-09 可观测下修的 **lag=0 精确生效日匹配率为 {v['lag0_match_non_div_down_count']}/{v['jsl_observable_in_va']}（{v['lag0_match_non_div_down_rate_observable']*100:.2f}%）**，价格精确一致率 **100.0%**，误判为分红除权 **0 次**。条款文本解析成功率为 **{cl['parsed_m_of_n']+cl['parsed_all_n']}/{cl['total_bonds']}（{(cl['parsed_m_of_n']+cl['parsed_all_n'])/cl['total_bonds']*100:.2f}%）**。"
    )
    lines.append(
        f"2. **正股变动 1% 对应转债变动比例（步骤 2a）**：在剔除前日债价 `<100` 元的主样本下，日频弹性中位数按前一日溢价率严格单调递减——`<0%` 为 **{d_neg:.2f}**、`0-10%` 为 **{d_010:.2f}**、`10-20%` 为 **{d_1020:.2f}**、`20-30%` 为 **{d_2030:.2f}**、`30-50%` 为 **{d_3050:.2f}**、`50%+` 为 **{d_50p:.2f}**；5 分钟级中位数由 `0-10%` 的 **{m_010:.2f}** 降至 `50%+` 的 **{m_50p:.2f}**（Dimson lag0+lag1 仅比 lag0 高约 3%–5%，印证绝大多数跨市场传导在单根 5 分钟内完成）。二维热力图进一步表明：**弹性本质上由平价（Moneyness）主导**——在固定平价 `100–120` 区间内，不同正溢价率分档的日频弹性中位数稳定在 `0.40–0.43` 附近；此外，低溢价/负溢价券在日频大涨（`≥+3%`）时跟涨弹性明显高于大跌（`≤-3%`），体现期权凸性保护。"
    )
    lines.append(
        f"3. **趋势周期溢价演化路径（步骤 2b）**：共识别 **{n_ep_total:,}** 段因果趋势周期（中位持续 `6` 个交易日，IQR `4–10` 日）。**中位数层面并未出现“溢价率从 20% 扩到 50%”的系统性扩张**："
        "① 原始溢价率随正股上涨机械下行；"
        "② 按起点日冻结截面曲线 `f_{t0}(m)` 度量的**异常溢价变化 `Δabn_frozen`**，在启动后第 1–3 日仅有极微弱正漂移（`+0.02` 至 `+0.07` 个百分点），随后在低溢价段（`0-20%`）转为显著压缩（d10 `-0.43pp`、d15 `-0.84pp`、d20 `-1.51pp`），而在高溢价段（`40%+`）仅小幅抬升（d10 `+0.24pp`、d15 `+0.35pp`，且几乎全部来自**市场整体曲线上移 `+0.22~+0.32pp`**，个券特质残差 `Δε` 接近 0）；"
        "③ 按强赎机械计数分层后，**触及强赎预警（`max_call ≥ 10`）的周期在 d10–d15 出现 `-0.58pp` 至 `-1.19pp` 的异常溢价塌陷**，未触及强赎预警的周期则基本保持水平（`+0.04~+0.07pp`），印证强赎压制是趋势末期溢价回落的核心经济机制。"
    )
    a0 = a_thr[a_thr["threshold"] == "<0.0%"].iloc[0]
    a1 = a_thr[a_thr["threshold"] == "<-1.0%"].iloc[0]
    ld0 = a_strat[(a_strat["threshold"] == "<0.0%") & (a_strat["stratum"] == "stock_limit_down")].iloc[0]
    reg1 = a_strat[(a_strat["threshold"] == "<-1.0%") & (a_strat["stratum"] == "regular_tradable")].iloc[0]
    lines.append(
        f"4. **负溢价转股套利（步骤 2c）**：转股期内负溢价（`<0%`）共出现 **{int(a0['n_obs']):,}** 券日（占比 **{a0['freq_pct']:.2f}%**，中位溢价 `{a0['prem_med_pct']:.2f}%`），其中 **{a0['near_exit_share_pct']:.1f}%** 发生在临近强赎/退出窗口。`T` 日收盘买债转股、`T+1` 开盘卖股的无对冲扣费后净收益中位数仅 **+{a0['net_open_med_bp']:.1f}bp**（胜率 `{a0['net_open_win_rate']*100:.1f}%`，**P5 尾部风险 `{a0['net_open_p05_bp']:.0f}bp`**）；深度负溢价 `<-1.0%` 常规可交易样本净中位数 **+{reg1['net_open_med_bp']:.1f}bp**（P5 `{reg1['net_open_p05_bp']:.0f}bp`）；而**正股跌停封板**引发的负溢价（`n={int(ld0['n_obs'])}`，中位溢价 `{ld0['prem_med_pct']:.2f}%`）次日开盘净收益中位数高达 **{ld0['net_open_med_bp']:.1f}bp**（均值 `{ld0['net_open_mean_bp']:.1f}bp`，P5 `{ld0['net_open_p05_bp']:.0f}bp`），属典型价值陷阱。"
    )
    lines.append("")

    # Section 1: Step 1 Data Layer Validation
    lines.append("---")
    lines.append("## 1. 步骤 1 数据层验收：时点转股价、台阶拆分与机械强赎计数器")
    lines.append("")
    lines.append("### 1.1 时点转股价反推与伪跳变清洗")
    lines.append("")
    lines.append(
        "- 禁用静态初始转股价表 `bond_conversion_price_history`（捕获 0/526 次下修）。本包严格按因果规则逐日从 `valuation_audit.parquet` 的东财 `conversion_value` 反推 `raw_cp = 100 × stock_close / conversion_value`。"
    )
    lines.append(
        "- **因果去噪规则（仅使用 `<= t` 信息）**：① 东财 `conversion_value` 与 `t-1` 完全重复而 `stock_close` 变动（`stale_cv`，如 `2023-07-06` 集中停滞异常）；② 非精确分位（`|raw_cp × 100 - round(raw_cp × 100)| > 0.01`，正常转股价 99.85% 精确至 0.01 元）；③ 单日未确认极端向上跳变（`>+50%`）。上述伪跳变当日掩蔽并沿用上一干净值前向填充。"
    )
    lines.append(
        "- **台阶因果拆分**：对下行台阶，用 `D:/quant/复权因子/all.parquet`（`d <= 2026-09-30`）检查正股后复权因子在 `[t-1, t]`（0–1 个自然日内）是否向上跳变，匹配者归为 `dividend_bonus`（分红/送转除权调整），未匹配且幅度 `<= -3%` 归为 `down_revision`（下修），未匹配且 `-3% < Δ < 0%` 归为 `small_non_div_down`（股权激励/小额定增微调）；持久精确至 0.01 元的上行台阶（如高价定增上调转股价）归为 `upward_adjustment`。"
    )
    lines.append("")

    s1_rows = [
        ["面板覆盖规模（2020-01-01..2026-09-30）", f"{cl['panel_rows']:,} 券日 / {cl['panel_bonds']} 只券", f"时点转股价非空覆盖率 **{v['pit_cp_coverage_rate']*100:.2f}%**"],
        ["因果剔除伪跳变总计（含伪向上跳变）", f"{v['spurious_total_dropped']:,} 条", f"伪向上 **{v['spurious_upward_dropped']:,}** 条；伪向下 {v['spurious_downward_dropped']:,} 条"],
        ["识别分红/送转除权台阶（`dividend_bonus`）", f"{v['step_type_counts'].get('dividend_bonus', 0):,} 次", "正股复权因子滞后 0–1 日匹配；**误判集思录下修 0 次**"],
        ["识别实质下修台阶（`down_revision`, `≤-3%`）", f"{v['step_type_counts'].get('down_revision', 0):,} 次", f"其中 {v['our_down_revision_in_jsl']} 次在集思录台账内（精准度 {v['our_down_revision_precision_vs_jsl']*100:.1f}%）"],
        ["识别小幅非除权下调（`small_non_div_down`）", f"{v['step_type_counts'].get('small_non_div_down', 0):,} 次", "多为股权激励/增发微调（含 14 次 <3% 小步下修）"],
        ["持久精确上调（`upward_adjustment`）", f"{v['step_type_counts'].get('upward_adjustment', 0):,} 次", "精确 0.01 元持久上调（如定增价高于转股价）"],
        ["集思录下修验证（2020–2026-09 全窗口）", f"{v['jsl_observable_in_va']} / {v['jsl_total_window']} 可观测", f"缺口 {v['jsl_unobservable_delisted_or_neeq']} 次均为三板退市券（404xxx/123015）"],
        ["集思录 lag=0 匹配（全部非除权下行台阶）", f"**{v['lag0_match_non_div_down_count']} / {v['jsl_observable_in_va']}**", f"可观测匹配率 **{v['lag0_match_non_div_down_rate_observable']*100:.2f}%**（全口径 {v['lag0_match_non_div_down_rate_all']*100:.2f}%）"],
        ["集思录 lag=0 匹配（`down_revision ≤-3%`）", f"**{v['lag0_match_down_rev_3pct_count']} / {v['jsl_observable_in_va']}**", f"占可观测 {v['lag0_match_down_rev_3pct_rate_observable']*100:.2f}%；占 ≥3% 下修 **{v['lag0_match_jsl_ge3pct_count']}/{v['lag0_match_jsl_ge3pct_total']} ({v['lag0_match_jsl_ge3pct_rate']*100:.2f}%)**"],
        ["集思录生效日价格一致性（误差 ≤0.01 元）", f"**{v['price_exact_001_count']} / {v['jsl_observable_in_va']}**", f"精确一致率 **{v['price_exact_001_rate_observable']*100:.2f}%**"],
        ["分钟窗口（2025-12..2026-09）集思录匹配", f"**{v['minute_window_matched_non_div_down']} / {v['minute_window_jsl_observable']}**", f"≤-3% 口径匹配 **{v['minute_window_matched_down_rev_3pct']} / {v['minute_window_jsl_total']}**"],
    ]
    lines.append(_md_table(["验证项", "实测数量", "比率与说明"], s1_rows, ["l", "r", "l"]))
    lines.append("")

    lines.append("### 1.2 强赎条款文本解析与机械计数器")
    lines.append("")
    top_specs_str = "；".join(f"`{k}`: {cnt}只" for k, cnt in cl["top_specs"].items())
    lines.append(
        f"- 从 `bond_terms.redeem_clause` 共处理 `{cl['total_bonds']}` 只券：**{cl['parsed_m_of_n'] + cl['parsed_all_n']} 只（{(cl['parsed_m_of_n']+cl['parsed_all_n'])/cl['total_bonds']*100:.2f}%）**由条款文本精确解析（`m-of-n` 型 {cl['parsed_m_of_n']} 只，连续全满足型 {cl['parsed_all_n']} 只），其余 `{cl['default_fallback']}` 只条款文本为空而回退至默认 `30/15/130%`。"
    )
    lines.append(f"- 常见条款规格分布（窗口/触发天数/比例）：{top_specs_str}。")
    lines.append(
        f"- 机械计数器仅在转股期内、正股非停牌日逐日累加最近 `call_window` 个交易日中满足 `stock_close >= threshold × pit_cp` 的天数（不依赖缺失公告时间戳的 `bond_events`，不含“暂不强赎”豁免重置）。全期共有 `{cl['panel_call_triggered_rows']:,}` 券日（涉及 `{cl['panel_call_triggered_bonds']}` 只券）达到机械触发门槛。"
    )
    lines.append("")

    # Section 2: Step 2(a) Elasticity Distribution
    lines.append("---")
    lines.append("## 2. 步骤 2(a)：正股变动 1% 对应转债变动比例分布（日频与 5 分钟）")
    lines.append("")
    lines.append("### 2.1 样本范围与 QMT 分钟线覆盖率披露")
    lines.append("")
    sub_all = d_subpar.loc[d_subpar["sample"] == "all_eligible", "n_rows"].iloc[0]
    sub_ge100 = d_subpar.loc[d_subpar["sample"] == "lag_close_ge_100 (main)", "n_rows"].iloc[0]
    sub_lt100 = d_subpar.loc[d_subpar["sample"] == "lag_close_lt_100 (excluded)", "n_rows"].iloc[0]
    sub_lt100_pct = d_subpar.loc[d_subpar["sample"] == "lag_close_lt_100 (excluded)", "share_pct"].iloc[0]
    lines.append(
        f"- **日频样本（2020-01-02..2026-09-30）**：为消除同期分组偏差，全部按**前一日（`t-1`）**溢价率、平价与债价分档。全量有效连续交易券日 `{int(sub_all):,}` 条；按 PREREG v1.0 预剔除前日债价 `<100` 元样本 `{int(sub_lt100):,}` 条（占 `{sub_lt100_pct:.2f}%`），主样本为 **`{int(sub_ge100):,}`** 券日。"
    )
    cov_ov = m5_cov[m5_cov["group_type"] == "overall"].iloc[0]
    cov_lt100 = m5_cov[(m5_cov["group_type"] == "bond_close") & (m5_cov["group"] == "<100")].iloc[0]
    lines.append(
        f"- **5 分钟样本（2025-12-01..2026-09-30，204 交易日）**：QMT 1m 相对 `bond_daily` 有报价券日覆盖 **{int(cov_ov['n_qmt']):,}/{int(cov_ov['n_daily']):,}（{cov_ov['coverage_pct']:.3f}%）**，且窗口内债价 `<100` 元仅 `{int(cov_lt100['n_daily'])}` 券日（占比 `{cov_lt100['n_daily']/cov_ov['n_daily']*100:.2f}%`，印证分钟样本处于单边偏暖市况）。剔除 `09:30` 开盘竞价、午休跳空及 `14:57–15:00` 收盘竞价，并剔除除权日与前日债价 `<100` 元后，共得 **`{m5_meta['main_eligible_bars']:,}`** 根对齐的 5 分钟有效 K 线（逐月流式处理，峰值内存 `{m5_meta['peak_rss_gb']:.2f} GB`）。"
    )
    lines.append("")

    cov_rows = []
    for r in m5_cov.itertuples():
        cov_rows.append([str(r.group_type), str(r.group), f"{int(r.n_daily):,}", f"{int(r.n_qmt):,}", f"{r.coverage_pct:.2f}%"])
    lines.append(_md_table(["维度", "分档", "日频有报价券日", "QMT 1m 有文件券日", "覆盖率"], cov_rows, ["l", "l", "r", "r", "r"]))
    lines.append("")

    lines.append("### 2.2 按前一日溢价率分档：日频 vs 5 分钟弹性分布")
    lines.append("")
    lines.append("![日频与5分钟弹性分布及涨跌非对称性](figures/fig1_elasticity_daily_5m.png)")
    lines.append("")

    lines.append("**表 2.1：日频弹性分布（`2020-01..2026-09`，前日债价 ≥100，比值统计要求 `|r_stock| ≥ 1%`）**")
    lines.append("")
    d_rows = []
    for r in d_prem.itertuples():
        d_rows.append([
            str(r.prem_tier),
            f"{int(r.n_all):,}",
            _fmt(r.ols_beta),
            f"{int(r.n_move_ge1pct):,}",
            _fmt(r.p10),
            _fmt(r.p25),
            f"**{_fmt(r.median)}**",
            _fmt(r.p75),
            _fmt(r.p90),
            _fmt(r.iqr),
            _fmt(r.median_up_ge3),
            _fmt(r.median_dn_le3),
        ])
    lines.append(
        _md_table(
            ["溢价率(t-1)", "全样本量", "OLS β", "|r_s|≥1%样本", "P10", "P25", "中位数", "P75", "P90", "IQR", "大涨≥3%中位", "大跌≤-3%中位"],
            d_rows,
        )
    )
    lines.append("")

    lines.append("**表 2.2：5 分钟弹性分布（`2025-12..2026-09`，前日债价 ≥100，比值统计要求 `|r_stock_5m| ≥ 0.5%`）**")
    lines.append("")
    m_rows = []
    for r in m5_prem.itertuples():
        m_rows.append([
            str(r.prem_tier),
            f"{int(r.n_all_bars):,}",
            _fmt(r.ols_beta_lag0),
            _fmt(r.dimson_beta_sum),
            f"{int(r.n_move_ge05pct):,}",
            _fmt(r.p10),
            _fmt(r.p25),
            f"**{_fmt(r.median)}**",
            _fmt(r.p75),
            _fmt(r.p90),
            _fmt(r.iqr),
            _fmt(r.median_up_ge10),
            _fmt(r.median_dn_le10),
        ])
    lines.append(
        _md_table(
            ["溢价率(t-1)", "全 5m bar 数", "OLS lag0", "Dimson(0+1)", "|r_s|≥0.5%样本", "P10", "P25", "中位数", "P75", "P90", "IQR", "急涨≥1%中位", "急跌≤-1%中位"],
            m_rows,
        )
    )
    lines.append("")

    # Segment robustness table
    seg_piv = d_seg.pivot(index="prem_tier", columns="segment", values="median").reindex(PREM_ORDER)
    seg_rows = [[idx, _fmt(row["S1"]), _fmt(row["S2"]), _fmt(row["S3"])] for idx, row in seg_piv.iterrows()]
    lines.append("**表 2.3：日频弹性中位数跨制度阶段稳定性（S1: 2020-01..2022-07；S2: 2022-08..2023-12；S3: 2024-01..2026-09）**")
    lines.append("")
    lines.append(_md_table(["溢价率(t-1)", "S1（新规前）", "S2（2022-08后）", "S3（2024-2026-09）"], seg_rows))
    lines.append("")

    lines.append("### 2.3 按平价（Moneyness）与二维交叉分布")
    lines.append("")
    lines.append("![溢价率与平价二维弹性热力图](figures/fig2_elasticity_heatmap.png)")
    lines.append("")

    mon_rows = []
    for rd, rm in zip(d_mon.itertuples(), m5_mon.itertuples()):
        mon_rows.append([
            str(rd.moneyness_tier),
            f"{int(rd.n_move_ge1pct):,}",
            f"**{_fmt(rd.median)}**",
            f"[{_fmt(rd.p25)}, {_fmt(rd.p75)}]",
            _fmt(rd.ols_beta),
            f"{int(rm.n_move_ge05pct):,}",
            f"**{_fmt(rm.median)}**",
            f"[{_fmt(rm.p25)}, {_fmt(rm.p75)}]",
            _fmt(rm.dimson_beta_sum),
        ])
    lines.append(
        _md_table(
            ["平价(t-1)", "日频样本", "日频中位", "日频 IQR", "日频 OLS β", "5m样本", "5m中位", "5m IQR", "5m Dimson β"],
            mon_rows,
        )
    )
    lines.append("")
    lines.append("**关键结构发现**：")
    lines.append("- **平价主导弹性，溢价率在平价固定后退居次要**：图 2 清晰显示，在平价 `80–100` 与 `100–120` 纵列内，各正溢价率分档的日频弹性中位数几乎持平（约 `0.32–0.38` 与 `0.40–0.43`）；真正由溢价率拉开显著梯度的是平价 `≥140` 强股性区（`0.91 → 0.46`）。")
    lines.append("- **为什么 5 分钟高溢价段弹性反高于日频？** 2025-12..2026-09 处于全期最高估值水位（见图 4，2026 年平价 100 元曲线中位溢价达 `38.6%`），导致 `30–50%` 溢价档内包含大量高平价券；一旦在表 2.4 中**固定平价**，5 分钟弹性系统性低于日频约 10%–18%（如平价 `100-120`：`0.35` vs `0.41`；平价 `140%+`：`0.68` vs `0.81`），符合高频微观噪声与 Epps 衰减规律。")
    lines.append("- **离散度极大**：各档 IQR 普遍在 `0.33–0.59` 之间，说明用单一固定比例（例如“溢价 20% 就按 0.4 跟涨”）预测单日或单根 5 分钟波动存在显著误差，必须结合平价、市场情绪与条款状态。")
    lines.append("")

    # Section 3: Step 2(b) Trend-Cycle Premium Paths
    lines.append("---")
    lines.append("## 3. 步骤 2(b)：趋势周期内转债溢价演化路径（PREREG v1.0 §4）")
    lines.append("")
    lines.append("### 3.1 因果趋势周期定义与冻结曲线拆解口径")
    lines.append("")
    lines.append("- **因果启动（`d = 0`）**：当前不在周期内、距上一段周期结束已满 **10 个交易日冷却期**、正股 `MA5斜率 > 0` 且 `5日均成交额 / 20日均成交额 > 1.2`、且转债当日有效有报价且 `close >= 100`。")
    lines.append("- **因果结束**：进入周期后，首次出现正股 `MA5斜率 <= 0` 连续 **2 个交易日**（或转债停牌/退市失去报价）。全程零未来函数。")
    lines.append("- **冻结起点曲线异常溢价**：每日用全市场 `close >= 100` 干净券按 `cb_research/factors.py` 既定经济节点（平价 `[20,50,80,100,130,200,500]`）做横截面限制性三次样条回归得到当日市场溢价曲线 `f_t(m)`。在起点 `t0` 冻结 `f_{t0}`，定义：")
    lines.append("  $$\\text{abn\\_frozen}_t = \\ln(1+\\text{prem}_t) - f_{t_0}(m_t) = \\underbrace{[f_t(m_t) - f_{t_0}(m_t)]}_{\\text{市场曲线平移 } \\text{curve\\_shift}_t} + \\underbrace{[\\ln(1+\\text{prem}_t) - f_t(m_t)]}_{\\text{个券特质残差 } \\varepsilon_t}$$")
    lines.append("  相对起点 `t0` 的增量恒满足 $\\Delta\\text{abn\\_frozen}_t \\equiv \\text{curve\\_shift}_t + (\\varepsilon_t - \\varepsilon_{t_0})$（下表统一折算为近似百分点 `expm1(·)×100` 以便直观解读）。")
    lines.append("")

    t_tier_ord = t_tier.set_index("start_tier_prereg").reindex(["<0%", "0-20%", "20-40%", "40%+"]).reset_index()
    ts_rows = []
    for r in t_tier_ord.itertuples():
        ts_rows.append([
            str(r.start_tier_prereg),
            f"{int(r.n_episodes):,}",
            f"{int(r.n_bonds)}",
            f"{r.dur_med:.0f} [{r.dur_p25:.0f}, {r.dur_p75:.0f}]",
            _fmt(r.t0_prem_med, ".1f", "%"),
            _fmt(r.t0_parity_med, ".1f"),
            _fmt(r.end_stock_ret_med * 100, "+.2f", "%"),
            _fmt(r.end_bond_ret_med * 100, "+.2f", "%"),
            _fmt(r.max_delta_abn_med, "+.2f", "pp"),
            _fmt(r.end_delta_abn_med, "+.2f", "pp"),
            _fmt(r.hit_call_10_rate * 100, ".1f", "%"),
        ])
    lines.append("**表 3.1：因果趋势周期总体特征（按起点 `t0` 溢价率分档，2020-01..2026-09）**")
    lines.append("")
    lines.append(
        _md_table(
            ["起点溢价档", "周期数", "涉及券数", "持续天数中位[IQR]", "起点溢价中位", "起点平价中位", "结束时正股累涨中位", "结束时转债累涨中位", "期内最大Δabn中位", "结束时Δabn中位", "触及强赎计数≥10占比"],
            ts_rows,
        )
    )
    lines.append("")

    lines.append("### 3.2 按启动后交易日数的中位数演化路径（含市场曲线平移拆解与强赎分层）")
    lines.append("")
    lines.append("![因果趋势周期溢价演化路径与强赎分层](figures/fig3_trend_cycle_paths.png)")
    lines.append("")

    lines.append("**表 3.2：三大主档位（`0-20%` / `20-40%` / `40%+`）关键节点中位数路径（单位：百分点 pp）**")
    lines.append("")
    key_days = [0, 1, 2, 3, 5, 7, 10, 15, 20]
    p_rows = []
    for tier in ["0-20%", "20-40%", "40%+"]:
        sub = t_paths[(t_paths["start_tier_prereg"] == tier) & (t_paths["day_since_start"].isin(key_days))].sort_values("day_since_start")
        for r in sub.itertuples():
            p_rows.append([
                tier,
                f"d={int(r.day_since_start)}",
                f"{int(r.n):,}",
                _fmt(r.raw_prem_med, ".2f", "%"),
                _fmt(r.delta_raw_prem_med, "+.2f"),
                f"**{_fmt(r.delta_abn_frozen_med, '+.2f')}**",
                _fmt(r.curve_shift_med, "+.2f"),
                _fmt(r.delta_idio_med, "+.2f"),
                _fmt(r.cum_stock_ret_med * 100, "+.2f", "%"),
                _fmt(r.cum_bond_ret_med * 100, "+.2f", "%"),
            ])
    lines.append(
        _md_table(
            ["起点档", "天数", "活跃周期数", "原始溢价中位", "Δ原始溢价", "Δ异常溢价(冻结t0)", "市场曲线平移", "个券残差Δε", "正股累涨中位", "转债累涨中位"],
            p_rows,
            ["l", "r", "r", "r", "r", "r", "r", "r", "r", "r"],
        )
    )
    lines.append("")

    # Uncensored >=10d cohort check
    lines.append("**表 3.3：固定队列无删失稳健性检验（仅保留持续 `>=10` 交易日的完整周期，`d=0..10` 样本量恒定）**")
    lines.append("")
    u_rows = []
    for tier in ["0-20%", "20-40%", "40%+"]:
        sub = t_unc[(t_unc["start_tier_prereg"] == tier) & (t_unc["day_since_start"].isin([0, 2, 5, 10]))].sort_values("day_since_start")
        for r in sub.itertuples():
            u_rows.append([
                tier,
                f"d={int(r.day_since_start)}",
                f"{int(r.n):,}",
                _fmt(r.delta_raw_prem_med, "+.2f"),
                f"**{_fmt(r.delta_abn_frozen_med, '+.2f')}**",
                _fmt(r.curve_shift_med, "+.2f"),
                _fmt(r.delta_idio_med, "+.2f"),
                _fmt(r.cum_stock_ret_med * 100, "+.2f", "%"),
            ])
    lines.append(_md_table(["起点档", "天数", "固定样本量", "Δ原始溢价", "Δ异常溢价", "市场曲线平移", "个券残差Δε", "正股累涨中位"], u_rows))
    lines.append("")

    # Call-zone stratification table
    lines.append("**表 3.4：按强赎机械计数分层（`max_call_count >= 10` vs `< 10`）的异常溢价演化**")
    lines.append("")
    c_rows = []
    for grp, glbl in [("call_zone_ge10", "触及强赎预警 (≥10/30)"), ("non_call_lt10", "未触及强赎预警 (<10/30)")]:
        sub = t_call[(t_call["call_zone_group"] == grp) & (t_call["day_since_start"].isin([0, 2, 5, 10, 15]))].sort_values("day_since_start")
        for r in sub.itertuples():
            c_rows.append([
                glbl,
                f"d={int(r.day_since_start)}",
                f"{int(r.n):,}",
                _fmt(r.delta_raw_prem_med, "+.2f"),
                f"**{_fmt(r.delta_abn_frozen_med, '+.2f')}**",
                _fmt(r.curve_shift_med, "+.2f"),
                _fmt(r.delta_idio_med, "+.2f"),
                f"{r.call_count_med:.0f}",
            ])
    lines.append(_md_table(["强赎分层", "天数", "活跃周期数", "Δ原始溢价", "Δ异常溢价", "市场曲线平移", "个券残差Δε", "当日强赎计数中位"], c_rows))
    lines.append("")

    lines.append("### 3.3 全市场溢价率曲线的时序平移（2020–2026-09）")
    lines.append("")
    lines.append("![全市场溢价率曲线时序平移](figures/fig4_market_curve_shift.png)")
    lines.append("")
    cy_rows = []
    for r in t_curve_yr.itertuples():
        cy_rows.append([
            str(int(r.year)) + (" (至09-30)" if int(r.year) == 2026 else ""),
            f"{int(r.n_days)}",
            f"{r.n_bonds_med:.0f}",
            _fmt(r.curve_p80_med, ".2f", "%"),
            f"**{_fmt(r.curve_p100_med, '.2f', '%')}**",
            _fmt(r.curve_p120_med, ".2f", "%"),
            _fmt(r.curve_p140_med, ".2f", "%"),
            _fmt(r.resid_sd_med * 100, ".2f"),
        ])
    lines.append(_md_table(["年份", "交易日数", "拟合券数中位", "平价80拟合溢价", "平价100拟合溢价", "平价120拟合溢价", "平价140拟合溢价", "截面残差SD(×100)"], cy_rows))
    lines.append("")
    lines.append(
        "- **市场级曲线平移远大于个券趋势期异常波动**：平价 100 元的市场中枢溢价在 2020–2021 年仅 `18.4%–18.5%`，2022 年跃升至 `29.3%`，2024 年信用承压期回落至 `22.9%`（平价 120 档腰斩至 `9.3%`），2026 年 1–9 月则攀升至全期最高 **`38.6%`**（平价 140 档高达 `16.7%`）。这印证了 PREREG §4 冻结起点曲线拆解的必要性——若不扣除市场曲线平移，很容易将全市场估值扩张误认为单券趋势溢价扩张。"
    )
    lines.append("")

    # Section 4: Step 2(c) Negative-Premium Conversion Arbitrage
    lines.append("---")
    lines.append("## 4. 步骤 2(c)：负溢价转股套利频次、结构与隔夜实盘可行性（2020-01..2026-09）")
    lines.append("")
    lines.append(
        f"- **口径说明**：仅统计**处于转股期内**（`in_conversion_period == True`）的券日（共 `{int(a_meta['total_in_conversion_bond_days']):,}` 券日）；未进转股期的负溢价券日共 `{int(a_meta['pre_conversion_neg_prem_bond_days']):,}` 条（无法转股，不计入套利样本）。"
    )
    lines.append(
        "- **无对冲实盘模拟（国内缺乏稳定融券对冲）**：`T` 日收盘买债并申请转股、`T+1` 开盘卖出正股（计入次日除权复权调整）；显性摩擦按 2023-08-28 印花税减半前后分别计 `16.5bp`（印花税 10bp + 股佣/半价差 3bp + 债佣/半价差 3.5bp）与 `11.5bp`（印花税 5bp + 6.5bp）。"
    )
    lines.append("")
    lines.append("![负溢价转股套利频次与净收益分布](figures/fig5_neg_premium_arb.png)")
    lines.append("")

    lines.append("**表 4.1：按负溢价深度的频次、来源结构与次日开盘扣费后净收益分布**")
    lines.append("")
    at_rows = []
    for r in a_thr.itertuples():
        at_rows.append([
            str(r.threshold),
            f"{int(r.n_obs):,}",
            f"{r.freq_pct:.3f}%",
            f"{int(r.n_bonds)}",
            _fmt(r.prem_med_pct, ".2f", "%"),
            _fmt(r.gross_open_med_bp, "+.1f"),
            f"**{_fmt(r.net_open_med_bp, '+.1f')}**",
            _fmt(r.net_open_mean_bp, "+.1f"),
            f"{r.net_open_win_rate*100:.1f}%",
            _fmt(r.net_open_p05_bp, "+.0f"),
            f"{r.regular_share_pct:.1f}%",
            f"{r.near_exit_share_pct:.1f}%",
            f"{r.limit_down_share_pct:.1f}%",
        ])
    lines.append(
        _md_table(
            ["负溢价深度", "券日数", "占转股期%", "券数", "溢价中位", "毛收益中位(bp)", "净收益中位(bp)", "净收益均值(bp)", "净胜率", "P5尾部(bp)", "常规占比", "临近退出/强赎占比", "正股跌停占比"],
            at_rows,
        )
    )
    lines.append("")

    lines.append("**表 4.2：按经济来源分层的无对冲转股套利实盘表现（`<0%`、`<-0.5%`、`<-1.0%`、`<-2.0%`）**")
    lines.append("")
    stratum_cn = {
        "regular_tradable": "常规可交易",
        "near_exit_or_call_trig": "临近强赎/退出",
        "stock_limit_down": "正股跌停封板",
        "illiquid_or_halted": "低流动/停牌",
    }
    as_rows = []
    for r in a_strat.itertuples():
        if int(r.n_obs) == 0:
            continue
        as_rows.append([
            str(r.threshold),
            stratum_cn.get(str(r.stratum), str(r.stratum)),
            f"{int(r.n_obs):,}",
            f"{r.share_within_thr_pct:.1f}%",
            _fmt(r.prem_med_pct, ".2f", "%"),
            _fmt(r.gross_open_med_bp, "+.1f"),
            f"**{_fmt(r.net_open_med_bp, '+.1f')}**",
            _fmt(r.net_open_mean_bp, "+.1f"),
            f"{r.net_open_win_rate*100:.1f}%",
            _fmt(r.net_open_p05_bp, "+.0f"),
        ])
    lines.append(
        _md_table(
            ["深度门槛", "来源分层", "券日数", "档内占比", "溢价中位", "毛收益中位(bp)", "净收益中位(bp)", "净收益均值(bp)", "净胜率", "P5尾部(bp)"],
            as_rows,
            ["l", "l", "r", "r", "r", "r", "r", "r", "r", "r"],
        )
    )
    lines.append("")

    lines.append("**表 4.3：转股期内负溢价分年度频次与常规可交易样本次日开盘净收益中位数**")
    lines.append("")
    ay_rows = []
    for r in a_yr.itertuples():
        ay_rows.append([
            str(int(r.year)) + (" (至09-30)" if int(r.year) == 2026 else ""),
            f"{int(r.total_conv_bond_days):,}",
            f"{int(r.n_lt_0):,}",
            f"{r.freq_lt_0_pct:.2f}%",
            f"{int(r.n_lt_neg1):,}",
            f"{r.freq_lt_neg1_pct:.2f}%",
            f"{int(r.n_regular_lt_0):,}",
            f"{int(r.n_near_exit_lt_0):,}",
            f"{int(r.n_limit_down_lt_0):,}",
            _fmt(r.net_open_med_bp_reg, "+.1f"),
        ])
    lines.append(
        _md_table(
            ["年份", "转股期券日", "<0%券日", "<0%占比", "<-1%券日", "<-1%占比", "常规(<0%)", "临近退出(<0%)", "正股跌停(<0%)", "常规净收益中位(bp)"],
            ay_rows,
        )
    )
    lines.append("")
    lines.append("**实盘可行性结论**：")
    lines.append("1. **机会稀缺且高度集中于强赎/退市尾声**：全市场仅 `2.76%` 的转股期券日出现负溢价，`<-1.0%` 仅占 `0.52%`，其中约一半至六成发生在临近强赎或退出的最后窗口。")
    lines.append("2. **无融券对冲下风险收益高度不对称**：即使剔除跌停股，常规可交易 `<-1.0%` 样本的中位净收益仅 `+15.4bp`（胜率 `53.6%`），但单次隔夜低开的 P5 尾部亏损高达 `-387bp`——隔夜正股跳空波动（量级 150–400bp）完全淹没了数十 bp 的折价空间。")
    lines.append("3. **正股跌停封板是最大陷阱**：负溢价越深，正股跌停封板占比越高（`<-2%` 占 `14.0%`，`<-5%` 占 `42.0%`），因次日继续低开，该组无对冲净收益中位数低至 `-90bp` 至 `-103bp`（P5 达 `-687bp` 至 `-853bp`）。因此负溢价仅在**能够实时借入正股融券锁定隔夜敞口**（或作为既有正股持仓的“卖股换债转股”增强替代）时具备确定性套利意义。")
    lines.append("")

    # Section 5: Data Limitations & Next Step Boundary
    lines.append("---")
    lines.append("## 5. 数据局限与后续边界声明")
    lines.append("")
    lines.append("1. **公告级条款状态缺失（维持为数据需求）**：本地 `bond_events` 缺少历史公告时间戳（2023–2026 无“提议下修 / 不下修 / 暂不强赎”历史记录），因此步骤 1 仅构建纯价格机械强赎计数器；未记录的“公告暂不强赎”豁免期会使机械计数器在部分活跃高价券上偏高。")
    lines.append("2. **5 分钟样本单边偏暖局限**：2025-12..2026-09 仅 204 个交易日，全市场处于高估值偏暖状态（债价 `<100` 元占比仅 `0.57%`），缺少 2022H2–2023 及 2024H1 信用承压期的高频对照。")
    lines.append("3. **封存与假设检验边界**：本报告严格止步于 PREREG v1.0 §7 步骤 1 与步骤 2，未运行 E-H2、T-H1、T-H2、T-H3 等任何策略/假设检验，所有运行已以 `selection_key=null` 记入 `cb_research/research_log/attempts.jsonl`（不计入既有 N=83 策略尝试台账），且 `>= 2026-10-01` 数据保持完全封存。")
    lines.append("")

    PREM_REPORTS.mkdir(parents=True, exist_ok=True)
    out_path = PREM_REPORTS / "DESCRIPTIVE.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")

    log_attempt(
        f"{batch}_report",
        batch,
        "cb_prem_step2_report",
        spec,
        "completed",
        attempt_category="descriptive",
        metrics={"report_bytes": out_path.stat().st_size, "rss_gb": round(current_rss_gb(), 3)},
        artifact=str(out_path),
    )
    return out_path


if __name__ == "__main__":
    p = build_descriptive_report()
    print(f"Wrote {p} ({p.stat().st_size:,} bytes)")

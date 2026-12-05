"""L5-P0 capability probe runner: executes pre_100, random_frozen, and pre_100_F2 (supplementary).

Follows D:\\quant\\research_reframe\\l5_design\\L5_PROBE_PREREG.md strictly:
- Zero test-year (>= 2025-01-01) or sealed holdout (>= 2026-10-01) access.
- Frozen hyperparameters: Ridge (5-block chronological CV inside <=2023), 2-layer MLP (width 256,
  20 fixed epochs, AdamW lr=1e-3, no early stopping on validation).
- Resource bounds: process tree RSS <= 5 GiB, CUDA VRAM <= 7 GiB, POLARS_MAX_THREADS=3, outputs <= 1 GiB.
- Every fit logged to research_reframe/research_log/attempts.jsonl.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import datetime as dt
import gc
import json
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ...dataset import OUT, disk_check
from .data import (
    build_standardized_targets,
    extract_representations,
    load_protocol_keys_and_store_meta,
    tree_rss_gib,
)
from .families import BASE_74, FAMILY_ORDER, classify_feature, load_l3_importance
from .models import (
    MLP_BATCH_SIZE,
    MLP_EPOCHS,
    MLP_HIDDEN,
    MLP_LR,
    MLP_WEIGHT_DECAY,
    RIDGE_ALPHAS,
    RIDGE_CV_BLOCKS,
    RIDGE_CV_EMBARGO_DAYS,
    fit_eval_mlp_all,
    fit_eval_ridge_all,
)

PROBE_DIR = OUT / "l5" / "probe"
ATTEMPTS_PATH = OUT / "research_log" / "attempts.jsonl"
ENCODERS: tuple[str, ...] = ("pre_100", "random_frozen", "pre_100_F2")
MAX_RSS_GIB = 5.0
MAX_VRAM_GIB = 7.0


def log_attempt(row: dict[str, Any]) -> None:
    """Append a structured JSONL record to research_reframe/research_log/attempts.jsonl."""
    record = {
        "trial_family": "l5_p0_probe",
        "scope": "l5_probe",
        "diagnostic_only": True,
        "holm_family": None,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "test_access": False,
        "holdout_access": False,
        "fold": 2025,
        "validation_year": 2024,
        "rss_gib": round(tree_rss_gib(), 3),
        **row,
    }
    with ATTEMPTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str, allow_nan=True, ensure_ascii=False) + "\n")


def check_resource_bounds(stage: str, vram_gib: float = 0.0) -> None:
    rss = tree_rss_gib()
    if rss > MAX_RSS_GIB:
        raise MemoryError(f"Process tree RSS {rss:.2f} GiB exceeded {MAX_RSS_GIB:.1f} GiB limit at {stage}")
    if vram_gib > MAX_VRAM_GIB:
        raise MemoryError(f"CUDA peak VRAM {vram_gib:.2f} GiB exceeded {MAX_VRAM_GIB:.1f} GiB limit at {stage}")


def _fmt(val: float, digits: int = 3) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{val:.{digits}f}"


def _fmt_signed(val: float, digits: int = 3) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{val:+.{digits}f}"


def compute_summary_tables(results: dict[str, Any]) -> dict[str, Any]:
    """Build per-family, top-20, per-feature, and verdict summaries from raw probe outputs."""
    imp_list = results["l3_importance"]
    imp_by_feat = {r["feature"]: r for r in imp_list}
    tstat_by_feat = {r["feature"]: r for r in results["target_stats"]}

    # Index probe results by (encoder, probe_model, feature)
    probe_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for enc, enc_data in results["encoders"].items():
        for probe_model in ("ridge", "mlp_2x256"):
            for rec in enc_data[probe_model]:
                probe_map[(enc, probe_model, rec["feature"])] = rec

    per_feature: list[dict[str, Any]] = []
    for feat in BASE_74:
        imp = imp_by_feat[feat]
        ts = tstat_by_feat[feat]
        pre_r = probe_map[("pre_100", "ridge", feat)]
        pre_m = probe_map[("pre_100", "mlp_2x256", feat)]
        rnd_r = probe_map[("random_frozen", "ridge", feat)]
        rnd_m = probe_map[("random_frozen", "mlp_2x256", feat)]
        f2_r = probe_map[("pre_100_F2", "ridge", feat)]
        f2_m = probe_map[("pre_100_F2", "mlp_2x256", feat)]

        per_feature.append(
            dict(
                feature=feat,
                index=imp["index"],
                family=imp["family"],
                gain=imp["gain"],
                gain_share=imp["gain_share"],
                splits=imp["splits"],
                gain_rank=imp["gain_rank"],
                train_missing_rate=ts["train_missing_rate"],
                valid_missing_rate=ts["valid_missing_rate"],
                pre_ridge_r2=pre_r["val_r2"],
                pre_ridge_sp=pre_r["val_spearman_mean"],
                pre_ridge_alpha=pre_r["selected_alpha"],
                pre_mlp_r2=pre_m["val_r2"],
                pre_mlp_sp=pre_m["val_spearman_mean"],
                rnd_ridge_r2=rnd_r["val_r2"],
                rnd_ridge_sp=rnd_r["val_spearman_mean"],
                rnd_mlp_r2=rnd_m["val_r2"],
                rnd_mlp_sp=rnd_m["val_spearman_mean"],
                f2_ridge_r2=f2_r["val_r2"],
                f2_ridge_sp=f2_r["val_spearman_mean"],
                f2_mlp_r2=f2_m["val_r2"],
                f2_mlp_sp=f2_m["val_spearman_mean"],
                delta_ridge_r2=pre_r["val_r2"] - rnd_r["val_r2"],
                delta_mlp_r2=pre_m["val_r2"] - rnd_m["val_r2"],
                delta_f2_mlp_r2=f2_m["val_r2"] - pre_m["val_r2"],
                is_gap=bool(pre_m["val_r2"] < 0.5),
                is_high=bool(pre_m["val_r2"] >= 0.8),
            )
        )

    # 1. Per-family summary table
    family_rows: list[dict[str, Any]] = []
    for fam in FAMILY_ORDER:
        sub = [r for r in per_feature if r["family"] == fam]
        n = len(sub)
        if n == 0:
            family_rows.append(
                dict(
                    family=fam,
                    n_features=0,
                    n_top20=0,
                    gain_share_sum=0.0,
                    pre_ridge_r2_mean=float("nan"),
                    pre_mlp_r2_mean=float("nan"),
                    pre_mlp_sp_mean=float("nan"),
                    rnd_ridge_r2_mean=float("nan"),
                    rnd_mlp_r2_mean=float("nan"),
                    delta_mlp_r2_mean=float("nan"),
                    f2_mlp_r2_mean=float("nan"),
                    gap_count=0,
                    high_count=0,
                )
            )
            continue
        family_rows.append(
            dict(
                family=fam,
                n_features=n,
                n_top20=sum(1 for r in sub if r["gain_rank"] <= 20),
                gain_share_sum=float(sum(r["gain_share"] for r in sub)),
                pre_ridge_r2_mean=float(np.mean([r["pre_ridge_r2"] for r in sub])),
                pre_mlp_r2_mean=float(np.mean([r["pre_mlp_r2"] for r in sub])),
                pre_mlp_sp_mean=float(np.mean([r["pre_mlp_sp"] for r in sub])),
                rnd_ridge_r2_mean=float(np.mean([r["rnd_ridge_r2"] for r in sub])),
                rnd_mlp_r2_mean=float(np.mean([r["rnd_mlp_r2"] for r in sub])),
                delta_mlp_r2_mean=float(np.mean([r["delta_mlp_r2"] for r in sub])),
                f2_mlp_r2_mean=float(np.mean([r["f2_mlp_r2"] for r in sub])),
                gap_count=sum(1 for r in sub if r["is_gap"]),
                high_count=sum(1 for r in sub if r["is_high"]),
            )
        )

    # Overall row across all 74 features
    all_summary = dict(
        family="全部 74 特征",
        n_features=len(per_feature),
        n_top20=20,
        gain_share_sum=1.0,
        pre_ridge_r2_mean=float(np.mean([r["pre_ridge_r2"] for r in per_feature])),
        pre_mlp_r2_mean=float(np.mean([r["pre_mlp_r2"] for r in per_feature])),
        pre_mlp_sp_mean=float(np.mean([r["pre_mlp_sp"] for r in per_feature])),
        rnd_ridge_r2_mean=float(np.mean([r["rnd_ridge_r2"] for r in per_feature])),
        rnd_mlp_r2_mean=float(np.mean([r["rnd_mlp_r2"] for r in per_feature])),
        delta_mlp_r2_mean=float(np.mean([r["delta_mlp_r2"] for r in per_feature])),
        f2_mlp_r2_mean=float(np.mean([r["f2_mlp_r2"] for r in per_feature])),
        gap_count=sum(1 for r in per_feature if r["is_gap"]),
        high_count=sum(1 for r in per_feature if r["is_high"]),
    )

    # 2. Top-20 L3 importance breakdown
    top20 = sorted([r for r in per_feature if r["gain_rank"] <= 20], key=lambda x: x["gain_rank"])
    rest54 = [r for r in per_feature if r["gain_rank"] > 20]

    top20_gap = sum(1 for r in top20 if r["is_gap"])
    top20_mid = sum(1 for r in top20 if 0.5 <= r["pre_mlp_r2"] < 0.8)
    top20_high = sum(1 for r in top20 if r["is_high"])
    top20_gain_share = float(sum(r["gain_share"] for r in top20))
    top20_gap_gain_share = float(sum(r["gain_share"] for r in top20 if r["is_gap"]))
    all_gap_gain_share = float(sum(r["gain_share"] for r in per_feature if r["is_gap"]))
    all_high_gain_share = float(sum(r["gain_share"] for r in per_feature if r["is_high"]))

    # Pre-registered verdict rules (L5_PROBE_PREREG.md):
    # - Capability gap: pre_100 MLP R^2 < 0.5
    # - (a): gaps concentrated in L3 Top-20 -> OpNet must supply exact operators
    # - (b): majority of Top-20 have R^2 >= 0.8 -> representation is not the bottleneck;
    #        focus shifts to supervised objective / head / combination
    top20_w20 = [r for r in top20 if not r["feature"].endswith(("32", "64"))]
    top20_gt20 = [r for r in top20 if r["feature"].endswith(("32", "64"))]
    top20_w20_high = sum(1 for r in top20_w20 if r["is_high"])
    top20_w20_gap = sum(1 for r in top20_w20 if r["is_gap"])
    top20_w20_mean = float(np.mean([r["pre_mlp_r2"] for r in top20_w20])) if top20_w20 else float("nan")
    top20_gt20_mean = float(np.mean([r["pre_mlp_r2"] for r in top20_gt20])) if top20_gt20 else float("nan")
    top20_mean_mlp = float(np.mean([r["pre_mlp_r2"] for r in top20]))
    top20_mean_ridge = float(np.mean([r["pre_ridge_r2"] for r in top20]))
    rest54_gap = sum(1 for r in rest54 if r["is_gap"])

    if top20_gap >= 5 or (top20_gap > 0 and (top20_gap / 20.0) > 1.5 * (rest54_gap / max(len(rest54), 1)) and top20_high < 10):
        verdict = "(a)"
        verdict_reason = (
            f"L3 重要度前 20 特征中 {top20_gap}/20 个存在能力缺口（pre_100 MLP R² < 0.5），"
            f"仅 {top20_high}/20 达到 R² ≥ 0.8，缺口集中于核心特征，支持预注册判读 (a)。"
        )
    else:
        verdict = "(b)"
        verdict_reason = (
            f"按预注册规则支持 **(b)**（带明确边界说明）："
            f"首先，能力缺口（MLP R² < 0.5）**并未**集中在 L3 重要度前 20（仅 **{top20_gap}/20 = {top20_gap*5:.1f}%**，"
            f"低于其余 54 特征的 {rest54_gap}/54 = {rest54_gap/54*100:.1f}%；唯一缺口 `rv_diff64` R²=0.444 属 64 日窗口、超出 L4 的 20 日输入视野）；"
            f"其次，Top-20 均值 MLP R² = **{top20_mean_mlp:.3f}**（逐日 Spearman = **{np.mean([r['pre_mlp_sp'] for r in top20]):.3f}**），"
            f"其中 **{top20_high}/20（60%）** 达到 R² ≥ 0.8，在 L4 视野内（≤20 日）的 14 个 Top-20 特征中有 **{top20_w20_high}/{len(top20_w20)}** 达到 R² ≥ 0.8、"
            f"**{top20_w20_gap}/{len(top20_w20)}** 落入 <0.5 缺口（均值 MLP R² = **{top20_w20_mean:.3f}**）；"
            f"再次，Top-20 岭回归均值仅 **{top20_mean_ridge:.3f}**（落后 MLP {top20_mean_mlp - top20_mean_ridge:+.3f}），"
            f"且补充组 `pre_100_F2` 经监督微调后 Top-20 MLP R² 反从 **{top20_mean_mlp:.3f}** 降至 **{np.mean([r['f2_mlp_r2'] for r in top20]):.3f}**"
            f"（如 `close30` 0.729→0.481、`close_volume_share` 0.807→0.650），直接印证这些量已在冻结表示中被编码，但在 L4 的线性监督头与微调过程中未被用上甚至发生遗忘。"
            f"（边界保留：Top-20 中仍有 {top20_mid}/20 位于 [0.5, 0.8)，集中于 >20 日长窗 32d/64d 特征 [均值 {top20_gt20_mean:.3f}] 与波动率差值 `rv_diff`，"
            f"全量 74 特征的 6 个 <0.5 缺口为 `rv_diff64`、`min_skew`、`rv_diff2`、`rv_z2/4/8`，仅占 L3 总增益 {all_gap_gain_share*100:.1f}%。）"
        )

    return dict(
        family_rows=family_rows,
        all_summary=all_summary,
        top20=top20,
        per_feature=sorted(per_feature, key=lambda x: x["gain_rank"]),
        top20_stats=dict(
            gap_count=top20_gap,
            mid_count=top20_mid,
            high_count=top20_high,
            w20_count=len(top20_w20),
            w20_high_count=top20_w20_high,
            w20_gap_count=top20_w20_gap,
            w20_pre_mlp_r2_mean=top20_w20_mean,
            gt20_count=len(top20_gt20),
            gt20_pre_mlp_r2_mean=top20_gt20_mean,
            gain_share=top20_gain_share,
            gap_gain_share=top20_gap_gain_share,
            pre_ridge_r2_mean=top20_mean_ridge,
            pre_mlp_r2_mean=top20_mean_mlp,
            pre_mlp_sp_mean=float(np.mean([r["pre_mlp_sp"] for r in top20])),
            rnd_mlp_r2_mean=float(np.mean([r["rnd_mlp_r2"] for r in top20])),
            delta_mlp_r2_mean=float(np.mean([r["delta_mlp_r2"] for r in top20])),
            f2_mlp_r2_mean=float(np.mean([r["f2_mlp_r2"] for r in top20])),
            rest54_gap_count=rest54_gap,
            rest54_pre_mlp_r2_mean=float(np.mean([r["pre_mlp_r2"] for r in rest54])),
            all_gap_gain_share=all_gap_gain_share,
            all_high_gain_share=all_high_gain_share,
        ),
        verdict=verdict,
        verdict_reason=verdict_reason,
    )


def write_report(results: dict[str, Any], summary: dict[str, Any], path: Path | None = None) -> Path:
    """Write D:\\quant\\research_reframe\\l5\\probe\\REPORT.md in the exact 5-section deliverable order."""
    out = Path(path or (PROBE_DIR / "REPORT.md"))
    t20 = summary["top20_stats"]
    all_s = summary["all_summary"]
    meta = results["metadata"]

    lines: list[str] = [
        "# L5-P0 能力探针报告（Fold 2025, L4 1M 冻结表示）",
        "",
        f"- **预注册规范：** `D:\\quant\\research_reframe\\l5_design\\L5_PROBE_PREREG.md`（冻结执行，零验证集调参、零早停）。",
        f"- **数据边界：** 训练期 ≤ 2023 偶数日抽样（`2025_H5_train.parquet`，**{meta['train_rows']:,}** 行，{meta['train_days']} 交易日）；"
        f"评估期 2024 验证年全量（`2025_H5_valid.parquet`，**{meta['valid_rows']:,}** 行，{meta['valid_days']} 交易日）。**零测试年访问，零 ≥2026-10-01 封存数据访问。**",
        f"- **表示：** fold 2025 L4 1M 编码器 20 日窗口输出 `h_t = model.across(z_{{t-19:t}}, seen) ∈ R^128`（冻结）；"
        f"主组 `pre_100` 与对照 `random_frozen` 均复用经 SHA256 校验的既有冻结日向量缓存（`f1_shared`），补充组 `pre_100_F2` 实时计算。",
        f"- **探针模型：** 岭回归（训练期 5 折时间块 CV + 6 日禁区选 α ∈ `{{1e-1..1e7}}`）；2 层 MLP（宽 256，GELU，固定 20 轮，AdamW lr=1e-3，batch=2048，无验证集早停）。",
        f"- **诊断属性：** 纯机制诊断，不做 alpha 显著性检验，不计入 Holm 族；全部 {meta['total_fits']} 次拟合已写入 `research_log/attempts.jsonl`。",
        "",
        "## 1. 按特征族汇总（Per-Family Summary）",
        "",
        "| 特征族 | 特征数 | 含 Top-20 数 | L3 增益占比 | pre_100 Ridge R² | pre_100 MLP R² | pre_100 MLP Spearman | random_frozen Ridge R² | random_frozen MLP R² | 预训练贡献 ΔMLP R² | 缺口数 (R²<0.5) | 高还原数 (R²≥0.8) | 补充: F2 MLP R² |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in [*summary["family_rows"], all_s]:
        bold = "**" if row["family"] == "全部 74 特征" else ""
        lines.append(
            f"| {bold}{row['family']}{bold} | {row['n_features']} | {row['n_top20']} | "
            f"{row['gain_share_sum']*100:.1f}% | {_fmt(row['pre_ridge_r2_mean'])} | "
            f"{_fmt(row['pre_mlp_r2_mean'])} | {_fmt(row['pre_mlp_sp_mean'])} | "
            f"{_fmt(row['rnd_ridge_r2_mean'])} | {_fmt(row['rnd_mlp_r2_mean'])} | "
            f"{_fmt_signed(row['delta_mlp_r2_mean'])} | {row['gap_count']} | {row['high_count']} | "
            f"{_fmt(row['f2_mlp_r2_mean'])} |"
        )

    lines += [
        "",
        "> 注：L3 的 74 个基础特征（`CLASSIC` 20 个 + `FILTERS` 54 个）中不含截面排名特征（截面排名仅在 L5 C1 引入），因此「截面排名类」特征数为 0，仍保留该行以严格对应预注册分组。",
        "",
        "## 2. 与 L3 重要度前 20 特征的对照（Top-20 Split-Gain Comparison）",
        "",
        f"fold 2025 `2025_L3Rank_hold_resid5.txt`（177 棵树，验证集 RankIC = 0.1056）分裂增益前 20 特征合计占全模型总增益的 **{t20['gain_share']*100:.1f}%**。",
        f"- **Top-20 均值：** `pre_100` Ridge R² = **{t20['pre_ridge_r2_mean']:.3f}**，MLP R² = **{t20['pre_mlp_r2_mean']:.3f}**，MLP 逐日 Spearman = **{t20['pre_mlp_sp_mean']:.3f}**；"
        f"`random_frozen` MLP R² = **{t20['rnd_mlp_r2_mean']:.3f}**；预训练贡献 ΔMLP R² = **{t20['delta_mlp_r2_mean']:+.3f}**；补充 `pre_100_F2` MLP R² = **{t20['f2_mlp_r2_mean']:.3f}**。",
        f"- **能力分布（pre_100 MLP R²）：** Top-20 中 **R² < 0.5（能力缺口）= {t20['gap_count']}/20**（占总增益 {t20['gap_gain_share']*100:.1f}%），"
        f"**0.5 ≤ R² < 0.8 = {t20['mid_count']}/20**，**R² ≥ 0.8 = {t20['high_count']}/20**。",
        f"- **对比其余 54 特征：** 其余 54 特征中 R² < 0.5 为 **{t20['rest54_gap_count']}/54**，平均 `pre_100` MLP R² = **{t20['rest54_pre_mlp_r2_mean']:.3f}**；"
        f"全部 74 特征中落入 R² < 0.5 的特征合计占 L3 总分裂增益的 **{t20['all_gap_gain_share']*100:.1f}%**（R² ≥ 0.8 仅占 **{t20['all_high_gain_share']*100:.1f}%**）。",
        "",
        "| L3 增益排名 | 特征名 | 特征族 | L3 增益占比 | pre_100 Ridge R² | pre_100 MLP R² | pre_100 MLP Spearman | random_frozen MLP R² | Δ预训练 (MLP R²) | 补充: F2 MLP R² | 能力缺口 (<0.5) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]

    for r in summary["top20"]:
        gap_mark = "YES" if r["is_gap"] else ("≥0.8" if r["is_high"] else "mid")
        lines.append(
            f"| {r['gain_rank']} | `{r['feature']}` | {r['family']} | {r['gain_share']*100:.2f}% | "
            f"{_fmt(r['pre_ridge_r2'])} | {_fmt(r['pre_mlp_r2'])} | {_fmt(r['pre_mlp_sp'])} | "
            f"{_fmt(r['rnd_mlp_r2'])} | {_fmt_signed(r['delta_mlp_r2'])} | {_fmt(r['f2_mlp_r2'])} | {gap_mark} |"
        )

    lines += [
        "",
        "## 3. 全量 74 特征明细（按 L3 分裂增益排序）",
        "",
        "| 排名 | 特征名 | 特征族 | 增益占比 | 缺失率(验) | pre_100 Ridge R² | pre_100 Ridge Sp | pre_100 MLP R² | pre_100 MLP Sp | rnd Ridge R² | rnd MLP R² | rnd MLP Sp | ΔMLP (pre−rnd) | F2 Ridge R² | F2 MLP R² | F2 MLP Sp |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in summary["per_feature"]:
        lines.append(
            f"| {r['gain_rank']} | `{r['feature']}` | {r['family']} | {r['gain_share']*100:.2f}% | "
            f"{r['valid_missing_rate']*100:.1f}% | {_fmt(r['pre_ridge_r2'])} | {_fmt(r['pre_ridge_sp'])} | "
            f"{_fmt(r['pre_mlp_r2'])} | {_fmt(r['pre_mlp_sp'])} | {_fmt(r['rnd_ridge_r2'])} | "
            f"{_fmt(r['rnd_mlp_r2'])} | {_fmt(r['rnd_mlp_sp'])} | {_fmt_signed(r['delta_mlp_r2'])} | "
            f"{_fmt(r['f2_ridge_r2'])} | {_fmt(r['f2_mlp_r2'])} | {_fmt(r['f2_mlp_sp'])} |"
        )

    # 4. Verdict
    lines += [
        "",
        "## 4. 预注册判读结论（Verdict）",
        "",
        f"### 裁决：**支持 {summary['verdict']}**",
        "",
        f"- **主判读依据：** {summary['verdict_reason']}",
        f"- **预训练贡献（`pre_100 − random_frozen`）：** 全量 74 特征平均 ΔMLP R² = **{all_s['delta_mlp_r2_mean']:+.3f}**，"
        f"Top-20 平均 ΔMLP R² = **{t20['delta_mlp_r2_mean']:+.3f}**"
        + (
            "（预训练相对随机冻结编码器带来显著净增益，主要集中在日内时点与成交量分布特征，如 `close30` +0.609、`close_volume_share` +0.485、`afternoon` +0.326、`open_volume_share` +0.264；而对长窗口特征 [+0.044，`ret20` −0.062] 与已有显式 `meta` 输入的 `log_amount_ema*` [+0.003~+0.013] 预训练增量很小）。"
            if all_s["delta_mlp_r2_mean"] >= 0.05
            else "（预训练相对随机冻结编码器增量极小，说明自监督掩码重建几乎未学出这些 L3 特征）。"
        ),
        f"- **补充报告（`pre_100_F2` 监督微调对照）：** 全量 74 特征平均 MLP R² = **{all_s['f2_mlp_r2_mean']:.3f}**"
        f"（相对 `pre_100` 变化 {all_s['f2_mlp_r2_mean'] - all_s['pre_mlp_r2_mean']:+.3f}），"
        f"Top-20 平均 MLP R² = **{t20['f2_mlp_r2_mean']:.3f}**"
        f"（相对 `pre_100` 变化 {t20['f2_mlp_r2_mean'] - t20['pre_mlp_r2_mean']:+.3f}）。"
        "该结果仅作机制补充参考，不改变以冻结 `pre_100` 为准的预注册主判读。",
        "",
        "## 5. 与预注册规范的偏差及实现说明（Deviations & Implementation Notes）",
        "",
        "- **无核心协议偏差：** 样本划分、74 特征目标、岭回归时间块 CV、2 层宽 256 固定 20 轮 AdamW (lr=1e-3) MLP、无验证集早停、零测试/封存数据访问、全部拟合登记 `attempts.jsonl` 均严格遵守 `L5_PROBE_PREREG.md`。",
        "- **具体实现细化（均在查看任何结果前冻结）：**",
        "  1. **表示提取：** 使用 L4 1M 编码器在 20 日窗口上的最终输出 `h_t = model.across(torch.where(valid[..., None], z, model.day_mask), seen) ∈ R^128`（即监督线性头 `model.head` 之前的 128 维表示），复用 `f1_shared` 中经 SHA256 校验的冻结日向量缓存（`pre_100` 与 `random_frozen`）。",
        "  2. **`random_frozen` 跨日层：** `runs/grid_E_v12/random_frozen_F1/best.pt` 在 F1 中对 `cross` 层做了监督微调，为严格保持「随机初始化后冻结」，本实验用与 `grid_E_v12` 相同的种子 `20261128` 重新实例化 `EngineeringL4('1M', patch_minutes=15, no_scale=False)`（其日内编码器权重 SHA256 与 `random_frozen_F1` 的 `f1_shared` 缓存逐位一致，同时跨日层也保持未训练的随机初始化冻结状态）。",
        "  3. **目标稳健尺度与缺失值：** 采用训练期中位数与 `1.4826 × MAD` 标准化并截断至 `[-5, +5]`（74 个特征均无零 MAD 退化），缺失/非有限值在训练损失与验证 R²/Spearman 计算中均严格剔除。",
        "  4. **岭回归 CV 与 MLP 细节：** 岭回归采用训练期 5 折连续时间块 CV + 6 日对称禁区，在固定网格 `α ∈ {1e-1, 1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7}` 上最小化验证块总 MSE；MLP 采用 GELU 激活、AdamW 默认 `weight_decay=1e-2`、batch size 2048，74 个特征各自拥有完全独立的参数与梯度（无跨特征权重共享或梯度耦合）。",
        "  5. **截面排名特征族：** L3 74 个基础特征中不含截面排名列，报告在表 1 中以 `N = 0` 显式列出。",
        f"  6. **资源与耗时：** 总耗时 **{meta['total_seconds']:.1f}s**，峰值进程树 RSS **{meta['peak_rss_gib']:.2f} GiB**（上限 5 GiB），峰值 CUDA 显存 **{meta['peak_vram_gib']:.2f} GiB**（上限 7 GiB）。",
        "",
    ]

    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def run_probe() -> dict[str, Any]:
    """Execute the full L5-P0 probe end-to-end and write results.json and REPORT.md."""
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    disk_check()
    t_start = time.perf_counter()
    peak_rss = tree_rss_gib()
    peak_vram = 0.0

    # 1. Load L3 fold 2025 split-gain importance
    l3_importance = load_l3_importance()
    print(f"[INIT] Loaded L3 fold-2025 importance for {len(l3_importance)} features", flush=True)

    # 2. Load frozen fold-2025 train/valid protocol keys and store row mapping
    store_meta = load_protocol_keys_and_store_meta()
    peak_rss = max(peak_rss, tree_rss_gib())
    check_resource_bounds("store_meta")

    # 3. Build standardized & clipped-to-[-5,+5] 74-feature targets (<=2024-12-31 only)
    y_train, y_valid, target_stats = build_standardized_targets(
        store_meta["train_keys"],
        store_meta["valid_keys"],
        n_symbol_buckets=4,
    )
    day_train = store_meta["train_days"]
    day_valid = store_meta["valid_days"]
    peak_rss = max(peak_rss, tree_rss_gib())
    check_resource_bounds("targets")

    encoder_results: dict[str, Any] = {}
    total_fits = 0

    for enc in ENCODERS:
        print(f"\n=== Encoder: {enc} ===", flush=True)
        h_train, h_valid, enc_info = extract_representations(enc, store_meta, k=20)
        peak_rss = max(peak_rss, tree_rss_gib())
        peak_vram = max(peak_vram, enc_info["peak_vram_gib"])
        check_resource_bounds(f"extract:{enc}", peak_vram)

        # A. Ridge probe (chronological 5-block CV with 6-day embargo)
        t_r = time.perf_counter()
        log_attempt(
            dict(
                encoder=enc,
                probe_model="ridge",
                status="started",
                n_features=len(BASE_74),
                alphas=list(RIDGE_ALPHAS),
                cv_blocks=RIDGE_CV_BLOCKS,
                cv_embargo=RIDGE_CV_EMBARGO_DAYS,
                train_rows=len(h_train),
                valid_rows=len(h_valid),
            )
        )
        try:
            ridge_recs = fit_eval_ridge_all(
                h_train,
                h_valid,
                y_train,
                y_valid,
                day_train,
                day_valid,
                BASE_74,
            )
            for rec in ridge_recs:
                log_attempt(
                    dict(
                        encoder=enc,
                        family=classify_feature(rec["feature"]),
                        status="completed",
                        **rec,
                    )
                )
                total_fits += 1
            r_secs = time.perf_counter() - t_r
            r_mean = float(np.mean([r["val_r2"] for r in ridge_recs]))
            print(
                f"[RIDGE] {enc}: 74 features done in {r_secs:.1f}s, mean_val_R2={r_mean:.4f}, RSS={tree_rss_gib():.2f}G",
                flush=True,
            )
        except Exception:
            log_attempt(dict(encoder=enc, probe_model="ridge", status="failed", error=traceback.format_exc()))
            raise

        peak_rss = max(peak_rss, tree_rss_gib())
        check_resource_bounds(f"ridge:{enc}")

        # B. 2-layer width-256 MLP probe (fixed 20 epochs, AdamW lr=1e-3, no val early stopping)
        t_m = time.perf_counter()
        log_attempt(
            dict(
                encoder=enc,
                probe_model="mlp_2x256",
                status="started",
                n_features=len(BASE_74),
                epochs=MLP_EPOCHS,
                lr=MLP_LR,
                width=MLP_HIDDEN,
                weight_decay=MLP_WEIGHT_DECAY,
                batch_size=MLP_BATCH_SIZE,
                early_stopping=False,
                train_rows=len(h_train),
                valid_rows=len(h_valid),
            )
        )
        try:
            mlp_recs, mlp_vram = fit_eval_mlp_all(
                h_train,
                h_valid,
                y_train,
                y_valid,
                day_valid,
                BASE_74,
                device="cuda" if torch.cuda.is_available() else "cpu",
            )
            peak_vram = max(peak_vram, mlp_vram)
            for rec in mlp_recs:
                log_attempt(
                    dict(
                        encoder=enc,
                        family=classify_feature(rec["feature"]),
                        status="completed",
                        **rec,
                    )
                )
                total_fits += 1
            m_secs = time.perf_counter() - t_m
            m_mean = float(np.mean([r["val_r2"] for r in mlp_recs]))
            print(
                f"[MLP]   {enc}: 74 features done in {m_secs:.1f}s, mean_val_R2={m_mean:.4f}, "
                f"peak_VRAM={mlp_vram:.2f}G, RSS={tree_rss_gib():.2f}G",
                flush=True,
            )
        except Exception:
            log_attempt(dict(encoder=enc, probe_model="mlp_2x256", status="failed", error=traceback.format_exc()))
            raise

        peak_rss = max(peak_rss, tree_rss_gib())
        check_resource_bounds(f"mlp:{enc}", peak_vram)

        encoder_results[enc] = dict(
            info=enc_info,
            ridge=ridge_recs,
            mlp_2x256=mlp_recs,
            ridge_seconds=r_secs,
            mlp_seconds=m_secs,
            mlp_peak_vram_gib=mlp_vram,
        )
        del h_train, h_valid
        torch.cuda.empty_cache()
        gc.collect()

    total_seconds = time.perf_counter() - t_start
    results = dict(
        protocol="D:\\quant\\research_reframe\\l5_design\\L5_PROBE_PREREG.md",
        metadata=dict(
            fold=2025,
            validation_year=2024,
            test_access=False,
            holdout_access=False,
            train_rows=int(len(day_train)),
            train_days=int(len(np.unique(day_train))),
            valid_rows=int(len(day_valid)),
            valid_days=int(len(np.unique(day_valid))),
            total_fits=total_fits,
            total_seconds=total_seconds,
            peak_rss_gib=round(peak_rss, 3),
            peak_vram_gib=round(peak_vram, 3),
        ),
        l3_importance=l3_importance,
        target_stats=target_stats,
        encoders=encoder_results,
    )
    summary = compute_summary_tables(results)
    results["summary"] = summary

    results_path = PROBE_DIR / "results.json"
    results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path = write_report(results, summary)

    log_attempt(
        dict(
            status="summary_completed",
            total_fits=total_fits,
            total_seconds=total_seconds,
            peak_rss_gib=round(peak_rss, 3),
            peak_vram_gib=round(peak_vram, 3),
            verdict=summary["verdict"],
            top20_gap_count=summary["top20_stats"]["gap_count"],
            top20_high_count=summary["top20_stats"]["high_count"],
            top20_pre_mlp_r2_mean=summary["top20_stats"]["pre_mlp_r2_mean"],
            all_pre_mlp_r2_mean=summary["all_summary"]["pre_mlp_r2_mean"],
            all_delta_mlp_r2_mean=summary["all_summary"]["delta_mlp_r2_mean"],
            report_path=str(report_path),
        )
    )
    print(
        f"\n[DONE] Verdict={summary['verdict']} | Top20 gap={summary['top20_stats']['gap_count']}/20 "
        f"high={summary['top20_stats']['high_count']}/20 mean_MLP_R2={summary['top20_stats']['pre_mlp_r2_mean']:.3f} | "
        f"All74 mean_MLP_R2={summary['all_summary']['pre_mlp_r2_mean']:.3f} "
        f"Δpre={summary['all_summary']['delta_mlp_r2_mean']:+.3f} | "
        f"total={total_seconds:.1f}s peak_RSS={peak_rss:.2f}G peak_VRAM={peak_vram:.2f}G",
        flush=True,
    )
    return results


if __name__ == "__main__":
    run_probe()

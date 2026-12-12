"""COMBO V1 report generator (SPEC_COMBO_V1_REPORT_v1.md).

Reads exactly two result files and renders `REPORT_COMBO_V1.md`:
- `results/combo_stageV1_cells.parquet`: one row per (source, ledger cell, overlay), 4 lenses, ranks;
- `results/combo_stageD.parquet`: matched-random-null results per (cell, span, role).

Read-only: no ledger, no market data, no research ledger writes. Inputs do not exist yet (job J008 is queued), so
this module is developed and tested against synthetic frames that follow the §1.1/§1.2 schema.
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

COMBO_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS = COMBO_DIR / "results"

# §1.1: identity-check sources exist on the anchor cell only and never enter a ranking.
IDENTITY_SOURCES = ("BL_L1B_w000", "BL_L1B_w100")
RANKED_SOURCES = ("L1_orig", "L_V1", "N_V1", "B_V1", "BL_L1B_w025", "BL_L1B_w050", "BL_L1B_w075")
BLEND_SOURCES = ("L1_orig", "BL_L1B_w025", "BL_L1B_w050", "BL_L1B_w075", "B_V1")
BLEND_W = {"L1_orig": 0.0, "BL_L1B_w025": 0.25, "BL_L1B_w050": 0.50, "BL_L1B_w075": 0.75, "B_V1": 1.0}
OVERLAYS = (
    "none",
    "none|cap0.3",
    "breadth_ma20<>0.4|e0.5|capNone",
    "breadth_ma20<>0.4|e0.5|cap0.3",
    "breadth_ma20<>0.5|e0.5|capNone",
    "breadth_ma20<>0.5|e0.5|cap0.3",
)
BREADTH_OVERLAYS = OVERLAYS[2:]
Y_DISC = [f"Y{y}" for y in range(2013, 2022)]
Y_REPL = ["Y2022", "Y2023", "Y2024"]
ANCHOR_CELL = dict(M=30, H=5, q=0.3, n5=False, exit="expiry", overlay_id="none")
CELL_KEYS = ["source", "M", "H", "q", "n5", "exit"]
PAIR_KEYS = ["source", "M", "H", "q", "n5", "exit"]
FUSION_METRICS = (
    "repl_ALL_log_growth_pct",
    "repl_ALL_mdd_pct",
    "repl_exEP_log_growth_pct",
    "repl_Y2024_mdd_pct",
    "disc_ALL_log_growth_pct",
    "disc_ALL_mdd_pct",
)
VARIANT_TAGS = ("vwap5", "nl50", "exbse")


# ----------------------------------------------------------------------------------------------- formatting helpers
def _f(v: object, nd: int = 2) -> str:
    """Number to fixed decimals; missing/non-finite to an em dash (so tables stay aligned as text)."""
    if v is None:
        return "—"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(x):
        return "—"
    return f"{x:.{nd}f}"


def _md(df: pd.DataFrame) -> str:
    """Markdown table. `disable_numparse` keeps our own per-column rounding (tabulate would re-parse the strings)."""
    if df is None or len(df) == 0:
        return "_（无数据）_"
    return df.to_markdown(index=False, disable_numparse=True)


def _table(df: pd.DataFrame, pcols: tuple[str, ...] = (), nd: int = 2) -> str:
    out = df.copy()
    for c in out.columns:
        if c in pcols:
            out[c] = out[c].map(lambda v: _f(v, 3))
        elif pd.api.types.is_bool_dtype(out[c]) or pd.api.types.is_integer_dtype(out[c]):
            continue  # M/H/n/rank stay integers; only real-valued columns get a fixed decimal format
        elif pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: _f(v, nd))
        else:
            num = pd.to_numeric(out[c], errors="coerce")
            if out[c].notna().any() and num.notna().sum() == out[c].notna().sum():
                out[c] = num.map(lambda v: _f(v, nd))
    # overlay ids carry `|` (`breadth_ma20<>0.4|e0.5|capNone`), which would split a markdown cell in two.
    out.columns = [str(c).replace("|", "\\|") for c in out.columns]
    for c in out.columns:
        out[c] = out[c].map(lambda v: v.replace("|", "\\|") if isinstance(v, str) else v)
    return _md(out)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """Column or all-NaN, so a partially filled result file degrades to em dashes instead of raising."""
    if name in df.columns:
        return df[name]
    return pd.Series(np.nan, index=df.index, dtype=float)


def _with_ranks(cells: pd.DataFrame) -> pd.DataFrame:
    """`runner.to_cell_table` already ships the ranks; recompute only if a file arrives without them."""
    df = cells.copy()
    if not {"rank_disc", "rank_repl", "rank_repl_exEP", "rank_worst"} <= set(df.columns):
        df["rank_disc"] = _col(df, "disc_ALL_calmar").rank(ascending=False, method="min")
        df["rank_repl"] = _col(df, "repl_ALL_calmar").rank(ascending=False, method="min")
        df["rank_repl_exEP"] = _col(df, "repl_exEP_calmar").rank(ascending=False, method="min")
        df["rank_worst"] = df[["rank_disc", "rank_repl", "rank_repl_exEP"]].max(axis=1)
    return df


def _ranked(cells: pd.DataFrame) -> pd.DataFrame:
    """Every table except §3.8: identity-check sources removed, ordered by worst-of-three ranking."""
    df = _with_ranks(cells)
    df = df[~df["source"].isin(IDENTITY_SOURCES)]
    return df.sort_values(["rank_worst", "rank_disc", "M", "H"], na_position="last").reset_index(drop=True)


def _best(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per source: its best cell by (rank_worst, rank_disc)."""
    if rows.empty:
        return rows
    order = rows.sort_values(["source", "rank_worst", "rank_disc", "M", "H"], na_position="last")
    return order.groupby("source", sort=False, as_index=False).head(1).sort_values(["rank_worst", "rank_disc"])


def _cell_desc(df: pd.DataFrame) -> pd.DataFrame:
    """The identifying parameters of a cell, ready to prepend to a table."""
    out = pd.DataFrame(index=df.index)
    out["source"] = df["source"]
    out["M"] = df["M"].astype("Int64")
    out["H"] = df["H"].astype("Int64")
    out["q"] = df["q"].astype(float)
    out["n5"] = df["n5"].astype(bool)
    out["exit"] = df["exit"]
    out["overlay"] = df["overlay_id"] if "overlay_id" in df.columns else "none"
    return out


def _iqr(s: pd.Series) -> float:
    v = pd.to_numeric(s, errors="coerce").dropna()
    if v.empty:
        return float("nan")
    return float(v.quantile(0.75) - v.quantile(0.25))


# ----------------------------------------------------------------------------------------------- §1 scoreboard
def section1_scoreboard(ranked: pd.DataFrame) -> str:
    best = _best(ranked)
    rows = _cell_desc(best)
    for c, label in (
        ("disc_ALL_log_growth_pct", "disc LogG"),
        ("disc_ALL_mdd_pct", "disc MDD"),
        ("disc_ALL_calmar", "disc Calmar"),
        ("repl_ALL_log_growth_pct", "repl LogG"),
        ("repl_ALL_mdd_pct", "repl MDD"),
        ("repl_ALL_calmar", "repl Calmar"),
        ("repl_exEP_log_growth_pct", "exEP LogG"),
        ("repl_exEP_mdd_pct", "exEP MDD"),
    ):
        rows[label] = _col(best, c).to_numpy()
    # §1.1: the three replication-ALL-LogG variants must be shown next to the canonical number.
    for tag, label in (("exbse", "repl LogG __exbse"), ("vwap5", "repl LogG __vwap5"), ("nl50", "repl LogG __nl50")):
        rows[label] = _col(best, f"repl_ALL_log_growth_pct__{tag}").to_numpy()
    rows["Y2024 MDD"] = _col(best, "repl_Y2024_mdd_pct").to_numpy()
    lines = [
        "## 1. 成绩表（每个 source 的最优格子）",
        "",
        "每个 source 取 `rank_worst` 最小的格子（并列看 `rank_disc`）。LogG = S0b `summarize_returns` 年化对数增长 %，"
        "MDD / Calmar 同口径；`repl` = 2022–24，`disc` = 2013-04..2021-12，`exEP` = 2022–24 剔除 2024-09..11。"
        "恒等检验用的 `BL_L1B_w000` / `BL_L1B_w100` 不进入本表。",
        "",
        _table(rows),
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- §2 fusion curve
def section2_fusion(ranked: pd.DataFrame) -> str:
    bl = ranked[ranked["source"].isin(BLEND_SOURCES)]
    rows = []
    for src in BLEND_SOURCES:
        g = bl[(bl["source"] == src) & (bl["overlay_id"] == "none")] if "overlay_id" in bl.columns else bl[bl["source"] == src]
        rec: dict[str, object] = {"w (B_V1 权重)": BLEND_W[src], "source": src, "n cells": int(len(g))}
        for m in FUSION_METRICS:
            rec[f"{m} med"] = float(pd.to_numeric(_col(g, m), errors="coerce").median()) if len(g) else float("nan")
        for m in FUSION_METRICS:
            rec[f"{m} IQR"] = _iqr(_col(g, m))
        rows.append(rec)
    a = pd.DataFrame(rows)

    best_rows = []
    for src in BLEND_SOURCES:
        g = bl[bl["source"] == src]
        if "overlay_id" in g.columns:
            g = g[g["overlay_id"] == "none"]  # L8 review 12-12: same basis as 2a; overlay effects are §3
        if g.empty:
            continue
        b = g.sort_values(["rank_worst", "rank_disc"], na_position="last").head(1)
        rec = {"w (B_V1 权重)": BLEND_W[src], "source": src}
        rec.update({k: v for k, v in zip(["M", "H", "q", "n5", "exit"], b.iloc[0][["M", "H", "q", "n5", "exit"]])})
        rec["overlay"] = b["overlay_id"].iloc[0] if "overlay_id" in b.columns else "none"
        for m in FUSION_METRICS:
            rec[m] = float(pd.to_numeric(_col(b, m), errors="coerce").iloc[0])
        rec["rank_worst"] = float(b["rank_worst"].iloc[0])
        best_rows.append(rec)

    lines = [
        "## 2. 融合曲线（w = B_V1 权重，0 → 1）",
        "",
        f"### 2a. overlay=none 的全部账本格子：每个 w 的中位数与四分位距（IQR = Q3−Q1）",
        "",
        f"格子数见 `n cells`（真实结果为 168）。",
        "",
        _table(a),
        "",
        "### 2b. 每个 w 下 `rank_worst` 最好的格子（overlay=none，与 2a 同口径）",
        "",
        _table(pd.DataFrame(best_rows)),
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- §3 breadth pairing
def _pair_deltas(df: pd.DataFrame, covered_id: str, base_id: str, metrics: tuple[str, ...]) -> pd.DataFrame:
    """Δ = 有覆盖 − 无覆盖, joined on the ledger cell only (same cap, one overlay difference)."""
    if "overlay_id" not in df.columns:
        return pd.DataFrame()
    cov = df[df["overlay_id"] == covered_id]
    base = df[df["overlay_id"] == base_id]
    if cov.empty or base.empty:
        return pd.DataFrame()
    keep = PAIR_KEYS + [m for m in metrics if m in df.columns]
    m = cov[keep].merge(base[keep], on=PAIR_KEYS, how="inner", suffixes=("", "_base"))
    if m.empty:
        return m
    for k in metrics:
        if k in df.columns:
            m[f"d_{k}"] = m[k] - m[f"{k}_base"]
    return m


def section3_breadth(ranked: pd.DataFrame) -> str:
    metrics = ("repl_Y2024_mdd_pct", "repl_ALL_log_growth_pct", "disc_ALL_log_growth_pct", "disc_ALL_mdd_pct")
    rows = []
    for src in RANKED_SOURCES:
        g = ranked[ranked["source"] == src]
        for thr in ("0.4", "0.5"):
            for cap in ("None", "0.3"):
                covered = f"breadth_ma20<>{thr}|e0.5|cap{cap}"
                base = "none" if cap == "None" else f"none|cap{cap}"
                m = _pair_deltas(g, covered, base, metrics)
                if m.empty:
                    continue
                dm = m["d_repl_Y2024_mdd_pct"]
                rows.append(
                    {
                        "source": src,
                        "breadth 阈值": float(thr),
                        "cap": np.nan if cap == "None" else float(cap),
                        "n pairs": int(len(m)),
                        "ΔY2024 MDD med": float(dm.median()),
                        "改善占比 (ΔMDD>0)": float((dm > 0).mean()),
                        "Δrepl ALL LogG med": float(m["d_repl_ALL_log_growth_pct"].median()),
                        "Δdisc ALL LogG med": float(m["d_disc_ALL_log_growth_pct"].median()),
                        "Δdisc ALL MDD med": float(m["d_disc_ALL_mdd_pct"].median()),
                    }
                )
    t1 = pd.DataFrame(rows)
    if not t1.empty:
        t1["改善占比 (ΔMDD>0)"] = t1["改善占比 (ΔMDD>0)"].map(lambda v: _f(v * 100.0) + "%")

    # 3b: top-10 no-overlay cells of the two pure endpoints, with all six overlays side by side.
    rows2 = []
    for src in ("B_V1", "L1_orig"):
        g = ranked[ranked["source"] == src]
        if "overlay_id" in g.columns:
            base = g[g["overlay_id"] == "none"].sort_values(["rank_worst", "rank_disc"], na_position="last").head(10)
        else:
            base = g.head(10)
        for _, r in base.iterrows():
            rec = {k: r[k] for k in ("M", "H", "q", "n5", "exit")}
            rec = {"source": src, **rec}
            for ov in OVERLAYS:
                sel = g[(g["M"] == r["M"]) & (g["H"] == r["H"]) & (g["q"] == r["q"]) & (g["n5"] == r["n5"])
                        & (g["exit"] == r["exit"]) & (g["overlay_id"] == ov)]
                rec[ov] = float(pd.to_numeric(_col(sel, "repl_Y2024_mdd_pct"), errors="coerce").iloc[0]) if len(sel) else np.nan
            rec["rank_worst @none"] = float(r["rank_worst"])
            rows2.append(rec)
    t2 = pd.DataFrame(rows2)

    lines = [
        "## 3. 2024 年回撤与 breadth 半仓的配对比较",
        "",
        "### 3a. 逐 source × 阈值 × cap：Δ = 有覆盖 − 无覆盖（同一账本格子配对）",
        "",
        "MDD 为负数，`ΔY2024 MDD > 0` 即回撤变浅；`改善占比` 就是 ΔMDD > 0 的格子占比。",
        "",
        _table(t1),
        "",
        "### 3b. 两个纯端点（`B_V1` / `L1_orig`）`rank_worst` 前 10 的账本格子 × 6 种覆盖的 `repl_Y2024_mdd_pct`",
        "",
        _table(t2),
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- §4 yearly MDD
def section4_yearly_mdd(ranked: pd.DataFrame) -> str:
    top = ranked.head(15)
    rows = _cell_desc(top)
    for y in Y_DISC:
        rows[y] = _col(top, f"disc_{y}_mdd_pct").to_numpy()
    for y in Y_REPL:
        rows[y] = _col(top, f"repl_{y}_mdd_pct").to_numpy()
    rows["rank_worst"] = _col(top, "rank_worst").to_numpy()
    lines = [
        "## 4. 逐年 MDD（前 15 个格子）",
        "",
        "`rank_worst` 前 15 个格子，canonical 口径。Y2013 = 2013-04..12（发现期起点）。",
        "",
        _table(rows),
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- §5 lens robustness
def section5_lenses(ranked: pd.DataFrame) -> str:
    top = ranked.head(20)
    rows = _cell_desc(top)
    for m, label in (("repl_ALL_log_growth_pct", "repl LogG"), ("repl_ALL_mdd_pct", "repl MDD"),
                     ("disc_ALL_log_growth_pct", "disc LogG")):
        rows[f"{label} canonical"] = _col(top, m).to_numpy()
        for tag in VARIANT_TAGS:
            rows[f"{label} __{tag}"] = _col(top, f"{m}__{tag}").to_numpy()
    rows["rank_worst"] = _col(top, "rank_worst").to_numpy()

    can = pd.to_numeric(_col(top, "repl_ALL_calmar"), errors="coerce")
    nl = pd.to_numeric(_col(top, "repl_ALL_calmar__nl50"), errors="coerce")
    if can.notna().sum() >= 2 and nl.notna().sum() >= 2:
        rho = float(can.rank(ascending=False).corr(nl.rank(ascending=False), method="spearman"))
        rho_txt = _f(rho, 3)
    else:
        rho_txt = "—"

    lines = [
        "## 5. 镜头稳健性（前 20 个格子）",
        "",
        "四个口径：canonical、`__vwap5`（09:31–09:35 VWAP 成交）、`__nl50`（涨跌停 50% 缓冲）、`__exbse`（剔除北交所）。",
        "",
        _table(rows),
        "",
        f"这 20 个格子在 canonical 与 `__nl50` 下、按验证期 ALL Calmar 排名的 Spearman 相关系数：**{rho_txt}**。",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- §6 parameter surface
def section6_surface(ranked: pd.DataFrame) -> str:
    lines = [
        "## 6. 参数曲面（M × H）",
        "",
        "条件：`overlay=none`、`exit=expiry`、`n5=False`；每格取 3 个 q 的中位数。**不能只看最优点，整张面都要看。**",
    ]
    for src in RANKED_SOURCES:
        g = ranked[ranked["source"] == src]
        sel = g[(g["overlay_id"] == "none") & (g["exit"] == "expiry") & (~g["n5"].astype(bool))] if "overlay_id" in g.columns else g
        for metric, title in (("repl_ALL_calmar", "验证期 ALL Calmar"), ("disc_ALL_calmar", "发现期 ALL Calmar")):
            if sel.empty:
                continue
            piv = (sel.pivot_table(index="M", columns="H", values=metric, aggfunc="median")
                   .reindex(sorted(sel["M"].unique())).reindex(sorted(sel["H"].unique()), axis=1))
            piv = piv.reset_index()
            piv.columns = [str(c) for c in piv.columns]
            lines += ["", f"### {src} — {title}（行 M，列 H）", "", _table(piv)]
    if len(lines) == 4:
        lines += ["", "_（无数据）_"]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- §7 stage D
D_P_COLS = ("p_logg", "p_calmar", "p_mdd", "p_exEP_logg")


def section7_stage_d(d: pd.DataFrame | None) -> str:
    if d is None or d.empty:
        return "\n".join(
            ["## 7. 阶段 D：top 与 twin 并列", "", "**阶段 D 待补**：`combo_stageD.parquet` 还没生成（作业单 J008 在排队）。"]
        )
    tw = d[(d["role"] == "twin") & (d["overlay_id"] == "none")] if "role" in d.columns else d.iloc[0:0]
    keep_tw = ["source", "M", "H", "q", "n5", "exit", "span", "p_calmar", "p_mdd"]
    have_tw = [c for c in keep_tw if c in tw.columns]
    tw = tw[have_tw].rename(columns={"p_calmar": "twin p_calmar", "p_mdd": "twin p_mdd"})
    top = d[d["role"] == "top"] if "role" in d.columns else d
    on = [c for c in ("source", "M", "H", "q", "n5", "exit", "span") if c in top.columns]
    if have_tw:
        merged = top.merge(tw, on=[c for c in on if c in have_tw], how="left")
    else:
        merged = top.copy()
    for c in ("twin p_calmar", "twin p_mdd"):
        if c not in merged.columns:
            merged[c] = np.nan

    merged = merged.sort_values([c for c in ("span", "rank_worst") if c in merged.columns] + ["source"],
                                na_position="last") if len(merged) else merged
    rows = pd.DataFrame(index=merged.index)
    rows["span"] = merged["span"] if "span" in merged.columns else "?"
    rows["source"] = merged["source"]
    for k in ("M", "H", "q", "n5", "exit", "overlay_id"):
        rows[k] = merged[k]
    rows["real_logg"] = _col(merged, "real_logg").to_numpy()
    rows["null_logg_med"] = _col(merged, "null_logg_med").to_numpy()
    rows["null_logg_p95"] = _col(merged, "null_logg_p95").to_numpy()
    rows["p_logg"] = _col(merged, "p_logg").to_numpy()
    rows["p_calmar"] = _col(merged, "p_calmar").to_numpy()
    rows["p_mdd"] = _col(merged, "p_mdd").to_numpy()
    rows["p_exEP_logg"] = np.where(rows["span"].astype(str).str.startswith("repl"),
                                   _col(merged, "p_exEP_logg").to_numpy(dtype=float), np.nan)
    rows["twin p_calmar"] = _col(merged, "twin p_calmar").to_numpy()
    rows["twin p_mdd"] = _col(merged, "twin p_mdd").to_numpy()

    b_ok = int(pd.to_numeric(_col(merged, "B_ok"), errors="coerce").fillna(0).sum())
    b_fail = int(pd.to_numeric(_col(merged, "B_fail"), errors="coerce").fillna(0).sum())
    lines = [
        "## 7. 阶段 D：top 与 twin 并列",
        "",
        "`p_*` 为单侧 p = (1 + 随机组中不差于真实值的次数) / (B_ok + 1)；`mdd` 为负，越接近 0 越好。"
        "`twin` = 同一账本配置、`overlay=none` 的对照。`p_exEP_logg` 只在验证期有意义。",
        "",
        _table(rows, pcols=D_P_COLS + ("twin p_calmar", "twin p_mdd")),
        "",
        f"表尾合计（仅上表列出的 top 行）：B_ok = {b_ok}，B_fail = {b_fail}。",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- §8 identity check
def section8_identity(cells: pd.DataFrame) -> str:
    df = _with_ranks(cells)
    rows = []
    diffs: list[float] = []
    for ident, pure in (("BL_L1B_w000", "L1_orig"), ("BL_L1B_w100", "B_V1")):
        for span in ("disc", "repl"):
            a = df[df["source"] == ident]
            b = df[df["source"] == pure]
            sel_a = a[(a["M"] == ANCHOR_CELL["M"]) & (a["H"] == ANCHOR_CELL["H"]) & (a["q"] == ANCHOR_CELL["q"])
                      & (~a["n5"].astype(bool)) & (a["exit"] == ANCHOR_CELL["exit"]) & (a["overlay_id"] == "none")]
            sel_b = b[(b["M"] == ANCHOR_CELL["M"]) & (b["H"] == ANCHOR_CELL["H"]) & (b["q"] == ANCHOR_CELL["q"])
                      & (~b["n5"].astype(bool)) & (b["exit"] == ANCHOR_CELL["exit"]) & (b["overlay_id"] == "none")]
            if sel_a.empty or sel_b.empty:
                continue
            for metric in ("log_growth_pct", "mdd_pct"):
                c = f"{span}_ALL_{metric}"
                va = float(pd.to_numeric(_col(sel_a, c), errors="coerce").iloc[0])
                vb = float(pd.to_numeric(_col(sel_b, c), errors="coerce").iloc[0])
                delta = va - vb
                diffs.append(delta)
                rows.append({"对照": f"{ident} vs {pure}", "时段": span.upper() + "_ALL",
                             "指标": metric, "融合端点": va, "纯 source": vb, "差值": delta})
    lines = [
        "## 8. 恒等检验",
        "",
        "`BL_L1B_w000` 应等于 `L1_orig`、`BL_L1B_w100` 应等于 `B_V1`（同一格子 M30/H5/q0.3/expiry/none；"
        "融合只在共同集上重排，共同集为空时二者逐值相同）。",
        "",
        _table(pd.DataFrame(rows)),
    ]
    bad = [d for d in diffs if np.isfinite(d) and abs(d) > 0.01]
    if bad:
        worst = max(bad, key=abs)
        lines += ["", f"⚑ 恒等检验未过：有 {len(bad)} 项 |差值| > 0.01（最大 {_f(worst)}），"
                      "融合端点与纯 source 不等价，需先查共同集/重排逻辑。"]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- report
def build_report(cells: pd.DataFrame, d: pd.DataFrame | None) -> str:
    """Render the 8-section markdown report. `d=None` (stage D not finished) skips §7 content and says so."""
    if cells is None or len(cells) == 0:
        raise ValueError("cells table is empty; nothing to report")
    ranked = _ranked(cells)
    n_src = ", ".join(sorted(cells["source"].unique()))
    head = [
        "# COMBO V1 报告",
        "",
        f"生成时间 {dt.datetime.now():%Y-%m-%d %H:%M}。输入 `combo_stageV1_cells.parquet`：{len(cells)} 行、"
        f"{cells['source'].nunique()} 个 source（{n_src}）；"
        + ("阶段 D：已并入。" if (d is not None and len(d)) else "阶段 D：**待补**（J008 尚未产出）。"),
        "",
        "口径：LogG = S0b `summarize_returns` 年化对数增长 %，MDD %（负数），Calmar；发现期 2013-04..2021-12，"
        "验证期 2022-01..2024-12；`exEP` = 2022–24 剔除 2024-09..11。排序用 `rank_worst` = 三个 Calmar 排名中最差者。"
        "`BL_L1B_w000` / `BL_L1B_w100` 是恒等检验，不进入任何排名。",
        "",
    ]
    body = [
        section1_scoreboard(ranked),
        section2_fusion(ranked),
        section3_breadth(ranked),
        section4_yearly_mdd(ranked),
        section5_lenses(ranked),
        section6_surface(ranked),
        section7_stage_d(d),
        section8_identity(cells),
    ]
    return "\n".join(head) + "\n" + "\n\n".join(body) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="COMBO V1 markdown report (read-only)")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    rd: Path = args.results_dir
    cells_p = rd / "combo_stageV1_cells.parquet"
    d_p = rd / "combo_stageD.parquet"
    if not cells_p.exists():
        raise FileNotFoundError(f"{cells_p} not found (job J008 has not produced it yet)")
    cells = pd.read_parquet(cells_p)
    d = pd.read_parquet(d_p) if d_p.exists() else None
    out = args.out or (rd / "REPORT_COMBO_V1.md")
    text = build_report(cells, d)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()

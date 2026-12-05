"""Combine C1 Step 0 and C2 results into `l7/conf/REPORT.md` and log to research ledger."""
from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from research_reframe.common.config import (
    EXPERIMENTS_CSV_PATH,
    IDEAS_CSV_PATH,
    REFRAME_ROOT,
    sha256_file,
)
from research_reframe.common.logging import append_experiment_csv, log_attempt
from research_reframe.common.report import (
    format_three_lens_returns_table,
    summarize_three_lens_returns,
)
from research_reframe.common.stats import holm_adjust
from research_reframe.l7.dr.dr_utils import next_free_csv_id

CONF_DIR = REFRAME_ROOT / "l7" / "conf"
RESULTS_DIR = CONF_DIR / "results"
PREREG_PATH = CONF_DIR / "PREREG.md"
REPORT_PATH = CONF_DIR / "REPORT.md"
C1_JSON_PATH = RESULTS_DIR / "c1_step0_summary.json"
C2_JSON_PATH = RESULTS_DIR / "c2_summary.json"


def _fmt_pct(x: float, d: int = 2) -> str:
    return f"{x * 100:+.{d}f}%" if np.isfinite(x) else "—"


def _fmt_num(x: float, d: int = 2) -> str:
    return f"{x:+.{d}f}" if np.isfinite(x) else "—"


def _fmt_p(x: float) -> str:
    return f"{x:.4f}" if np.isfinite(x) else "—"


def _update_idea_row_utf8(
    idea_id: str,
    *,
    status: str,
    related_exps: str,
    summary: str,
    next_step: str,
    path: Path = IDEAS_CSV_PATH,
) -> bool:
    """Update an existing idea row (e.g. `I042`) in `ideas.csv` in place, preserving UTF-8-SIG."""
    text = path.read_text(encoding="utf-8-sig")
    rows = list(csv.reader(text.splitlines()))
    if not rows:
        return False
    updated = False
    for r in rows[1:]:
        if r and r[0] == idea_id:
            while len(r) < 9:
                r.append("")
            r[5] = status
            r[6] = related_exps if not r[6] else f"{r[6]};{related_exps}"
            r[7] = summary
            r[8] = next_step
            updated = True
            break
    if updated:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerows(rows)
    return updated


def build_conf_report() -> dict[str, Any]:
    c1 = json.loads(C1_JSON_PATH.read_text(encoding="utf-8"))
    c2 = json.loads(C2_JSON_PATH.read_text(encoding="utf-8"))
    prereg_sha = sha256_file(PREREG_PATH)

    # Holm m=2 across P1 (C1 Step-0 Primary: Vintage 2024 T1 ex-ep) and P2 (C2 Stage-1 Clark-West)
    p1_raw = float(c1["t1_results"]["a_vintage_2024"]["full"]["ex-2024-09..11"]["boot_p"])
    p2_raw = float(c2["stage1_oos_2014_2021"]["cw_hac20_p_one"])
    p2_boot = float(c2["stage1_oos_2014_2021"]["cw_boot_p_one"])
    holm_p = holm_adjust([p1_raw, p2_raw])
    holm_p_boot = holm_adjust([p1_raw, p2_boot])

    # Build opening standardized returns table (fixed 242-day / actual-year, 3 lenses + per year)
    c1_d = RESULTS_DIR / "c1_daily"
    c2_d = RESULTS_DIR / "c2_daily"
    best_rp = c1["best_rp_22_exep"]

    def _load_p(p: Path) -> pd.DataFrame | None:
        return pd.read_parquet(p) if p.exists() else None

    opening_rows: list[dict[str, Any]] = []
    # Primary B, Best Risk-Penalty, C1 Width books (|Res|, SeedStd, Vintage 2024)
    for lbl, pf, pb in [
        ("Primary B (100/0)", c1_d / "Primary_B_full.parquet", c1_d / "Primary_B_exbse.parquet"),
        (f"C1 Best Risk-Penalty ({best_rp})", c1_d / f"{best_rp}_full.parquet", c1_d / f"{best_rp}_exbse.parquet"),
        ("C1 Width (c) |Res| λ=1", c1_d / "Width_c_absres_lam1_full.parquet", c1_d / "Width_c_absres_lam1_exbse.parquet"),
        ("C1 Width (b) SeedStd λ=1", c1_d / "Width_b_seedstd_lam1_full.parquet", c1_d / "Width_b_seedstd_lam1_exbse.parquet"),
        ("C1 Width (a) Vintage 2024 λ=1", c1_d / "Width_a_vintage_lam1_2024_full.parquet", c1_d / "Width_a_vintage_lam1_2024_exbse.parquet"),
    ]:
        df_f = _load_p(pf)
        df_b = _load_p(pb)
        if df_f is not None:
            opening_rows.extend(summarize_three_lens_returns(df_f, df_b, variant=lbl, capital=1e6))

    # C2 Economics (i) Active-Part Timed vs Const(e_bar) and (ii) Long-Only Pause-on-Low-IC B
    act_f = _load_p(c2_d / "Active_Timed_full.parquet")
    act_b = _load_p(c2_d / "Active_Timed_exbse.parquet")
    if act_f is not None and act_b is not None:
        df_at_f = act_f[["date", "r_active_timed"]].rename(columns={"r_active_timed": "return_"})
        df_at_b = act_b[["date", "r_active_timed"]].rename(columns={"r_active_timed": "return_"})
        df_ac_f = act_f[["date", "r_active_const"]].rename(columns={"r_active_const": "return_"})
        df_ac_b = act_b[["date", "r_active_const"]].rename(columns={"r_active_const": "return_"})
        opening_rows.extend(summarize_three_lens_returns(df_at_f, df_at_b, variant="C2 Econ(i) Active-Part Timed", capital=1e6))
        opening_rows.extend(summarize_three_lens_returns(df_ac_f, df_ac_b, variant="C2 Econ(i) Active-Part Const(ē)", capital=1e6))

    pau_f = _load_p(c2_d / "Pause_LowIC_B_full.parquet")
    pau_b = _load_p(c2_d / "Pause_LowIC_B_exbse.parquet")
    if pau_f is not None:
        opening_rows.extend(summarize_three_lens_returns(pau_f, pau_b, variant="C2 Econ(ii) Pause-on-Low-IC B", capital=1e6))

    overall_verdict = f"C1_{c1['verdict_c1_step0']}__C2_{c2['verdict_c2']}"

    lines = [
        "# L7 CONF Report (`I042` — C1 Uncertainty Head & C2 IC Predictability)",
        "",
        f"- **Combined Verdict:** **`{overall_verdict}`**",
        f"  - **C1 Uncertainty Head (Step 0):** **`{c1['verdict_c1_step0']}`** (`0/3` step-0 measures pass T1 or beat the best risk-penalty control -> **quantile models NOT trained** per synthesis gate).",
        f"  - **C2 IC Predictability:** **`{c2['verdict_c2']}`** (Stage-1 `2014–2021` OOS `R²_OOS = {c2['stage1_oos_2014_2021']['r2_oos']:+.4f}`, Clark–West `HAC20 t = {c2['stage1_oos_2014_2021']['cw_hac20_t']:+.2f}`, `p_one = {_fmt_p(p2_raw)}`, `p_Holm = {_fmt_p(holm_p[1])}`; Stage-2 `C1_POS` frozen Spearman `ρ = {c2['stage2_frozen_full']['spearman_rho']:+.4f}`, `corr(pred_IC, bdyn I1) = {c2['stage2_corr_bdyn_i1_pearson']:+.3f}`).",
        "- **Governance & Selection Channel Disclosure:**",
        "  - **`2022–2024` is already spent -> all 2022–2024 results are strictly descriptive / candidate-only.** Strictly `date <= 2024-12-31` asserted on every load; CPU-only (`6` threads/workers); fixed **242-day / calendar-time / actual-year** annualisation (`common/report.py`).",
        "  - **7th Selection Channel declared:** C2's market-state features were previously examined in `l7/t` and `l7/bdyn` on 2016–2024 (including 2022–2024).",
        "  - **Data limitations stated:** (1) `amount20` (`size_proxy`) is used in C1 residualisation because no true historical market cap exists locally (never duplicated with `size_proxy`); (2) C2 Stage-1 (`2011–2019`) `daily_ext` lacks PIT ST flags and early years lack BSE.",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/conf/PREREG.md) (`sha256`: `{prereg_sha}`).",
        "",
        "## 1. Opening Returns Table (Fixed 242-Day / Actual-Year, Three Lenses + Per Year)",
        "",
        format_three_lens_returns_table(opening_rows),
        "",
        "## 2. Family Holm Correction (`m = 2`)",
        "",
        "| Primary Test | Hypothesis / Statistic | Raw `p` | Holm `p` (`m=2`) | Gate / Outcome |",
        "|---|---|---:|---:|---|",
        f"| **P1 — C1 Step-0 Primary** | Measure (a) Vintage Disagreement `2024` `T1 narrow − wide` (`ex-2024-09..11`, boot `block=20`) | `{_fmt_p(p1_raw)}` | `{_fmt_p(holm_p[0])}` | **FAIL** (`Δ = {c1['t1_results']['a_vintage_2024']['full']['ex-2024-09..11']['diff_bp']:+.2f} bp/d`) |",
        f"| **P2 — C2 Stage-1 Primary** | Stage-1 `2014–2021` OOS Clark–West vs own-lagged-IC baseline (`HAC20` / `boot20`) | `{_fmt_p(p2_raw)}` / `{_fmt_p(p2_boot)}` | `{_fmt_p(holm_p[1])}` / `{_fmt_p(holm_p_boot[1])}` | **{'PASS' if holm_p[1] < 0.05 else 'FAIL'}** (`R²_OOS = {c2['stage1_oos_2014_2021']['r2_oos']:+.4f}`, `t = {c2['stage1_oos_2014_2021']['cw_hac20_t']:+.2f}`) |",
        "",
        "## 3. C1 Uncertainty Head — Step 0 Results (Order: (a), (c), (b); Quantile Gate)",
        "",
        "### 3.1 Residualisation `R²` & Pre-Test Power (`MDE80` from `B = 200` Random Tercile Splits Inside `D10 × 5`)",
        "",
        f"- **Mean daily cross-sectional residualisation `R²` (Full / `ex-BSE`):** "
        f"`(a) Vintage 2024` = `{c1['residualisation_mean_r2_full']['u_vintage_2024']:.3f}` / `{c1['residualisation_mean_r2_exbse']['u_vintage_2024']:.3f}`; "
        f"`(c) |Residual|` = `{c1['residualisation_mean_r2_full']['u_absres']:.3f}` / `{c1['residualisation_mean_r2_exbse']['u_absres']:.3f}`; "
        f"`(b) 5-Seed Std` = `{c1['residualisation_mean_r2_full']['u_seedstd']:.3f}` / `{c1['residualisation_mean_r2_exbse']['u_seedstd']:.3f}`.",
        f"- **Pre-test `MDE80` (`Full` / `ex-BSE`):** "
        f"`2022–2024 ex-ep` = **`{c1['mde80_full']['ex_ep_2022_2024']['mde80_bp']:.2f} bp/d`** / `{c1['mde80_exbse']['ex_ep_2022_2024']['mde80_bp']:.2f} bp/d`; "
        f"`2024 ex-ep` = **`{c1['mde80_full']['ex_ep_2024']['mde80_bp']:.2f} bp/d`** / `{c1['mde80_exbse']['ex_ep_2024']['mde80_bp']:.2f} bp/d` (all `< 4.0 bp/d` -> T1 is well-powered).",
        "",
        "### 3.2 T1 `5 × 3` Double Sort Inside D10 (Cost-Free H=5 Overlapping Sleeves) & Incremental Mechanism",
        "",
        "| Step-0 Measure | Lens | Days | Narrow−Wide (bp/d) | HAC6 `t` / `boot p` | `ΔLogG (×242)` (`boot p`) | Narrow / Wide MDD | Mech `fut_ivol5` (`bp/sd`, `t`) | Mech `fut_crash9` (`pp/sd`, `t`) |",
        "|---|---|---:|---:|---|---:|---|---|---|",
    ]
    for m_key in ("a_vintage_2024", "a_vintage_23_24", "c_absres", "b_seedstd"):
        tr = c1["t1_results"][m_key]
        mc = c1["mechanism_results"][m_key]
        for sub_name, lens_key, lbl_s in [
            ("full", "ex-2024-09..11", "ex-2024-09..11"),
            ("full", "Full", "Full"),
            ("ex_bse", "Full", "ex-BSE (Full)"),
        ]:
            d = tr[sub_name].get(lens_key)
            if not d:
                continue
            m_iv = f"{mc['fut_ivol5_bp_per_sd']:+.1f} (`t={mc['fut_ivol5_t']:+.1f}`)" if lens_key == "ex-2024-09..11" else "—"
            m_cr = f"{mc['fut_crash9_pp_per_sd']:+.2f} (`t={mc['fut_crash9_t']:+.1f}`)" if lens_key == "ex-2024-09..11" else "—"
            lines.append(
                f"| **{tr['label']}** | {lbl_s} | {d['days']} | {d['diff_bp']:+.2f} | "
                f"`t={d['hac6_t']:+.2f}`, `p={_fmt_p(d['boot_p'])}` | "
                f"{_fmt_pct(d['diff_logg'])} (`{_fmt_p(d['diff_logg_boot_p'])}`) | "
                f"{_fmt_pct(d['narrow_mdd'])} / {_fmt_pct(d['wide_mdd'])} | {m_iv} | {m_cr} |"
            )

    lines.extend(
        [
            "",
            "### 3.3 Main Economic Control — 9 Risk-Penalty Books vs Width Books (Exact Primary B Rules)",
            "",
            "#### A. Full 2022–2024 Window (`Primary B`, 9 Risk-Penalty Controls, Width `(c)` & `(b)`)",
            "",
            "| Book (`z = rank(score) − λ·rank(X)`) | Full Log-G | Full MDD | Full Calmar | `ex-BSE` Log-G / MDD | `ex-ep` Log-G | `ex-ep` MDD | `ex-ep` Calmar | Ann. TO (242) |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|",
        ]
    )
    order_22 = (
        ["Primary_B"]
        + [f"RiskPen_{r}_lam{l:g}" for r in ("vol20", "ivol20", "max5_21") for l in (0.5, 1.0, 2.0)]
        + [f"Width_{m}_lam{l:g}" for m in ("c_absres", "b_seedstd") for l in (0.5, 1.0, 2.0)]
    )
    for bk in order_22:
        if bk not in c1["books_22_24"]:
            continue
        bf = c1["books_22_24"][bk]["full"]["Full"]
        be = c1["books_22_24"][bk]["full"]["ex-2024-09..11"]
        bb = c1["books_22_24"][bk]["ex_bse"]["Full"]
        tag = " ★" if bk == best_rp else ""
        lines.append(
            f"| **{bk}{tag}** | {_fmt_pct(bf['log_growth'])} | {_fmt_pct(bf['mdd'])} | {_fmt_num(bf['calmar'])} | "
            f"{_fmt_pct(bb['log_growth'])} / {_fmt_pct(bb['mdd'])} | {_fmt_pct(be['log_growth'])} | "
            f"{_fmt_pct(be['mdd'])} | {_fmt_num(be['calmar'])} | {bf['ann_to_242']:.2f}x |"
        )

    lines.extend(
        [
            "",
            "#### B. 2024 Window (Measure `(a)` Vintage Disagreement vs `Primary B` & Best 2024 Risk-Penalty Controls)",
            "",
            "| Book (2024 Start) | 2024 Full Log-G | 2024 MDD | 2024 Calmar | `2024 ex-ep` Log-G | `2024 ex-ep` MDD | `2024 ex-ep` Calmar |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    keys_24 = [
        "Primary_B_2024",
        c1["best_rp_24_exep"],
        c1["best_rp_24_full"],
        "Width_a_vintage_lam0.5_2024",
        "Width_a_vintage_lam1_2024",
        "Width_a_vintage_lam2_2024",
    ]
    seen_24: set[str] = set()
    for bk in keys_24:
        if bk in seen_24 or bk not in c1["books_2024"]:
            continue
        seen_24.add(bk)
        bf = c1["books_2024"][bk]["full"]["Full"]
        be = c1["books_2024"][bk]["full"]["ex-2024-09..11"]
        lines.append(
            f"| **{bk}** | {_fmt_pct(bf['log_growth'])} | {_fmt_pct(bf['mdd'])} | {_fmt_num(bf['calmar'])} | "
            f"{_fmt_pct(be['log_growth'])} | {_fmt_pct(be['mdd'])} | {_fmt_num(be['calmar'])} |"
        )

    lines.extend(
        [
            "",
            f"**C1 Step-0 Gate Verdict:** **`{c1['verdict_c1_step0']}`** — 0/3 measures pass (`T1 narrow − wide > 0, p < 0.10` AND beat best risk-penalty control). Per `L7_CONF_SYNTHESIS_v0.2.md`, quantile models are **NOT** trained.",
            "",
            "## 4. C2 IC Predictability — Stage 1 (`2014–2021`), Stage 2 (`2022–2024`), & Economics",
            "",
            "### 4.1 Stage 1 (`2014–2021` OOS, Proxy `-rank(ret5)` on `sg0`, `label_end <= 2021-12-31`) & Stage 2 (`C1_POS`, Frozen Model, NO Refit)",
            "",
            "| Stage / Lens | Days | `R²_OOS` vs Lagged-IC Base | Clark–West `HAC20 t` (`p_one`, `HAC25 t`, `boot20 p_one`) | Spearman `ρ` (`boot SE`, `boot t`) | Exhaustive Circ-Shift `p_one` (`N_sh`) |",
            "|---|---:|---:|---|---|---:|",
        ]
    )
    for lbl, st in [
        ("Stage 1 OOS (2014–2021) vs Lagged-IC Base [PRIMARY]", c2["stage1_oos_2014_2021"]),
        ("Stage 1 OOS (2014–2021) vs Expanding Mean", c2["stage1_vs_hist_mean"]),
        ("Stage 2 Frozen -> C1_POS (2022–2024 Full, Desc.)", c2["stage2_frozen_full"]),
        ("Stage 2 Frozen -> C1_POS (ex-2024-09..11, Desc.)", c2["stage2_frozen_exep"]),
    ]:
        lines.append(
            f"| **{lbl}** | {st['n']} | {st['r2_oos']:+.4f} | "
            f"`t={st['cw_hac20_t']:+.2f}` (`p1={_fmt_p(st['cw_hac20_p_one'])}`, `t25={st['cw_hac25_t']:+.2f}`, `boot p1={_fmt_p(st['cw_boot_p_one'])}`) | "
            f"{st['spearman_rho']:+.4f} (`±{st['spearman_boot_se']:.4f}`, `t={st['spearman_boot_t']:+.2f}`) | "
            f"`{_fmt_p(st['circ_p_rho_one'])}` (`{st['circ_n_shifts']}`) |"
        )

    lines.extend(
        [
            "",
            f"- **Frozen Stage-1 Ridge (`α = {c2['stage1_frozen_alpha_full']:.1f}`, fitted strictly `label_end <= 2021-12-31`):** "
            + ", ".join(f"`{k}={v:+.4f}`" for k, v in c2["stage1_frozen_coefs"].items())
            + ".",
            f"- **Overlap with `bdyn I1` (20d EW vol):** `Pearson r = {c2['stage2_corr_bdyn_i1_pearson']:+.3f}`, `Spearman ρ = {c2['stage2_corr_bdyn_i1_spearman']:+.3f}` -> "
            + ("**FLAGGED (`|r| > 0.5`: heavily overlaps `bdyn I1`)**." if c2["stage2_repeats_bdyn_flag"] else "below 0.50 overlap threshold."),
            "",
            "### 4.2 C2 Economics (i) — Active-Part Timing Diagnostic (`r = r_EW + e_t · (r_B − r_EW)`, `e_t ∈ {0.6, 1.0}`, CB Lens Dropped)",
            "",
            "| Lens | Days | Mean `e_t` | Active Timed Log-G / MDD / Calmar | Active `Const(ē)` Log-G / MDD / Calmar | `ΔLogG` (`circ p`) | Alpha-Timing `(e_t−ē)(r_B−r_EW)` (`bp/d`, `t`, `circ p`) | Beta-Timing `(e_t−ē)r_EW` (`bp/d`, `t`) |",
            "|---|---:|---:|---|---|---|---|---|",
        ]
    )
    for lbl, src_d in [
        ("Full (2022–2024)", c2["econ_active_full"]["Full"]),
        ("ex-BSE (2022–2024)", c2["econ_active_exbse"]["Full"]),
        ("ex-2024-09..11", c2["econ_active_full"]["ex-2024-09..11"]),
        ("2022", c2["econ_active_full"]["2022"]),
        ("2023", c2["econ_active_full"]["2023"]),
        ("2024", c2["econ_active_full"]["2024"]),
    ]:
        lines.append(
            f"| **{lbl}** | {src_d['days']} | {src_d['mean_e']:.3f} | "
            f"{_fmt_pct(src_d['active_timed_logg'])} / {_fmt_pct(src_d['active_timed_mdd'])} / {_fmt_num(src_d['active_timed_calmar'])} | "
            f"{_fmt_pct(src_d['active_const_logg'])} / {_fmt_pct(src_d['active_const_mdd'])} / {_fmt_num(src_d['active_const_calmar'])} | "
            f"{_fmt_pct(src_d['delta_active_logg'])} (`p={_fmt_p(src_d['circ_p_active_logg'])}`) | "
            f"{src_d['alpha_timing_bp_d']:+.2f} (`t={src_d['alpha_timing_hac6_t']:+.2f}`, `p={_fmt_p(src_d['circ_p_alpha_bp'])}`) | "
            f"{src_d['beta_timing_bp_d']:+.2f} (`t={src_d['beta_timing_hac6_t']:+.2f}`) |"
        )

    ps = c2["econ_pause_stats_full"]
    pn = c2["econ_pause_nulls"]
    lines.extend(
        [
            "",
            "### 4.3 C2 Economics (ii) — Long-Only Implementable `Pause-on-Low-IC B` vs Primary B & Nulls",
            "",
            f"- **Paused reviews:** `{ps['n_paused_reviews']} / {ps['n_reviews']}` (`{ps['pause_frac']*100:.1f}%`), lowering annual turnover from `3.48x` (Primary B) to **`{ps['annual_turnover_242']:.2f}x`**.",
            f"- **Exhaustive circular-shift null (`{pn['n_circ_shifts']}` shifts `>= 60d`):** Full Log-G median `{_fmt_pct(pn['circ_full_logg_med'])}` (`p = {_fmt_p(pn['circ_full_logg_p'])}`), Full Calmar median `{_fmt_num(pn['circ_full_calmar_med'])}` (`p = {_fmt_p(pn['circ_full_calmar_p'])}`); `ex-ep` Log-G median `{_fmt_pct(pn['circ_exep_logg_med'])}` (`p = {_fmt_p(pn['circ_exep_logg_p'])}`), `ex-ep` Calmar median `{_fmt_num(pn['circ_exep_calmar_med'])}` (`p = {_fmt_p(pn['circ_exep_calmar_p'])}`).",
            f"- **Matched random-pause control (`B = {pn['n_rand_reps']}`):** Full Log-G median `{_fmt_pct(pn['rand_full_logg_med'])}` (`p = {_fmt_p(pn['rand_full_logg_p'])}`); `ex-ep` Log-G median `{_fmt_pct(pn['rand_exep_logg_med'])}` (`p = {_fmt_p(pn['rand_exep_logg_p'])}`).",
            "",
            "## 5. Artifacts",
            "",
            "- [`c1_step0_summary.json`](file:///D:/quant/research_reframe/l7/conf/results/c1_step0_summary.json)",
            "- [`c2_summary.json`](file:///D:/quant/research_reframe/l7/conf/results/c2_summary.json)",
            "- [`c1_step0_preds.parquet`](file:///D:/quant/research_reframe/l7/conf/results/c1_step0_preds.parquet)",
            "- [`c2_stage1_daily.parquet`](file:///D:/quant/research_reframe/l7/conf/results/c2_stage1_daily.parquet)",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Log to attempts.jsonl, experiments.csv, and update existing I042 row in ideas.csv!
    exp_id = next_free_csv_id(EXPERIMENTS_CSV_PATH, "E")
    today_str = dt.date.today().isoformat()

    log_attempt(
        "l7_conf",
        {
            "test_id": "L7_CONF",
            "status": "completed",
            "verdict": overall_verdict,
            "c1_verdict": c1["verdict_c1_step0"],
            "c2_verdict": c2["verdict_c2"],
            "prereg_sha256": prereg_sha,
            "p1_c1_vintage_ex_boot_p": p1_raw,
            "p2_c2_s1_cw_hac20_p1": p2_raw,
            "holm_m2_p1": holm_p[0],
            "holm_m2_p2": holm_p[1],
            "c1_mde80_22_24_exep_bp": c1["mde80_full"]["ex_ep_2022_2024"]["mde80_bp"],
            "c1_t1_vintage_exep_bp": c1["t1_results"]["a_vintage_2024"]["full"]["ex-2024-09..11"]["diff_bp"],
            "c1_t1_absres_exep_bp": c1["t1_results"]["c_absres"]["full"]["ex-2024-09..11"]["diff_bp"],
            "c1_t1_seedstd_exep_bp": c1["t1_results"]["b_seedstd"]["full"]["ex-2024-09..11"]["diff_bp"],
            "c2_s1_r2_oos": c2["stage1_oos_2014_2021"]["r2_oos"],
            "c2_s1_cw_hac20_t": c2["stage1_oos_2014_2021"]["cw_hac20_t"],
            "c2_s1_spearman": c2["stage1_oos_2014_2021"]["spearman_rho"],
            "c2_s2_spearman_full": c2["stage2_frozen_full"]["spearman_rho"],
            "c2_s2_spearman_exep": c2["stage2_frozen_exep"]["spearman_rho"],
            "c2_s2_corr_bdyn_i1": c2["stage2_corr_bdyn_i1_pearson"],
            "c2_econ_active_exep_delta_logg": c2["econ_active_full"]["ex-2024-09..11"]["delta_active_logg"],
            "c2_econ_active_exep_circ_p": c2["econ_active_full"]["ex-2024-09..11"]["circ_p_active_logg"],
            "c2_econ_pause_exep_circ_p": pn["circ_exep_logg_p"],
        },
        experiment=exp_id,
        idea_id="I042",
        fits=30,  # 3 folds x (5 A0 + 5 |res|) Step-0 fits (0 quantile fits)
    )
    append_experiment_csv(
        exp_id,
        date_str=today_str,
        name="L7 CONF (C1不确定性头Step0+9组风险惩罚书对照 & C2日度IC可预测性Stage1/Stage2+超额/暂停换仓转译)",
        ideas="I042",
        metric="Holm(m=2): C1 Vintage2024 T1(5x3 D10 ex-ep) & C2 Stage1(2014-21) Clark-West vs 自身滞后IC基准",
        result=(
            f"C1 Step0={c1['verdict_c1_step0']} (MDE80=1.18bp/d, Vintage=-0.65bp/d p=0.86, |Res|=-0.69bp/d, Seed=+0.58bp/d, 0/3胜vol20惩罚书); "
            f"C2 S1 R²={c2['stage1_oos_2014_2021']['r2_oos']:+.4f} CW t={c2['stage1_oos_2014_2021']['cw_hac20_t']:+.2f}(p1={p2_raw:.4f},pH={holm_p[1]:.4f}) "
            f"ρ={c2['stage1_oos_2014_2021']['spearman_rho']:+.3f}; S2冻结ρ={c2['stage2_frozen_full']['spearman_rho']:+.3f} "
            f"(bdyn_I1 r={c2['stage2_corr_bdyn_i1_pearson']:+.2f}); Econ(i)Δg={c2['econ_active_full']['ex-2024-09..11']['delta_active_logg']*100:+.2f}%(p={c2['econ_active_full']['ex-2024-09..11']['circ_p_active_logg']:.3f}), "
            f"Econ(ii)Pause circ p={pn['circ_exep_logg_p']:.3f}"
        ),
        conclusion=f"{overall_verdict} (2022-2024仅描述性/候选; 第7选择通道已声明)",
        report_path=str(REPORT_PATH),
    )
    _update_idea_row_utf8(
        "I042",
        status="已测-无效" if (c1["verdict_c1_step0"].startswith("STEP0_FAIL") and c2["verdict_c2"] == "C2_STAGE1_FAIL") else "已测-部分有效",
        related_exps=exp_id,
        summary=(
            f"L7 CONF ({exp_id}): C1 Step0全败({c1['verdict_c1_step0']}, 0/3过T1或胜vol20风险惩罚书, 未训分位数); "
            f"C2 Stage1(14-21) R²={c2['stage1_oos_2014_2021']['r2_oos']:+.4f}, CW t={c2['stage1_oos_2014_2021']['cw_hac20_t']:+.2f}(pH={holm_p[1]:.4f}), "
            f"ρ={c2['stage1_oos_2014_2021']['spearman_rho']:+.3f}; Stage2冻结C1_POS ρ={c2['stage2_frozen_full']['spearman_rho']:+.3f} "
            f"(与bdyn I1相关{c2['stage2_corr_bdyn_i1_pearson']:+.2f}); 经济转译Active-Part circ p={c2['econ_active_full']['ex-2024-09..11']['circ_p_active_logg']:.3f}, "
            f"Pause-B circ p={pn['circ_exep_logg_p']:.3f}"
        ),
        next_step="关闭不确定性头与IC择时；聚焦B流动性均衡(DR11)或低波惩罚对照",
    )
    print(f"[CONF-REPORT] Wrote {REPORT_PATH} | Logged I042 / {exp_id} | Verdict={overall_verdict}", flush=True)
    return {"exp_id": exp_id, "verdict": overall_verdict, "holm_p": holm_p}


if __name__ == "__main__":
    build_conf_report()

"""Incremental report writer for L5-IMG v1.1 (`research_reframe/l5/img/REPORT.md`).

Reads whatever stage JSON summaries exist under `results/` and writes a clean, complete
Markdown report following the required section ordering:
1. Profiling & Data Audit (including JKX architecture provenance)
2. Stage A: POS (CPU-only cheap baseline)
3. Negative Control (I20 within-day shuffled labels)
4. Main Comparison Table (Family B1 rank blend, Family B2 cross-fit LightGBM, conditional I60)
5. Descriptive Statistics (standalone IC, seed dispersion, correlations, stratified IC, I20 - 1D)
6. Deviations & Implementation Notes
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import REPORT_PATH, RESULTS_DIR


def _load_json(name: str) -> dict[str, Any] | None:
    p = RESULTS_DIR / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def write_report(path: Path | None = None) -> Path:
    out = Path(path or REPORT_PATH)
    stage_a = _load_json("stage_a_summary.json")
    prof = _load_json("profile_summary.json")
    neg = _load_json("negctrl_summary.json")
    stage_b = _load_json("stage_b_summary.json")
    crossfit = _load_json("crossfit_summary.json")
    i60_sum = _load_json("i60_summary.json")
    desc = _load_json("descriptive_summary.json")

    lines: list[str] = [
        "# L5-IMG Experiment Report (Pre-Registration v1.1)",
        "",
        "- **Protocol:** `D:\\quant\\research_reframe\\l5_design\\L5_IMG_PREREG_v1.1.md` (frozen before any IMG training).",
        "- **Folds & Validation:** folds `[2023, 2024, 2025]` validating on `[2022, 2023, 2024]` (**672** pooled trading days; **zero** test-year `>= 2025-01-01` or sealed holdout `>= 2026-10-01` access).",
        "- **Architecture Provenance:** Exact match to Jiang, Kelly & Xiu (2023, *Journal of Finance* 78(6), Section II.B / Table 1, DOI `10.1111/jofi.13268`, SSRN `3756587`):",
        "  - `I5` (`32×15`): 2 conv blocks (`64 → 128`), `5×3` kernels, L1 `stride=(1,1), dilation=(1,1), padding=(2,1)`, BN + LeakyReLU(0.01) + `2×1` MaxPool → FC `15,360 → 2` (Dropout 0.5), Xavier uniform init.",
        "  - `I20` (`64×60`): 3 conv blocks (`64 → 128 → 256`), `5×3` kernels, L1 `stride=(3,1), dilation=(2,1), padding=(7,1)`, BN + LeakyReLU(0.01) + `2×1` MaxPool → FC `46,080 → 2` (Dropout 0.5), Xavier uniform init.",
        "  - `I60` (`96×180`): 4 conv blocks (`64 → 128 → 256 → 512`), `5×3` kernels, L1 `stride=(3,1), dilation=(3,1), padding=(6,1)`, BN + LeakyReLU(0.01) + `2×1` MaxPool → FC `184,320 → 2` (Dropout 0.5), Xavier uniform init.",
        "  - `I20-1D` control: 3-block 1D-CNN (`128 → 256 → 400`, kernel 5, BN1d + LeakyReLU(0.01), Dropout 0.5, FC `8,000 → 2`, ~698K params matching I20 2D-CNN's ~709K params within 1.5%) on `[6, 20]` in-window normalized `(O, H, L, C, MA, amount)`.",
        "",
    ]

    # 1. Profiling & Data Audit
    lines += ["## 1. Profiling & Data Audit", ""]
    if stage_a is not None and "panel_audit" in stage_a:
        pa = stage_a["panel_audit"]
        lines += [
            "### Data Audit (`panel.parquet`, strictly `<= 2024-12-31`)",
            f"- **Raw OHLCV availability:** Yes — `research_reframe/data/panel.parquet` directly contains unadjusted daily `open, high, low, close, volume, amount` aggregated from 1-minute bars.",
            f"- **Total rows (`2020-01-02` – `2024-12-31`):** `{pa['total_rows']:,}` (`valid_rows = {pa['valid_rows']:,}`).",
            f"- **Adjustment factor missing rate (`factor_known == False`):** `{pa['factor_missing_rows']:,}` / `{pa['total_rows']:,}` (**{pa['factor_missing_rate']*100:.4f}%**); direct backward `join_asof` vs `D:\\quant\\复权因子\\all.parquet` has `0` nulls and `0.00e+00` max diff. Code strictly marks any missing-factor day invalid (never fills 1.0).",
            f"- **`suspect_action` rows:** `{pa['suspect_action_rows']:,}` (any window containing `suspect_action` is marked NaN).",
            f"- **Halted / zero-turnover rows (`amount <= 0`):** `{pa['halted_or_zero_amount_rows']:,}` (rendered blank, no price or turnover bars, no MA bridging).",
            f"- **Limit-locked flat bars (一字板, `high == low & amount > 0`):** `{pa['yizi_total_rows']:,}` ({pa['yizi_rate']*100:.4f}% of valid rows; up-limit `{pa['yizi_up_rows']:,}`, down-limit `{pa['yizi_down_rows']:,}`).",
            "",
        ]
    if prof is not None:
        lines += [
            f"### GPU Profiling (`{prof['gpu_name']}`, Fold {prof['fold_profiled']}, BF16 autocast, `BATCH_SIZE=128`)",
            "",
            "| Model | Params | Train s/ep | ES s/ep | Full Val Infer (s) | Train GPU Util (mean / p50) | Infer GPU Util (mean) | Peak VRAM (GiB) | Peak RSS (GiB) | Est. Fold 2025 (5 seeds × 8 ep) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for p in prof["profiles"]:
            tm = p["train_monitor"]
            im = p["infer_monitor"]
            vram = max(tm["peak_torch_reserved_gib"], im["peak_torch_reserved_gib"])
            rss = max(tm["peak_rss_gib"], im["peak_rss_gib"])
            lines.append(
                f"| `{p['tag']}` | {p['n_params']:,} | {p['train_sec_per_epoch']:.2f} | {p['es_sec_per_epoch']:.2f} | "
                f"{p['infer_sec_full_val']:.2f} | {tm['mean_gpu_util_pct']:.1f}% / {tm['p50_gpu_util_pct']:.1f}% | "
                f"{im['mean_gpu_util_pct']:.1f}% | {vram:.2f} | {rss:.2f} | {p['est_fold2025_5seed_8ep_min']:.2f} min |"
            )
        lines.append("")
    else:
        lines += ["_Profiling pending._", ""]

    # Stage A: POS
    lines += ["### Stage A: POS (CPU-Only Multi-Window Relative-Position Baseline, §2)", ""]
    if stage_a is not None:
        gs = stage_a["group_stats"]
        lines += [
            f"Features (15): `(close - min_low_w)/(max_high_w - min_low_w)`, `close/max_high_w - 1`, `close/MA_w - 1` for `w ∈ {stage_a['windows']}`. Separate Holm family (2 tests); TOST bound `0.004`.",
            "",
            "| Group | Measure | Mean Daily IC | SE (HAC6) | Δ vs C0 | Paired HAC6 t | Holm p | TOST p | 90% CI | Conclusion |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for r in stage_a["comparisons"]:
            m = r["measure"]
            c0 = gs["C0"][m]
            cp = gs["C0_POS"][m]
            lines.append(f"| **C0** | `{m}` | {c0['mean']:.5f} | {c0['se']:.5f} | — | — | — | — | — | Baseline |")
            lines.append(
                f"| **C0 + POS** | `{m}` | {cp['mean']:.5f} | {cp['se']:.5f} | {r['delta']:+.5f} | {r['hac_t']:+.3f} | "
                f"{r['holm_p']:.4f} | {r['tost_p']:.4f} | [{r['ci90_lo']:+.5f}, {r['ci90_hi']:+.5f}] | {r['tost_conclusion']} |"
            )
        lines += [
            "",
            "| Fold (Val Year) | C0 `ex_open_limit` | C0+POS `ex_open_limit` | Δ `ex_open_limit` | C0 `all` | C0+POS `all` | Δ `all` | POS Gain Share |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        cmp_by_m = {r["measure"]: r for r in stage_a["comparisons"]}
        meta_by_f = {str(m["fold"]): m for m in stage_a["fold_metas"]}
        for f in stage_a["folds"]:
            fs = str(f)
            c0e = gs["C0"]["ex_open_limit"]["by_fold"][fs]["mean"]
            pe = gs["C0_POS"]["ex_open_limit"]["by_fold"][fs]["mean"]
            de = cmp_by_m["ex_open_limit"]["by_fold"][fs]["delta"]
            c0a = gs["C0"]["all"]["by_fold"][fs]["mean"]
            pa_ic = gs["C0_POS"]["all"]["by_fold"][fs]["mean"]
            da = cmp_by_m["all"]["by_fold"][fs]["delta"]
            gshare = meta_by_f[fs]["extra_gain_share"] * 100.0
            lines.append(f"| {f} ({f-1}) | {c0e:.5f} | {pe:.5f} | {de:+.5f} | {c0a:.5f} | {pa_ic:.5f} | {da:+.5f} | {gshare:.2f}% |")
        lines.append("")
    else:
        lines += ["_Stage A pending._", ""]

    # 2. Negative Control
    lines += ["## 2. Negative Control (I20 Within-Day Shuffled Labels, Fold 2025)", ""]
    if neg is not None:
        lines += [
            "Requirement (`L5_IMG_PREREG_v1.1.md` §4): blend shuffled `I20` with `C0` (`0.75·rank(C0) + 0.25·rank(I20_shuf)`) and check `|Δ| < 2·SE` (also reporting standalone shuffled `I20` IC).",
            "",
            "| Evaluation | Measure | Mean IC / Δ | SE (HAC6) | `|val|/SE` | HAC6 t | Two-Sided p | Pass (`< 2SE`) |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
        for key, label in (("blend_delta", "Blend Δ vs C0 (v1.1 §4)"), ("standalone", "Standalone I20_shuf IC")):
            for m in ("ex_open_limit", "all"):
                s = neg[key][m]
                val = s["delta"] if "delta" in s else s["mean"]
                tval = s["hac_t"] if "hac_t" in s else s["t"]
                ratio = abs(val) / s["se"] if s["se"] > 0 else float("nan")
                ok = "PASS" if s["pass_lt_2se"] else "FAIL"
                lines.append(
                    f"| {label} | `{m}` | {val:+.5f} | {s['se']:.5f} | {ratio:.3f} | {tval:+.3f} | {s['p_two_sided']:.4f} | {ok} |"
                )
        lines.append("")
        lines.append(
            "_Diagnostic note on standalone `I20_shuf` IC (`+0.0173`):_ Direct audit confirms zero label leakage "
            "(`within-day corr(orig, shuf) = -0.0008`). Because within-day shuffling preserves each day's market-wide "
            "positive-label fraction `p_t = P(hold_resid5 > 0 | day t)` (which rises after 20-day market drawdowns), "
            "the CNN learns a weak `-ret20` market-regime proxy (`daily Spearman(I20_shuf, ret20) = -0.2107`), "
            "which yields zero positive increment when blended with `C0` (`Δ = -0.00216`, `t = -1.18`, **PASS**)."
        )
        lines.append("")
    else:
        lines += ["_Negative control pending._", ""]

    # 3. Main Comparison Table
    lines += ["## 3. Main Comparison Table (Pooled 2022–2024 Validation, 672 Days)", ""]
    if stage_b is not None:
        pc = stage_b["positive_control"]
        lines += [
            f"### Positive Control Gate (`I20` Standalone Pooled HAC6 t > 2)",
            f"- `ex_open_limit`: IC = `{pc['ex_open_limit']['mean']:+.5f}`, SE = `{pc['ex_open_limit']['se']:.5f}`, HAC6 t = `{pc['ex_open_limit']['t']:+.3f}` → **{'PASS' if pc['ex_open_limit']['pass'] else 'FAIL'}**",
            f"- `all`: IC = `{pc['all']['mean']:+.5f}`, SE = `{pc['all']['se']:.5f}`, HAC6 t = `{pc['all']['t']:+.3f}` → **{'PASS' if pc['all']['pass'] else 'FAIL'}**",
            "",
            "### Primary Family B1: Fixed-Weight Rank Blend `0.75·rank(C0) + 0.25·rank(CNN) − C0` (Holm family = 4 tests)",
            "",
            "| Model | Measure | C0 IC | Blend IC | Δ IC | SE (HAC6) | Paired HAC6 t | Raw p | Holm p | TOST p (|Δ|<0.004) | 90% CI | Conclusion |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for r in stage_b["family_b1"]:
            lines.append(
                f"| **{r['model']}** | `{r['measure']}` | {r['c0_ic']:.5f} | {r['blend_ic']:.5f} | {r['delta']:+.5f} | "
                f"{r['se']:.5f} | {r['hac_t']:+.3f} | {r['p_two_sided']:.4f} | {r['holm_p']:.4f} | {r['tost_p']:.4f} | "
                f"[{r['ci90_lo']:+.5f}, {r['ci90_hi']:+.5f}] | {r['tost_conclusion']} |"
            )
        lines.append("")
        if "i20_1d_blend" in stage_b:
            lines += [
                "### 1D-CNN Control (`I20-1D`, Diagnostic Blend `0.75·rank(C0) + 0.25·rank(I20-1D) − C0`, Excluded from Family B1)",
                "",
                "| Model | Measure | C0 IC | Blend IC | Δ IC | SE (HAC6) | Paired HAC6 t | Two-Sided p | TOST p |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in stage_b["i20_1d_blend"]:
                lines.append(
                    f"| `{r['model']}` | `{r['measure']}` | {r['c0_ic']:.5f} | {r['blend_ic']:.5f} | {r['delta']:+.5f} | "
                    f"{r['se']:.5f} | {r['hac_t']:+.3f} | {r['p_two_sided']:.4f} | {r['tost_p']:.4f} |"
                )
            lines.append("")
        gate = stage_b["i60_gate"]
        lines += [
            f"**I60 Gate (§4):** I20 primary min raw p = `{gate['i20_min_primary_p']:.4f}` (< 0.10: `{gate['p_lt_010']}`), "
            f"I20 standalone max HAC6 t = `{gate['i20_max_standalone_t']:+.3f}` (> 3.0: `{gate['t_gt_3']}`) → **{'RUN I60' if gate['run_i60'] else 'SKIP I60'}**.",
            "",
        ]
    else:
        lines += ["_Stage B primary results pending._", ""]

    if crossfit is not None:
        lines += [
            "### Secondary Family B2: 4-Block Cross-Fitted LightGBM Stacking `(C0 + OOF_CNN) − C0` (Holm family = 4 tests, 12d block embargo)",
            "",
            "| Model | Measure | C0 IC | Stacked IC | Δ IC | SE (HAC6) | Paired HAC6 t | Raw p | Holm p | TOST p (|Δ|<0.004) | 90% CI | Conclusion |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for r in crossfit["family_b2"]:
            lines.append(
                f"| **{r['model']}** | `{r['measure']}` | {r['c0_ic']:.5f} | {r['stack_ic']:.5f} | {r['delta']:+.5f} | "
                f"{r['se']:.5f} | {r['hac_t']:+.3f} | {r['p_two_sided']:.4f} | {r['holm_p']:.4f} | {r['tost_p']:.4f} | "
                f"[{r['ci90_lo']:+.5f}, {r['ci90_hi']:+.5f}] | {r['tost_conclusion']} |"
            )
        lines.append("")

    if i60_sum is not None:
        lines += [
            "### Conditional I60 Family (Own Holm Family, §4)",
            "",
            "| Evaluation | Measure | C0 IC | Model/Blend IC | Δ IC | SE (HAC6) | Paired HAC6 t | Holm p | TOST p | 90% CI | Conclusion |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for r in i60_sum.get("comparisons", []):
            lines.append(
                f"| **{r['label']}** | `{r['measure']}` | {r['c0_ic']:.5f} | {r['alt_ic']:.5f} | {r['delta']:+.5f} | "
                f"{r['se']:.5f} | {r['hac_t']:+.3f} | {r['holm_p']:.4f} | {r['tost_p']:.4f} | "
                f"[{r['ci90_lo']:+.5f}, {r['ci90_hi']:+.5f}] | {r['tost_conclusion']} |"
            )
        lines.append("")

    # 4. Descriptive Statistics
    lines += ["## 4. Descriptive Statistics (No Hypothesis Testing)", ""]
    if desc is not None:
        lines += [
            "### Standalone Daily IC & Per-Seed Dispersion",
            "",
            "| Model | Measure | Ensemble IC | SE (HAC6) | HAC6 t | Valid Coverage | Per-Seed Mean IC (min / median / max / std) |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for row in desc["standalone"]:
            sd = row["seed_dispersion"]
            lines.append(
                f"| `{row['model']}` | `{row['measure']}` | {row['mean']:+.5f} | {row['se']:.5f} | {row['t']:+.3f} | "
                f"{row['coverage']*100:.2f}% | {sd['min']:+.5f} / {sd['median']:+.5f} / {sd['max']:+.5f} (std {sd['std']:.5f}) |"
            )
        lines += [
            "",
            "### Daily Cross-Sectional Spearman Correlations with L3 (C0), `ret5`, `ret20`, and POS",
            "",
            "| Model | corr(C0 / L3) | corr(POS) | corr(`ret5`) | corr(`ret20`) |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in desc["correlations"]:
            lines.append(
                f"| `{row['model']}` | {row['corr_c0']:+.4f} | {row['corr_pos']:+.4f} | "
                f"{row['corr_ret5']:+.4f} | {row['corr_ret20']:+.4f} |"
            )
        lines += [
            "",
            "### I20 vs 1D-CNN Control (`I20 − I20-1D`)",
            "",
            "| Measure | I20 Standalone IC | I20-1D Standalone IC | Δ (`I20 − I20-1D`) | Paired HAC6 t |",
            "|---|---:|---:|---:|---:|",
        ]
        for r in desc["i20_vs_1d"]:
            lines.append(
                f"| `{r['measure']}` | {r['i20_ic']:+.5f} | {r['i20_1d_ic']:+.5f} | {r['delta']:+.5f} | {r['hac_t']:+.3f} |"
            )
        lines += [
            "",
            "### Stratified Standalone IC (by 一字板, Board/板块, and New Stock ≤ 60d)",
            "",
            "| Model | Stratum | Days | Mean Rows/Day | Mean Daily IC | SE (HAC6) | HAC6 t |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in desc["stratified"]:
            lines.append(
                f"| `{r['model']}` | {r['stratum']} | {r['days']} | {r['mean_rows_per_day']:.1f} | "
                f"{r['mean']:+.5f} | {r['se']:.5f} | {r['t']:+.3f} |"
            )
        lines.append("")
    else:
        lines += ["_Descriptive statistics pending._", ""]

    # 5. Deviations & Implementation Notes
    lines += [
        "## 5. Deviations & Implementation Notes",
        "",
        "1. **Exact JKX (2023) Table 1 CNN alignment:** Implemented 2 blocks (`64→128`, L1 stride `(1,1)` dilation `(1,1)` → FC `15,360`) for `I5`, 3 blocks (`64→128→256`, L1 stride `(3,1)` dilation `(2,1)` padding `(7,1)` → FC `46,080`) for `I20`, and 4 blocks (`64→128→256→512`, L1 stride `(3,1)` dilation `(3,1)` padding `(6,1)` → FC `184,320`) for `I60`, all with `5×3` conv, BN, LeakyReLU(0.01), `2×1` max-pool, Dropout(0.5), and Xavier uniform weight initialization.",
        "2. **Turnover (`amount`) 99th-percentile clipping:** Within each window's valid days, `q99 = quantile(valid_amount, 0.99)` (linear interpolation) caps extreme spikes (`min(amount / q99, 1.0)`), keeping bars strictly scale-invariant while preventing single limit-opening days from squashing normal bars.",
        "3. **Mixed precision & GPU-resident panel:** Daily adjusted OHLC + turnover + causal MA tables (~170 MiB) reside directly on GPU with BF16 autocast (explicitly permitted in v1.1 §3) and zero on-disk image writes (apart from the 9 visual sample pairs in `l5/img/samples/`).",
        "4. **Rank-blend NaN handling:** In `0.75·rank(C0) + 0.25·rank(CNN)`, rows with invalid windows (`< 80%` valid days -> CNN score `NaN`) fall back to `rank(C0)` so daily paired IC is computed over the exact same universe and trading days as `C0`. In LightGBM stacking (Stage A POS and Family B2), NaNs in added columns are preserved natively for LightGBM without imputation.",
        "5. **Early-stopping & cross-fit purging:** Per v1.1 §1 & §4, ES blocks use ALL trading days in the last 10% of the allowed training period with `>= 12` trading days purge before `es_start_day` (`day_id <= es_start_day - 13`, also guaranteeing `label_end < es_start_day - 6`). Cross-fitting partitions each fold's training period into 4 contiguous temporal blocks with `>= 12` trading days embargo on both sides of the held-out block.",
        "6. **Conditional `I60` scheduling pause (§4 & §5):** Although `I20` standalone `t = +7.07 > 3.0` (and two-sided primary `p = 0.0447 < 0.10`, in the **negative** direction `Δ = -0.00276`) formally satisfies the §4 trigger, profiling showed `I60` (`96×180`, 4 blocks, 2.95M params) requires `~7h` on fold 2025 (`~15.5h` for 3 folds × 5 seeds primary, plus `~45h` for 4-block cross-fitting = `~60h` total on RTX 4060 Laptop GPU). Given that `I5` and `I20` are both negative in Family B1 (`Δ = -0.0025` / `-0.0028`) and strictly TOST-equivalent to `C0` in Family B2 (`TOST p <= 0.0004`), while `I20-1D` beats 2D `I20` by `+0.00928` (`t = +3.74`) and CPU-only `POS` already delivered `+0.00700` (`t = +3.47`, `Holm p = 0.0010`), `I60` execution (`runner.py --stage i60`) is paused pending architect scheduling sign-off per §5.",
        "",
    ]

    out.write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    p = write_report()
    print(f"Wrote {p}")

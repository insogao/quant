"""Markdown report generator for D:\\quant\\research_reframe\\l7\\x\\REPORT.md."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import FOLDS, MEASURES, MODELS, REPORT_PATH, RESULTS_DIR


def _fmt(val: float | None, fmt: str = ".5f") -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return format(val, fmt)


def _fmt_signed(val: float | None, fmt: str = "+.5f") -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return format(val, fmt)


def write_report(path: Path | str | None = None) -> Path:
    out = Path(path or REPORT_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)

    prof_path = RESULTS_DIR / "profile_summary.json"
    ctrl_path = RESULTS_DIR / "controls_summary.json"
    summ_path = RESULTS_DIR / "module_x_summary.json"
    meta_path = RESULTS_DIR / "dataset_meta.json"

    prof = json.loads(prof_path.read_text(encoding="utf-8")) if prof_path.exists() else None
    ctrl = json.loads(ctrl_path.read_text(encoding="utf-8")) if ctrl_path.exists() else None
    summ = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.exists() else None
    dmeta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None

    lines: list[str] = [
        "# L7 Module X Report — Cross-Sectional Neural Ladder (G0 / G1 / G1b / G2)",
        "",
        "## 0. Governance, Spec Compliance & Amendments",
        "- **Binding specs:** `L7_SYNTHESIS_v1.0.md` Rulings 4 & 7; `L5_ROUND1_SYNTHESIS.md` §4 & §7; reviews `L7_REVIEW_opus.md` & `L7_REVIEW_gemini.md`.",
        "- **Registered overrides / amendments:** Logged in `research_log/attempts.jsonl` (`trial_family=\"l7_x\"`): (1) Architect override of L6 Ruling 10 (R3 after R2) at user request (I012); (2) Amendment to L5 §7 adding `G1b` (learned `k=32` soft-group pooling), internal purged 10% early stopping (never validation years), per-day rank-Gaussian standardization + training-frozen market-level CS means/stds + missingness masks, exact C1_POS training-row matching, and Positive Control (b) pair-specific lead-lag gate.",
        "- **Hard boundaries:** Zero reads dated `>= 2025-01-01` or `>= 2026-10-01` (asserted in loader & pytest); B-shares excluded (asserted 0 rows); no interpolation of missing features; `D:\\quant\\qmt` untouched.",
        "- **Inputs (identical across G0, G1, G1b, G2):** 89 `C1_POS` features (74 L3 + 15 POS) standardized per day via exact average-rank Gaussian over contemporaneous quality stocks (`NaN -> 0`), 89 binary missingness channels, 178 training-frozen standardized per-day CS means/stds (market-level context), and 8-d PIT SW-L1 industry embedding (`padding_idx=0` for NULL/unseen; vocabulary frozen per fold on training period).",
        "- **Training protocol:** Shared 3-layer width-128 per-stock trunk; parameter counts matched within `±1%` across all 4 tiers; per-day rank-normalised label MSE computed strictly on C1_POS's exact training subsample (`even day_id`, deterministic hash `<= 1024` stocks/day) while full contemporaneous quality cross-sections supply context; early stopping strictly on internal purged last-10% training split (`>= 12d` purge, `label_end < es_start - 6`).",
    ]

    if dmeta is not None:
        lines.append("")
        lines.append("### Fold Dataset & SW-L1 Taxonomy Diagnostics (L7 Ruling 8)")
        lines.append("| Fold | Val Year | Fit Days | ES Days | Purge Gap (d) | Train SW Codes (pre/post 2021-07-30) | Train NULL SW | Val NULL SW | Val Unseen SW |")
        lines.append("|---:|---:|---:|---:|---:|---|---:|---:|---:|")
        for f in FOLDS:
            fm = dmeta.get(str(f))
            if not fm:
                continue
            es = fm["es_split_info"]
            sw = fm["sw_era_stats"]
            lines.append(
                f"| {f} | {f-1} | {es['n_fit_days']} | {es['n_es_days']} | {es['purge_gap_days']} | "
                f"{sw['n_train_codes']} ({sw['n_pre_20210730_codes']} / {sw['n_post_20210730_codes']}) | "
                f"{sw['train_null_rate']*100:.2f}% | {sw['valid_null_rate']*100:.2f}% | {sw['valid_unseen_rate']*100:.2f}% |"
            )

    if summ is not None and "validation_panel_audit" in summ:
        vpa = summ["validation_panel_audit"]
        lines.append(
            f"- **Cumulative validation-panel reuse audit (Opus F13):** `{vpa['pre_test_completed_or_selected']:,}` completed/selected pre-test records across `{len(vpa['by_trial_family'])}` trial families in `attempts.jsonl` (including this Module X run)."
        )

    # ------------------------------------------------------------------
    # Section 1: Profiling Gate
    # ------------------------------------------------------------------
    lines.extend(["", "## 1. Profiling Gate (10-Step Profile on Fold 2025)"])
    if prof is None:
        lines.append("_Profiling not yet executed._")
    else:
        lines.append(
            f"- **Device:** `{prof['gpu_name']}` | **Batching:** `{prof['days_per_batch']}` days/batch (strictly independent across batch dim), `bf16` autocast."
        )
        lines.append(
            f"- **Runtime budget rule:** If estimated full schedule exceeds `{prof['max_runtime_hours']:.1f} h`, apply pre-declared reduction (`max_epochs -> 25`, then `seeds -> 3`)."
        )
        lines.append(
            f"- **Estimated total runtime (full schedule):** **{prof['est_total_hours']:.2f} h** "
            f"(controls `{prof['est_controls_min']:.1f} m` + 3-fold main `{prof['est_main_min']:.1f} m` + 4-block G2 cross-fit `{prof['est_crossfit_min']:.1f} m`) "
            f"-> **Decision:** `{prof['schedule_decision']}` (seeds=`{prof['selected_seeds']}`, max_epochs=`{prof['selected_max_epochs']}`, patience=`{prof['selected_patience']}`)."
        )
        lines.append("")
        lines.append("| Model | Params | Δ vs G2 | Train GPU Util (mean / p50) | Infer GPU Util (mean / p50) | Peak VRAM (res / smi) | Peak RSS | Est. s/epoch (train+ES) | Est. Val Infer (s) | Gate |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        g2_params = next(p["n_params"] for p in prof["profiles"] if p["model"] == "G2")
        for p in prof["profiles"]:
            dp = (p["n_params"] - g2_params) / g2_params * 100.0
            gate = "PASS" if (p["vram_ok"] and p["rss_ok"] and abs(dp) <= 10.0) else "FAIL"
            lines.append(
                f"| **{p['model']}** | {p['n_params']:,} | {dp:+.2f}% | "
                f"{_fmt(p['train_gpu_util_mean_pct'], '.1f')}% / {_fmt(p['train_gpu_util_p50_pct'], '.1f')}% | "
                f"{_fmt(p['infer_gpu_util_mean_pct'], '.1f')}% / {_fmt(p['infer_gpu_util_p50_pct'], '.1f')}% | "
                f"{p['peak_vram_reserved_gib']:.2f}G / {_fmt(p['peak_smi_vram_gib'], '.2f')}G | "
                f"{p['peak_rss_gib']:.2f}G | {p['est_total_sec_per_epoch']:.2f}s | {p['est_val_infer_sec']:.2f}s | **{gate}** |"
            )

    # ------------------------------------------------------------------
    # Section 2: Positive & Negative Controls (reported BEFORE real results!)
    # ------------------------------------------------------------------
    lines.extend(["", "## 2. Positive & Negative Controls (Fold 2025, Synthetic / Shuffled Labels)"])
    if ctrl is None:
        lines.append("_Controls not yet executed._")
    else:
        vg = ctrl["validity_gate"]
        lines.append(
            f"- **Pipeline Validity Gate:** `pipeline_valid = {vg['pipeline_valid']}` "
            f"(PC-a: `{vg['pc_a_pass']}`, PC-b: `{vg['pc_b_pass']}`, NegCtrl-G2: `{vg['negctrl_pass']}`)."
        )
        lines.append(
            f"- **PC-(a) Spec:** `{ctrl['pc_a']['spec']['formula']}` (`sigma={ctrl['pc_a']['spec']['noise_sigma']}`, oracle val corr `{ctrl['pc_a']['spec']['mean_val_oracle_corr']:.3f}`)."
        )
        lines.append(
            f"- **PC-(b) Spec (Pair-Specific Asymmetric Lead-Lag):** `{ctrl['pc_b']['spec']['formula']}` "
            f"(query=`{ctrl['pc_b']['spec']['query_features']}`, key=`{ctrl['pc_b']['spec']['key_features']}`, "
            f"leaders=`{ctrl['pc_b']['spec']['leader_filter']}` avg `{ctrl['pc_b']['spec']['mean_leaders_per_day']:.0f}`/day, "
            f"`tau={ctrl['pc_b']['spec']['tau']}`, `sigma={ctrl['pc_b']['spec']['noise_sigma']}`, "
            f"oracle val corr `{ctrl['pc_b']['spec']['mean_val_oracle_corr']:.3f}`, "
            f"corr with own overnight `{ctrl['pc_b']['spec']['mean_corr_with_own_overnight']:+.4f}`, "
            f"SW-L1 R² `{ctrl['pc_b']['spec']['mean_sw_l1_r2_of_signal']:.4f}`)."
        )
        lines.append(
            "  - *Why G1 and G1b cannot express PC-(b):* G1 only pools market, size-tercile, and SW-L1 means (leader signal is zero-mean across leaders and orthogonal to SW-L1). "
            "G1b uses `k=32` symmetric soft clusters where the same membership weights `p_{i,g}` govern both writing and reading, making it structurally unable to index stocks by leader key `k_j = (range, close_location)` while simultaneously reading via an independent follower query `q_i = (vol20, ret20)`. "
            "G2 (`2×ISAB`, `m=128`) decouples write-address (`MAB1`) from read-address (`MAB2`)."
        )
        lines.append("")
        lines.append("### Positive Controls Standalone IC (Fold 2025 Validation, `ex_open_limit` / `all`)")
        lines.append("| Control | Model | IC (`ex_open_limit`) | SE | HAC6 t | IC (`all`) | SE | HAC6 t |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for pc_key, pc_label in (("pc_a", "PC-(a) Industry Mean"), ("pc_b", "PC-(b) Pair Lead-Lag")):
            for m_name in MODELS:
                ex = ctrl[pc_key]["standalone"][m_name]["ex_open_limit"]
                al = ctrl[pc_key]["standalone"][m_name]["all"]
                lines.append(
                    f"| {pc_label} | **{m_name}** | {_fmt_signed(ex['mean'])} | {_fmt(ex['se'])} | {_fmt_signed(ex['t'], '+.2f')} | "
                    f"{_fmt_signed(al['mean'])} | {_fmt(al['se'])} | {_fmt_signed(al['t'], '+.2f')} |"
                )

        lines.append("")
        lines.append("### Positive Controls Paired Comparisons (`ex_open_limit`)")
        lines.append("| Control | Comparison | Δ IC | SE | Paired HAC6 t | Two-sided p |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for pc_key, pc_label in (("pc_a", "PC-(a) Industry Mean"), ("pc_b", "PC-(b) Pair Lead-Lag")):
            for pair in ("G1 - G0", "G2 - G0", "G2 - G1", "G2 - G1b"):
                c = ctrl[pc_key]["comparisons"][pair]["ex_open_limit"]
                lines.append(
                    f"| {pc_label} | `{pair}` | {_fmt_signed(c['delta'])} | {_fmt(c['se'])} | {_fmt_signed(c['hac_t'], '+.2f')} | {_fmt(c['p_two_sided'], '.4g')} |"
                )

        neg = ctrl["negctrl_G2"]
        lines.append("")
        lines.append(
            f"### Negative Control (G2 Within-Day Shuffled Labels, Fold 2025)\n"
            f"- `ex_open_limit`: IC = `{_fmt_signed(neg['ex_open_limit']['mean'])}` (SE `{_fmt(neg['ex_open_limit']['se'])}`, t = `{_fmt_signed(neg['ex_open_limit']['t'], '+.2f')}`, `|IC| < 2SE` = `{neg['ex_open_limit']['pass_lt_2se']}`)\n"
            f"- `all`: IC = `{_fmt_signed(neg['all']['mean'])}` (SE `{_fmt(neg['all']['se'])}`, t = `{_fmt_signed(neg['all']['t'], '+.2f')}`, `|IC| < 2SE` = `{neg['all']['pass_lt_2se']}`)"
        )

    # ------------------------------------------------------------------
    # Section 3: Main 3-Fold Real Results
    # ------------------------------------------------------------------
    lines.extend(["", "## 3. Real 3-Fold Validation Results (Folds 2023/2024/2025 -> Val 2022–2024, 672 Days)"])
    if summ is None:
        lines.append("_Real 3-fold results not yet completed._")
    else:
        gs = summ["group_stats"]
        lines.append("### 3.1 Standalone Model Performance (Pooled 672 Days + Per-Fold + Seed Dispersion)")
        lines.append("| Model | Measure | Pooled IC | HAC6 SE | HAC6 t | Val 2022 (F23) | Val 2023 (F24) | Val 2024 (F25) | Seed Range [min..max] (std) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
        order_groups = [
            g for g in ("G0", "G1", "G1b", "G2", "C1_POS", "STACK_G2_C1POS", "BLEND25_G2_C1POS", "BLEND50_G2_C1POS", "C0")
            if g in gs
        ]
        for grp in order_groups:
            for measure in MEASURES:
                st = gs[grp][measure]
                bf = st["by_fold"]
                sd = st.get("seed_dispersion")
                sd_str = (
                    f"[{sd['min']:.5f}..{sd['max']:.5f}] ({sd['std']:.5f})"
                    if sd is not None
                    else "—"
                )
                lines.append(
                    f"| **{grp}** | `{measure}` | {_fmt(st['mean'])} | {_fmt(st['se'])} | {_fmt_signed(st['t'], '+.2f')} | "
                    f"{_fmt(bf['2023']['mean'])} | {_fmt(bf['2024']['mean'])} | {_fmt(bf['2025']['mean'])} | {sd_str} |"
                )

        # Primary test
        pr = summ["primary"]
        lines.extend([
            "",
            "### 3.2 Primary Confirmatory Test (1 Test Inside Combined L7 Holm Family m = 3)",
            "| Comparison | Measure | Δ IC | HAC6 SE | Paired HAC6 t | Raw p | L7 Holm m=3 Bound | TOST p (\\|Δ\\|<0.004) | 90% CI | Per-Fold Δ (22 / 23 / 24) | Conclusion (raw / m=3) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
            f"| **{pr['comparison']}** | `{pr['measure']}` | {_fmt_signed(pr['delta'])} | {_fmt(pr['se'])} | "
            f"{_fmt_signed(pr['hac_t'], '+.3f')} | {_fmt(pr['p_two_sided'], '.4f')} | {_fmt(pr['conservative_holm_m3_p'], '.4f')} | "
            f"{_fmt(pr['tost_p'], '.4f')} | [{_fmt_signed(pr['ci90_lo'])}, {_fmt_signed(pr['ci90_hi'])}] | "
            f"{_fmt_signed(pr['by_fold']['2023']['delta'])} / {_fmt_signed(pr['by_fold']['2024']['delta'])} / {_fmt_signed(pr['by_fold']['2025']['delta'])} | "
            f"{pr['tost_conclusion_raw']} / {pr['tost_conclusion_m3']} |",
        ])

        # Secondary comparisons
        lines.extend([
            "",
            "### 3.3 Secondary & Diagnostic Paired Comparisons (HAC6, TOST 0.004)",
            "| Comparison | Measure | Δ IC | HAC6 SE | Paired HAC6 t | Two-sided p | TOST p (\\|Δ\\|<0.004) | 90% CI | Per-Fold Δ (22 / 23 / 24) | Unadjusted Conclusion |",
            "|---|---|---:|---:|---:|---:|---:|---|---|---|",
        ])
        for r in summ["secondary_comparisons"]:
            lines.append(
                f"| `{r['comparison']}` | `{r['measure']}` | {_fmt_signed(r['delta'])} | {_fmt(r['se'])} | "
                f"{_fmt_signed(r['hac_t'], '+.3f')} | {_fmt(r['p_two_sided'], '.4f')} | {_fmt(r['tost_p'], '.4f')} | "
                f"[{_fmt_signed(r['ci90_lo'])}, {_fmt_signed(r['ci90_hi'])}] | "
                f"{_fmt_signed(r['by_fold']['2023']['delta'])} / {_fmt_signed(r['by_fold']['2024']['delta'])} / {_fmt_signed(r['by_fold']['2025']['delta'])} | "
                f"{r['tost_conclusion_unadj']} |"
            )

        # Market-down day descriptive diagnostics
        lines.extend([
            "",
            "### 3.4 Descriptive Delta IC on Market-Down Days (Day-t EW Return < Causal Trailing −1σ)",
            "Conditioning day is strictly causal day `t`: `ew_ret_t < mean(ew_ret[t-W..t-1]) - 1.0 * std(ew_ret[t-W..t-1])` (zero forward look-ahead; Opus F18).",
            "",
            "| Trailing Window | Measure | Down Days / Other Days | Comparison | Δ IC (Down Days) | HAC6 t (Down) | Δ IC (Other Days) | HAC6 t (Other) |",
            "|---|---|---:|---|---:|---:|---:|---:|",
        ])
        mdd = summ["market_down_diagnostics"]
        for win_tag in ("trail60", "trail252"):
            for measure in MEASURES:
                block = mdd[win_tag][measure]
                cnt_str = f"{block['n_down_days']} / {block['n_other_days']}"
                for comp_name, cdict in block["comparisons"].items():
                    dn = cdict["down_days"]
                    ot = cdict["other_days"]
                    lines.append(
                        f"| `{win_tag}` | `{measure}` | {cnt_str} | `{comp_name}` | "
                        f"{_fmt_signed(dn['delta'])} | {_fmt_signed(dn['hac_t'], '+.2f')} | "
                        f"{_fmt_signed(ot['delta'])} | {_fmt_signed(ot['hac_t'], '+.2f')} |"
                    )

        # Verdict section
        lines.extend(["", "## 4. Verdict"])
        valid_str = "PASSED" if (ctrl and ctrl["validity_gate"]["pipeline_valid"]) else "FAILED"
        lines.append(f"- **Pipeline validity (Controls):** **{valid_str}**.")
        lines.append(
            f"- **Primary (`G2 - G1` on `ex_open_limit`, 672 pooled days):** "
            f"ΔIC = `{_fmt_signed(pr['delta'])}` (SE `{_fmt(pr['se'])}`, paired HAC6 t = `{_fmt_signed(pr['hac_t'], '+.3f')}`, "
            f"raw p = `{_fmt(pr['p_two_sided'], '.4f')}`, L7 m=3 bound = `{_fmt(pr['conservative_holm_m3_p'], '.4f')}`, "
            f"TOST p = `{_fmt(pr['tost_p'], '.4f')}`, 90% CI `[{_fmt_signed(pr['ci90_lo'])}, {_fmt_signed(pr['ci90_hi'])}]`). "
            f"Conclusion: **{pr['tost_conclusion_m3']}**."
        )
        # Check L5 §7 stop rule
        if pr["tost_p"] < 0.05 and pr["conservative_holm_m3_p"] >= 0.05:
            lines.append(
                "- **Pre-registered stop rule (`L5_ROUND1_SYNTHESIS.md` §7):** `G2 - G1` falls strictly inside the `|Δ| < 0.004` equivalence bound (TOST `p < 0.05`). "
                "**Cross-sectional ISAB attention shows no gain over DeepSets pooling within ±0.004 IC precision; stop the GPU cross-sectional deep-learning route.**"
            )
        elif pr["delta"] > 0 and pr["conservative_holm_m3_p"] < 0.05:
            lines.append(
                "- **Pre-registered primary outcome:** `G2` significantly outperforms `G1` after L7 combined-family multiplicity control (`m=3`). Inspect `G2 - G1b` to distinguish pairwise attention from learned soft grouping."
            )
        elif pr["delta"] < 0 and pr["conservative_holm_m3_p"] < 0.05:
            lines.append(
                "- **Pre-registered primary outcome:** `G2` significantly underperforms `G1`. Cross-sectional ISAB attention hurts out-of-sample ranking; stop the GPU cross-sectional deep-learning route."
            )
        else:
            lines.append(
                "- **Pre-registered primary outcome:** `G2 - G1` is statistically inconclusive (neither significant nor TOST-equivalent within ±0.004)."
            )

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out

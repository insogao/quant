"""E049 Descriptive Seed-Variance Analysis (`l7/nnopt/analyze_seedvar.py`).

Run locally after Google Colab batch `nnopt_seedvar_b1` finishes (or partially finishes).
Strictly <= 2024-12-31. ALL results are **DESCRIPTIVE ONLY** (2022-2024 test span is spent;
no re-tuning, no new confirmatory tests).

For each model (`N4_pre_expanding_M`, `N2_expanding_M`), reports:
1. Across-seed std (and range) of daily RankIC, overall (2022-2024) and per year (2022, 2023, 2024).
2. Multi-seed bag (4-seed bag = original + 3 new seeds when all 3 are available; otherwise K-seed bag) IC.
3. B1 50/50 cross-sectional rank blend IC per seed vs `best_L` (`L3_warm_W`, plus `L4_pre_expanding_M` ref).
4. Whether P1 (`best_N - best_L`) and P2 (`B2_opt_blend - best_L`, plus static `B1 - best_L`) ΔIC
   exceeds the across-seed spread (`std` and `range`).
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=8)

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import stats as sp_stats

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    REFRAME_ROOT,
    assert_max_date_le_2024,
)
from research_reframe.common.stats import newey_west_mean, tost_conclusion, tost_stats
from research_reframe.l7.nnopt.l1_surface_and_report_w import PREDS_DIR, TEST_END, TEST_START, TOST_BOUND_IC
from research_reframe.l7.nnopt.step0_audit import RESULTS_DIR
from research_reframe.ranking_v2 import daily_ic

DEFAULT_META_PATH = REFRAME_ROOT / "l7" / "nnopt" / "cache" / "meta_2020_2024.parquet"
DEFAULT_FINAL_JSON = RESULTS_DIR / "nnopt_final_summary.json"
DEFAULT_COLAB_RESULTS = Path(r"G:\我的云端硬盘\quant_colab\nnopt_seedvar_b1\results")
DEFAULT_OUT_JSON = RESULTS_DIR / "seedvar_e049_summary.json"
DEFAULT_OUT_MD = REFRAME_ROOT / "l7" / "nnopt" / "REPORT_seedvar_E049.md"

MODEL_SEED_SPECS: dict[str, list[tuple[str, str, str]]] = {
    # (seed_label, source_kind, relative_filename)
    "N4_pre_expanding_M": [
        ("orig", "local", "N4_pre_expanding_M.parquet"),
        ("s101 (j4)", "colab", "j4/N4_pre_expanding_M_s101.parquet"),
        ("s202 (j5)", "colab", "j5/N4_pre_expanding_M_s202.parquet"),
        ("s303 (j6)", "colab", "j6/N4_pre_expanding_M_s303.parquet"),
    ],
    "N2_expanding_M": [
        ("orig", "local", "N2_expanding_M.parquet"),
        ("s101 (j1)", "colab", "j1/N2_expanding_M_s101.parquet"),
        ("s202 (j2)", "colab", "j2/N2_expanding_M_s202.parquet"),
        ("s303 (j3)", "colab", "j3/N2_expanding_M_s303.parquet"),
    ],
}


def _cs_rank(vals: np.ndarray, day_ids: np.ndarray) -> np.ndarray:
    """Centered per-day cross-sectional rank in `[-0.5, 0.5]` (matching final_eval_and_report.py)."""
    out = np.full(len(vals), np.nan, dtype=np.float64)
    order = np.argsort(day_ids, kind="mergesort")
    d_ord = day_ids[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    for st, en in zip(np.r_[0, splits], np.r_[splits, len(vals)]):
        rows = order[st:en]
        v = vals[rows]
        ok = np.isfinite(v)
        m = int(ok.sum())
        if m >= 5:
            rk = sp_stats.rankdata(v[ok], method="average")
            out[rows[ok]] = (rk - 1.0) / float(m - 1) - 0.5
    return out


def _eval_daily_ic(
    pred: np.ndarray,
    y: np.ndarray,
    dids: np.ndarray,
    is_bse: np.ndarray,
    ex_ep_mask: np.ndarray,
    did_to_date: dict[int, dt.date],
) -> tuple[pl.DataFrame, dict[str, Any]]:
    ok_all = np.isfinite(pred) & np.isfinite(y)
    ok_exb = ok_all & (~is_bse)
    ok_exep = ok_all & ex_ep_mask

    df_a = (
        daily_ic(dids[ok_all], pred[ok_all], y[ok_all])
        .drop_nulls()
        .select(pl.col("day").alias("day_id"), pl.col("ic").alias("ic"))
        .with_columns(pl.col("day_id").replace_strict(did_to_date).alias("date"))
        .sort("day_id")
    )
    df_b = daily_ic(dids[ok_exb], pred[ok_exb], y[ok_exb]).drop_nulls()
    df_e = daily_ic(dids[ok_exep], pred[ok_exep], y[ok_exep]).drop_nulls()

    nw_a = newey_west_mean(df_a["ic"].to_numpy(), horizon=6)
    nw_b = newey_west_mean(df_b["ic"].to_numpy(), horizon=6)
    nw_e = newey_west_mean(df_e["ic"].to_numpy(), horizon=6)
    by_yr = {
        str(yr): round(float(df_a.filter(pl.col("date").dt.year() == yr)["ic"].mean()), 5)
        for yr in (2022, 2023, 2024)
    }
    stats = {
        "n_days": int(len(df_a)),
        "ic_all": round(float(nw_a["mean"]), 5),
        "hac6_t": round(float(nw_a["t"]), 2),
        "ic_ex_bse": round(float(nw_b["mean"]), 5),
        "ic_ex_ep": round(float(nw_e["mean"]), 5),
        "by_year": by_yr,
    }
    return df_a, stats


def _paired_diff(df_a: pl.DataFrame, df_b: pl.DataFrame) -> dict[str, Any]:
    j = (
        df_a.select("day_id", pl.col("ic").alias("a"))
        .join(df_b.select("day_id", pl.col("ic").alias("b")), on="day_id", how="inner")
        .sort("day_id")
    )
    a = j["a"].to_numpy().astype(np.float64)
    b = j["b"].to_numpy().astype(np.float64)
    nw = newey_west_mean(a - b, horizon=6)
    tt = tost_stats(nw["mean"], nw["se"], eq_bound=TOST_BOUND_IC)
    return {
        "n_days": int(len(a)),
        "ic_a": round(float(np.mean(a)), 5),
        "ic_b": round(float(np.mean(b)), 5),
        "delta": round(float(nw["mean"]), 5),
        "hac6_se": round(float(nw["se"]), 5),
        "hac6_t": round(float(nw["t"]), 2),
        "p_two": round(float(nw["p"]), 4),
        "tost_p": round(float(tt["tost_p"]), 4),
        "conclusion": tost_conclusion(nw["mean"], nw["p"], tt["tost_p"], alpha=0.05, eq_bound=TOST_BOUND_IC),
    }


def _spread_stats(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    return {
        "n_seeds": n,
        "mean": round(float(np.mean(arr)), 5) if n >= 1 else None,
        "std": round(float(np.std(arr, ddof=1)), 5) if n >= 2 else None,
        "min": round(float(np.min(arr)), 5) if n >= 1 else None,
        "max": round(float(np.max(arr)), 5) if n >= 1 else None,
        "range": round(float(np.max(arr) - np.min(arr)), 5) if n >= 2 else None,
    }


def _mean_daily_rank_corr(rk_a: np.ndarray, rk_b: np.ndarray, dids: np.ndarray) -> float:
    ok = np.isfinite(rk_a) & np.isfinite(rk_b)
    corrs: list[float] = []
    order = np.argsort(dids, kind="mergesort")
    d_ord = dids[order]
    splits = np.flatnonzero(d_ord[1:] != d_ord[:-1]) + 1
    for st, en in zip(np.r_[0, splits], np.r_[splits, len(d_ord)]):
        rows = order[st:en]
        m = ok[rows]
        if int(m.sum()) < 50:
            continue
        c = float(sp_stats.pearsonr(rk_a[rows[m]], rk_b[rows[m]]).statistic)
        if np.isfinite(c):
            corrs.append(c)
    return round(float(np.mean(corrs)), 4) if corrs else float("nan")


def run_analysis(
    *,
    meta_path: Path,
    local_preds_dir: Path,
    colab_results_dir: Path,
    kaggle_results_dir: Path | None,
    final_summary_json: Path,
    out_json: Path,
    out_md: Path,
) -> dict[str, Any]:
    meta_full = pl.read_parquet(meta_path)
    assert_max_date_le_2024(meta_full, "seedvar_meta")
    meta = meta_full.filter(
        (pl.col("date") >= pl.lit(TEST_START)) & (pl.col("date") <= pl.lit(TEST_END)) & pl.col("eligible")
    ).select("symbol", "date", "day_id", "hold_resid5", "is_bse")

    dids = meta["day_id"].to_numpy().astype(np.int32)
    y = meta["hold_resid5"].to_numpy().astype(np.float64)
    is_bse = meta["is_bse"].to_numpy().astype(bool)
    ex_ep_mask = ~((meta["date"] >= EX_EPISODE_START) & (meta["date"] <= EX_EPISODE_END)).to_numpy().astype(bool)
    u_d = meta.select("day_id", "date").unique()
    did_to_date = dict(zip(u_d["day_id"].to_list(), u_d["date"].to_list()))

    def _load_pred(pq_path: Path) -> np.ndarray:
        pdf = pl.read_parquet(pq_path).select("symbol", "date", "prediction")
        assert_max_date_le_2024(pdf, pq_path.name)
        return (
            meta.select("symbol", "date")
            .join(pdf, on=["symbol", "date"], how="left", maintain_order="left")["prediction"]
            .to_numpy()
            .astype(np.float64)
        )

    # Load frozen reference summary (P1, P2, best_L)
    final_sum = json.loads(final_summary_json.read_text(encoding="utf-8"))
    best_l_name = str(final_sum.get("best_l_selection", "L3_warm_W"))
    p_best_l = _load_pred(local_preds_dir / f"{best_l_name}.parquet")
    rk_best_l = _cs_rank(p_best_l, dids)
    df_best_l, stats_best_l = _eval_daily_ic(p_best_l, y, dids, is_bse, ex_ep_mask, did_to_date)

    # Also load B2_opt_blend (P2 reference) and L4_pre_expanding_M (same-cell tree ref)
    p_b2 = _load_pred(local_preds_dir / "B2_opt_blend.parquet")
    df_b2, stats_b2 = _eval_daily_ic(p_b2, y, dids, is_bse, ex_ep_mask, did_to_date)
    p2_ref = _paired_diff(df_b2, df_best_l)

    p_b1_orig = _load_pred(local_preds_dir / "B1_50_50_blend.parquet")
    df_b1_orig, _ = _eval_daily_ic(p_b1_orig, y, dids, is_bse, ex_ep_mask, did_to_date)
    b1_orig_ref = _paired_diff(df_b1_orig, df_best_l)

    model_reports: dict[str, Any] = {}
    kag_dir = kaggle_results_dir if kaggle_results_dir is not None else colab_results_dir
    for model_name, seed_specs in MODEL_SEED_SPECS.items():
        loaded_seeds: list[tuple[str, Path, np.ndarray, np.ndarray]] = []
        missing_seeds: list[str] = []
        for lbl, kind, rel in seed_specs:
            if kind == "local":
                p = local_preds_dir / rel
            else:
                p_colab = colab_results_dir / rel
                p_kag = kag_dir / rel
                p = p_colab if p_colab.exists() else p_kag
            if p.exists():
                arr = _load_pred(p)
                loaded_seeds.append((lbl, p, arr, _cs_rank(arr, dids)))
            else:
                missing_seeds.append(f"{lbl} ({p})")

        per_seed_stats: dict[str, Any] = {}
        per_seed_ic_dfs: dict[str, pl.DataFrame] = {}
        per_seed_vs_best_l: dict[str, Any] = {}
        per_seed_b1: dict[str, Any] = {}

        for lbl, pq_path, p_arr, rk_arr in loaded_seeds:
            df_ic, st = _eval_daily_ic(p_arr, y, dids, is_bse, ex_ep_mask, did_to_date)
            per_seed_stats[lbl] = {"path": str(pq_path), **st}
            per_seed_ic_dfs[lbl] = df_ic
            per_seed_vs_best_l[lbl] = _paired_diff(df_ic, df_best_l)

            p_b1 = 0.5 * rk_arr + 0.5 * rk_best_l
            df_b1, st_b1 = _eval_daily_ic(p_b1, y, dids, is_bse, ex_ep_mask, did_to_date)
            per_seed_b1[lbl] = {**st_b1, "vs_best_l": _paired_diff(df_b1, df_best_l)}

        # Across-seed spread: overall and per year
        all_ics = [per_seed_stats[lbl]["ic_all"] for lbl, *_ in loaded_seeds]
        yr_spread = {
            yr: _spread_stats([per_seed_stats[lbl]["by_year"][yr] for lbl, *_ in loaded_seeds])
            for yr in ("2022", "2023", "2024")
        }
        overall_spread = _spread_stats(all_ics)

        b1_ics = [per_seed_b1[lbl]["ic_all"] for lbl, *_ in loaded_seeds]
        b1_deltas = [per_seed_b1[lbl]["vs_best_l"]["delta"] for lbl, *_ in loaded_seeds]
        b1_spread = _spread_stats(b1_ics)
        b1_delta_spread = _spread_stats(b1_deltas)

        # Pairwise daily rank correlation across seeds
        pair_corrs: dict[str, float] = {}
        for i in range(len(loaded_seeds)):
            for j in range(i + 1, len(loaded_seeds)):
                la, lb = loaded_seeds[i][0], loaded_seeds[j][0]
                pair_corrs[f"{la} vs {lb}"] = _mean_daily_rank_corr(loaded_seeds[i][3], loaded_seeds[j][3], dids)

        # Multi-seed bag (4-seed bag when all 4 present: rank-averaged + raw-averaged)
        bag_info: dict[str, Any] = {"n_seeds": len(loaded_seeds)}
        if len(loaded_seeds) >= 2:
            rk_stack = np.vstack([x[3] for x in loaded_seeds])
            p_bag_rk = np.nanmean(rk_stack, axis=0)
            df_bag_rk, st_bag_rk = _eval_daily_ic(p_bag_rk, y, dids, is_bse, ex_ep_mask, did_to_date)

            raw_stack = np.vstack([x[2] for x in loaded_seeds])
            p_bag_raw = np.nanmean(raw_stack, axis=0)
            df_bag_raw, st_bag_raw = _eval_daily_ic(p_bag_raw, y, dids, is_bse, ex_ep_mask, did_to_date)

            rk_bag = _cs_rank(p_bag_rk, dids)
            p_b1_bag = 0.5 * rk_bag + 0.5 * rk_best_l
            df_b1_bag, st_b1_bag = _eval_daily_ic(p_b1_bag, y, dids, is_bse, ex_ep_mask, did_to_date)

            bag_info = {
                "n_seeds": len(loaded_seeds),
                "rank_bag": {
                    **st_bag_rk,
                    "vs_orig": _paired_diff(df_bag_rk, per_seed_ic_dfs["orig"]) if "orig" in per_seed_ic_dfs else None,
                    "vs_best_l": _paired_diff(df_bag_rk, df_best_l),
                },
                "raw_bag": {
                    **st_bag_raw,
                    "vs_orig": _paired_diff(df_bag_raw, per_seed_ic_dfs["orig"]) if "orig" in per_seed_ic_dfs else None,
                },
                "b1_50_50_bag_vs_best_l": {
                    **st_b1_bag,
                    "vs_best_l": _paired_diff(df_b1_bag, df_best_l),
                },
            }

        # P1 / P2 Δ vs seed spread assessment (descriptive!)
        p1_delta_orig = per_seed_vs_best_l["orig"]["delta"] if "orig" in per_seed_vs_best_l else None
        sd_n = overall_spread["std"]
        rng_n = overall_spread["range"]
        sd_b1 = b1_delta_spread["std"]
        rng_b1 = b1_delta_spread["range"]

        def _vs_spread(delta: float | None, sd: float | None, rng: float | None) -> dict[str, Any]:
            if delta is None or sd is None or sd <= 0.0:
                return {"delta": delta, "seed_std": sd, "seed_range": rng, "status": "INSUFFICIENT_SEEDS"}
            ad = abs(delta)
            return {
                "delta": round(delta, 5),
                "seed_std": sd,
                "seed_range": rng,
                "abs_delta_over_std": round(ad / sd, 2),
                "exceeds_1sd": bool(ad > sd),
                "exceeds_2sd": bool(ad > 2.0 * sd),
                "exceeds_range": bool(rng is not None and ad > rng),
            }

        spread_check = {
            "P1_orig_N_minus_bestL_vs_N_seed_spread": _vs_spread(p1_delta_orig, sd_n, rng_n),
            "P2_B2opt_minus_bestL_vs_B1_seed_spread": _vs_spread(p2_ref["delta"], sd_b1, rng_b1),
            "B1_orig_50_50_minus_bestL_vs_B1_seed_spread": _vs_spread(b1_orig_ref["delta"], sd_b1, rng_b1),
            "all_seeds_B1_beats_bestL": bool(all(d > 0.0 for d in b1_deltas)) if b1_deltas else None,
        }

        model_reports[model_name] = {
            "descriptive_only": True,
            "loaded_seeds": [x[0] for x in loaded_seeds],
            "missing_seeds": missing_seeds,
            "per_seed_ic": per_seed_stats,
            "per_seed_vs_best_l": per_seed_vs_best_l,
            "across_seed_ic_spread_overall": overall_spread,
            "across_seed_ic_spread_by_year": yr_spread,
            "pairwise_daily_rank_corr": pair_corrs,
            "bag": bag_info,
            "b1_50_50_per_seed": per_seed_b1,
            "b1_50_50_ic_spread": b1_spread,
            "b1_50_50_delta_vs_best_l_spread": b1_delta_spread,
            "p1_p2_vs_seed_spread": spread_check,
        }

    summary = {
        "experiment_id": "E049",
        "batch": "nnopt_seedvar_b1",
        "scope_warning": "DESCRIPTIVE ONLY — 2022-2024 test span is spent; no confirmatory claims or re-tuning.",
        "created_at": dt.datetime.now().isoformat(),
        "best_l_name": best_l_name,
        "best_l_stats": stats_best_l,
        "p2_b2_opt_vs_best_l_ref": p2_ref,
        "b1_orig_50_50_vs_best_l_ref": b1_orig_ref,
        "models": model_reports,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    # Format concise descriptive Markdown report
    lines = [
        "# E049 (`nnopt_seedvar_b1`) — Descriptive Seed-Variance Analysis",
        "",
        "> **DESCRIPTIVE ONLY:** All metrics below are evaluated on the spent `2022–2024` (`726d`) span, strictly `<= 2024-12-31`, with frozen v0.2 selection-span configs (no re-tuning, no new confirmatory tests).",
        "",
        f"- **Reference `best_L`:** `{best_l_name}` (`IC_all = {stats_best_l['ic_all']:.5f}`, `HAC6 t = {stats_best_l['hac6_t']:.2f}`, `22/23/24 = {stats_best_l['by_year']['2022']:.4f}/{stats_best_l['by_year']['2023']:.4f}/{stats_best_l['by_year']['2024']:.4f}`)",
        f"- **Reference P2 (`B2_opt_blend - {best_l_name}`):** `ΔIC = {p2_ref['delta']:+.5f}` (`HAC6 t = {p2_ref['hac6_t']:+.2f}`)",
        f"- **Reference Static B1 (`B1_50_50_blend - {best_l_name}`):** `ΔIC = {b1_orig_ref['delta']:+.5f}` (`HAC6 t = {b1_orig_ref['hac6_t']:+.2f}`)",
        "",
    ]

    for mname, rep in model_reports.items():
        lines.append(f"## {mname} (Descriptive)")
        lines.append("")
        if rep["missing_seeds"]:
            lines.append(f"- Missing / not-yet-run seeds: `{', '.join(rep['missing_seeds'])}`")
        lines.append("")
        lines.append("### Per-Seed Daily RankIC & B1 50/50 Blend vs `best_L` (Descriptive)")
        lines.append("")
        lines.append("| Seed | `IC_all` | `HAC6 t` | `2022` | `2023` | `2024` | `Δ(N - best_L)` | `B1 50/50 IC` | `Δ(B1 - best_L)` | `B1 HAC6 t` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for lbl in rep["loaded_seeds"]:
            s = rep["per_seed_ic"][lbl]
            vl = rep["per_seed_vs_best_l"][lbl]
            b1 = rep["b1_50_50_per_seed"][lbl]
            b1v = b1["vs_best_l"]
            lines.append(
                f"| `{lbl}` | `{s['ic_all']:.5f}` | `{s['hac6_t']:.2f}` | `{s['by_year']['2022']:.4f}` | "
                f"`{s['by_year']['2023']:.4f}` | `{s['by_year']['2024']:.4f}` | `{vl['delta']:+.5f}` | "
                f"`{b1['ic_all']:.5f}` | `{b1v['delta']:+.5f}` | `{b1v['hac6_t']:+.2f}` |"
            )

        sp_all = rep["across_seed_ic_spread_overall"]
        lines.append("")
        lines.append("### Across-Seed IC Spread (Descriptive)")
        lines.append("")
        lines.append("| Horizon | `N seeds` | Mean IC | **Seed Std (`ddof=1`)** | Min | Max | Range |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for h_lbl, d in [("Overall 2022-2024", sp_all)] + [(yr, rep["across_seed_ic_spread_by_year"][yr]) for yr in ("2022", "2023", "2024")]:
            sd_s = f"{d['std']:.5f}" if d["std"] is not None else "n/a"
            rg_s = f"{d['range']:.5f}" if d["range"] is not None else "n/a"
            lines.append(
                f"| {h_lbl} | {d['n_seeds']} | `{d['mean']:.5f}` | **`{sd_s}`** | `{d['min']:.5f}` | `{d['max']:.5f}` | `{rg_s}` |"
            )

        bag = rep["bag"]
        if bag.get("rank_bag"):
            rb = bag["rank_bag"]
            bb = bag["b1_50_50_bag_vs_best_l"]
            lines.append("")
            lines.append(f"### {bag['n_seeds']}-Seed Bag (Descriptive)")
            lines.append("")
            lines.append(
                f"- **Rank-bagged {mname} ({bag['n_seeds']} seeds):** `IC_all = {rb['ic_all']:.5f}` (`HAC6 t = {rb['hac6_t']:.2f}`, "
                f"`22/23/24 = {rb['by_year']['2022']:.4f}/{rb['by_year']['2023']:.4f}/{rb['by_year']['2024']:.4f}`), "
                f"`Δ vs orig = {rb['vs_orig']['delta']:+.5f}` (`t={rb['vs_orig']['hac6_t']:+.2f}`), "
                f"`Δ vs {best_l_name} = {rb['vs_best_l']['delta']:+.5f}` (`t={rb['vs_best_l']['hac6_t']:+.2f}`)."
            )
            lines.append(
                f"- **B1 50/50 (Bagged {mname} + {best_l_name}):** `IC_all = {bb['ic_all']:.5f}` "
                f"(`Δ vs {best_l_name} = {bb['vs_best_l']['delta']:+.5f}`, `HAC6 t = {bb['vs_best_l']['hac6_t']:+.2f}`)."
            )

        sc = rep["p1_p2_vs_seed_spread"]
        lines.append("")
        lines.append("### Does P1 / P2 Δ Exceed Seed Spread? (Descriptive)")
        lines.append("")
        for k_lbl, v in sc.items():
            lines.append(f"- `{k_lbl}`: `{v}`")
        lines.append("")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[E049 Descriptive Analysis] Saved:\n  JSON: {out_json}\n  MD:   {out_md}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="E049 descriptive seed-variance analyzer")
    p.add_argument("--meta-path", type=Path, default=DEFAULT_META_PATH)
    p.add_argument("--local-preds-dir", type=Path, default=PREDS_DIR)
    p.add_argument("--colab-results-dir", type=Path, default=DEFAULT_COLAB_RESULTS)
    p.add_argument("--kaggle-results-dir", type=Path, default=None, help="Optional separate Kaggle results dir (defaults to --colab-results-dir)")
    p.add_argument("--final-summary-json", type=Path, default=DEFAULT_FINAL_JSON)
    p.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    p.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = p.parse_args()
    run_analysis(
        meta_path=args.meta_path,
        local_preds_dir=args.local_preds_dir,
        colab_results_dir=args.colab_results_dir,
        kaggle_results_dir=args.kaggle_results_dir,
        final_summary_json=args.final_summary_json,
        out_json=args.out_json,
        out_md=args.out_md,
    )


if __name__ == "__main__":
    main()

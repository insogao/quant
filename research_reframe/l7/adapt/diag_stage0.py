"""Post-merge Stage 0 diagnostics (descriptive only; no gate re-grading).

- W3: IC by days since regime switch for every arm (3-seed rank ensemble) vs the planted oracle and the
  causal Bayes-filter oracle (re-implemented verbatim from nullmarket/adapt_worlds.py, which does not
  export the daily Bayes IC vector); switch-tracking diagnostics (does the arm's tilt between mom20 and
  rev5 follow the true regime?).
- W7: is the canary failure a pipeline leak or a selection effect? IC of a pure trailing-volatility score
  (no labels, no loss_mask used) on the censored label set.
- W0: number of P2 events found by the detector (P2 null t = 0 means < 2 events -> check never ran).

Appends sections to results/stage0/REPORT_STAGE0.md and writes results/stage0/diag_stage0.json + w3_ic_by_age.png.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from research_reframe.l7.adapt.run_stage0 import (
    GATE_BASE_SEED, SEEDS, _detect_p2_events_on_panel, _rank_average_ensemble,
)
from research_reframe.nullmarket.adapt_worlds import (
    WorldConfig, _cs_zscore, compute_daily_rank_ic_matrix, generate_world_panel,
)

RES = Path(r"D:\quant\research_reframe\l7\adapt\results")
OUT = RES / "stage0"
CKPT_DIRS = {"ADAPT_S": OUT, "ADAPT_M": RES / "stage0_M_colab", "LGBM_89D": OUT, "LGBM_plus": OUT}
ARMS = tuple(CKPT_DIRS)
AGE_BINS = ((1, 5), (6, 10), (11, 20), (21, 40), (41, 999))


def _ens(arm: str, wid: str, p: int, ctx: np.ndarray) -> np.ndarray:
    d = CKPT_DIRS[arm] / "ckpts" / arm
    return _rank_average_ensemble([np.load(d / f"{wid}_p{p}_s{s}.npz")["preds"] for s in SEEDS], ctx)


def _bayes_w3(pan: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Verbatim copy of the W3 Bayes filter in adapt_worlds.generate_world_panel (Step 4)."""
    T, N = pan["T"], pan["N"]
    r_cc, ctx = pan["audit"]["r_cc_hist"], pan["g2_context_mask"]
    y, lm, g1 = pan["y_hold_resid5"], pan["loss_mask"], pan["audit"]["g1_extra_raw"]
    mom = np.zeros((T, N)); rev = np.zeros((T, N))
    for t in range(25, T):
        mom[t] = _cs_zscore(r_cc[t - 19 : t + 1].sum(axis=0), ctx[t])
        rev[t] = -_cs_zscore(r_cc[t - 4 : t + 1].sum(axis=0), ctx[t])
    ic_mom = compute_daily_rank_ic_matrix(mom, y, lm)
    ic_rev = compute_daily_rank_ic_matrix(rev, y, lm)
    p = 0.5
    pp = np.full(T, 0.5); bp = np.zeros((T, N))
    for t in range(T):
        p = 0.98 * p + 0.02 * (1.0 - p)
        g0 = float(g1[t, 0])
        lp = -0.5 * ((g0 - 0.55) / 0.85) ** 2
        ln = -0.5 * ((g0 + 0.55) / 0.85) ** 2
        if t >= 6 and np.isfinite(ic_mom[t - 6]) and np.isfinite(ic_rev[t - 6]):
            dd = float(ic_mom[t - 6] - ic_rev[t - 6])
            lp += -0.5 * ((dd - 0.22) / 0.14) ** 2
            ln += -0.5 * ((dd + 0.22) / 0.14) ** 2
        mx = max(lp, ln)
        num = p * math.exp(lp - mx)
        p = float(np.clip(num / max(num + (1.0 - p) * math.exp(ln - mx), 1e-18), 0.01, 0.99))
        pp[t] = p
        bp[t] = p * mom[t] + (1.0 - p) * rev[t]
    return compute_daily_rank_ic_matrix(bp, y, lm), pp, mom, rev


def _age_since_switch(regime: np.ndarray) -> np.ndarray:
    age = np.zeros(len(regime), dtype=int)
    last = -10_000
    for t in range(len(regime)):
        if t > 0 and regime[t] != regime[t - 1]:
            last = t
        age[t] = t - last if last >= 0 else 10_000
    return age


def w3_diag() -> dict:
    curves = {k: {b: [] for b in AGE_BINS} for k in ("oracle", "bayes", "mom20_only", "rev5_only", *ARMS)}
    regime_ic = {k: {"mom": [], "rev": []} for k in ("oracle", "bayes", "mom20_only", "rev5_only", *ARMS)}
    track = {a: {"corr_tilt_regime": [], "corr_tilt_bayes": [], "tilt_mom": [], "tilt_rev": []} for a in ("bayes", *ARMS)}
    LAGS = tuple(range(0, 81, 5))
    lagscan = {a: {L: [] for L in LAGS} for a in ("bayes", *ARMS)}
    post20 = {k: [] for k in ("oracle", "bayes", *ARMS)}
    per_panel = []
    for p in range(5):
        pan = generate_world_panel(WorldConfig(world_id="W3", panel_idx=p, base_seed=GATE_BASE_SEED))
        T, t_sp = pan["T"], pan["t_split"]
        sl = slice(t_sp, T - 6)
        y, lm, ctx = pan["y_hold_resid5"], pan["loss_mask"], pan["g2_context_mask"]
        reg = pan["audit"]["regime"]
        b_ic, pp, mom, rev = _bayes_w3(pan)
        age = _age_since_switch(reg)[sl]
        rg = reg[sl]
        ics = {
            "oracle": compute_daily_rank_ic_matrix(pan["oracle_score"], y, lm)[sl],
            "bayes": b_ic[sl],
            "mom20_only": compute_daily_rank_ic_matrix(mom, y, lm)[sl],
            "rev5_only": compute_daily_rank_ic_matrix(rev, y, lm)[sl],
        }
        preds = {a: _ens(a, "W3", p, ctx) for a in ARMS}
        for a in ARMS:
            ics[a] = compute_daily_rank_ic_matrix(preds[a], y, lm)[sl]
        # Tilt: rank-corr(pred, mom20) - rank-corr(pred, rev5); context mask only (no labels)
        tilts = {"bayes": (2.0 * pp - 1.0)[sl]}
        for a in ARMS:
            tilts[a] = (compute_daily_rank_ic_matrix(preds[a], mom, ctx) - compute_daily_rank_ic_matrix(preds[a], rev, ctx))[sl]
        for k, v in ics.items():
            for b in AGE_BINS:
                m = (age >= b[0]) & (age <= b[1]) & np.isfinite(v)
                curves[k][b].append(float(np.mean(v[m])) if m.any() else np.nan)
            regime_ic[k]["mom"].append(float(np.nanmean(v[rg > 0])) if (rg > 0).any() else np.nan)
            regime_ic[k]["rev"].append(float(np.nanmean(v[rg < 0])) if (rg < 0).any() else np.nan)
        for a, tv in tilts.items():
            ok = np.isfinite(tv)
            track[a]["corr_tilt_regime"].append(float(np.corrcoef(tv[ok], rg[ok])[0, 1]))
            bb = (2.0 * pp - 1.0)[sl]
            track[a]["corr_tilt_bayes"].append(float(np.corrcoef(tv[ok], bb[ok])[0, 1]) if a != "bayes" else 1.0)
            track[a]["tilt_mom"].append(float(np.nanmean(tv[rg > 0])))
            track[a]["tilt_rev"].append(float(np.nanmean(tv[rg < 0])))
            for L in LAGS:  # corr(tilt_t, regime_{t-L}) over the test window
                rl = reg[t_sp - L : T - 6 - L]
                lagscan[a][L].append(float(np.corrcoef(tv[ok], rl[ok])[0, 1]))
        for k in post20:
            v = ics[k]
            sums = [float(np.nansum(v[sd - t_sp + 1 : min(sd - t_sp + 21, len(v))])) for sd in pan["audit"]["switch_days"]]
            post20[k].append(float(np.mean(sums)) if sums else np.nan)
        per_panel.append({"panel": p, "n_test_switches": len(pan["audit"]["switch_days"]),
                          "n_test_days": int(T - 6 - t_sp), "frac_mom_regime": round(float(np.mean(rg > 0)), 3)})
        del pan
    med = lambda xs: round(float(np.nanmedian(xs)), 4)
    return {
        "per_panel": per_panel,
        "ic_by_days_since_switch": {k: {f"{b[0]}-{b[1] if b[1] < 999 else '+'}": med(v[b]) for b in AGE_BINS} for k, v in curves.items()},
        "ic_by_regime": {k: {r: med(v[r]) for r in ("mom", "rev")} for k, v in regime_ic.items()},
        "switch_tracking": {a: {k: med(v) for k, v in d.items()} for a, d in track.items()},
        "post_switch_ic_sum_20d": {k: med(v) for k, v in post20.items()},
        "tilt_regime_lag_scan": {a: {str(L): med(v) for L, v in d.items()} for a, d in lagscan.items()},
    }


def w7_diag() -> dict:
    rows = []
    for p in range(5):
        pan = generate_world_panel(WorldConfig(world_id="W7", panel_idx=p, base_seed=GATE_BASE_SEED))
        T, t_sp = pan["T"], pan["t_split"]
        sl = slice(t_sp, T - 6)
        y, lm, ctx = pan["y_hold_resid5"], pan["loss_mask"], pan["g2_context_mask"]
        r = pan["audit"]["r_cc_hist"]
        vol = np.zeros_like(r)
        for t in range(20, T):
            vol[t] = r[t - 19 : t + 1].std(axis=0)
        # Same vol score, evaluated on (a) censored labels / loss_mask vs (b) uncensored 5d label rebuilt w/o censoring.
        ic_cens = compute_daily_rank_ic_matrix(vol, y, lm)[sl]
        lgbm = _ens("LGBM_89D", "W7", p, ctx)
        rho_pred_vol = compute_daily_rank_ic_matrix(lgbm, vol, ctx)[sl]
        rows.append({"panel": p, "ic_trailing_vol20_on_censored": round(float(np.nanmean(ic_cens)), 4),
                     "rankcorr_LGBM89D_pred_vs_vol20": round(float(np.nanmean(rho_pred_vol)), 4)})
        del pan
    return {"per_panel": rows,
            "median_ic_vol20": round(float(np.median([x["ic_trailing_vol20_on_censored"] for x in rows])), 4),
            "median_rho_lgbm_vol": round(float(np.median([x["rankcorr_LGBM89D_pred_vs_vol20"] for x in rows])), 4)}


def w0_diag() -> dict:
    ev = []
    for p in range(5):
        pan = generate_world_panel(WorldConfig(world_id="W0", panel_idx=p, base_seed=GATE_BASE_SEED))
        ev.append(len(_detect_p2_events_on_panel(pan)))
        del pan
    return {"n_p2_events_per_panel": ev}


def _plot(w3: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = w3["ic_by_days_since_switch"]
    bins = list(c["oracle"].keys())
    x = np.arange(len(bins))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    style = {"oracle": ("#555", "--"), "bayes": ("#000", "-"), "ADAPT_S": ("#d62728", "-"), "ADAPT_M": ("#ff7f0e", "-"),
             "LGBM_89D": ("#1f77b4", "-"), "LGBM_plus": ("#2ca02c", "-"), "mom20_only": ("#999", ":"), "rev5_only": ("#bbb", ":")}
    for k, (col, ls) in style.items():
        ax.plot(x, [c[k][b] for b in bins], color=col, ls=ls, marker="o", lw=1.8, label=k)
    ax.axhline(0, color="#ccc", lw=0.8)
    ax.set_xticks(x, bins); ax.set_xlabel("days since regime switch"); ax.set_ylabel("daily RankIC (median of 5 panels)")
    ax.set_title("W3 regime-switch world: IC by days since switch")
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.38))
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def _md(w3: dict, w7: dict, w0: dict, budget: list[str]) -> list[str]:
    L = ["", "## 6. W3 Diagnostics (Regime Switch; descriptive, post hoc)", "",
         f"Per panel: {w3['per_panel']}", "",
         "### 6a. IC by days since switch (median of 5 panels, 3-seed ensembles)", "",
         *(["![W3 IC by age](w3_ic_by_age.png)", ""] if w3.get("_png") else [])]
    c = w3["ic_by_days_since_switch"]
    bins = list(c["oracle"].keys())
    L += ["| Series | " + " | ".join(bins) + " | IC in mom regime | IC in rev regime | PostSw20 sum |",
          "|---|" + "---:|" * (len(bins) + 3)]
    for k in c:
        ps = w3["post_switch_ic_sum_20d"].get(k)
        L.append(f"| `{k}` | " + " | ".join(f"{c[k][b]:+.3f}" for b in bins)
                 + f" | {w3['ic_by_regime'][k]['mom']:+.3f} | {w3['ic_by_regime'][k]['rev']:+.3f} | "
                 + (f"{ps:+.2f}" if ps is not None else "—") + " |")
    L += ["", "### 6b. Switch tracking: tilt = rankcorr(pred, mom20) − rankcorr(pred, rev5) (Bayes: 2p−1)", "",
          "| Arm | corr(tilt, true regime) | corr(tilt, Bayes 2p−1) | mean tilt in mom regime | mean tilt in rev regime |",
          "|---|---:|---:|---:|---:|"]
    for a, d in w3["switch_tracking"].items():
        L.append(f"| `{a}` | {d['corr_tilt_regime']:+.3f} | {d['corr_tilt_bayes']:+.3f} | {d['tilt_mom']:+.3f} | {d['tilt_rev']:+.3f} |")
    ls = w3["tilt_regime_lag_scan"]; lg = list(next(iter(ls.values())).keys())
    L += ["", "### 6c. Lag scan: corr(tilt_t, regime_{t−L}) (median of 5 panels; peak lag = how stale the arm's regime view is)", "",
          "| Arm | " + " | ".join(f"L={x}" for x in lg) + " | peak L |", "|---|" + "---:|" * (len(lg) + 1)]
    for a, d in ls.items():
        pk = max(d, key=lambda k: d[k])
        L.append(f"| `{a}` | " + " | ".join(f"{d[x]:+.2f}" for x in lg) + f" | {pk} |")
    L += ["", "## 7. W7 Canary Check (is the failure a leak or a selection effect?)", "",
          f"- W7 has zero planted alpha; labels drop the bottom 25% of 5-day forward returns (loss_mask only).",
          f"- IC of a label-free trailing 20d volatility score on the censored labels: median **{w7['median_ic_vol20']:+.4f}** "
          f"(per panel {[x['ic_trailing_vol20_on_censored'] for x in w7['per_panel']]}).",
          f"- Rank-corr of LGBM_89D predictions with that volatility score: median **{w7['median_rho_lgbm_vol']:+.4f}**.",
          "", "## 8. W0 P2-Machinery Check", "",
          f"- P2 events detected per W0 panel: `{w0['n_p2_events_per_panel']}` (the P2 null t-test needs >= 2 events; with fewer it defaults to pass, t = 0).",
          ""]
    L += budget
    return L


def stage_a_budget() -> list[str]:
    pf = json.loads((RES / "stage0_M_colab" / "profile_gate_2019Q1_M_L4.json").read_text(encoding="utf-8"))
    ep_full = pf["est_sec_per_fusion_epoch"]  # one full-model epoch over 1689 train days (2019Q1 fold)
    ep_g2 = 0.55 * ep_full  # G2-only step cost factor assumed in profile_gate.py (NOT measured)
    val = pf["ms_per_val_day"] / 1000.0 * pf["full_fold_val_days"]
    # Stage A G2-only: 3 G2-pre epochs + 4 head/fusion-equivalent epochs (G2 path only) = 7 G2 epochs; expanding train window,
    # one fold per year 2013..2021 -> mean train length ~ 0.73 x 2019Q1 (linear growth assumption).
    rows = []
    for lbl, n_ep, f_len in (("low (3 G2 epochs, 0.73x len)", 3, 0.73), ("central (7 G2 epochs, 0.73x len)", 7, 0.73),
                             ("high (7 epochs at full-model cost, 1.0x len)", 7, 1.0)):
        per_fold_s = n_ep * (ep_g2 if "full-model" not in lbl else ep_full) * f_len + val
        tot_h = per_fold_s * 9 * 3 / 3600.0
        rows.append(f"| {lbl} | {per_fold_s / 3600:.3f} | {tot_h:.1f} | {tot_h / 2:.1f} |")
    return ["## 9. Stage A Budget Projection (G2-only, rung M, 3 seeds, 9 strided folds 2013–2021, Colab L4)", "",
            f"- Inputs from the L4 profile gate: {ep_full:.1f} s per full-model epoch at 2019Q1 (1689 train days), "
            f"{pf['ms_per_val_day']:.1f} ms/val day, peak VRAM {pf['peak_vram_train_gib']:.2f} GiB of 22.5 GiB.",
            "- **Assumptions (not measured):** G2-only step = 0.55 × full step (factor hard-coded in profile_gate.py); "
            "the training window expands, so the mean fold is ~0.73 × the 2019Q1 length; Stage A epoch count is not fixed in the synthesis yet.",
            "- Packing 2 seeds per L4 fits easily in VRAM, but train GPU utilisation is already 86%, so expect ≤ 1.3× throughput from packing, not 2×.",
            "", "| Scenario | GPU-h / fold-seed | Total GPU-h (27 fold-seeds) | Wall-h on 2 L4s |", "|---|---:|---:|---:|", *rows,
            "", "- Recommendation: run a 30-day G2-only profile on the L4 (~2 min) to replace the 0.55 factor before freezing the budget table.", ""]


def main() -> None:
    w3, w7, w0 = w3_diag(), w7_diag(), w0_diag()
    try:
        _plot(w3, OUT / "w3_ic_by_age.png")
        w3["_png"] = True
    except ImportError:  # matplotlib not installed in .venv; table only
        w3["_png"] = False
    budget = stage_a_budget()
    (OUT / "diag_stage0.json").write_text(json.dumps({"W3": w3, "W7": w7, "W0": w0}, indent=1, default=str), encoding="utf-8")
    rep = OUT / "REPORT_STAGE0.md"
    txt = rep.read_text(encoding="utf-8")
    marker = "\n<!-- DIAG_STAGE0 -->\n"
    txt = txt.split(marker)[0]
    rep.write_text(txt + marker + "\n".join(_md(w3, w7, w0, budget)) + "\n", encoding="utf-8")
    print(json.dumps({"W3": {k: w3[k] for k in ("ic_by_days_since_switch", "ic_by_regime", "switch_tracking", "post_switch_ic_sum_20d")}, "W7": w7, "W0": w0}, indent=1, default=str))


if __name__ == "__main__":
    main()

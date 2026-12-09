"""Analyse the Stage 0 diagnostic round (tuning block only) -> results/diag/diag_summary.json + REPORT_STAGE0_DIAG.md."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from research_reframe.l7.adapt.diag.run_diag import PANELS, SEEDS3, W3_SCHED, out_root
from research_reframe.l7.adapt.diag_stage0 import _age_since_switch, _bayes_w3
from research_reframe.l7.adapt.gate_v2 import TUNING_BASE_SEED, evaluate_w7_v2
from research_reframe.l7.adapt.run_stage0 import _rank_average_ensemble
from research_reframe.nullmarket import adapt_worlds as v1
from research_reframe.nullmarket import adapt_worlds_v2 as v2

ic_fn = v1.compute_daily_rank_ic_matrix
AGE_BINS = ((1, 5), (6, 10), (11, 20), (21, 40), (41, 999))
LAGS = tuple(range(0, 81, 5))
RIDGE_LAM = 1.0  # pre-declared probe ridge penalty on standardised features


def _bin_lbl(b):
    return f"{b[0]}-{b[1]}" if b[1] < 999 else f"{b[0]}+"


def _load(group: str, cfg: str, wid: str, p: int, s: int):
    d = out_root() / "ckpts" / group / cfg
    npz, js = d / f"{wid}_p{p}_s{s}.npz", d / f"{wid}_p{p}_s{s}.json"
    if not (npz.exists() and js.exists()):
        return None, None
    return np.load(npz), json.loads(js.read_text(encoding="utf-8"))


def _panel(wid: str, p: int, gen=v1):
    return gen.generate_world_panel(gen.WorldConfig(world_id=wid, panel_idx=p, base_seed=TUNING_BASE_SEED))


def _ridge(Xtr, ytr, Xte, lam=RIDGE_LAM):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    A1 = np.c_[A, np.ones(len(A))]
    B1 = np.c_[B, np.ones(len(B))]
    reg = lam * np.eye(A1.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(A1.T @ A1 + reg, A1.T @ ytr)
    return B1 @ w


def _r2(y, yh):
    return float(1.0 - ((y - yh) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-12))


def _med(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return round(float(np.median(xs)), 4) if xs else float("nan")


# ---------------------------------------------------------------- W3 (D1 / D2)
def analyse_w3() -> dict:
    cfgs = [f"{r}_{s}" for r in ("S", "M") for s in W3_SCHED]
    series = ["oracle", "bayes", "LGBM_89D", "LGBM_plus", *cfgs]
    acc = {k: {"ic": [], "ratio": [], "post20": [], "age": {b: [] for b in AGE_BINS}, "lag": {L: [] for L in LAGS},
               "tilt_sign_acc_age": {b: [] for b in AGE_BINS}} for k in series}
    probe = {c: {"train_fit_test_acc": [], "test_cv_acc": [], "age": {b: [] for b in AGE_BINS}, "in_sample_acc": []} for c in cfgs}
    base_probe = {k: {"acc": [], "age": {b: [] for b in AGE_BINS}} for k in ("g1slot0_today", "g1slot0_mean10", "bayes_sign")}
    n_have = {c: 0 for c in cfgs}
    for p in PANELS:
        pan = _panel("W3", p)
        T, t_sp, w0 = pan["T"], pan["t_split"], pan["warmup_days"]
        sl = slice(t_sp, T - 6)
        y, lm, ctx = pan["y_hold_resid5"], pan["loss_mask"], pan["g2_context_mask"]
        reg = pan["audit"]["regime"]
        age = _age_since_switch(reg)[sl]
        rg = reg[sl]
        b_ic, pp, mom, rev = _bayes_w3(pan)
        preds = {}
        for arm in ("LGBM_89D", "LGBM_plus"):
            ps = [_load("LGBM", arm, "W3", p, s)[0] for s in SEEDS3]
            if all(z is not None for z in ps):
                preds[arm] = _rank_average_ensemble([z["preds"] for z in ps], ctx)
        caps = {}
        for c in cfgs:
            ps = [_load("W3", c, "W3", p, s)[0] for s in SEEDS3]
            ps = [z for z in ps if z is not None]
            if len(ps) == len(SEEDS3):
                preds[c] = _rank_average_ensemble([z["preds"] for z in ps], ctx)
                caps[c] = [z["c_all"] for z in ps]
                n_have[c] += 1
        ics = {"oracle": ic_fn(pan["oracle_score"], y, lm)[sl], "bayes": b_ic[sl]}
        tilts = {"bayes": (2 * pp - 1)[sl]}
        for k, pr in preds.items():
            ics[k] = ic_fn(pr, y, lm)[sl]
            tilts[k] = (ic_fn(pr, mom, ctx) - ic_fn(pr, rev, ctx))[sl]
        oic = float(np.nanmean(ics["oracle"]))
        for k, v in ics.items():
            a = acc[k]
            a["ic"].append(float(np.nanmean(v)))
            a["ratio"].append(float(np.nanmean(v)) / oic)
            sums = [float(np.nansum(v[sd - t_sp + 1 : min(sd - t_sp + 21, len(v))])) for sd in pan["audit"]["switch_days"]]
            a["post20"].append(float(np.mean(sums)) if sums else np.nan)
            for b in AGE_BINS:
                m = (age >= b[0]) & (age <= b[1]) & np.isfinite(v)
                a["age"][b].append(float(np.mean(v[m])) if m.any() else np.nan)
        for k, tv in tilts.items():
            ok = np.isfinite(tv)
            for L in LAGS:
                rl = reg[t_sp - L : T - 6 - L]
                acc[k]["lag"][L].append(float(np.corrcoef(tv[ok], rl[ok])[0, 1]))
            for b in AGE_BINS:
                m = (age >= b[0]) & (age <= b[1]) & ok
                acc[k]["tilt_sign_acc_age"][b].append(float(np.mean(np.sign(tv[m]) == rg[m])) if m.any() else np.nan)
        # Probes: linear readout of the TRUE regime from c_t (fit on train days, score on test days)
        tr = np.arange(w0, t_sp - 6)
        te = np.arange(t_sp, T - 6)
        for c, clist in caps.items():
            for C in clist:
                okr = np.isfinite(C[tr]).all(1)
                okt = np.isfinite(C[te]).all(1)
                Xtr, ytr = C[tr][okr], reg[tr][okr]
                Xte, yte, age_te = C[te][okt], reg[te][okt], _age_since_switch(reg)[te][okt]
                if len(np.unique(ytr)) < 2:
                    continue
                yh = np.sign(_ridge(Xtr, ytr, Xte))
                probe[c]["train_fit_test_acc"].append(float(np.mean(yh == yte)))
                probe[c]["in_sample_acc"].append(float(np.mean(np.sign(_ridge(Xtr, ytr, Xtr)) == ytr)))
                for b in AGE_BINS:
                    m = (age_te >= b[0]) & (age_te <= b[1])
                    probe[c]["age"][b].append(float(np.mean(yh[m] == yte[m])) if m.any() else np.nan)
                # 5 contiguous-block CV within the test window (upper bound: is regime linearly present at all?)
                folds = np.array_split(np.arange(len(Xte)), 5)
                hit = []
                for f in folds:
                    trm = np.setdiff1d(np.arange(len(Xte)), np.arange(max(0, f[0] - 6), min(len(Xte), f[-1] + 7)))
                    if len(np.unique(yte[trm])) < 2:
                        continue
                    hit.extend(list(np.sign(_ridge(Xte[trm], yte[trm], Xte[f])) == yte[f]))
                probe[c]["test_cv_acc"].append(float(np.mean(hit)) if hit else np.nan)
        g0 = pan["audit"]["g1_extra_raw"][:, 0]
        g10 = np.array([g0[max(0, t - 9) : t + 1].mean() for t in range(T)])
        for k, sc in (("g1slot0_today", g0), ("g1slot0_mean10", g10), ("bayes_sign", 2 * pp - 1)):
            yh = np.sign(sc[te]) if k == "bayes_sign" else np.sign(_ridge(sc[tr][:, None], reg[tr], sc[te][:, None]))
            base_probe[k]["acc"].append(float(np.mean(yh == reg[te])))
            a_te = _age_since_switch(reg)[te]
            for b in AGE_BINS:
                m = (a_te >= b[0]) & (a_te <= b[1])
                base_probe[k]["age"][b].append(float(np.mean(yh[m] == reg[te][m])) if m.any() else np.nan)
        del pan
    out = {"n_panels_complete": n_have, "series": {}}
    for k, a in acc.items():
        if not a["ic"]:
            continue
        lag = {L: _med(v) for L, v in a["lag"].items()} if a["lag"][0] else {}
        out["series"][k] = {
            "ic": _med(a["ic"]), "ic_over_oracle": _med(a["ratio"]), "post_switch_sum20": _med(a["post20"]),
            "ic_by_age": {_bin_lbl(b): _med(v) for b, v in a["age"].items()},
            "lag_scan": {str(L): x for L, x in lag.items()},
            "peak_lag": (max(lag, key=lambda L: lag[L]) if lag else None),
            "corr_lag0": lag.get(0),
            "tilt_sign_acc_by_age": {_bin_lbl(b): _med(v) for b, v in a["tilt_sign_acc_age"].items()} if a["tilt_sign_acc_age"][AGE_BINS[0]] else {},
        }
    out["probe_ct"] = {c: {"train_fit_test_acc": _med(v["train_fit_test_acc"]), "in_sample_acc": _med(v["in_sample_acc"]),
                           "test_block_cv_acc": _med(v["test_cv_acc"]), "acc_by_age": {_bin_lbl(b): _med(x) for b, x in v["age"].items()}}
                       for c, v in probe.items() if v["train_fit_test_acc"]}
    out["probe_baselines"] = {k: {"acc": _med(v["acc"]), "acc_by_age": {_bin_lbl(b): _med(x) for b, x in v["age"].items()}} for k, v in base_probe.items()}
    return out


# ---------------------------------------------------------------- D3
def analyse_d3() -> dict:
    res: dict = {}
    for wid in ("W1", "W2", "W4"):
        rows = {}
        orc = {}
        for p in PANELS:
            orc[p] = _load("LGBM", "LGBM_89D", wid, p, 101)[1]
        for ep in (4, 12, 24):
            for lrm in (0.5, 1.0, 2.0):
                cfg = f"S_ep{ep}_lr{lrm}"
                r, rg2, el = [], [], []
                for p in PANELS:
                    z, m = _load("D3", cfg, wid, p, 101)
                    if m is None:
                        continue
                    r.append(m["ic"] / m["oracle_ic"])
                    el.append(m["elapsed_sec"])
                    pan = None
                    if "preds_g2" in z:
                        pan = pan or _panel(wid, p)
                        sl = slice(pan["t_split"], pan["T"] - 6)
                        rg2.append(float(np.nanmean(ic_fn(z["preds_g2"][sl], pan["y_hold_resid5"][sl], pan["loss_mask"][sl]))) / m["oracle_ic"])
                rows[cfg] = {"n": len(r), "ratio_med": _med(r), "ratio_mean": round(float(np.mean(r)), 4) if r else float("nan"),
                             "g2aux_ratio_med": _med(rg2), "sec_med": _med(el)}
        for arm in ("LGBM_89D", "LGBM_plus"):
            r = [m["ic"] / m["oracle_ic"] for p in PANELS for (_, m) in [_load("LGBM", arm, wid, p, 101)] if m is not None]
            rows[arm] = {"n": len(r), "ratio_med": _med(r), "ratio_mean": round(float(np.mean(r)), 4) if r else float("nan")}
        res[wid] = rows
    return res


# ---------------------------------------------------------------- D4
def analyse_d4() -> dict:
    res: dict = {}
    for var in ("S_monthly", "S_g1only"):
        rat, er, hs, hb, gp, pr_m, pr_c = [], [], [], [], [], [], []
        for p in PANELS:
            pan = None
            for s in SEEDS3:
                z, m = _load("D4", var, "W8", p, s)
                if m is None:
                    continue
                rat.append(m["ic"] / m["oracle_ic"])
                er.append(m["m_effective_rank"])
                hs.append(m.get("slot_entropy_stock"))
                hb.append(m.get("slot_entropy_g1bank"))
                gp.append(m.get("grad_probe"))
                pan = pan or _panel("W8", p)
                T, t_sp, w0, V = pan["T"], pan["t_split"], pan["warmup_days"], pan["V_sw"]
                lead = pan["audit"]["r_cc_hist"][:, :V]
                tr, te = np.arange(w0, t_sp), np.arange(t_sp, T)
                # Fixed-model probe: train-period m_t/c_t come from ONE cold model (causal pass); fit on the first 70% of
                # train days, score on the last 30% after a 6-day gap (test-period m_t come from fine-tuned models -> shift).
                n_tr = len(tr)
                a_idx, b_idx = tr[: int(0.7 * n_tr)], tr[int(0.7 * n_tr) + 6 :]
                for key, store in (("m_all", pr_m), ("c_all", pr_c)):
                    X = z[key].astype(np.float64)
                    oka, okb = np.isfinite(X[a_idx]).all(1), np.isfinite(X[b_idx]).all(1)
                    store.append(_r2(lead[b_idx][okb], _ridge(X[a_idx][oka], lead[a_idx][oka], X[b_idx][okb], lam=10.0)))
        gpv = [g for g in gp if g]
        res[var] = {
            "n_runs": len(rat), "ic_over_oracle_med": _med(rat), "m_eff_rank_med": _med(er),
            "slot_entropy_stock_med": _med(hs), "slot_entropy_g1bank_med": _med(hb),
            "probe_r2_leader_ret_from_m": _med(pr_m), "probe_r2_leader_ret_from_c": _med(pr_c),
            "grad_probe": {
                "any_m_past_requires_grad": any(g["any_m_past_requires_grad"] for g in gpv) if gpv else None,
                "median_m_today_grad_norm": _med([g["median_m_today_grad_norm"] for g in gpv]),
                "max_frac_days_zero_m_today_grad": max((g["frac_days_zero_m_today_grad"] for g in gpv), default=float("nan")),
                "median_comp_param_grad_norm": _med([g["median_comp_param_grad_norm"] for g in gpv]),
                "max_frac_days_zero_comp_grad": max((g["frac_days_zero_comp_grad"] for g in gpv), default=float("nan")),
                "comp_params_reached": f"{min((g['comp_params_reached'] for g in gpv), default=0)}/{gpv[0]['comp_params_total'] if gpv else 0}",
            },
        }
    # Readout of leader returns from raw g1_ind (information available at the input) for reference
    r2_raw = []
    for p in PANELS:
        pan = _panel("W8", p)
        T, t_sp, w0, V = pan["T"], pan["t_split"], pan["warmup_days"], pan["V_sw"]
        lead = pan["audit"]["r_cc_hist"][:, :V]
        X = pan["g1_ind"].reshape(T, -1).astype(np.float64)
        tr = np.arange(w0, t_sp)
        a_idx, b_idx = tr[: int(0.7 * len(tr))], tr[int(0.7 * len(tr)) + 6 :]
        r2_raw.append(_r2(lead[b_idx], _ridge(X[a_idx], lead[a_idx], X[b_idx], lam=10.0)))
    res["probe_r2_leader_ret_from_raw_g1_ind"] = _med(r2_raw)
    for arm in ("LGBM_89D", "LGBM_plus"):
        r = [m["ic"] / m["oracle_ic"] for p in PANELS for (_, m) in [_load("LGBM", arm, "W8", p, 101)] if m is not None]
        res[arm] = {"ic_over_oracle_med": _med(r), "n": len(r)}
    return res


# ---------------------------------------------------------------- W7 v2
def analyse_w7() -> dict:
    from research_reframe.l7.adapt.tests.test_w7_v2 import _leak_industry_survival, _leak_label, _random, _vol20
    rows = []
    for p in PANELS:
        for gen, tag in ((v1, "v1"), (v2, "v2")):
            pan = _panel("W7", p, gen)
            sl = slice(pan["t_split"], pan["T"] - 6)
            y, lm = pan["y_hold_resid5"], pan["loss_mask"]
            ref = _random(pan, 11)
            ic_ref = ic_fn(ref[sl], y[sl], lm[sl])
            row = {"panel": p, "gen": tag}
            for name, sc in (("vol20", _vol20(pan)), ("random", _random(pan, 1)), ("LEAK_industry_survival", _leak_industry_survival(pan)),
                             ("LEAK_label30", _leak_label(pan))):
                v = ic_fn(sc[sl], y[sl], lm[sl])
                ev = evaluate_w7_v2(v, ic_ref)
                row[name] = {"ic": ev["ic_arm"], "passed": ev["passed"]}
            if tag == "v2":
                lg = {}
                for arm in ("LGBM_89D", "LGBM_plus"):
                    z, m = _load("LGBM", arm, "W7v2", p, 101)
                    if z is not None:
                        lg[arm] = ic_fn(z["preds"][sl], y[sl], lm[sl])
                if len(lg) == 2:
                    ev = evaluate_w7_v2(lg["LGBM_plus"], lg["LGBM_89D"])
                    row["LGBM_89D_ic"] = ev["ic_lgbm"]
                    row["LGBM_plus_ic"] = ev["ic_arm"]
                    row["LGBM_plus_vs_89D_passed"] = ev["passed"]
            rows.append(row)
    return {"rows": rows}


def _f(x, fmt="+.3f"):
    try:
        return format(float(x), fmt) if x is not None and np.isfinite(float(x)) else "—"
    except (TypeError, ValueError):
        return str(x)


def write_tables(summ: dict) -> list[str]:
    L: list[str] = []
    w3 = summ["W3"]
    S = w3["series"]
    bins = [_bin_lbl(b) for b in AGE_BINS]
    L += ["## D1/D2. W3 regime switch (tuning panels p0–p4, 3-seed rank ensembles; medians across panels)", "",
          f"Panels complete per config: `{w3['n_panels_complete']}`", "",
          "### Headline per config", "",
          "| Series | IC | IC/oracle | PostSw20 sum | corr(lean, regime) L=0 | peak lag (d) |", "|---|---:|---:|---:|---:|---:|"]
    for k, v in S.items():
        L.append(f"| `{k}` | {_f(v['ic'], '+.4f')} | {_f(v['ic_over_oracle'], '.2f')} | {_f(v['post_switch_sum20'], '+.2f')} | "
                 f"{_f(v['corr_lag0'], '+.2f')} | {v['peak_lag'] if v['peak_lag'] is not None else '—'} |")
    L += ["", "### IC by days since switch", "", "| Series | " + " | ".join(bins) + " |", "|---|" + "---:|" * len(bins)]
    for k, v in S.items():
        L.append(f"| `{k}` | " + " | ".join(_f(v["ic_by_age"][b]) for b in bins) + " |")
    lags = [str(x) for x in LAGS]
    L += ["", "### Lag curve: corr(lean_t, regime_{t−L}), lean = rankcorr(pred, mom20) − rankcorr(pred, rev5); Bayes lean = 2p−1", "",
          "| Series | " + " | ".join(f"L{x}" for x in lags) + " |", "|---|" + "---:|" * len(lags)]
    for k, v in S.items():
        if v["lag_scan"]:
            L.append(f"| `{k}` | " + " | ".join(_f(v["lag_scan"][x], "+.2f") for x in lags) + " |")
    L += ["", "### Is the lean's sign right? sign(lean) == regime, by days since switch", "", "| Series | " + " | ".join(bins) + " |", "|---|" + "---:|" * len(bins)]
    for k, v in S.items():
        if v["tilt_sign_acc_by_age"]:
            L.append(f"| `{k}` | " + " | ".join(_f(v["tilt_sign_acc_by_age"][b], ".2f") for b in bins) + " |")
    L += ["", "### D2 probe: linear (ridge λ=1, standardised) readout of the TRUE regime from c_t", "",
          "Fit on train-period c_t (cold model, causal pass), scored on test days; `test-CV` = 5 contiguous blocks inside the test window "
          "(6-day purge), an upper bound on whether the regime is linearly present at all. Per seed, median across panels×seeds.", "",
          "| c_t source | in-sample acc | train→test acc | test-CV acc | " + " | ".join(bins) + " |", "|---|---:|---:|---:|" + "---:|" * len(bins)]
    for c, v in w3["probe_ct"].items():
        L.append(f"| `{c}` | {_f(v['in_sample_acc'], '.2f')} | {_f(v['train_fit_test_acc'], '.2f')} | {_f(v['test_block_cv_acc'], '.2f')} | "
                 + " | ".join(_f(v["acc_by_age"][b], ".2f") for b in bins) + " |")
    for k, v in w3["probe_baselines"].items():
        L.append(f"| baseline `{k}` | — | {_f(v['acc'], '.2f')} | — | " + " | ".join(_f(v["acc_by_age"][b], ".2f") for b in bins) + " |")
    d3 = summ["D3"]
    L += ["", "## D3. Underfit check (ADAPT_S, monthly schedule, seed 101, tuning p0–p4; median IC/oracle)", "",
          "| World | " + " | ".join(f"ep{e}·lr×{m}" for e in (4, 12, 24) for m in (0.5, 1.0, 2.0)) + " | LGBM_89D | LGBM_plus |",
          "|---|" + "---:|" * 11]
    for wid, rows in d3.items():
        cells = [_f(rows[f"S_ep{e}_lr{m}"]["ratio_med"], ".2f") for e in (4, 12, 24) for m in (0.5, 1.0, 2.0)]
        L.append(f"| `{wid}` | " + " | ".join(cells) + f" | {_f(rows['LGBM_89D']['ratio_med'], '.2f')} | {_f(rows['LGBM_plus']['ratio_med'], '.2f')} |")
    L += ["", "G2 aux-head only (encoder quality, same runs):", "", "| World | " + " | ".join(f"ep{e}·lr×{m}" for e in (4, 12, 24) for m in (0.5, 1.0, 2.0)) + " |", "|---|" + "---:|" * 9]
    for wid, rows in d3.items():
        L.append(f"| `{wid}` | " + " | ".join(_f(rows[f"S_ep{e}_lr{m}"]["g2aux_ratio_med"], ".2f") for e in (4, 12, 24) for m in (0.5, 1.0, 2.0)) + " |")
    L += ["", "Median wall-seconds per fit (3 concurrent workers on the 4060): " + ", ".join(
        f"ep{e}: {_f(d3['W1'][f'S_ep{e}_lr1.0']['sec_med'], '.0f')}s" for e in (4, 12, 24))]
    d4 = summ["D4"]
    L += ["", "## D4. W8 compressor (ADAPT_S, tuning p0–p4 × 3 seeds)", "",
          "| Variant | IC/oracle | m_t eff. rank | slot entropy (stocks) | slot entropy (G1 tokens) | R² leader ret ← m_t | R² leader ret ← c_t |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for var in ("S_monthly", "S_g1only"):
        v = d4[var]
        L.append(f"| `{var}` | {_f(v['ic_over_oracle_med'], '.2f')} | {_f(v['m_eff_rank_med'], '.1f')} | {_f(v['slot_entropy_stock_med'], '.3f')} | "
                 f"{_f(v['slot_entropy_g1bank_med'], '.3f')} | {_f(v['probe_r2_leader_ret_from_m'], '+.3f')} | {_f(v['probe_r2_leader_ret_from_c'], '+.3f')} |")
    L.append(f"| reference: raw `g1_ind` input | — | — | — | — | {_f(d4['probe_r2_leader_ret_from_raw_g1_ind'], '+.3f')} | — |")
    L.append(f"| `LGBM_89D` / `LGBM_plus` | {_f(d4['LGBM_89D']['ic_over_oracle_med'], '.2f')} / {_f(d4['LGBM_plus']['ic_over_oracle_med'], '.2f')} | | | | | |")
    L += ["", "R² probes: ridge (λ=10, standardised) readout of the 12 industry-leader day-t returns, fit on the first 70% of "
          "train days and scored on the last 30% (6-day gap), all from the single cold model's causal pass (fixed model).", ""]
    L += ["", "Gradient probe (after training, fp32, train mode with c_t-dropout disabled, rank loss only, 40 train days per run):", ""]
    for var in ("S_monthly", "S_g1only"):
        L.append(f"- `{var}`: {d4[var]['grad_probe']}")
    L += ["", "## W7 v2. Generator fix (tuning p0–p4; criterion from `gate_v2.evaluate_w7_v2`, reference = random score)", "",
          "| gen | panel | vol20 IC (pass) | random IC (pass) | LEAK industry-survival IC (pass) | LEAK label IC (pass) | LGBM_89D IC | LGBM_plus IC | plus-vs-89D pass |",
          "|---|---:|---|---|---|---|---:|---:|---|"]
    for r in summ["W7v2"]["rows"]:
        c = lambda k: f"{r[k]['ic']:+.4f} ({'P' if r[k]['passed'] else 'F'})"
        L.append(f"| {r['gen']} | {r['panel']} | {c('vol20')} | {c('random')} | {c('LEAK_industry_survival')} | {c('LEAK_label30')} | "
                 f"{_f(r.get('LGBM_89D_ic'), '+.4f')} | {_f(r.get('LGBM_plus_ic'), '+.4f')} | {r.get('LGBM_plus_vs_89D_passed', '—')} |")
    return L


def main() -> None:
    summ = {"tuning_base_seed": TUNING_BASE_SEED, "W3": analyse_w3(), "D3": analyse_d3(), "D4": analyse_d4(), "W7v2": analyse_w7()}
    out = out_root()
    (out / "diag_summary.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")
    (out / "DIAG_TABLES.md").write_text("\n".join(write_tables(summ)) + "\n", encoding="utf-8")
    print("wrote", out / "DIAG_TABLES.md")


if __name__ == "__main__":
    main()

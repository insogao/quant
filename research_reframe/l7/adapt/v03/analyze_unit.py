"""E063 unit-check analysis: U1-U5 per config (3-seed rank ensembles, median across tuning panels p0-p4),
slot diagnostics, ROCKET-style ridge reference, leader-R^2 probes, selection rule, ablation table.

Usage: python -m research_reframe.l7.adapt.v03.analyze_unit --phase cycle1 [--final]
       python -m research_reframe.l7.adapt.v03.analyze_unit --phase ablation
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_reframe.l7.adapt.diag_stage0 import _age_since_switch, _bayes_w3, _cs_zscore  # noqa: F401
from research_reframe.l7.adapt.gate_v2 import TUNING_BASE_SEED, evaluate_w7_v2
from research_reframe.l7.adapt.run_stage0 import _rank_average_ensemble, evaluate_arm_on_world_panel
from research_reframe.l7.adapt.v03.engine_v03 import gather_feats_for_day, group_returns
from research_reframe.l7.adapt.v03.run_unit import (
    ABLATIONS,
    ABLATIONS_V031,
    CYCLES,
    FROZEN_FILE,
    FROZEN_FILE_V031,
    PANELS,
    ROOT,
    SEEDS,
    cfg_hash,
    root_for,
)
from research_reframe.nullmarket import adapt_worlds as v1
from research_reframe.nullmarket import adapt_worlds_v2 as v2

ic_fn = v1.compute_daily_rank_ic_matrix
DIAG = Path(str(ROOT).replace("v03_unit", "diag")) / "ckpts" / "LGBM"
_PANEL_CACHE: dict = {}


def panel(world: str, p: int) -> dict:
    key = (world, p)
    if key not in _PANEL_CACHE:
        gen = v2 if world == "W7v2" else v1
        wid = "W7" if world == "W7v2" else world
        _PANEL_CACHE[key] = gen.generate_world_panel(gen.WorldConfig(world_id=wid, panel_idx=p, base_seed=TUNING_BASE_SEED))
    return _PANEL_CACHE[key]


def _load(d: Path, world: str, p: int, s: int):
    npz, js = d / f"{world}_p{p}_s{s}.npz", d / f"{world}_p{p}_s{s}.json"
    if not (npz.exists() and js.exists()):
        return None, None
    return np.load(npz), json.loads(js.read_text(encoding="utf-8"))


def ens(d: Path, world: str, p: int, seeds=SEEDS):
    zs = [_load(d, world, p, s) for s in seeds]
    if any(z[0] is None for z in zs):
        return None, None
    pan = panel(world, p)
    return _rank_average_ensemble([z[0]["preds"] for z in zs], pan["g2_context_mask"]), zs


def lgbm(arm: str, world: str, p: int, seeds=(101,)):
    for base in (DIAG / arm, ROOT / "lgbm" / arm / "ref"):
        zs = [_load(base, world, p, s)[0] for s in seeds]
        if all(z is not None for z in zs):
            return _rank_average_ensemble([z["preds"] for z in zs], panel(world, p)["g2_context_mask"])
    return None


def _sl(pan):
    return slice(pan["t_split"], pan["T"] - 6)


def ratio(pred, pan) -> float:
    sl = _sl(pan)
    v = ic_fn(pred[sl], pan["y_hold_resid5"][sl], pan["loss_mask"][sl])
    return float(np.nanmean(v)) / pan["audit"]["oracle_ic_test_mean"]


def med(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return round(float(np.median(xs)), 4) if xs else float("nan")


def _ridge(Xa, ya, Xb, lam):
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
    A = np.c_[(Xa - mu) / sd, np.ones(len(Xa))]
    B = np.c_[(Xb - mu) / sd, np.ones(len(Xb))]
    reg = lam * np.eye(A.shape[1])
    reg[-1, -1] = 0
    return B @ np.linalg.solve(A.T @ A + reg, A.T @ ya)


def leader_r2(C: np.ndarray, pan: dict) -> float:
    """Fixed-model probe (cold model's train-period causal pass): ridge lam=10, first 70% of train days -> last 30% (6-day gap)."""
    V = pan["V_sw"]
    lead = pan["audit"]["r_cc_hist"][:, :V]
    tr = np.arange(pan["warmup_days"], pan["t_split"])
    a, b = tr[: int(0.7 * len(tr))], tr[int(0.7 * len(tr)) + 6 :]
    ok_a, ok_b = np.isfinite(C[a]).all(1), np.isfinite(C[b]).all(1)
    if ok_a.sum() < 20 or ok_b.sum() < 5:
        return float("nan")
    yb = lead[b][ok_b]
    yh = _ridge(C[a][ok_a].astype(np.float64), lead[a][ok_a], C[b][ok_b].astype(np.float64), 10.0)
    return float(1 - ((yb - yh) ** 2).sum() / max(((yb - yb.mean(0)) ** 2).sum(), 1e-12))


def rocket_ref(fb: np.ndarray, pan: dict, *, extra_mode: str = "none") -> float:
    """L0 closed-form ridge (lam=1) on the cold model's filter-bank features (+ check-matched context/gather/G3)
    -> per-day z-scored label. Returns IC/oracle (or raw IC for null worlds W0/W7v2)."""
    T, w0, t_sp = pan["T"], pan["warmup_days"], pan["t_split"]
    y, lm = pan["y_hold_resid5"], pan["loss_mask"]
    ind, brd, board = group_returns(pan) if extra_mode == "gather" else (None, None, None)
    ctx_vec = None
    if extra_mode == "w3_truth":
        ctx_vec = pan["audit"]["regime"].astype(np.float64)
    elif extra_mode == "w3_bayes":
        _, pp, _, _ = _bayes_w3(pan)
        ctx_vec = 2.0 * pp - 1.0

    def _feat_day(t: int, m: np.ndarray) -> np.ndarray:
        x = fb[t, m].astype(np.float64)
        if extra_mode == "gather":
            idx = np.flatnonzero(m)
            g = gather_feats_for_day(t, idx, pan, ind, brd, board).astype(np.float64) * 40.0
            x = np.concatenate([x, g], axis=1)
        elif ctx_vec is not None:
            x = np.concatenate([x, x * float(ctx_vec[t])], axis=1)
        elif extra_mode == "g3":
            g3d = pan["g3_session"][t, m].reshape(int(m.sum()), -1).astype(np.float64)
            x = np.concatenate([x, g3d], axis=1)
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    Xs, ys = [], []
    for t in range(w0, t_sp - 6):
        m = lm[t] & np.isfinite(fb[t]).all(1)
        if m.sum() < 10:
            continue
        yt = y[t, m].astype(np.float64)
        Xs.append(_feat_day(t, m))
        ys.append((yt - yt.mean()) / (yt.std() + 1e-9))
    X, Y = np.concatenate(Xs), np.concatenate(ys)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = np.c_[(X - mu) / sd, np.ones(len(X))]
    reg = 1.0 * np.eye(A.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(A.T @ A + reg, A.T @ Y)

    pred = np.full((T, pan["N"]), np.nan)
    for t in range(t_sp, T):
        m = np.isfinite(fb[t]).all(1)
        if m.any():
            xt = _feat_day(t, m)
            pred[t, m] = np.c_[(xt - mu) / sd, np.ones(len(xt))] @ w
    oic = pan["audit"]["oracle_ic_test_mean"]
    if oic and oic > 1e-6:
        return ratio(pred, pan)
    sl = _sl(pan)
    return float(np.nanmean(ic_fn(pred[sl], y[sl], lm[sl])))


def lean_stats(pred, pan):
    from research_reframe.l7.adapt.diag_stage0 import _bayes_w3
    T, t_sp = pan["T"], pan["t_split"]
    sl = _sl(pan)
    y, lm, ctx = pan["y_hold_resid5"], pan["loss_mask"], pan["g2_context_mask"]
    reg = pan["audit"]["regime"]
    b_ic, pp, mom, rev = _bayes_w3(pan)
    lean = (ic_fn(pred, mom, ctx) - ic_fn(pred, rev, ctx))[sl]
    rg = reg[sl]
    ok = np.isfinite(lean)
    corr0 = float(np.corrcoef(lean[ok], rg[ok])[0, 1])
    age = _age_since_switch(reg)[sl]
    m = (age >= 6) & (age <= 10) & ok
    acc610 = float(np.mean(np.sign(lean[m]) == rg[m])) if m.any() else float("nan")
    icv = ic_fn(pred[sl], y[sl], lm[sl])
    sums = [float(np.nansum(icv[sd - t_sp + 1 : min(sd - t_sp + 21, len(icv))])) for sd in pan["audit"]["switch_days"]]
    bsum = pan["audit"]["bayes_oracle_post_switch_sum"] or 0.0
    return {"lean_corr0": corr0, "lean_acc_6_10": acc610, "postsw20": float(np.mean(sums)) if sums else float("nan"), "bayes_sum": bsum}


def slot_summary(zs_list) -> dict:
    keys = ("static_partition_r2", "assignment_turnover_l1", "active_slot_perplexity", "slot_entropy_stocks")
    out = {}
    for k in keys:
        out[k] = med([m["slot_diag"][k] for zs in zs_list for (_, m) in zs if m and "slot_diag" in m])
    out["tau"] = med([m.get("tau") for zs in zs_list for (_, m) in zs if m and "tau" in m])
    return out


# ------------------------------------------------------------------------------------------------------- checks
def analyse_config(phase: str, name: str, final: bool) -> dict:
    base = root_for(phase) / phase / name
    R: dict = {"name": name}
    # U1
    u1 = {}
    for w in ("W1", "W2", "W4"):
        rs, ls, rk = [], [], []
        for p in PANELS:
            e, zs = ens(base / "U1", w, p)
            g = lgbm("LGBM_89D", w, p)
            if e is None or g is None:
                continue
            pan = panel(w, p)
            rs.append(ratio(e, pan))
            ls.append(ratio(g, pan))
            z101 = zs[0][0]
            if "fb_feats" in z101:
                rk.append(rocket_ref(z101["fb_feats"].astype(np.float32), pan))
        u1[w] = {"n": len(rs), "ratio": med(rs), "lgbm89": med(ls), "rocket_ridge": med(rk)}
    floor_ok = all(u1[w]["ratio"] >= 0.70 for w in ("W1", "W2"))
    rel_ok = all(u1[w]["ratio"] >= 0.9 * u1[w]["lgbm89"] for w in u1)
    R["U1"] = {**u1, "pass": bool(floor_ok and rel_ok and all(u1[w]["n"] == 5 for w in u1))}
    # U2 (+ oracle + L0 ridge ceilings)
    st, lg = [], []
    rs, lr = [], []
    rk_plain, rk_truth, rk_bayes = [], [], []
    zsl = []
    for p in PANELS:
        e, zs = ens(base / "U2", "W3", p)
        g = lgbm("LGBM_plus", "W3", p, seeds=SEEDS)
        if e is None or g is None:
            continue
        zsl.append(zs)
        pan = panel("W3", p)
        st.append(lean_stats(e, pan))
        lg.append(lean_stats(g, pan))
        rs.append(ratio(e, pan))
        lr.append(ratio(g, pan))
        if "fb_feats" in zs[0][0]:
            fb = zs[0][0]["fb_feats"].astype(np.float32)
            rk_plain.append(rocket_ref(fb, pan, extra_mode="none"))
            rk_truth.append(rocket_ref(fb, pan, extra_mode="w3_truth"))
            rk_bayes.append(rocket_ref(fb, pan, extra_mode="w3_bayes"))
    if st:
        u2 = {k: med([s[k] for s in st]) for k in st[0]}
        u2l = {k: med([s[k] for s in lg]) for k in lg[0]}
        u2.update({
            "ratio": med(rs), "lgbm_plus_ratio": med(lr), "lgbm_plus": u2l, "n": len(st),
            "l0_ridge_plain": med(rk_plain), "l0_ridge_truth": med(rk_truth), "l0_ridge_bayes": med(rk_bayes),
        })
        u2["pass"] = bool(u2["lean_corr0"] >= 0.5 and u2["ratio"] >= 0.8 * u2["lgbm_plus_ratio"] and u2["lean_acc_6_10"] >= 0.6
                          and u2["postsw20"] >= u2l["postsw20"] and len(st) == 5)
        u2["postsw20_ge_bayes_over_1p5"] = bool(u2["postsw20"] >= u2["bayes_sum"] / 1.5)
        R["U2"] = u2
    for tag in ("U2oracle_truth", "U2oracle_bayes"):
        rs2 = []
        for p in PANELS:
            e, _ = ens(base / tag, "W3", p)
            if e is not None:
                rs2.append(ratio(e, panel("W3", p)))
        if rs2:
            R[tag] = {"ratio": med(rs2), "n": len(rs2)}
    # U3 (+ L0 ridge ceiling on fb + gather)
    u3 = {}
    for row in ("U3A", "U3B", "U3C"):
        rs, l89, r2c, r2ct, rk_g, zs_row = [], [], [], [], [], []
        for p in PANELS:
            e, zs = ens(base / row, "W8", p)
            g = lgbm("LGBM_89D", "W8", p)
            if e is None or g is None:
                continue
            pan = panel("W8", p)
            zs_row.append(zs)
            rs.append(ratio(e, pan))
            l89.append(ratio(g, pan))
            if "fb_feats" in zs[0][0]:
                rk_g.append(rocket_ref(zs[0][0]["fb_feats"].astype(np.float32), pan, extra_mode="gather"))
            for z, _ in zs:
                if "c_t" in z:
                    r2c.append(leader_r2(z["c_t"], pan))
                if "c_tilde" in z:
                    r2ct.append(leader_r2(z["c_tilde"], pan))
        u3[row] = {"n": len(rs), "ratio": med(rs), "lgbm89": med(l89), "l0_ridge_gather": med(rk_g),
                   "leader_r2_c_t": med(r2c), "leader_r2_c_tilde": med(r2ct), "slots": slot_summary(zs_row)}
    if u3.get("U3C", {}).get("n"):
        u3["pass_C"] = bool(u3["U3C"]["ratio"] >= u3["U3C"]["lgbm89"] and u3["U3C"]["n"] == 5)
        u3["pass_B"] = bool(np.isfinite(u3["U3B"]["leader_r2_c_t"]) and u3["U3B"]["leader_r2_c_t"] >= 0.12)
        u3["pass_A"] = bool(u3["U3A"]["ratio"] >= u3["U3A"]["lgbm89"])
        u3["pass"] = bool(u3["pass_C"] and u3["pass_B"])
        u3["predeclared_drop_compressor"] = bool((not u3["pass_B"]) and u3["pass_A"] and u3["pass_C"])
    R["U3"] = u3
    # U4 (+ L0 ridge null IC)
    u4 = {}
    for w in ("W0", "W7v2"):
        npass, ics, rk_u4, n = 0, [], [], 0
        for p in PANELS:
            e, zs = ens(base / "U4", w, p)
            g = lgbm("LGBM_89D", w, p)
            if e is None or g is None:
                continue
            n += 1
            pan = panel(w, p)
            sl = _sl(pan)
            if "fb_feats" in zs[0][0]:
                rk_u4.append(rocket_ref(zs[0][0]["fb_feats"].astype(np.float32), pan, extra_mode="none"))
            if w == "W0":
                r = evaluate_arm_on_world_panel(pan, e, [0.0, 0.0, 0.0], ref_lgbm_preds=g)
                ok = r["passed"]
                ics.append(r["mean_ic"])
            else:
                r = evaluate_w7_v2(ic_fn(e[sl], pan["y_hold_resid5"][sl], pan["loss_mask"][sl]), ic_fn(g[sl], pan["y_hold_resid5"][sl], pan["loss_mask"][sl]))
                ok = r["passed"]
                ics.append(r["ic_arm"])
            npass += int(ok)
        u4[w] = {"n": n, "n_pass": npass, "median_ic": med(ics), "l0_ridge_ic": med(rk_u4), "pass": bool(n == 5 and npass >= 4)}
    u4["pass"] = bool(all(u4[w]["pass"] for w in ("W0", "W7v2")))
    R["U4"] = u4
    # U5 (+ L0 ridge ceiling on fb + g3)
    if final:
        rs, rk_g3 = [], []
        zs9 = []
        for p in PANELS:
            e, zs = ens(base / "U5", "W9", p)
            if e is not None:
                pan = panel("W9", p)
                rs.append(ratio(e, pan))
                zs9.append(zs)
                if "fb_feats" in zs[0][0]:
                    rk_g3.append(rocket_ref(zs[0][0]["fb_feats"].astype(np.float32), pan, extra_mode="g3"))
        g9 = [ratio(lgbm("LGBM_89D", "W9", p), panel("W9", p)) for p in PANELS if lgbm("LGBM_89D", "W9", p) is not None]
        R["U5"] = {"n": len(rs), "ratio": med(rs), "lgbm89": med(g9), "l0_ridge_g3": med(rk_g3), "pass": bool(len(rs) == 5 and med(rs) >= 0.50)}
    checks = ["U1", "U2", "U3", "U4"] + (["U5"] if final else [])
    R["n_checks_passed"] = int(sum(bool(R.get(c, {}).get("pass")) for c in checks))
    core = [R["U1"][w]["ratio"] for w in ("W1", "W2", "W4")] + [R.get("U2", {}).get("ratio"), R["U3"].get("U3C", {}).get("ratio")]
    R["median_ratio_U1_U3"] = med(core)
    return R


def analyse_ablation(phase: str = "ablation") -> dict:
    v031 = phase == "v031_ablation"
    rt = root_for(phase)
    fz = json.loads((FROZEN_FILE_V031 if v031 else FROZEN_FILE).read_text(encoding="utf-8"))
    src = rt / fz["from"] / fz["name"]
    out = {}
    frozen = {}
    for w, chk in (("W1", "U1"), ("W2", "U1"), ("W4", "U1"), ("W3", "U2"), ("W8", "U3C")):
        rs, extra = [], []
        for p in PANELS:
            e, _ = ens(src / chk, w, p)
            if e is None:
                continue
            rs.append(ratio(e, panel(w, p)))
            if w == "W3":
                extra.append(lean_stats(e, panel(w, p))["lean_corr0"])
        frozen[w] = {"n": len(rs), "ratio": med(rs), **({"lean_corr0": med(extra)} if extra else {})}
    out["frozen (" + fz["name"] + ")"] = frozen
    for arm, seeds in (("LGBM_89D", (101,)), ("LGBM_plus", (101,))):
        row = {}
        for w in ("W1", "W2", "W4", "W3", "W8", "W9"):
            rs, extra = [], []
            for p in PANELS:
                g = lgbm(arm, w, p, seeds=SEEDS if (w == "W3" and arm == "LGBM_plus") else seeds)
                if g is None:
                    continue
                rs.append(ratio(g, panel(w, p)))
                if w == "W3":
                    extra.append(lean_stats(g, panel(w, p))["lean_corr0"])
            row[w] = {"n": len(rs), "ratio": med(rs), **({"lean_corr0": med(extra)} if extra else {})}
        out[arm] = row
    for name, _, worlds, stock in (ABLATIONS_V031 if v031 else ABLATIONS):
        base = rt / phase / name / name
        row = {}
        for w in worlds:
            rs, extra = [], []
            for p in PANELS:
                e, zs = ens(base, w, p)
                if e is None:
                    continue
                pan = panel(w, p)
                rs.append(ratio(e, pan))
                if w == "W3":
                    extra.append(lean_stats(e, pan)["lean_corr0"])
            row[w] = {"n": len(rs), "ratio": med(rs), **({"lean_corr0": med(extra)} if extra else {})}
        out[name] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--freeze", action="store_true", help="Freeze top-ranked config to FROZEN_CONFIG.json")
    a = ap.parse_args()
    rt = root_for(a.phase)
    if a.phase in ("ablation", "v031_ablation"):
        res = analyse_ablation(a.phase)
    else:
        res = {e["name"]: analyse_config(a.phase, e["name"], a.final or a.phase == "v031") for e in CYCLES[a.phase]}
        ranked = sorted(res.values(), key=lambda r: (-r["n_checks_passed"], -(r["median_ratio_U1_U3"] if np.isfinite(r["median_ratio_U1_U3"]) else -9)))
        res["_selection"] = {"rule": "n_checks_passed desc, then median IC/oracle over U1-U3 desc",
                             "order": [(r["name"], r["n_checks_passed"], r["median_ratio_U1_U3"]) for r in ranked]}
        if a.freeze:
            winner_name = ranked[0]["name"]
            entry = next(e for e in CYCLES[a.phase] if e["name"] == winner_name)
            fz_doc = {
                "from": a.phase,
                "name": entry["name"],
                "arch": entry["arch"],
                "hp": entry["hp"],
                "config_hash": cfg_hash(entry),
                "selection_order": res["_selection"]["order"],
            }
            fz_path = FROZEN_FILE_V031 if a.phase == "v031" else FROZEN_FILE
            fz_path.write_text(json.dumps(fz_doc, indent=2), encoding="utf-8")
    p = rt / a.phase / f"analysis{'_final' if a.final else ''}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()

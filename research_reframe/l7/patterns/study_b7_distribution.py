"""E070 Amendment B7 (spec `L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md` §9): distribution shape of red-brick swing returns.

Reads `<in-dir>/b7_trades.parquet` + `b7_periodogram.parquet` (written by `export_b7_events.py`, an ops heavy job) and
writes descriptive tables only (B-family look #6):
  0. acceptance: reproduce the B6 V0-tercile anchor (ΔDaily = event − 2c, date-clustered) from the exported table;
  1. per-trade distributions for event / 2c / random-day, per span: quantiles, skew, excess kurtosis, Hartigan dip test,
     Gaussian mixture 1..4 components by BIC, histogram counts + PNG figures (linear + log density);
  2. quantile-difference curve τ = 0.01..0.99 (event − control) with a date-cluster bootstrap 90% band;
  3. conditional distributions (V0 fixed bucket, Top, pos250 tercile, B4 state, L5/W5 causal terciles) and quantile
     regression at τ ∈ {0.1, 0.5, 0.9};
  4. holding-day distribution vs geometric (discrete hazard) and the per-stock Welch dominant brick period (+ stability
     across the two spans vs a shuffled-pairing null).
Light: one process, reads one parquet (~3M rows); runs locally (≤ 4 GB).
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import signal as sp_signal
from scipy import stats as sp_stats

QS = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
TAUS = np.round(np.arange(1, 100) / 100.0, 2)
QR_TAUS = (0.1, 0.5, 0.9)
SPANS = ("discovery", "replication")
SEED = 20261212
HIST_EDGES = np.concatenate([[-np.inf], np.round(np.arange(-0.30, 0.6001, 0.005), 3), [np.inf]])
# B6 anchor (REPORT_B6, V0 causal terciles, ΔDaily event − 2c, bp/d): acceptance of the export
B6_ANCHOR = {"discovery": {1: 4.88, 2: -0.01, 3: -3.01}, "replication": {1: 2.41, 2: -2.48, 3: -3.77}}
ANCHOR_TOL_BP = 0.06


# ---------------------------------------------------------------------------
# pure helpers (unit-tested on synthetic data)
# ---------------------------------------------------------------------------

def clustered_mean_t(x: np.ndarray, cl: np.ndarray) -> dict[str, float]:
    """Mean with cluster-robust SE (CR0 with G/(G-1)), identical in form to common.stats.clustered_se_mean."""
    ok = np.isfinite(x)
    x, cl = x[ok], cl[ok]
    n = len(x)
    if n < 10:
        return {"n": n, "mean": np.nan, "se": np.nan, "t": np.nan, "G": 0}
    m = float(x.mean())
    _, inv = np.unique(cl, return_inverse=True)
    G = int(inv.max()) + 1
    s = np.bincount(inv, weights=x - m)
    se = float(np.sqrt(G / max(G - 1, 1) * np.sum(s ** 2)) / n)
    return {"n": n, "mean": m, "se": se, "t": m / se if se > 0 else np.nan, "G": G}


def shape_stats(x: np.ndarray, *, dip: bool = True, dip_max_n: int = 200_000, seed: int = SEED) -> dict[str, Any]:
    x = x[np.isfinite(x)]
    out: dict[str, Any] = {"n": int(len(x))}
    if len(x) < 20:
        return out
    qv = np.quantile(x, QS)
    out.update({"mean_bp": float(x.mean() * 1e4), "sd_bp": float(x.std(ddof=1) * 1e4), "skew": float(sp_stats.skew(x)),
                "exkurt": float(sp_stats.kurtosis(x)), "share_pos": float((x > 0).mean())})
    out.update({f"q{int(round(q * 100)):02d}_bp": float(v * 1e4) for q, v in zip(QS, qv)})
    if dip:
        import diptest

        xs = x if len(x) <= dip_max_n else np.random.default_rng(seed).choice(x, dip_max_n, replace=False)
        # tiny jitter breaks exact ties (prices on a 0.01 grid) that otherwise inflate the dip statistic
        xs = xs + np.random.default_rng(seed + 1).uniform(-5e-6, 5e-6, len(xs))
        d, p = diptest.diptest(xs)
        out.update({"dip": float(d), "dip_p": float(p), "dip_n": int(len(xs))})
    return out


def gmm_bic(x: np.ndarray, kmax: int = 4, max_n: int = 200_000, seed: int = SEED) -> dict[str, Any]:
    from sklearn.mixture import GaussianMixture

    x = x[np.isfinite(x)]
    if len(x) > max_n:
        x = np.random.default_rng(seed).choice(x, max_n, replace=False)
    X = x.reshape(-1, 1)
    fits = []
    for k in range(1, kmax + 1):
        g = GaussianMixture(n_components=k, covariance_type="full", n_init=3, random_state=seed, max_iter=500).fit(X)
        order = np.argsort(g.means_.ravel())
        fits.append({"k": k, "bic": float(g.bic(X)), "converged": bool(g.converged_),
                     "weights": [float(w) for w in g.weights_[order]], "means_bp": [float(m * 1e4) for m in g.means_.ravel()[order]],
                     "sd_bp": [float(np.sqrt(c) * 1e4) for c in g.covariances_.ravel()[order]]})
    best = min(fits, key=lambda f: f["bic"])
    return {"n_fit": int(len(x)), "best_k": best["k"], "fits": fits}


def hist_counts(x: np.ndarray, edges: np.ndarray = HIST_EDGES) -> np.ndarray:
    return np.histogram(x[np.isfinite(x)], bins=edges)[0]


def _date_groups(dates: np.ndarray) -> list[np.ndarray]:
    _, inv = np.unique(dates, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    cuts = np.flatnonzero(np.diff(inv[order])) + 1
    return np.split(order, cuts)


def quantile_diff_curve(x_ev: np.ndarray, d_ev: np.ndarray, x_ct: np.ndarray, d_ct: np.ndarray, *, taus: np.ndarray = TAUS,
                        n_boot: int = 200, seed: int = SEED) -> dict[str, np.ndarray]:
    """Q_event(τ) − Q_control(τ); 90% band from a bootstrap that resamples entry DATES jointly for both sets
    (event and its control share the entry date, so the resampling respects same-day dependence)."""
    ok_e, ok_c = np.isfinite(x_ev), np.isfinite(x_ct)
    x_ev, d_ev, x_ct, d_ct = x_ev[ok_e], d_ev[ok_e], x_ct[ok_c], d_ct[ok_c]
    point = np.quantile(x_ev, taus) - np.quantile(x_ct, taus)
    ud = np.unique(np.concatenate([d_ev, d_ct]))
    ie, ic = np.searchsorted(ud, d_ev), np.searchsorted(ud, d_ct)
    ge = _date_groups(ie)
    gc_ = _date_groups(ic)
    ke = {int(ie[g[0]]): g for g in ge}
    kc = {int(ic[g[0]]): g for g in gc_}
    empty = np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, len(taus)))
    for b in range(n_boot):
        pick = rng.integers(0, len(ud), len(ud))
        se = np.concatenate([ke.get(int(p), empty) for p in pick])
        sc = np.concatenate([kc.get(int(p), empty) for p in pick])
        boots[b] = np.quantile(x_ev[se], taus) - np.quantile(x_ct[sc], taus)
    return {"tau": taus, "diff": point, "lo90": np.quantile(boots, 0.05, axis=0), "hi90": np.quantile(boots, 0.95, axis=0),
            "q_ev": np.quantile(x_ev, taus), "q_ct": np.quantile(x_ct, taus)}


def hazard_vs_geometric(hold: np.ndarray, kmax: int = 30, cap: int = 60) -> dict[str, Any]:
    """Discrete hazard h(k) = P(H = k | H >= k). A geometric (memoryless) holding time has a constant hazard; the
    reference is the MLE geometric on H >= 1 with the 60-day cap treated as right-censoring."""
    h = hold[np.isfinite(hold)].astype(np.int64)
    h = h[h >= 1]
    n = len(h)
    cens = h >= cap
    p_hat = float((~cens).sum() / h.sum()) if n else np.nan  # censored-geometric MLE: events / total exposure
    ks = np.arange(1, kmax + 1)
    at_risk = np.array([(h >= k).sum() for k in ks], dtype=float)
    ev = np.array([((h == k) & ~cens).sum() for k in ks], dtype=float)
    haz = np.where(at_risk > 0, ev / np.maximum(at_risk, 1), np.nan)
    pmf = np.array([(h == k).mean() for k in ks]) if n else np.full(kmax, np.nan)
    geo = p_hat * (1 - p_hat) ** (ks - 1)
    # chi-square of observed vs geometric counts over k = 1..kmax (+ tail bin), descriptive
    obs = np.append(np.array([(h == k).sum() for k in ks], dtype=float), float((h > kmax).sum()))
    exp_ = np.append(geo * n, n * (1 - p_hat) ** kmax)
    chi2 = float(np.sum((obs - exp_) ** 2 / np.maximum(exp_, 1e-9)))
    return {"n": int(n), "mean": float(h.mean()) if n else np.nan, "median": float(np.median(h)) if n else np.nan,
            "share_capped": float(cens.mean()) if n else np.nan, "p_geo": p_hat, "k": ks.tolist(), "hazard": haz.tolist(),
            "pmf": pmf.tolist(), "pmf_geo": geo.tolist(), "chi2": chi2, "chi2_df": int(kmax - 1),
            "hazard_cv_k1_10": float(np.nanstd(haz[:10]) / np.nanmean(haz[:10])) if n else np.nan}


def welch_dominant_period(x: np.ndarray, *, min_n: int = 250, nperseg: int = 256, pmin: float = 2.0, pmax: float = 128.0) -> dict[str, float]:
    """Dominant period (trading days) of a brick-value series from its Welch periodogram (NaNs dropped, mean removed).
    Peak searched over periods in [pmin, pmax]; `peak_share` = power at the peak / total power in that band."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < min_n or np.nanstd(x) <= 0:
        return {"n_obs": int(len(x)), "dom_period": np.nan, "peak_share": np.nan}
    f, pxx = sp_signal.welch(x, fs=1.0, nperseg=min(nperseg, len(x)), detrend="constant")
    band = (f > 0) & (f >= 1.0 / pmax) & (f <= 1.0 / pmin)
    if not band.any() or pxx[band].sum() <= 0:
        return {"n_obs": int(len(x)), "dom_period": np.nan, "peak_share": np.nan}
    i = int(np.argmax(np.where(band, pxx, -np.inf)))
    return {"n_obs": int(len(x)), "dom_period": float(1.0 / f[i]), "peak_share": float(pxx[i] / pxx[band].sum())}


def period_stability(p1: np.ndarray, p2: np.ndarray, *, tol: float = 0.2, n_null: int = 200, seed: int = SEED) -> dict[str, float]:
    """Per-stock dominant period in span 1 vs span 2: Spearman ρ (log periods) and share within ±tol, vs a null
    that re-pairs stocks at random (what the indicator's own smoothing alone would produce)."""
    ok = np.isfinite(p1) & np.isfinite(p2)
    a, b = np.log(p1[ok]), np.log(p2[ok])
    if len(a) < 20:
        return {"n": int(len(a))}
    rho = float(sp_stats.spearmanr(a, b).statistic)
    within = float(np.mean(np.abs(np.exp(b - a) - 1.0) <= tol))
    rng = np.random.default_rng(seed)
    nw = np.array([np.mean(np.abs(np.exp(rng.permutation(b) - a) - 1.0) <= tol) for _ in range(n_null)])
    return {"n": int(len(a)), "spearman_log": rho, "share_within_tol": within, "null_share_mean": float(nw.mean()),
            "null_share_p95": float(np.quantile(nw, 0.95)), "tol": tol}


COLS = {"event": "#c0392b", "c2c": "#2c7fb8", "rand": "#7f7f7f"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def png_hist(counts: dict[str, np.ndarray], edges: np.ndarray, title: str, path: Path) -> None:
    """Overlaid step density per set: linear (left) and log10 (right) y axis."""
    plt = _plt()
    inner = edges[1:-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, lg in zip(axes, (False, True)):
        for k, c in counts.items():
            d = c[1:-1] / max(c.sum(), 1) / np.diff(inner).mean()
            ax.stairs(d, inner, color=COLS.get(k, "black"), label=k, lw=1.2)
        ax.axvline(0, color="#bbb", ls="--", lw=0.8)
        ax.set_xlabel("swing r_net")
        ax.set_ylabel("density" + (" (log)" if lg else ""))
        if lg:
            ax.set_yscale("log")
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def png_qdiff(q: pl.DataFrame, path: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, sp in zip(axes, SPANS):
        for ctl, col in (("c2c", COLS["c2c"]), ("rand", COLS["rand"])):
            d = q.filter((pl.col("span") == sp) & (pl.col("control") == ctl)).sort("tau")
            ax.plot(d["tau"], d["diff_bp"], color=col, label=f"event - {ctl}")
            ax.fill_between(d["tau"].to_numpy(), d["lo90_bp"].to_numpy(), d["hi90_bp"].to_numpy(), color=col, alpha=0.2)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_title(sp)
        ax.set_xlabel("tau")
        ax.legend()
    axes[0].set_ylabel("Q_event - Q_control (bp)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def png_hazard(hold: dict[str, Any], path: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, sp in zip(axes, SPANS):
        for st in ("event", "c2c", "rand"):
            h = hold.get(f"{sp}|{st}")
            if h and h["n"]:
                ax.plot(h["k"], h["hazard"], marker="o", ms=3, color=COLS[st], label=f"{st} (geo p={h['p_geo']:.3f})")
                ax.axhline(h["p_geo"], color=COLS[st], ls=":", lw=0.8)
        ax.set_title(f"{sp}: hazard P(H=k | H>=k)")
        ax.set_xlabel("holding day k")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def png_period(per: pl.DataFrame, path: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.geomspace(2, 128, 25)
    for sp in SPANS:
        p = per.filter(pl.col("span") == sp)["dom_period"].drop_nulls().drop_nans().to_numpy()
        axes[0].hist(p, bins=bins, histtype="step", label=sp)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("dominant period (trading days)")
    axes[0].legend()
    wide = per.pivot(on="span", index="symbol", values="dom_period")
    if all(s in wide.columns for s in SPANS):
        axes[1].scatter(wide[SPANS[0]], wide[SPANS[1]], s=3, alpha=0.3)
        axes[1].set_xscale("log")
        axes[1].set_yscale("log")
        axes[1].plot([2, 128], [2, 128], color="black", lw=0.6)
        axes[1].set_xlabel(f"{SPANS[0]} period")
        axes[1].set_ylabel(f"{SPANS[1]} period")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def causal_terciles(vals: np.ndarray, n_hist: np.ndarray, dates: list[dt.date]) -> np.ndarray:
    from research_reframe.l7.patterns.study_b5_personality import assign_causal_yearly_terciles

    return assign_causal_yearly_terciles(vals, n_hist, dates)[0]


def quantile_regression(y: np.ndarray, X: np.ndarray, names: list[str], *, taus=QR_TAUS, max_n: int = 150_000, seed: int = SEED) -> dict[str, Any]:
    import statsmodels.api as sm

    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X = y[ok], X[ok]
    if len(y) > max_n:
        idx = np.random.default_rng(seed).choice(len(y), max_n, replace=False)
        y, X = y[idx], X[idx]
    Xc = sm.add_constant(X, has_constant="add")
    out: dict[str, Any] = {"n_fit": int(len(y)), "names": ["const"] + names}
    for tau in taus:
        r = sm.QuantReg(y, Xc).fit(q=tau, max_iter=5000)
        out[f"tau{tau:g}"] = {"coef_bp": [float(c * 1e4) for c in r.params], "se_bp": [float(s * 1e4) for s in r.bse]}
    return out


def robustness_lenses(tr: pl.DataFrame) -> dict[str, Any]:
    is_bse = pl.col("symbol").str.ends_with(".XBSE") | pl.col("symbol").str.ends_with(".BJ") | pl.col("trade_symbol").str.ends_with(".XBSE") | pl.col("trade_symbol").str.ends_with(".BJ")
    lenses = {"ex_pre_bse": ~pl.col("pre_bse") if "pre_bse" in tr.columns else pl.lit(True), "ex_bse": ~is_bse,
              "ex_2024_09_11": ~pl.col("date").is_between(dt.date(2024, 9, 1), dt.date(2024, 11, 30))}
    out: dict[str, Any] = {}
    for name, keep in lenses.items():
        t = tr.filter(keep)
        for sp in SPANS:
            x = {st: _np(t.filter((pl.col("span") == sp) & (pl.col("set") == st)), "r_net") for st in ("event", "c2c", "rand")}
            x = {k: v[np.isfinite(v)] for k, v in x.items()}
            rec: dict[str, Any] = {"n_event": int(len(x["event"])), "n_dropped": int(tr.filter(~keep & (pl.col("span") == sp)).height)}
            for st in ("event", "c2c", "rand"):
                rec[f"{st}_mean_bp"] = float(x[st].mean() * 1e4) if len(x[st]) else None
            for ctl in ("c2c", "rand"):
                if len(x["event"]) >= 20 and len(x[ctl]) >= 20:
                    d = np.quantile(x["event"], (0.05, 0.25, 0.5, 0.75, 0.95)) - np.quantile(x[ctl], (0.05, 0.25, 0.5, 0.75, 0.95))
                    rec[f"qdiff_{ctl}_bp"] = [round(float(v * 1e4), 1) for v in d]
            out[f"{name}|{sp}"] = rec
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def _np(df: pl.DataFrame, c: str) -> np.ndarray:
    return df[c].to_numpy()


def anchor_check(tr: pl.DataFrame) -> dict[str, Any]:
    ev = tr.filter(pl.col("set") == "event").select("event_id", "date", "span", "V0_tercile", "r_net", "hold_days")
    c2 = tr.filter(pl.col("set") == "c2c").select("event_id", pl.col("r_net").alias("r_c"), pl.col("hold_days").alias("h_c"))
    j = ev.join(c2, on="event_id", how="inner")
    dr = (_np(j, "r_net") / np.where(_np(j, "hold_days") > 0, _np(j, "hold_days"), np.nan)) - (_np(j, "r_c") / np.where(_np(j, "h_c") > 0, _np(j, "h_c"), np.nan))
    dts = np.array(j["date"].cast(pl.Int32).to_numpy())
    out: dict[str, Any] = {"cells": {}, "max_abs_dev_bp": 0.0}
    for sp in SPANS:
        for g, ref in B6_ANCHOR[sp].items():
            m = (_np(j, "span") == sp) & (_np(j, "V0_tercile") == g)
            c = clustered_mean_t(dr[m], dts[m])
            v = round(c["mean"] * 1e4, 2)
            out["cells"][f"{sp}_Q{g}"] = {"bp": v, "b6": ref, "t": round(c["t"], 2), "n": c["n"]}
            out["max_abs_dev_bp"] = max(out["max_abs_dev_bp"], abs(v - ref))
    out["pass"] = bool(out["max_abs_dev_bp"] <= ANCHOR_TOL_BP)
    return out


def run(in_dir: Path, out_dir: Path, *, n_boot: int = 200, skip_anchor: bool = False) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pq = in_dir / "b7_trades.parquet"
    tr = pl.read_parquet(pq)
    R: dict[str, Any] = {"input": str(pq), "input_sha256_16": hashlib.sha256(pq.read_bytes()).hexdigest()[:16],
                         "max_date": str(max(tr["date"].max(), tr["trade_date"].max()))}
    assert dt.date.fromisoformat(R["max_date"]) <= dt.date(2024, 12, 31)
    # 0. acceptance
    if not skip_anchor:
        R["anchor"] = anchor_check(tr)
        print(f"[B7] B6 anchor: max |dev| {R['anchor']['max_abs_dev_bp']:.3f} bp -> {'PASS' if R['anchor']['pass'] else 'FAIL'}", flush=True)
        if not R["anchor"]["pass"]:
            (out_dir / "b7_summary.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")
            raise SystemExit("[B7] export does not reproduce the B6 anchor; stop (no distribution outputs).")
    # L5/W5 causal terciles over all events (warm-up included, as in B5)
    ev_all = tr.filter(pl.col("set") == "event").sort("event_id")
    evd = ev_all["date"].to_list()
    nh = _np(ev_all, "n_hist").astype(np.int32)
    terc = pl.DataFrame({"event_id": _np(ev_all, "event_id"), "L5_tercile": causal_terciles(_np(ev_all, "L5"), nh, evd).astype(np.int8),
                         "W5_tercile": causal_terciles(_np(ev_all, "W5"), nh, evd).astype(np.int8)})
    tr = tr.join(terc, on="event_id", how="left").filter(pl.col("span").is_in(SPANS))
    # 1. shapes + GMM + histograms
    R["shape"], R["gmm"] = {}, {}
    hist_rows = []
    for sp in SPANS:
        counts = {}
        for st in ("event", "c2c", "rand"):
            x = _np(tr.filter((pl.col("span") == sp) & (pl.col("set") == st)), "r_net")
            R["shape"][f"{sp}|{st}"] = shape_stats(x)
            R["gmm"][f"{sp}|{st}"] = gmm_bic(x)
            counts[st] = hist_counts(x)
            hist_rows += [{"span": sp, "set": st, "lo": float(HIST_EDGES[i]), "hi": float(HIST_EDGES[i + 1]), "count": int(c)} for i, c in enumerate(counts[st])]
            print(f"[B7] shape {sp}|{st}: n={len(x):,} best_k={R['gmm'][f'{sp}|{st}']['best_k']}", flush=True)
        png_hist(counts, HIST_EDGES, f"B7 swing r_net, {sp}", out_dir / f"b7_hist_{sp}.png")
    pl.DataFrame(hist_rows).write_csv(out_dir / "b7_hist_counts.csv")
    # 2. quantile-difference curves
    qrows = []
    R["qdiff"] = {}
    for sp in SPANS:
        e = tr.filter((pl.col("span") == sp) & (pl.col("set") == "event"))
        for ctl in ("c2c", "rand"):
            c = tr.filter((pl.col("span") == sp) & (pl.col("set") == ctl))
            q = quantile_diff_curve(_np(e, "r_net"), _np(e, "date").astype("datetime64[D]").astype(np.int64),
                                    _np(c, "r_net"), _np(c, "date").astype("datetime64[D]").astype(np.int64), n_boot=n_boot)
            qrows += [{"span": sp, "control": ctl, "tau": float(q["tau"][i]), "q_event_bp": q["q_ev"][i] * 1e4, "q_control_bp": q["q_ct"][i] * 1e4,
                       "diff_bp": q["diff"][i] * 1e4, "lo90_bp": q["lo90"][i] * 1e4, "hi90_bp": q["hi90"][i] * 1e4} for i in range(len(q["tau"]))]
            sel = {f"tau{t:.2f}": round(float(q["diff"][list(np.round(q["tau"], 2)).index(t)] * 1e4), 1) for t in (0.05, 0.25, 0.5, 0.75, 0.95)}
            R["qdiff"][f"{sp}|{ctl}"] = sel
            print(f"[B7] qdiff {sp} vs {ctl}: {sel}", flush=True)
    pl.DataFrame(qrows).write_csv(out_dir / "b7_quantile_diff.csv")
    png_qdiff(pl.DataFrame(qrows), out_dir / "b7_quantile_diff.png")
    # 3. conditional distributions + quantile regression
    attrs = {"V0_fixed": [0, 1, 2, 3], "top": [False, True], "pos250_tercile": [1, 2, 3], "b4_state": [False, True],
             "L5_tercile": [1, 2, 3], "W5_tercile": [1, 2, 3]}
    crow = []
    for sp in SPANS:
        for a, levels in attrs.items():
            for lv in levels:
                for st in ("event", "c2c"):
                    x = _np(tr.filter((pl.col("span") == sp) & (pl.col("set") == st) & (pl.col(a) == lv)), "r_net")
                    s = shape_stats(x, dip=False)
                    crow.append({"span": sp, "attr": a, "level": str(lv), "set": st, **{k: s.get(k) for k in ["n", "mean_bp", "skew"] + [f"q{int(round(q * 100)):02d}_bp" for q in QS]}})
    cond = pl.DataFrame(crow)
    cond.write_csv(out_dir / "b7_conditional.csv")
    # right-tail shift by attribute level: event q90 − c2c q90 (both spans), the §9.5 "stable right-tail mover" check
    R["right_tail"] = {}
    for a, levels in attrs.items():
        for lv in levels:
            v = {}
            for sp in SPANS:
                sub = cond.filter((pl.col("span") == sp) & (pl.col("attr") == a) & (pl.col("level") == str(lv)))
                qe = sub.filter(pl.col("set") == "event")["q90_bp"].to_list()
                qc = sub.filter(pl.col("set") == "c2c")["q90_bp"].to_list()
                v[sp] = round(qe[0] - qc[0], 1) if qe and qc and qe[0] is not None and qc[0] is not None else None
            R["right_tail"][f"{a}={lv}"] = v
    names = ["V0_20_50", "V0_50_100", "V0_ge100", "top", "pos_Q2", "pos_Q3", "b4_state", "L5_Q2", "L5_Q3", "W5_Q2", "W5_Q3"]
    R["qreg"] = {}
    for sp in SPANS:
        e = tr.filter((pl.col("span") == sp) & (pl.col("set") == "event") & (pl.col("V0_fixed") >= 0) & pl.col("pos250_tercile").is_in([1, 2, 3])
                      & pl.col("L5_tercile").is_in([1, 2, 3]) & pl.col("W5_tercile").is_in([1, 2, 3]))
        v0f, pt, l5, w5 = (_np(e, c) for c in ("V0_fixed", "pos250_tercile", "L5_tercile", "W5_tercile"))
        X = np.column_stack([v0f == 1, v0f == 2, v0f == 3, _np(e, "top"), pt == 2, pt == 3, _np(e, "b4_state"), l5 == 2, l5 == 3, w5 == 2, w5 == 3]).astype(float)
        R["qreg"][sp] = quantile_regression(_np(e, "r_net"), X, names)
        print(f"[B7] qreg {sp}: n_fit={R['qreg'][sp]['n_fit']:,}", flush=True)
    # robustness lenses (descriptive, point values): ex pre-BSE rows (N005), ex all BSE, ex event dates 2024-09..11
    R["lenses"] = robustness_lenses(tr)
    # 4. holding days vs geometric + periodogram
    R["hold"] = {f"{sp}|{st}": hazard_vs_geometric(_np(tr.filter((pl.col("span") == sp) & (pl.col("set") == st)), "hold_days"))
                 for sp in SPANS for st in ("event", "c2c", "rand")}
    png_hazard(R["hold"], out_dir / "b7_hold_hazard.png")
    pp = in_dir / "b7_periodogram.parquet"
    if pp.exists():
        per = pl.read_parquet(pp)
        png_period(per, out_dir / "b7_period.png")
        R["period"] = {}
        for sp in SPANS:
            p = _np(per.filter(pl.col("span") == sp), "dom_period")
            p = p[np.isfinite(p)]
            R["period"][sp] = {"n": int(len(p)), **{f"q{int(q * 100):02d}": float(np.quantile(p, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
                               "hist": np.histogram(p, bins=[2, 4, 8, 16, 32, 64, 128.01])[0].tolist()}
        wide = per.pivot(on="span", index="symbol", values="dom_period")
        if all(s in wide.columns for s in SPANS):
            R["period"]["stability"] = period_stability(_np(wide, SPANS[0]).astype(float), _np(wide, SPANS[1]).astype(float))
    (out_dir / "b7_summary.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")
    return R


def main(argv: list[str] | None = None) -> None:
    from research_reframe.l7.patterns.study_b3_swing import OUT_DIR

    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, default=OUT_DIR / "b7")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR / "b7")
    ap.add_argument("--n-boot", type=int, default=200)
    a = ap.parse_args(argv)
    R = run(a.in_dir, a.out_dir, n_boot=a.n_boot)
    from research_reframe.common.logging import append_attempt_record
    from research_reframe.l7.patterns.study_b6_level import ATTEMPTS_PATH

    rec = append_attempt_record({
        "ts": dt.datetime.now().isoformat(timespec="seconds"), "experiment_id": "E070_B7", "family": "E070_PATTERN_EVENTS_B",
        "look_number": 6, "look_type": "descriptive_distribution_shape_sixth_B_look", "window": "2013-04-01..2021-12-31 (+ 2022-01-04..2024-12-31)",
        "input_sha256_16": R["input_sha256_16"], "anchor_max_dev_bp": R.get("anchor", {}).get("max_abs_dev_bp"),
        "gmm_best_k": {k: v["best_k"] for k, v in R["gmm"].items()}, "qdiff": R["qdiff"],
        "note": "E070 Amendment B7 (§9): distribution shape of swing r_net, event vs 2c vs random-day; descriptive only; 6th B look.",
    }, path=ATTEMPTS_PATH)
    print(f"({rec['kind']}) [B7] logged B-family look #6", flush=True)


if __name__ == "__main__":
    main()

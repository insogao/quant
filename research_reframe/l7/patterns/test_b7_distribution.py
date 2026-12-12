"""Synthetic-data tests for the B7 analysis helpers (no market data read)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from research_reframe.l7.patterns import study_b7_distribution as b7


def test_clustered_mean_matches_common_stats():
    from research_reframe.common.stats import clustered_se_mean

    rng = np.random.default_rng(0)
    x = rng.normal(0.001, 0.02, 3000)
    cl = rng.integers(0, 150, 3000)
    a = b7.clustered_mean_t(x, cl)
    b = clustered_se_mean(x, cl)
    assert a["mean"] == pytest.approx(float(b["mean"]))
    assert a["se"] == pytest.approx(float(b["se"]), rel=1e-6)


def test_shape_stats_quantiles_and_dip():
    rng = np.random.default_rng(1)
    uni = rng.normal(0, 0.03, 20000)
    bi = np.concatenate([rng.normal(-0.05, 0.01, 10000), rng.normal(0.05, 0.01, 10000)])
    su, sb = b7.shape_stats(uni), b7.shape_stats(bi)
    assert su["q50_bp"] == pytest.approx(np.median(uni) * 1e4)
    assert su["dip_p"] > 0.05 and sb["dip_p"] < 0.001
    assert abs(su["skew"]) < 0.1 and abs(su["exkurt"]) < 0.15


def test_gmm_bic_picks_two_components():
    rng = np.random.default_rng(2)
    x = np.concatenate([rng.normal(-0.04, 0.01, 6000), rng.normal(0.06, 0.02, 4000)])
    g = b7.gmm_bic(x)
    assert g["best_k"] == 2
    f2 = g["fits"][1]
    assert f2["means_bp"][0] == pytest.approx(-400, abs=20) and f2["means_bp"][1] == pytest.approx(600, abs=30)
    assert f2["weights"][0] == pytest.approx(0.6, abs=0.03)


def test_quantile_diff_curve_locates_right_tail_shift():
    rng = np.random.default_rng(3)
    n = 20000
    d = rng.integers(0, 400, n)
    ctl = rng.normal(0, 0.03, n)
    ev = ctl.copy()
    ev[ev > np.quantile(ev, 0.8)] *= 1.5  # only the right tail moves
    q = b7.quantile_diff_curve(ev, d, ctl, d, n_boot=50)
    i10, i50, i95 = (list(q["tau"]).index(t) for t in (0.10, 0.50, 0.95))
    assert abs(q["diff"][i10]) < 0.002 and abs(q["diff"][i50]) < 0.002 and q["diff"][i95] > 0.015
    assert q["lo90"][i95] > 0 and q["lo90"][i50] <= 0 <= q["hi90"][i50]


def test_hazard_geometric_flat_vs_peaked():
    rng = np.random.default_rng(4)
    geo = np.minimum(rng.geometric(0.2, 50000), 60).astype(float)
    hz = b7.hazard_vs_geometric(geo)
    assert hz["p_geo"] == pytest.approx(0.2, abs=0.005)
    assert hz["hazard_cv_k1_10"] < 0.05
    peaked = np.minimum(np.round(rng.normal(8, 1, 50000)).clip(1), 60)
    hp = b7.hazard_vs_geometric(peaked)
    assert hp["hazard_cv_k1_10"] > 0.5 and hp["chi2"] > 100 * hz["chi2"]


def test_hazard_treats_cap_as_censored():
    h = np.array([60.0] * 50 + [1.0] * 50)
    r = b7.hazard_vs_geometric(h)
    assert r["share_capped"] == 0.5 and r["p_geo"] == pytest.approx(50 / (50 * 60 + 50))


def test_welch_dominant_period_recovers_cycle():
    rng = np.random.default_rng(5)
    t = np.arange(1500)
    x = 40 + 20 * np.sin(2 * np.pi * t / 25) + rng.normal(0, 5, len(t))
    x[rng.choice(len(t), 50, replace=False)] = np.nan
    r = b7.welch_dominant_period(x)
    assert r["dom_period"] == pytest.approx(25, rel=0.1) and r["peak_share"] > 0.1
    assert np.isnan(b7.welch_dominant_period(x[:100])["dom_period"])


def test_period_stability_vs_null():
    rng = np.random.default_rng(6)
    p1 = np.exp(rng.uniform(np.log(4), np.log(100), 500))
    stable = b7.period_stability(p1, p1 * rng.uniform(0.95, 1.05, 500))
    assert stable["share_within_tol"] == 1.0 and stable["null_share_p95"] < 0.3 and stable["spearman_log"] > 0.98
    unstable = b7.period_stability(p1, rng.permutation(p1))
    assert unstable["share_within_tol"] < unstable["null_share_p95"] + 0.05


def test_png_hist_renders(tmp_path):
    rng = np.random.default_rng(7)
    c = {k: b7.hist_counts(rng.normal(0, 0.05, 1000)) for k in ("event", "c2c", "rand")}
    b7.png_hist(c, b7.HIST_EDGES, "t", tmp_path / "h.png")
    assert (tmp_path / "h.png").read_bytes()[1:4] == b"PNG"


def _toy_trades(n_ev: int = 3000, seed: int = 8) -> pl.DataFrame:
    """Long table shaped like export_b7_events output: event rows + c2c rows (same event_id) + rand rows."""
    rng = np.random.default_rng(seed)
    days = [dt.date(2013, 1, 2) + dt.timedelta(days=int(i)) for i in rng.integers(0, 4300, n_ev)]
    span = ["warmup" if d < dt.date(2013, 4, 1) else "discovery" if d <= dt.date(2021, 12, 31) else "replication" for d in days]
    base = pl.DataFrame({"event_id": np.arange(n_ev), "date": days, "symbol": [f"{i % 300:06d}.SZ" for i in range(n_ev)], "span": span,
                         "V0": rng.uniform(0, 150, n_ev), "V0_fixed": rng.integers(0, 4, n_ev).astype(np.int8), "V0_tercile": rng.integers(1, 4, n_ev).astype(np.int8),
                         "pos250": rng.uniform(0, 1, n_ev), "pos250_tercile": rng.integers(1, 4, n_ev).astype(np.int8), "top": rng.random(n_ev) < 0.2,
                         "b4_state": rng.random(n_ev) < 0.5, "L5": rng.normal(0, 1, n_ev), "W5": rng.uniform(0, 1, n_ev), "n_hist": rng.integers(0, 6, n_ev)})
    out = []
    for st, mu in (("event", 0.004), ("c2c", 0.0), ("rand", 0.0)):
        out.append(base.with_columns(pl.lit(st).alias("set"), pl.Series("r_net", rng.normal(mu, 0.05, n_ev)),
                                     pl.Series("hold_days", np.minimum(rng.geometric(0.25, n_ev), 60).astype(float)),
                                     pl.col("date").alias("trade_date"), pl.col("symbol").alias("trade_symbol"), pl.lit(False).alias("pre_bse")))
    return pl.concat(out)


def test_anchor_check_math():
    tr = _toy_trades()
    a = b7.anchor_check(tr)
    ev = tr.filter(pl.col("set") == "event").sort("event_id")
    c2 = tr.filter(pl.col("set") == "c2c").sort("event_id")
    diff = (ev["r_net"] / ev["hold_days"] - c2["r_net"] / c2["hold_days"]).to_numpy()
    m = (ev["span"] == "discovery").to_numpy() & (ev["V0_tercile"] == 1).to_numpy()
    assert a["cells"]["discovery_Q1"]["bp"] == pytest.approx(round(diff[m].mean() * 1e4, 2))
    assert a["pass"] is False  # random toy data cannot hit the B6 anchor


def test_run_end_to_end_on_toy(tmp_path):
    tr = _toy_trades()
    tr.write_parquet(tmp_path / "b7_trades.parquet")
    pl.DataFrame({"symbol": ["a", "a", "b", "b"], "span": ["discovery", "replication"] * 2, "n_obs": [500] * 4,
                  "dom_period": [10.0, 11.0, 30.0, 28.0], "peak_share": [0.2] * 4}).write_parquet(tmp_path / "b7_periodogram.parquet")
    with pytest.raises(SystemExit):
        b7.run(tmp_path, tmp_path / "o", n_boot=10)
    R = b7.run(tmp_path, tmp_path / "o", n_boot=10, skip_anchor=True)
    assert set(R["gmm"]) == {f"{sp}|{st}" for sp in b7.SPANS for st in ("event", "c2c", "rand")}
    assert len(pl.read_csv(tmp_path / "o" / "b7_quantile_diff.csv")) == 2 * 2 * 99
    assert R["qreg"]["discovery"]["names"][0] == "const" and len(R["qreg"]["discovery"]["tau0.9"]["coef_bp"]) == 12
    assert all((tmp_path / "o" / f).exists() for f in ("b7_hist_replication.png", "b7_quantile_diff.png", "b7_hold_hazard.png", "b7_period.png"))
    assert R["period"]["discovery"]["n"] == 2
    assert R["lenses"]["ex_bse|discovery"]["n_dropped"] == 0 and "qdiff_rand_bp" in R["lenses"]["ex_pre_bse|replication"]

"""Unit tests for L7 ROTATION (I084 / E067) using synthetic fixtures.

Covers all §10 & architect-required tests:
1. `load_sw_members` version purity, max_date <= 2024-12-31 guard, and zero cross-version membership;
2. Sector indices: float-mcap weighted on t-1 weights + yearly streaming equivalence;
3. Append-invariance of all event indicators (M, A, Placebo-A, L, P, Acc, T, C, primary_sig);
4. C strict purge (tau + 5 < t) & Beta-Binomial prior estimated ONLY from <= t purged events;
5. P strictly uses t-1 close (perturbing day-t close leaves P[t] bit-identical);
6. Placebo-A construction (mid-ranked 40%-60% disjoint from M);
7. V-auction never fills at open price (fill = 09:31-09:35 VWAP only);
8. Episode-clustered SE, clustered OLS, and Romano-Wolf cluster step-down in `common/stats`;
9. Step 0 counts-only summary (zero returns).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from research_reframe.common.reference import attach_sw_members_pit, load_sw_members
from research_reframe.common.stats import clustered_ols, clustered_se_mean, romano_wolf_cluster_stepdown
from research_reframe.l7.rotation.events import RotationParams, detect_rotation_events, summarize_step0_counts_only
from research_reframe.l7.rotation.sectors import (
    build_sector_indices_from_frame,
    build_sector_indices_streaming,
    compute_v_auction_fill_price,
)


def _make_synthetic_sector_df(n_days: int = 420, n_sectors: int = 12, seed: int = 123) -> pl.DataFrame:
    """Create a realistic synthetic multi-sector daily DataFrame starting 2012-01-04."""
    rng = np.random.default_rng(seed)
    # Generate business-like dates
    dates: list[dt.date] = []
    cur = dt.date(2012, 1, 4)
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += dt.timedelta(days=1)

    rows = []
    mkt_ret = rng.normal(0.0003, 0.010, size=n_days)
    sec_rets = rng.normal(0.0, 0.016, size=(n_days, n_sectors))
    # Inject a strong mainline in sector 0 during days 260..300, then drawdown at 305..315,
    # while sector 5 ignites at low position on day 310!
    sec_rets[260:300, 0] += 0.008
    sec_rets[302:312, 0] -= 0.015
    sec_rets[100:305, 5] -= 0.0015  # put sector 5 in low 250d position
    sec_rets[310, 5] = 0.045        # strong ignition day

    close_idx = np.ones((n_days, n_sectors), dtype=np.float64)
    for t in range(n_days):
        r_tot = mkt_ret[t] + sec_rets[t]
        if t == 0:
            close_idx[t] = 1.0 + r_tot
        else:
            close_idx[t] = close_idx[t - 1] * (1.0 + r_tot)

    amt_base = rng.uniform(5e8, 2e9, size=(n_days, n_sectors))
    amt_base[260:300, 0] *= 2.5
    amt_base[302:312, 0] *= 0.45   # volume drop for A trigger
    amt_base[310, 5] *= 3.0        # volume surge for L trigger

    for t in range(n_days):
        tot_amt = float(np.sum(amt_base[t]))
        for s in range(n_sectors):
            c = float(close_idx[t, s])
            r_exc = float(sec_rets[t, s])
            up_f = 0.85 if r_exc >= 0.025 else (0.55 if r_exc > 0 else 0.35)
            rows.append(
                {
                    "date": dates[t],
                    "sector": f"SW_{s:02d}",
                    "close_idx": c,
                    "high_idx": c * 1.015,
                    "low_idx": c * 0.985,
                    "ret": float(mkt_ret[t] + r_exc),
                    "excess_ret": r_exc,
                    "amount": float(amt_base[t, s]),
                    "amount_share": float(amt_base[t, s] / tot_amt),
                    "up_frac": up_f,
                    "n_constituents": 20,
                }
            )
    return pl.DataFrame(rows)


def test_load_sw_members_version_guard_and_no_cross_version(tmp_path: Path) -> None:
    # 1. Valid SW2014 file with future in_date & out_date past 2024-12-31
    p14 = tmp_path / "sw_member_2014.parquet"
    df14 = pl.DataFrame(
        {
            "symbol": ["000001.XSHE", "000002.XSHE", "000003.XSHE"],
            "l2_code": ["801011.SI", "801012.SI", "801013.SI"],
            "in_date": [dt.date(2014, 1, 1), dt.date(2015, 1, 1), dt.date(2025, 2, 1)],
            "out_date": [dt.date(2018, 6, 1), dt.date(2025, 6, 1), None],
            "sw_version": ["SW2014", "SW2014", "SW2014"],
        }
    )
    df14.write_parquet(p14)

    # Guard: max_date > 2024-12-31 must raise PermissionError
    with pytest.raises(PermissionError):
        load_sw_members("SW2014", max_date=dt.date(2025, 1, 1), path=p14)

    loaded = load_sw_members("2014", max_date=dt.date(2024, 12, 31), path=p14)
    assert loaded.height == 2  # 2025-02-01 entry dropped
    assert set(loaded["sw_version"].to_list()) == {"SW2014"}
    # Future out_date (2025-06-01) must be masked to None
    out_002 = loaded.filter(pl.col("symbol") == "000002.XSHE")["out_date"].to_list()[0]
    assert out_002 is None

    # 2. Cross-version contamination in file must raise ValueError
    p_bad = tmp_path / "sw_mixed.parquet"
    df_bad = df14.with_columns(pl.Series("sw_version", ["SW2014", "SW2021", "SW2014"]))
    df_bad.write_parquet(p_bad)
    with pytest.raises(ValueError, match="Cross-version"):
        load_sw_members("SW2014", max_date=dt.date(2024, 12, 31), path=p_bad)

    # 3. attach_sw_members_pit refuses mismatched version and enforces in_date <= date <= out_date
    panel = pl.DataFrame(
        {
            "symbol": ["000001.XSHE", "000001.XSHE", "000001.XSHE"],
            "date": [dt.date(2013, 12, 31), dt.date(2016, 1, 4), dt.date(2019, 1, 2)],
        }
    )
    with pytest.raises(ValueError, match="Cross-version"):
        attach_sw_members_pit(panel, loaded, version="SW2021", max_date=dt.date(2024, 12, 31))

    att = attach_sw_members_pit(panel, loaded, version="SW2014", max_date=dt.date(2024, 12, 31)).sort("date")
    assert att["l2_code"].to_list() == [None, "801011.SI", None]  # before in_date, active, after out_date


def test_sector_indices_float_mcap_t1_weights_and_streaming(tmp_path: Path) -> None:
    # 2 stocks in 1 sector across year boundary 2014-12-30..2015-01-05
    dates = [dt.date(2014, 12, 30), dt.date(2014, 12, 31), dt.date(2015, 1, 5)]
    stock_rows = []
    # Stock A: close 10 -> 11 (+10%) -> 12.1 (+10%), float_shares=100 (mcap_t0=1000, mcap_t1=1100)
    # Stock B: close 10 -> 10 (0%)   -> 9.0 (-10%),  float_shares=300 (mcap_t0=3000, mcap_t1=3000)
    prices = {"A": [10.0, 11.0, 12.1], "B": [10.0, 10.0, 9.0]}
    for i, d in enumerate(dates):
        for sym in ("A", "B"):
            c = prices[sym][i]
            stock_rows.append({"symbol": sym, "date": d, "open": c, "high": c, "low": c, "close": c, "amount": 1e6, "factor": 1.0})
    stock_df = pl.DataFrame(stock_rows)
    members = pl.DataFrame(
        {
            "symbol": ["A", "B"],
            "l2_code": ["SEC1", "SEC1"],
            "in_date": [dt.date(2014, 1, 1), dt.date(2014, 1, 1)],
            "out_date": [None, None],
            "sw_version": ["SW2014", "SW2014"],
        }
    )
    cap = pl.DataFrame(
        {
            "symbol": ["A", "B"],
            "available_date": [dt.date(2014, 1, 1), dt.date(2014, 1, 1)],
            "float_shares": [100.0, 300.0],
            "total_shares": [100.0, 300.0],
        }
    )
    sec = build_sector_indices_from_frame(stock_df, members, cap, version="SW2014", max_date=dt.date(2024, 12, 31)).sort("date")
    # On 2014-12-31: t-1 weights are A=1000, B=3000 -> ret = (1000*0.10 + 3000*0.0)/4000 = 0.025
    assert abs(sec["ret"].to_list()[0] - 0.025) < 1e-12
    # On 2015-01-05: t-1 weights are A=1100, B=3000 -> ret = (1100*0.10 + 3000*(-0.10))/4100 = -190/4100
    assert abs(sec["ret"].to_list()[1] - (-190.0 / 4100.0)) < 1e-12

    # Streaming across 2 yearly parquet files must match single-frame bit-for-bit
    p14 = tmp_path / "2014.parquet"
    p15 = tmp_path / "2015.parquet"
    stock_df.filter(pl.col("date").dt.year() == 2014).write_parquet(p14)
    stock_df.filter(pl.col("date").dt.year() == 2015).write_parquet(p15)
    sec_stream = build_sector_indices_streaming([p14, p15], members, cap, version="SW2014", max_date=dt.date(2024, 12, 31)).sort("date")
    assert np.allclose(sec["ret"].to_numpy(), sec_stream["ret"].to_numpy(), atol=1e-12)
    assert np.allclose(sec["close_idx"].to_numpy(), sec_stream["close_idx"].to_numpy(), atol=1e-12)


def test_append_invariance() -> None:
    df_long = _make_synthetic_sector_df(n_days=420, n_sectors=10, seed=7)
    dates = df_long["date"].unique().sort().to_list()
    cutoff_d = dates[369]  # first 370 days
    df_short = df_long.filter(pl.col("date") <= pl.lit(cutoff_d))

    params = RotationParams(a_dd=0.06, v_mult=1.5)
    ev_s = detect_rotation_events(df_short, params)
    ev_l = detect_rotation_events(df_long, params)

    T_s = len(ev_s["dates"])
    for key in ("M_mask", "Placebo_M_mask", "A_trig", "A_active", "A_ep_id", "PlA_active", "L_mask", "P_mask", "Acc_mask", "T_excl", "C_avail", "primary_sig", "placebo_sig"):
        assert np.array_equal(ev_s[key], ev_l[key][:T_s]), f"Append-invariance failed on {key}"
    assert np.allclose(ev_s["C_val"], ev_l["C_val"][:T_s], equal_nan=True, atol=1e-12)
    assert np.allclose(ev_s["C_prior_mean"], ev_l["C_prior_mean"][:T_s], equal_nan=True, atol=1e-12)


def test_c_purge_and_causal_prior() -> None:
    df = _make_synthetic_sector_df(n_days=380, n_sectors=10, seed=99)
    params = RotationParams(a_dd=0.06, v_mult=1.5, c_horizon=5)
    ev_base = detect_rotation_events(df, params)

    # Perturb excess_ret on day t_check and day t_check - 2 (inside the 5-day purge window of t_check)
    dates = ev_base["dates"]
    t_check = 350
    d_pert = {dates[t_check], dates[t_check - 2], dates[t_check + 1]}
    df_pert = df.with_columns(
        pl.when(pl.col("date").is_in(list(d_pert)))
        .then(pl.col("excess_ret") + 0.50)
        .otherwise(pl.col("excess_ret"))
        .alias("excess_ret")
    )
    ev_pert = detect_rotation_events(df_pert, params)
    # Neither C_val[t_check] nor C_prior_mean[t_check] may change!
    assert np.allclose(ev_base["C_val"][t_check], ev_pert["C_val"][t_check], atol=1e-12, equal_nan=True)
    assert abs(ev_base["C_prior_mean"][t_check] - ev_pert["C_prior_mean"][t_check]) < 1e-12


def test_p_uses_t_minus_1_close_only() -> None:
    df = _make_synthetic_sector_df(n_days=340, n_sectors=8, seed=11)
    params = RotationParams()
    ev_base = detect_rotation_events(df, params)
    t_test = 300
    d_test = ev_base["dates"][t_test]

    # Spike close_idx on day t_test by +50% -> P_mask[t_test] must remain bit-identical!
    df_spike = df.with_columns(
        pl.when(pl.col("date") == pl.lit(d_test))
        .then(pl.col("close_idx") * 1.50)
        .otherwise(pl.col("close_idx"))
        .alias("close_idx")
    )
    ev_spike = detect_rotation_events(df_spike, params)
    assert np.array_equal(ev_base["P_mask"][t_test], ev_spike["P_mask"][t_test])


def test_placebo_a_construction() -> None:
    df = _make_synthetic_sector_df(n_days=380, n_sectors=12, seed=42)
    ev = detect_rotation_events(df, RotationParams(a_dd=0.06, v_mult=1.5))
    # Placebo-M must NEVER overlap with top-3 M on any day
    assert not np.any(ev["M_mask"] & ev["Placebo_M_mask"])
    assert ev["Placebo_M_mask"].sum() > 0


def test_v_auction_never_fills_at_open() -> None:
    bars = pl.DataFrame(
        {
            "minute": ["09:25", "09:30", "09:31", "09:32", "09:33", "09:34", "09:35", "09:36"],
            "close": [5.00, 5.00, 10.0, 10.2, 10.4, 10.6, 10.8, 20.0],
            "volume": [1000.0, 1000.0, 100.0, 100.0, 100.0, 100.0, 100.0, 5000.0],
            "amount": [5000.0, 5000.0, 1000.0, 1020.0, 1040.0, 1060.0, 1080.0, 100000.0],
        }
    )
    px = compute_v_auction_fill_price(bars)
    # Exact 09:31-09:35 VWAP = (1000+1020+1040+1060+1080)/500 = 10.40 (open 5.00 and 09:36 20.00 ignored!)
    assert abs(px - 10.40) < 1e-12

    with pytest.raises(ValueError, match="forbids"):
        compute_v_auction_fill_price(bars, fill_mode="open")


def test_clustered_se_ols_and_romano_wolf() -> None:
    rng = np.random.default_rng(2026)
    G, m = 30, 5
    clusters = np.repeat(np.arange(G), m)
    cluster_eff = rng.normal(0.01, 0.02, size=G)
    y = np.repeat(cluster_eff, m) + rng.normal(0.0, 0.005, size=G * m)

    st = clustered_se_mean(y, clusters, one_sided_positive=True)
    naive_se = float(np.std(y, ddof=1) / np.sqrt(len(y)))
    # Positive intra-cluster correlation -> clustered SE must exceed naive SE
    assert st["se"] > naive_se * 1.5
    assert st["n_clusters"] == G
    assert st["mde_80"] > 0.0

    X = rng.normal(0.0, 1.0, size=(G * m, 2))
    ols = clustered_ols(y, X, clusters)
    assert ols["coef"].shape == (3,)
    assert ols["n_clusters"] == G

    # Romano-Wolf across K=9 hypotheses: rw_p >= raw_p and bounded in [0, 1]
    mat = np.vstack([y + 0.002 * k for k in range(9)])
    rw = romano_wolf_cluster_stepdown(mat, clusters, n_boot=300, seed=7)
    assert np.all(rw["rw_p"] >= rw["raw_p"] - 1e-12)
    assert np.all((rw["rw_p"] >= 0.0) & (rw["rw_p"] <= 1.0))


def test_step0_counts_only_no_returns() -> None:
    df = _make_synthetic_sector_df(n_days=420, n_sectors=12, seed=7)
    ev = detect_rotation_events(df, RotationParams(a_dd=0.06, v_mult=1.5))
    s0 = summarize_step0_counts_only(ev, start_date=dt.date(2013, 1, 1), end_date=dt.date(2021, 12, 31))
    assert "independent_A_episodes" in s0 and "mde80_5d_excess_est_pct" in s0
    # Strictly no return/outcome metric keys
    forbidden = {"mean_return", "log_growth", "sharpe", "cagr", "excess_return"}
    assert not (forbidden & set(s0.keys()))


def _build_real_2015_sector(source: str) -> pl.DataFrame | None:
    """Real 2015-01 sector frame built from one daily source (None when the local inputs are missing).

    SPEC_DAILY_V2_READERS_v1 §2.3: the path comes from `daily_year_path` and the adjustment factors are passed
    explicitly, so legacy (`data_quark/daily`) and v2 (`datahub/stock/1d`) must produce identical output.
    """
    from research_reframe.common import reference as ref
    from research_reframe.common.daily_source import daily_year_path, load_adj_factors

    p_1d = daily_year_path(2015, source)
    p_sw = ref.REFERENCE_DIR / "sw_member_2014.parquet"
    if not (p_1d.exists() and p_sw.exists()):
        return None
    members = ref.load_sw_members("SW2014", max_date=dt.date(2021, 12, 31))
    cap = ref.load_share_capital(max_date="2025-01-01")
    return build_sector_indices_streaming(
        [p_1d], members, cap, version="SW2014", sector_col="l2_code", max_date=dt.date(2015, 1, 31),
        adj_df=load_adj_factors(source=source, max_date=dt.date(2015, 1, 31)),
    )


@pytest.mark.parametrize("source", ["legacy", "v2"])
def test_real_1d_schema_ts_and_adj_factor_sample(source: str) -> None:
    """F06 + F26: Verify streaming sector builder on a real <= 2024 1d parquet from each daily source
    with ts->date conversion (2015-01-05 anchor), causal adj_factor join, and R005 SW2014."""
    sec = _build_real_2015_sector(source)
    if sec is None:
        pytest.skip(f"Real 1d 2015 parquet (source={source}) or R005 sw_member_2014.parquet not present")
    assert sec.height > 0
    # 2015-01-05 is the first bar of 2015.parquet -> first t-1 weighted return is 2015-01-06
    assert sec["date"].min() == dt.date(2015, 1, 6)
    assert sec["date"].max() <= dt.date(2015, 1, 31)
    assert sec["ret"].is_finite().all()


def test_daily_source_legacy_and_v2_sector_outputs_equal() -> None:
    """SPEC_DAILY_V2_READERS_v1 §2.3: one schema, one result across both daily layouts.

    Deviation from the spec's literal `frame.equals` (reported to L8): `build_sector_indices_streaming`
    aggregates with `pl.col("ret").mean()` inside `group_by`, and that float summation order is not
    process-stable — two runs of the SAME code on the SAME files already differ by <= 8.9e-16 (measured on
    2011-2013 at `POLARS_MAX_THREADS=1`). The check is therefore: identical keys/schema, every non-float
    column exactly equal, and `max|delta| <= 1e-12` on float columns.
    """
    lg = _build_real_2015_sector("legacy")
    v2 = _build_real_2015_sector("v2")
    if lg is None or v2 is None:
        pytest.skip("Both legacy and v2 2015 daily parquets required for the cross-source equality check")
    assert lg.columns == v2.columns
    a, b = lg.sort(["sector", "date"]), v2.sort(["sector", "date"])
    assert a.height == b.height
    assert a["date"].equals(b["date"]) and a["sector"].equals(b["sector"])
    float_cols = {c for c, t in zip(a.columns, a.dtypes) if t in (pl.Float32, pl.Float64)}
    for c in a.columns:
        if c in float_cols:
            d = (a[c] - b[c]).abs().max()
            assert d is None or float(d) <= 1e-12, f"{c}: max|delta|={d}"
        else:
            assert a[c].equals(b[c]), f"{c} differs"


def test_adj_path_explicit_missing_raises(tmp_path: Path) -> None:
    """SPEC §2.1: an explicitly passed `adj_path` never falls back silently (F06 fail-closed)."""
    with pytest.raises(FileNotFoundError):
        build_sector_indices_streaming(
            [], pl.DataFrame(), pl.DataFrame(), version="SW2014", adj_path=tmp_path / "nope" / "all.parquet"
        )


def test_adj_df_and_adj_path_together_raise() -> None:
    """SPEC v2 §7: `adj_df` supersedes `adj_path`; passing both is a programming error, not a silent choice."""
    df = pl.DataFrame({"symbol": ["000001.XSHE"], "date": [dt.date(2015, 1, 5)], "factor": [1.0]})
    with pytest.raises(ValueError):
        build_sector_indices_streaming(
            [], pl.DataFrame(), pl.DataFrame(), version="SW2014", adj_df=df, adj_path=Path("all.parquet")
        )


def test_adj_df_requires_event_columns() -> None:
    """The `adj_df` contract is (symbol, date, factor) — anything else must fail loudly, not by as-of drift."""
    bad = pl.DataFrame({"symbol": ["000001.XSHE"], "d": [dt.date(2015, 1, 5)], "hfq_factor": [1.0]})
    with pytest.raises(ValueError):
        build_sector_indices_streaming([], pl.DataFrame(), pl.DataFrame(), version="SW2014", adj_df=bad)


def test_thin_sector_eligibility_rule_min_10_constituents() -> None:
    """§12 Step 0 Amendment: sectors with < 10 valid t-1 float-mcap constituents are excluded from M and L."""
    df = _make_synthetic_sector_df(n_days=340, n_sectors=10, seed=11)
    # Make sector SW_00 and SW_05 thin (n_constituents = 5 < 10)
    df_thin = df.with_columns(
        pl.when(pl.col("sector").is_in(["SW_00", "SW_05"]))
        .then(pl.lit(5))
        .otherwise(pl.lit(20))
        .alias("n_constituents")
    )
    ev = detect_rotation_events(df_thin, RotationParams(a_dd=0.06, v_mult=1.5, min_constituents=10))
    idx_0 = ev["sectors"].index("SW_00")
    idx_5 = ev["sectors"].index("SW_05")
    assert not ev["M_mask"][:, idx_0].any()
    assert not ev["L_mask"][:, idx_0].any()
    assert not ev["M_mask"][:, idx_5].any()
    assert not ev["L_mask"][:, idx_5].any()


# ---------------------------------------------------------------------------
# v0.4 Unit Tests (§4 item 2)
# ---------------------------------------------------------------------------

def test_v04_append_invariance_of_relative_A_link_and_beta_hat() -> None:
    """v0.4 §4.2: Relative-drawdown A, flow-linkage link_{s,m}, and rolling 120d beta_hat must be append-invariant."""
    from research_reframe.l7.rotation.events import compute_flow_linkage
    from research_reframe.l7.rotation.sectors import build_sector_indices_from_frame

    # 1. Build a 220-day synthetic multi-stock panel -> test rolling 120d beta_hat append-invariance
    rng = np.random.default_rng(31)
    n_days = 220
    dates = [dt.date(2019, 1, 2) + dt.timedelta(days=i) for i in range(n_days)]
    syms = [f"S{k:02d}" for k in range(12)]
    sec_map = {s: f"SEC_{k % 3}" for k, s in enumerate(syms)}
    rows = []
    for k, s in enumerate(syms):
        px = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=n_days)))
        for t, d in enumerate(dates):
            rows.append({
                "symbol": s, "date": d,
                "open": float(px[t]), "high": float(px[t] * 1.01), "low": float(px[t] * 0.99),
                "close": float(px[t]), "amount": float(1e7 * rng.uniform(0.5, 2.0)), "factor": 1.0,
            })
    bars_full = pl.DataFrame(rows)
    members = pl.DataFrame({
        "symbol": syms,
        "l2_code": [sec_map[s] for s in syms],
        "in_date": [dt.date(2018, 1, 1)] * len(syms),
        "out_date": [None] * len(syms),
        "sw_version": ["SW2014"] * len(syms),
    }).with_columns(pl.col("out_date").cast(pl.Date))
    cap = pl.DataFrame({
        "symbol": syms,
        "ann_date": [dt.date(2018, 1, 1)] * len(syms),
        "available_date": [dt.date(2018, 1, 1)] * len(syms),
        "float_shares": [1e7] * len(syms),
        "total_shares": [1e7] * len(syms),
    })

    cut_d = dates[170]
    sec_short = build_sector_indices_from_frame(
        bars_full.filter(pl.col("date") <= cut_d), members, cap, version="SW2014", max_date=dt.date(2021, 12, 31)
    )
    sec_long = build_sector_indices_from_frame(
        bars_full, members, cap, version="SW2014", max_date=dt.date(2021, 12, 31)
    )
    s_short = sec_short.sort(["sector", "date"])
    s_long_cut = sec_long.filter(pl.col("date") <= cut_d).sort(["sector", "date"])
    b1 = s_short["beta_hat"].to_numpy()
    b2 = s_long_cut["beta_hat"].to_numpy()
    ok = np.isfinite(b1) & np.isfinite(b2)
    assert ok.sum() > 50
    assert np.allclose(b1[ok], b2[ok], atol=1e-12, rtol=1e-12), "beta_hat drifted on future append!"

    # 2. Relative-drawdown A and link_{s,m} append-invariance
    df_ev = _make_synthetic_sector_df(n_days=340, n_sectors=10, seed=42)
    cut_ev = df_ev["date"].unique().sort().to_list()[280]
    p = RotationParams(a_dd=0.06, v_mult=1.5, min_constituents=10, signal_start_date=dt.date(2014, 3, 3))
    ev_s = detect_rotation_events(df_ev.filter(pl.col("date") <= cut_ev), p)
    ev_l = detect_rotation_events(df_ev, p)
    n_s = len(ev_s["dates"])
    assert np.array_equal(ev_s["A_active"], ev_l["A_active"][:n_s])
    assert np.array_equal(ev_s["super_ep_id"], ev_l["super_ep_id"][:n_s])

    lk_s, _ = compute_flow_linkage(ev_s["amt_share"], ev_s["A_active"])
    lk_l, _ = compute_flow_linkage(ev_l["amt_share"], ev_l["A_active"])
    ok_lk = np.isfinite(lk_s) & np.isfinite(lk_l[:n_s])
    assert ok_lk.sum() > 0
    assert np.allclose(lk_s[ok_lk], lk_l[:n_s][ok_lk], atol=1e-12, rtol=1e-12)


def test_v04_link_uses_strictly_t_minus_1_only() -> None:
    """v0.4 §4.2: Poisoning amt_share on day t (for the non-M candidate s) or > t must NOT alter link_{s,m}(t)."""
    from research_reframe.l7.rotation.events import compute_flow_linkage

    rng = np.random.default_rng(77)
    T, S = 120, 4
    amt_share = rng.uniform(0.05, 0.30, size=(T, S))
    A_active = np.zeros((T, S), dtype=bool)
    A_active[100, 0] = True  # mainline m=0 active on t=100

    lk_clean, m_clean = compute_flow_linkage(amt_share, A_active, window=250, min_periods=60)
    assert m_clean[100, 1] == 0 and np.isfinite(lk_clean[100, 1])

    # Poison day t=100 for sector s=1 and ALL days > 100 for ALL sectors
    amt_pois = amt_share.copy()
    amt_pois[100, 1] = 999.0
    amt_pois[101:, :] = -999.0
    lk_pois, _ = compute_flow_linkage(amt_pois, A_active, window=250, min_periods=60)
    assert lk_clean[100, 1] == lk_pois[100, 1], "link_{s,m}(t) leaked day t or > t data!"


def test_v04_exclusions_self_rebound_repeat_5d_and_right_boundary() -> None:
    """v0.4 §1.3 & §4.2: verify self-rebound, 5-day repeat-launch cooldown, and right-boundary exclusions."""
    from research_reframe.l7.rotation.events import apply_v04_exclusions

    T, S = 25, 3
    dates = [dt.date(2021, 11, 10) + dt.timedelta(days=i) for i in range(T)]
    end_d = dates[20]  # right boundary -> t + 6 <= 20 means t <= 14 allowed; t >= 15 excluded
    L = np.zeros((T, S), dtype=bool)
    A = np.zeros((T, S), dtype=bool)

    # 1. Self-rebound: t=5, sector 0 is ONLY active A sector and triggers L -> excluded
    A[5, 0] = True
    L[5, 0] = True
    # 2. Multi-A day: t=6, sectors 0 and 1 BOTH active A, sector 0 triggers L -> NOT sole active A, kept
    A[6, 0] = True
    A[6, 1] = True
    L[6, 0] = True
    # 3. 5-day repeat launch on sector 2: fires at t=3 (kept), t=5 (gap 2 <= 5, excl), t=8 (gap 5 <= 5, excl), t=9 (gap 6 > 5, kept)
    L[3, 2] = True
    L[5, 2] = True
    L[8, 2] = True
    L[9, 2] = True
    # 4. Right boundary: t=16 (16 + 6 = 22 > 20) -> excluded
    L[16, 1] = True

    elig, st = apply_v04_exclusions(
        L, A, dates, start_date=dates[0], end_date=end_d, repeat_cooldown_days=5, right_boundary_days=6
    )
    assert not elig[5, 0] and st["excl_self_rebound"] == 1
    assert elig[6, 0]
    assert elig[3, 2] and (not elig[5, 2]) and (not elig[8, 2]) and elig[9, 2]
    assert st["excl_repeat_5d"] == 2
    assert not elig[16, 1] and st["excl_right_boundary"] == 1
    assert st["kept_events"] == 3


def test_v04_wild_cluster_bootstrap_coverage_and_power() -> None:
    """v0.4 §4.2: Rademacher WCR bootstrap achieves calibrated Type-I error (~5%) under null and rejects under signal."""
    from research_reframe.common.stats import wild_cluster_bootstrap_ols

    rng = np.random.default_rng(2026)
    G, m = 40, 8
    N = G * m
    clusters = np.repeat(np.arange(G), m)

    # 1. Null calibration over 80 Monte Carlo draws (one-sided alpha=0.05 -> expect ~2..9 false rejections out of 80)
    rej = 0
    for rep in range(80):
        x_treat = np.repeat(rng.integers(0, 2, size=G).astype(np.float64), m)
        if x_treat.sum() == 0 or x_treat.sum() == N:
            continue
        x_ctrl = rng.standard_normal(N)
        u_g = np.repeat(rng.normal(0.0, 1.0, size=G), m)
        eps = rng.normal(0.0, 1.0, size=N)
        y = 0.5 * x_ctrl + u_g + eps  # true beta_treat = 0
        X = np.column_stack([np.ones(N), x_treat, x_ctrl])
        res = wild_cluster_bootstrap_ols(y, X, clusters, param_idx=1, n_boot=399, seed=1000 + rep, alternative="greater")
        if res["p_boot"] < 0.05:
            rej += 1
    emp_alpha = rej / 80.0
    assert 0.0 <= emp_alpha <= 0.14, f"WCR null rejection rate out of calibrated range: {emp_alpha:.3f}"

    # 2. Strong positive signal + joint contrast beta_1 - beta_2
    x1 = np.repeat(rng.integers(0, 2, size=G).astype(np.float64), m)
    x2 = np.repeat(rng.integers(0, 2, size=G).astype(np.float64), m)
    u_g = np.repeat(rng.normal(0.0, 0.5, size=G), m)
    y_sig = 1.5 * x1 + 0.0 * x2 + u_g + rng.normal(0.0, 0.5, size=N)
    X_j = np.column_stack([np.ones(N), x1, x2])
    res_sig = wild_cluster_bootstrap_ols(
        y_sig, X_j, clusters, contrast=[0.0, 1.0, -1.0], n_boot=999, seed=7, alternative="greater"
    )
    assert res_sig["estimate"] > 1.0
    assert res_sig["p_boot"] < 0.01

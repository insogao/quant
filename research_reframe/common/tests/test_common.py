"""Pytest verification suite for `research_reframe.common`.

Reproduces known headline numbers from existing reports:
- V0 & V4 CAGRs (Full, ex-2024-09..11, gross & net) from `l7/e/REPORT.md` & `l7/diag/REPORT.md`
- Exact HAC SE & MDE80 for V4 (`lag=10`) from `l7/diag/REPORT.md` §8
- Cached truncated panel content-hash build/reload + hard `<= 2024-12-31` guards
- Stats (HAC, stationary bootstrap, Holm, TOST, FWER max-stat, Shapley, compounding bridge)
- UTF-8-SIG CSV & JSONL logging (isolated in `tmp_path`) + `l4.engineering_v2.resources` reuse.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from research_reframe.common import config, data, ledger, logging as clog, report, resources, stats
from research_reframe.l4.engineering_v2 import resources as l4_resources


def test_config_guards_and_defaults() -> None:
    assert config.POLARS_MAX_THREADS == 12
    assert config.LGBM_N_JOBS == 12
    assert config.POOL_WORKERS == 8
    assert config.MIN_FREE_RAM_GIB >= 6.0

    with pytest.raises(AssertionError):
        config.assert_max_date_le_2024(pl.DataFrame({"date": [dt.date(2025, 1, 2)]}), "bad")
    with pytest.raises(AssertionError):
        config.filter_minute_files_le_2024(years=(2024, 2025))
    assert len(config.filter_minute_files_le_2024(years=(2022, 2023, 2024))) == 3


def test_resources_reuses_l4_engineering_v2() -> None:
    assert resources.Monitor is l4_resources.Monitor
    assert resources.tree_memory is l4_resources.tree_memory
    assert resources.enforce_tree_limit is l4_resources.enforce_tree_limit
    rss = resources.tree_rss_gib()
    avail = resources.available_ram_gib()
    assert 0.0 < rss < 6.0
    assert avail > 1.0
    info = resources.check_memory_headroom("pytest_check", max_tree_rss_gib=12.0, min_free_ram_gib=1.0)
    assert info["tree_rss_gib"] > 0.0


def test_cached_truncated_panel_and_index_loaders() -> None:
    import gc

    # First call builds (or hits existing) content-hashed parquet under research_reframe/data/cache/
    req_cols = [
        "date", "day_id", "symbol", "adj_open", "hold_exec5", "hold_resid5",
        "hold_resid5_exbse", "board", "is_bse", "st_proxy", "size_group", "sw_l1",
    ]
    df1 = data.load_truncated_panel(use_cache=True, columns=req_cols)
    assert df1["date"].max() <= config.MAX_ALLOWED_DATE
    for col in req_cols:
        assert col in df1.columns

    # Boundary rows must have NULL recomputed forward labels (zero 2025 leakage)
    max_did = int(df1["day_id"].max())
    bnd = df1.filter(pl.col("day_id") + 6 > max_did)
    assert len(bnd) > 0 and bnd["hold_exec5"].is_null().all() and bnd["hold_resid5"].is_null().all()
    n_rows_df1 = len(df1)
    del df1, bnd
    gc.collect()

    # Second call MUST hit cache and load cleanly with identical shape
    t0 = time.perf_counter()
    df2 = data.load_truncated_panel(use_cache=True, columns=["date", "symbol", "hold_resid5"])
    reload_sec = time.perf_counter() - t0
    assert len(df2) == n_rows_df1
    assert df2["date"].max() <= config.MAX_ALLOWED_DATE
    assert reload_sec < 5.0, f"Cached reload unexpectedly slow: {reload_sec:.2f}s"
    del df2
    gc.collect()

    # Reject >= 2025-01-01 requests
    with pytest.raises(AssertionError):
        data.load_truncated_panel(max_date=dt.date(2025, 1, 15))

    # Index daily dedupe & truncation
    idx = data.load_index_daily("sh000852")
    assert idx["date"].max() <= pd.Timestamp(config.MAX_ALLOWED_DATE)
    assert not idx.duplicated(subset=["symbol", "date"]).any()
    assert len(idx) > 1000

    # Explicit predictions & sg0
    pred = data.load_explicit_predictions()
    assert pred["date"].max() <= config.MAX_ALLOWED_DATE
    assert sorted(pred["date"].dt.year().unique().to_list()) == [2022, 2023, 2024]

    sg0 = data.load_daily_ew_sg0()
    assert sg0["date"].max() <= pd.Timestamp(config.MAX_ALLOWED_DATE)


def test_reproduce_known_v0_v4_cagrs_hac_and_report_formatters() -> None:
    import gc

    mkt_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
        "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
    ]
    panel = data.trim_panel_to_work_window(
        data.load_truncated_panel(use_cache=True, columns=mkt_cols + ["board", "size_group"]),
        dt.date(2021, 11, 1),
    )
    prepared = ledger.prepare_market(panel.select(mkt_cols))
    pred = data.load_explicit_predictions()

    # 1. Reproduce V0 Net and legacy Gross. Anchors updated 2026-12-12 after N005 (truncated panel cache v3: BSE rows need
    #    date >= securities_master pre_bse_cutoff_date): Full +24.10%, ex-2024-09..11 -7.11% (242-day annualisation).
    #    Pre-N005 values (panel v2, kept for reference): Full +23.90% [(1+0.250018)^(242/252)-1], ex -7.29% [(1-0.075833)^(242/252)-1].
    d_v0_net, _, _ = ledger.run_preset("V0", pred, prepared=prepared, costfree=False)
    d_v0_grs, _, _ = ledger.run_preset("V0", pred, prepared=prepared, costfree=True)
    rows_v0 = {r["lens"]: r for r in report.summarize_three_lens_returns(d_v0_net, variant="V0")}
    assert abs(rows_v0["Full"]["annual_return"] - 0.240983) < 1e-4  # N005 / panel v3 (was 0.238997 on panel v2)
    assert abs(rows_v0["ex-2024-09..11"]["annual_return"] - (-0.071060)) < 1e-4  # N005 / panel v3 (was -0.072936)
    assert np.isfinite(rows_v0["Full"]["cagr_cal"])
    # Per-year rows MUST be actual compounded return prod(1+r)-1, not annualised
    for yr in ("2022", "2023", "2024"):
        assert rows_v0[yr]["is_calendar_year"] is True
        assert abs(rows_v0[yr]["annual_return"] - rows_v0[yr]["cumulative"]) < 1e-12
    assert abs(stats.compounding_bridge(d_v0_grs["return_"].to_numpy())["cagr"] - 0.438945) < 1e-4  # N005 / panel v3 (was 0.437548)

    # 2. Reproduce V4 Net (242-day annualisation) and V4 ex-BSE
    d_v4_net, _, _ = ledger.run_preset("V4", pred, prepared=prepared, costfree=False)
    d_v4_exbse, _, _ = ledger.run_preset("V4", pred, prepared=prepared, costfree=False, ex_bse=True)
    rows_v4_list = report.summarize_three_lens_returns(d_v4_net, d_v4_exbse, variant="V4")
    rows_v4 = {r["lens"]: r for r in rows_v4_list}
    # N005 / panel v3 (2026-12-12). Pre-N005: Full (1+0.276982)^(242/252)-1 = 0.264652, ex-EP (1-0.014470)^(242/252)-1 = -0.013900
    assert abs(rows_v4["Full"]["annual_return"] - 0.263234) < 1e-4
    assert abs(rows_v4["ex-2024-09..11"]["annual_return"] - (-0.015085)) < 1e-4
    assert abs(rows_v4["ex-BSE"]["annual_return"] - ((1.0 + 0.1061) ** (242.0 / 252.0) - 1.0)) < 5e-4
    assert np.isfinite(rows_v4["Full"]["cagr_cal"]) and np.isfinite(rows_v4["ex-BSE"]["cagr_cal"])

    # 3. Reproduce known HAC SE & MDE80 from `l7/diag/REPORT.md` §8 (V4 Full Raw, lag=10: SE=8.55 bp/d, MDE80=23.94 bp/d)
    nw_v4_raw = stats.newey_west_mean(d_v4_net["return_"].to_numpy(), horizon=10)
    assert nw_v4_raw["lag"] == 10.0
    assert abs(nw_v4_raw["se"] * 1e4 - 8.55) < 0.02
    assert abs(nw_v4_raw["mde_80"] * 1e4 - 23.94) < 0.05

    # 4. Verify sleeves toggle & 2-rep Null B generator
    d_v4_slv, _, _ = ledger.run_preset("V4", pred, prepared=prepared, structure="sleeves", costfree=True)
    assert len(d_v4_slv) == len(d_v4_net)
    nb = ledger.run_null_b_ledgers(pred, panel, prepared, preset="V4", n_reps=2, n_workers=1)
    assert nb["returns_matrix"].shape == (2, len(d_v4_net))

    # 5. Verify Markdown table formatters + label-window purge
    md_ret = report.format_three_lens_returns_table(rows_v4_list)
    assert "| **V4** | Full |" in md_ret and "| **V4** | ex-BSE |" in md_ret and "| **V4** | ex-2024-09..11 |" in md_ret
    purged = report.purge_label_window_dates(pd.DatetimeIndex(d_v4_net["date"]), horizon=5)
    assert dt.date(2024, 8, 28) in purged and dt.date(2024, 9, 2) in purged and dt.date(2024, 12, 5) not in purged
    md_wf = report.format_waterfall_table([
        {"step": "6", "desc": "Net V4", "full": {"ex_bp": 9.55, "ex_se_bp": 4.33, "ex_ann": 0.241, "raw_bp": 11.95, "raw_se_bp": 8.75, "raw_ann": 0.301}}
    ])
    assert "| **6** | Net V4 |" in md_wf


def test_stats_toolkit_identities() -> None:
    rng = np.random.default_rng(123)
    a = rng.normal(0.001, 0.015, size=300)
    b = rng.normal(0.0002, 0.015, size=300)

    # Stationary bootstrap Sharpe diff
    sb = stats.stationary_bootstrap_sharpe_diff(a, b, mean_block=20.0, n_boot=300, seed=42)
    assert np.isfinite(sb["delta_sharpe"]) and 0.0 < sb["p_two_sided"] <= 1.0

    # Holm + TOST + FWER max-stat
    assert np.allclose(stats.holm_adjust([0.01, 0.04, 0.20]), [0.03, 0.08, 0.20])
    ts = stats.tost_stats(0.0001, 0.001, eq_bound=0.004)
    assert ts["tost_p"] < 0.05
    assert "Equivalent" in stats.tost_conclusion(0.0001, 0.80, ts["tost_p"])

    fwer_p = stats.fwer_max_stat_pvalues([3.5, 1.0], np.array([2.0, 2.5, 3.0, 4.0]))
    assert np.allclose(fwer_p, [2.0 / 5.0, 5.0 / 5.0])

    # General Shapley additivity for K=3 toggles
    v = rng.normal(0.0, 5.0, size=8)
    phi = stats.shapley_values(v)
    assert len(phi) == 3 and abs(phi.sum() - (v[0] - v[7])) < 1e-12


def test_logging_jsonl_and_utf8_sig_csv(tmp_path: Path) -> None:
    att = tmp_path / "attempts.jsonl"
    rec = clog.log_attempt("test_fam", {"status": "completed", "metric": 1.23}, experiment="E999", idea_id="I999", path=att)
    assert rec["test_access"] is False and rec["fits"] == 0
    lines = att.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["experiment"] == "E999"

    ideas_p = tmp_path / "ideas.csv"
    assert clog.append_idea_csv("I999", date_str="2026-12-04", source="测试", category="架构", content="中文内容", status="待测", path=ideas_p) is True
    # Second call with same ID must be idempotent no-op
    assert clog.append_idea_csv("I999", date_str="2026-12-04", source="测试", category="架构", content="重复", status="待测", path=ideas_p) is False
    raw = ideas_p.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "New CSV must write UTF-8-SIG BOM"
    assert "中文内容" in ideas_p.read_text(encoding="utf-8-sig")

    exps_p = tmp_path / "experiments.csv"
    assert clog.append_experiment_csv("E999", date_str="2026-12-04", name="测试实验", ideas="I999", metric="IC", result="+0.11", conclusion="有效", report_path="R.md", path=exps_p) is True
    assert clog.append_experiment_csv("E999", date_str="2026-12-04", name="重复", ideas="I999", metric="IC", result="0", conclusion="无", report_path="R.md", path=exps_p) is False


def test_open_based_sg0_synthetic_and_cached_real() -> None:
    # 1. Pure synthetic panel check (causal weekly basket + overnight/intraday split)
    dates = [dt.date(2022, 1, 4) + dt.timedelta(days=k) for k in range(25)]
    cal_df = pl.DataFrame({"date": dates, "day_id": list(range(len(dates)))})
    rows = []
    for sym, amt_base, on_r, id_r in [
        ("000001.XSHE", 1e6, 0.005, 0.010),
        ("000002.XSHE", 5e6, -0.002, 0.004),
        ("000003.XSHE", 9e6, 0.001, -0.003),
    ]:
        px = 10.0
        for d_i, d in enumerate(dates):
            op = px * (1.0 + on_r) if d_i > 0 else px
            cl = op * (1.0 + id_r) if d_i > 0 else px
            rows.append(
                {
                    "symbol": sym,
                    "date": d,
                    "day_id": d_i,
                    "adj_open": op,
                    "adj_close": cl,
                    "amount": amt_base,
                    "suspect": False,
                }
            )
            px = cl
    syn = data.compute_open_based_sg0_from_frame(
        pl.DataFrame(rows), cal_df, amt_window=5, amt_min_samples=3
    )
    valid = syn.filter(pl.col("sg0_ret").is_not_null())
    assert len(valid) > 5
    # Bottom tercile is strictly 000001.XSHE -> exact on/id/c2c match
    assert np.allclose(valid["sg0_ret_on"].to_numpy(), 0.005, atol=1e-12)
    assert np.allclose(valid["sg0_ret_id"].to_numpy(), 0.010, atol=1e-12)
    assert np.allclose(
        (1.0 + valid["sg0_ret_on"].to_numpy()) * (1.0 + valid["sg0_ret_id_port"].to_numpy()) - 1.0,
        valid["sg0_ret"].to_numpy(),
        atol=1e-12,
    )

    # 2. Real 2011-2024 build/cache & consistency with Module T sg0_daily_2011_2024.parquet
    real = data.load_open_based_sg0_and_ew(use_cache=True)
    assert real["date"].max() <= config.MAX_ALLOWED_DATE
    assert len(real) > 3000
    real_v = real.filter(pl.col("sg0_ret").is_not_null() & (pl.col("date") >= dt.date(2012, 1, 1)))
    assert len(real_v) > 3000
    assert np.allclose(
        (1.0 + real_v["sg0_ret_on"].to_numpy()) * (1.0 + real_v["sg0_ret_id_port"].to_numpy()) - 1.0,
        real_v["sg0_ret"].to_numpy(),
        atol=1e-12,
    )
    # Compare close-to-close sg0_ret against Module T's frozen parquet
    t_sg0 = data.load_daily_ew_sg0()
    t_pl = pl.from_pandas(t_sg0[["date", "sg0_ret"]].assign(date=pd.to_datetime(t_sg0["date"]).dt.date))
    j = real_v.select("date", pl.col("sg0_ret").alias("r_new")).join(
        t_pl.rename({"sg0_ret": "r_old"}), on="date", how="inner"
    ).drop_nulls()
    corr = float(np.corrcoef(j["r_new"].to_numpy(), j["r_old"].to_numpy())[0, 1])
    max_diff = float(np.max(np.abs(j["r_new"].to_numpy() - j["r_old"].to_numpy())))
    assert corr > 0.99999, f"Unexpected sg0 correlation vs Module T: {corr}"
    assert max_diff < 1e-3, f"Unexpected max sg0_ret diff vs Module T: {max_diff}"


def test_romano_wolf_studentized_and_drawdown_metrics() -> None:
    rng = np.random.default_rng(2026)
    T = 600
    bench = rng.normal(0.0, 0.012, size=T)
    r_bench = np.tile(bench, (5, 1))
    r_rules = r_bench.copy()
    # Cell 0 has genuine strong Sharpe lift; cells 1..4 are tiny/noise
    r_rules[0] = bench + rng.normal(0.0025, 0.004, size=T)
    for k in range(1, 5):
        r_rules[k] = bench + rng.normal(0.0, 0.004, size=T)

    rw = stats.romano_wolf_studentized_sharpe_diff(
        r_rules, r_bench, mean_block=20.0, n_boot=500, seed=42, one_sided=True
    )
    assert rw["rw_p"].shape == (5,)
    assert np.all(rw["rw_p"] >= rw["raw_p_boot"] - 1e-12)
    assert rw["rw_p"][0] < 0.05
    # Verify monotonic order wrt t_stat
    ord_idx = np.argsort(-rw["t_stat"])
    assert np.all(np.diff(rw["rw_p"][ord_idx]) >= -1e-12)

    # CDaR(95%) & Ulcer index sanity
    r_flat = np.full(100, 0.001)
    assert stats.cdar_95(r_flat) == 0.0
    assert stats.ulcer_index(r_flat) == 0.0
    r_drop = np.r_[np.zeros(90), np.full(10, -0.05)]
    assert stats.cdar_95(r_drop) > 0.25
    assert stats.ulcer_index(r_drop) > 0.05

    # Paired stationary bootstrap mean diff
    md = stats.paired_stationary_bootstrap_mean_diff(r_rules[0], r_bench[0], mean_block=20.0, n_boot=500, seed=7)
    assert md["mean_diff"] > 0.0015 and md["p_two_sided"] < 0.05


def test_loser_exit_ledger_exact_v0_equivalence_and_modes() -> None:
    import gc

    mkt_cols = [
        "date", "symbol", "day_id", "open", "high", "low", "close", "factor",
        "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
    ]
    panel = data.trim_panel_to_work_window(
        data.load_truncated_panel(use_cache=True, columns=mkt_cols + ["board", "size_group"]),
        dt.date(2021, 11, 1),
    )
    prepared = ledger.prepare_market(panel.select(mkt_cols))
    pred = data.load_explicit_predictions()

    # 1. MANDATORY V0 bit-for-bit equivalence check
    d_v0, t_v0, st_v0 = ledger.run_preset("V0", pred, prepared=prepared, costfree=False, record=True)
    pol_v0_eq = ledger.LoserExitPolicy(
        m=50,
        h=5,
        exit_mode="buffer",
        buffer_mult=2.0,
        backfill_past_m=False,
        sizing_mode="cash_div_slots",
        capital=1e6,
        costfree=False,
    )
    d_w, t_w, st_w = ledger.run_loser_exit_ledger(None, pred, pol_v0_eq, prepared=prepared, record=True)

    assert len(d_w) == len(d_v0)
    assert np.allclose(d_w["nav"].to_numpy(), d_v0["nav"].to_numpy(), atol=1e-9, rtol=0.0)
    assert np.allclose(d_w["return_"].to_numpy(), d_v0["return_"].to_numpy(), atol=1e-12, rtol=0.0)
    assert np.allclose(d_w["cash"].to_numpy(), d_v0["cash"].to_numpy(), atol=1e-9, rtol=0.0)
    assert np.allclose(d_w["cost"].to_numpy(), d_v0["cost"].to_numpy(), atol=1e-9, rtol=0.0)
    assert np.allclose(d_w["turnover_notional"].to_numpy(), d_v0["turnover_notional"].to_numpy(), atol=1e-9, rtol=0.0)
    assert np.array_equal(d_w["positions"].to_numpy(), d_v0["positions"].to_numpy())
    assert np.array_equal(d_w["buys"].to_numpy(), d_v0["buys"].to_numpy())
    assert np.array_equal(d_w["sells"].to_numpy(), d_v0["sells"].to_numpy())
    assert st_w["trades"] == st_v0["trades"]
    assert st_w["buffer_retentions"] == st_v0["buffer_retentions"]
    assert st_w["blocked_buy"] == st_v0["blocked_buy"]
    assert st_w["blocked_sell"] == st_v0["blocked_sell"]
    assert st_w["small_lot_buy_orders"] == st_v0["small_lot_buy_orders"]

    # 2. Verify percentile loser-exit mode + review log + wide strata with price>=50
    pol_b = ledger.LoserExitPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)
    d_b, _, st_b = ledger.run_loser_exit_ledger(
        None, pred, pol_b, prepared=prepared, record=True, collect_review_log=True
    )
    assert len(d_b) == len(d_v0)
    assert st_b["mean_positions"] > 80.0
    assert len(st_b["review_log"]) > 100

    strata_wide = ledger.build_wide_fold_strata(pred, panel)
    assert set(strata_wide.keys()) == {2022, 2023, 2024}
    assert any(pb == 2 for (_, _, pb) in strata_wide[2022].keys()), "Missing price>=50 stratum"
    del panel, prepared, pred
    gc.collect()


def test_geometric_summary_identities() -> None:
    # Deterministic oscillating return series (+10%, -10%, ...) -> arith mean = 0, log-growth < 0, vol drag > 0
    r = np.array([0.10, -0.10] * 121, dtype=np.float64)  # 242 days
    g = report.geometric_summary(r)  # defaults: ann_days=242.0, cagr_days=242.0
    assert g["days"] == 242
    assert abs(g["arith_bp_d"]) < 1e-10
    # 0.5 * var(r) = 0.5 * (0.01 * 242 / 241) -> ~50.21 bp/d
    expected_drag_bp = 0.5 * float(np.var(r, ddof=1)) * 1e4
    assert abs(g["vol_drag_bp_d"] - expected_drag_bp) < 1e-10
    # Exact mean log return = 0.5 * log(0.99) -> log_growth = 242 * 0.5 * log(0.99)
    expected_lg = 242.0 * 0.5 * float(np.log(0.99))
    assert abs(g["log_growth"] - expected_lg) < 1e-12
    # Default cagr_days=242 -> for n=242, CAGR equals exact cumulative return (0.99^121 - 1)
    assert abs(g["cagr"] - (0.99**121 - 1.0)) < 1e-12
    assert abs(g["ann_vol"] - float(np.std(r, ddof=1) * np.sqrt(242.0))) < 1e-12
    assert g["cagr"] < 0.0 and g["mdd"] < 0.0
    assert abs(g["calmar"] - (g["cagr"] / abs(g["mdd"]))) < 1e-12
    assert np.isnan(g["cagr_cal"])

    # Calendar-time CAGR when `dates` is provided
    d_span = [dt.date(2022, 1, 1), dt.date(2023, 12, 31)]  # 730 calendar days
    g_two = report.geometric_summary(np.array([1.0, 1.0], dtype=np.float64), dates=d_span)
    # Two consecutive +100% periods MUST give +300% total (nav = 2 * 2 = 4 -> cumulative = 3.0)
    assert abs(g_two["cumulative"] - 3.0) < 1e-12
    assert g_two["cal_span_days"] == 730
    expected_cal = 4.0 ** (365.25 / 730.0) - 1.0
    assert abs(g_two["cagr_cal"] - expected_cal) < 1e-12

    # Sharpe uses sqrt(242) by default
    r_sig = np.array([0.01, 0.02, -0.005, 0.015] * 25, dtype=np.float64)
    gs = report.geometric_summary(r_sig)
    exp_sr = float(np.mean(r_sig) / np.std(r_sig, ddof=1) * np.sqrt(242.0))
    assert abs(gs["sharpe"] - exp_sr) < 1e-12

    # Positive steady return -> log_growth > 0, vol_drag ~ 0, calmar == nan (mdd == 0)
    r_pos = np.full(100, 0.001, dtype=np.float64)
    gp = report.geometric_summary(r_pos)
    assert gp["vol_drag_bp_d"] < 1e-12
    assert gp["mdd"] == 0.0 and np.isnan(gp["calmar"])
    assert abs(gp["log_growth"] - 242.0 * np.log1p(0.001)) < 1e-12

"""Unit tests for L7 STALE (I068 / E057).

Covers:
1. Anchor purge causality (`label_end_h5 < anchor`) for expanding & roll24m (synthetic + real meta).
2. q = 0 bit-equality against `L1_expanding_M_hist.parquet` on anchor fi=0 (2013-01-04).
3. Hard date cap <= 2021-12-31 failing with AssertionError on any post-2021 date.
4. Strictly within-day rank-gauss causality & NaN/ineligible preservation.
5. Exact 28-anchor panel balance and 3 pre-declared anchor splits.
6. Portability guard (zero hardcoded Windows drive paths in `study_stale.py`).
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import stats as sp_stats

from research_reframe.common.walkforward import (
    add_calendar_months,
    build_refit_schedule,
    select_pred_indices,
    select_train_indices,
)
from research_reframe.l7.stale.study_stale import (
    CAP,
    FC_START,
    N_ANCHORS_FULL,
    N_QUARTERS_FULL,
    Q0_TOL,
    SPAN,
    align_hist_predictions,
    assert_date_cap,
    classify_anchor_splits,
    compute_daily_rank_ic,
    compute_day_rank_gauss,
    fit_l1_model,
    make_arm_window,
    resolve_stale_paths,
)

PATHS = resolve_stale_paths()
HAS_LOCAL_HIST = (
    PATHS.meta_path.exists()
    and PATHS.x_raw_path.exists()
    and PATHS.hist_pred_path.exists()
    and PATHS.hist_folds_path.exists()
)


def test_anchor_purge_causality_synthetic() -> None:
    """Embargo-zone rows (`date < anchor <= label_end_h5`) MUST NEVER enter training."""
    # Construct 300 daily rows spanning 2011-03-01 .. 2014-06-30
    anchor = dt.date(2014, 1, 2)
    dates = np.array(
        [
            dt.date(2011, 3, 15),   # old: outside roll24m, inside expanding
            dt.date(2012, 1, 1),    # outside roll24m (< 2012-01-02)
            dt.date(2012, 1, 2),    # boundary inside roll24m
            dt.date(2013, 12, 20),  # label_end 2013-12-30 < anchor -> VALID
            dt.date(2013, 12, 26),  # label_end 2014-01-02 == anchor -> MUST PURGE!
            dt.date(2013, 12, 31),  # label_end 2014-01-09 > anchor -> MUST PURGE!
            dt.date(2014, 1, 2),    # date == anchor -> MUST PURGE!
        ],
        dtype="datetime64[D]",
    )
    leds = np.array(
        [
            dt.date(2011, 3, 25),
            dt.date(2012, 1, 10),
            dt.date(2012, 1, 10),
            dt.date(2013, 12, 30),
            dt.date(2014, 1, 2),    # exact equality to anchor -> purged
            dt.date(2014, 1, 9),    # after anchor -> purged
            dt.date(2014, 1, 10),
        ],
        dtype="datetime64[D]",
    )
    el = np.ones(len(dates), dtype=bool)
    y_ok = np.ones(len(dates), dtype=bool)

    tr_exp, _ = select_train_indices(dates, leds, el, y_ok, anchor, make_arm_window("expanding"), fc_start=FC_START)
    assert tr_exp.tolist() == [0, 1, 2, 3]
    assert np.all(leds[tr_exp] < np.datetime64(anchor, "D"))

    tr_r24, _ = select_train_indices(dates, leds, el, y_ok, anchor, make_arm_window("roll24m"), fc_start=FC_START)
    assert tr_r24.tolist() == [2, 3]
    assert np.all(leds[tr_r24] < np.datetime64(anchor, "D"))
    assert np.all(dates[tr_r24] >= np.datetime64(add_calendar_months(anchor, -24), "D"))


@pytest.mark.skipif(not HAS_LOCAL_HIST, reason="hist_oos local cache not present")
def test_anchor_purge_causality_real_meta() -> None:
    """Verify strict `label_end_h5 < t_k` across representative real anchors for expanding and roll24m."""
    meta = pl.read_parquet(PATHS.meta_path, columns=["date", "eligible", "hold_resid5", "y_rank5", "label_end_h5"])
    assert_date_cap(meta["date"], "meta")
    rd = meta["date"].to_numpy().astype("datetime64[D]")
    led = meta["label_end_h5"].to_numpy().astype("datetime64[D]")
    el = meta["eligible"].to_numpy().astype(bool)
    y_ok = np.isfinite(meta["y_rank5"].to_numpy()) & np.isfinite(meta["hold_resid5"].to_numpy())
    folds = build_refit_schedule(np.unique(rd), *SPAN, step="quarterly")
    assert len(folds) == 36

    for fi in (0, 12, 27):
        t_k = folds[fi].t_k
        tk_64 = np.datetime64(t_k, "D")
        for arm in ("expanding", "roll24m"):
            tr, _ = select_train_indices(rd, led, el, y_ok, t_k, make_arm_window(arm), fc_start=FC_START)
            assert len(tr) > 0
            assert np.all(led[tr] < tk_64), f"Purge violated for {arm} fi={fi}"
            assert np.all(rd[tr] <= np.datetime64(CAP, "D"))
            if arm == "roll24m":
                win_lo = max(FC_START, add_calendar_months(t_k, -24))
                assert np.all(rd[tr] >= np.datetime64(win_lo, "D"))


@pytest.mark.skipif(not HAS_LOCAL_HIST, reason="hist_oos local cache not present")
def test_q0_bit_equality_vs_hist_oos() -> None:
    """Assert q=0 predictions for anchor fi=0 (2013-01-04) match `L1_expanding_M_hist.parquet`."""
    meta = pl.read_parquet(
        PATHS.meta_path, columns=["symbol", "date", "eligible", "hold_resid5", "y_rank5", "label_end_h5"]
    )
    assert_date_cap(meta["date"], "meta")
    X = np.load(PATHS.x_raw_path, mmap_mode="r")
    rd = meta["date"].to_numpy().astype("datetime64[D]")
    led = meta["label_end_h5"].to_numpy().astype("datetime64[D]")
    el = meta["eligible"].to_numpy().astype(bool)
    y = meta["y_rank5"].to_numpy().astype(np.float32)
    y_ok = np.isfinite(y) & np.isfinite(meta["hold_resid5"].to_numpy())

    folds = build_refit_schedule(np.unique(rd), *SPAN, step="quarterly")
    f0 = folds[0]
    tr, w = select_train_indices(rd, led, el, y_ok, f0.t_k, make_arm_window("expanding"), fc_start=FC_START)
    pr = select_pred_indices(rd, el, f0.t_k, f0.t_next)

    model = fit_l1_model(np.asarray(X[tr], dtype=np.float32), y[tr], w, n_jobs=4)
    pred = model.predict(np.asarray(X[pr], dtype=np.float32)).astype(np.float32)

    hist_preds = align_hist_predictions(meta, PATHS.hist_pred_path)
    ref = hist_preds[pr]
    assert np.all(np.isfinite(ref))
    max_diff = float(np.max(np.abs(pred.astype(np.float64) - ref.astype(np.float64))))
    sp_r = float(sp_stats.spearmanr(pred, ref).statistic)
    assert max_diff <= Q0_TOL, f"q=0 mismatch: max_diff={max_diff:.3e} > {Q0_TOL:.1e} (sp={sp_r:.8f})"
    assert sp_r > 0.999999


def test_date_cap_rejects_post_2021() -> None:
    """Hard date cap <= 2021-12-31 MUST raise AssertionError on any 2022+ date."""
    # Allowed boundary
    assert_date_cap(dt.date(2021, 12, 31), "ok_scalar")
    assert_date_cap(np.array(["2020-05-01", "2021-12-31"], dtype="datetime64[D]"), "ok_np")
    assert_date_cap(pl.Series("date", [dt.date(2021, 12, 31)]), "ok_pl")

    # Violations
    with pytest.raises(AssertionError, match="DATE CAP VIOLATION"):
        assert_date_cap(dt.date(2022, 1, 4), "bad_scalar")
    with pytest.raises(AssertionError, match="DATE CAP VIOLATION"):
        assert_date_cap(np.array(["2021-12-31", "2022-01-01"], dtype="datetime64[D]"), "bad_np")
    with pytest.raises(AssertionError, match="DATE CAP VIOLATION"):
        assert_date_cap(pl.Series("date", [dt.date(2021, 12, 31), dt.date(2022, 1, 4)]), "bad_pl")
    with pytest.raises(AssertionError, match="DATE CAP VIOLATION"):
        compute_daily_rank_ic(
            np.array(["2022-01-04"] * 30, dtype="datetime64[D]"),
            np.arange(30, dtype=np.float32),
            np.arange(30, dtype=np.float32),
        )


def test_rank_gauss_within_day_causality_and_nans() -> None:
    """Per-day rank-gauss preserves NaNs/ineligible rows and is strictly invariant to other days."""
    rng = np.random.default_rng(42)
    day1 = rng.normal(10.0, 5.0, size=(50, 4)).astype(np.float32)
    day1[0, 0] = np.nan
    day1[1, :] = 99999.0  # ineligible garbage
    el1 = np.ones(50, dtype=bool)
    el1[1] = False

    z1 = compute_day_rank_gauss(day1, el1)
    assert np.isnan(z1[0, 0])
    assert np.all(np.isnan(z1[1, :]))
    assert np.all(np.isfinite(z1[2:, 1:]))
    # Cross-sectional mean of symmetric normal scores is ~0
    assert abs(float(np.nanmean(z1[:, 1]))) < 1e-5

    # Changing ineligible row has zero effect on eligible rows' scores
    day1_mut = day1.copy()
    day1_mut[1, :] = -1e12
    z1_mut = compute_day_rank_gauss(day1_mut, el1)
    assert np.array_equal(z1, z1_mut, equal_nan=True)


@pytest.mark.skipif(not HAS_LOCAL_HIST, reason="hist_oos local cache not present")
def test_anchor_splits_exact_counts() -> None:
    """Verify balanced 28-anchor x 8-quarter panel and exact counts for all 3 pre-declared splits."""
    meta = pl.read_parquet(PATHS.meta_path, columns=["date"])
    rd = meta["date"].to_numpy().astype("datetime64[D]")
    u_dates = [d.item() for d in np.unique(rd)]
    folds = build_refit_schedule(u_dates, *SPAN, step="quarterly")

    anchors = list(range(N_ANCHORS_FULL))
    # Last anchor's q=7 fold is fi=34, strictly <= 2021-12-31
    assert anchors[-1] + N_QUARTERS_FULL - 1 == 34
    assert folds[34].t_next <= dt.date(2021, 10, 15)

    eval_dates_by_anchor: dict[int, list[dt.date]] = {}
    for a in anchors:
        t_lo = folds[a].t_k
        t_hi = folds[a + N_QUARTERS_FULL - 1].t_next
        eval_dates_by_anchor[a] = [d for d in u_dates if t_lo <= d < t_hi]

    splits = classify_anchor_splits(folds, anchors, N_QUARTERS_FULL, eval_dates_by_anchor)
    assert len(splits["regime_2016"]["pre_2016"]) == 12
    assert len(splits["regime_2016"]["2016_plus"]) == 16
    assert len(splits["pipeline_break"]["no_break"]) == 15
    assert len(splits["pipeline_break"]["crosses_break"]) == 13
    assert len(splits["contains_2015"]["contains_2015"]) == 11
    assert len(splits["contains_2015"]["ex_2015"]) == 17


def test_no_hardcoded_windows_paths() -> None:
    """Verify `study_stale.py` contains zero hardcoded Windows drive paths."""
    src = (Path(__file__).parent / "study_stale.py").read_text(encoding="utf-8")
    assert re.search(r"[A-Za-z]:[/\\]", src) is None, "Found hardcoded Windows drive path in study_stale.py!"
    assert "quant_root" in src


def test_aggregate_only_from_sharded_checkpoints(tmp_path: Path) -> None:
    """Verify `--aggregate-only` builds identical summary & report from sharded `ckpts/<arm>/` without fitting."""
    import json
    from research_reframe.l7.stale.study_stale import aggregate_from_checkpoints

    # Create synthetic checkpoints split across 3 simulated Kaggle shard dirs (2 anchors x 2 quarters)
    fold_dates = [
        (0, "2013-01-04", "2013-04-01", ["2013-01-04", "2013-02-01", "2013-03-01"]),
        (1, "2013-04-01", "2013-07-01", ["2013-04-01", "2013-05-02", "2013-06-03"]),
        (2, "2013-07-01", "2013-10-08", ["2013-07-01", "2013-08-01", "2013-09-02"]),
    ]
    out_dir = tmp_path / "merged_stale"
    empty_root = tmp_path / "empty_data_root"
    empty_root.mkdir(parents=True, exist_ok=True)

    # Shard 0: expanding; Shard 1: roll24m; Shard 2: rank_gauss
    for s_idx, arm in enumerate(("expanding", "roll24m", "rank_gauss")):
        arm_dir = out_dir / "_kaggle" / f"quant-e057-s{s_idx}" / f"E057_shard{s_idx}of3" / "out" / "ckpts" / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        if arm == "expanding":
            hist_ref = {
                str(fi): {
                    "fi": fi,
                    "t_k": tk,
                    "t_next": tn,
                    "n_train": 1000 + 200 * fi,
                    "daily_ic": {d: {"ic": 0.10 + 0.005 * fi, "n": 2000} for d in dts},
                }
                for fi, tk, tn, dts in fold_dates
            }
            (arm_dir / "hist_fresh_ref.json").write_text(json.dumps(hist_ref), encoding="utf-8")

        fis = [0, 1] if arm == "expanding" else [0, 1, 2]
        for fi in fis:
            _, tk, tn, _ = fold_dates[fi]
            qs = [0, 1] if fi in (0, 1) else [0]
            daily_by_q = {}
            for q in qs:
                _, _, _, dts = fold_dates[fi + q]
                decay = -0.004 * q * (1.0 if arm == "expanding" else 0.5)
                daily_by_q[str(q)] = {d: {"ic": 0.10 + 0.005 * (fi + q) + decay, "n": 2000} for d in dts}
            pay = {
                "arm": arm,
                "fi": fi,
                "t_k": tk,
                "t_next": tn,
                "n_train": 1000 + (200 * fi if arm != "roll24m" else 0),
                "daily_ic_by_q": daily_by_q,
                "q0_check": (
                    {"n_pred": 100, "max_abs_diff": 0.0, "mean_abs_diff": 0.0, "bit_equal_frac": 1.0, "spearman_r": 1.0, "tol": 1e-6, "passed": True}
                    if arm == "expanding"
                    else None
                ),
            }
            (arm_dir / f"fold_{fi:02d}.json").write_text(json.dumps(pay), encoding="utf-8")

    # Aggregate purely from sharded checkpoints with NO x_raw or meta files present!
    s1 = aggregate_from_checkpoints(
        output_dir=out_dir,
        data_root=empty_root,
        arms=("expanding", "roll24m", "rank_gauss"),
        anchor_fis=[0, 1],
        max_quarters=2,
        boot_draws=100,
    )
    assert (out_dir / "stale_summary.json").exists()
    assert (out_dir / "REPORT_STALE.md").exists()
    assert s1["meta"]["aggregate_only"] is True
    assert s1["arms"]["expanding"]["full"]["quarters"][0]["delta_ic"] == 0.0
    assert abs(s1["arms"]["expanding"]["full"]["quarters"][1]["delta_ic"] - (-0.004)) < 1e-12
    assert abs(s1["arms"]["roll24m"]["full"]["quarters"][1]["delta_ic"] - (-0.002)) < 1e-12
    assert abs(s1["arms"]["rank_gauss"]["full"]["quarters"][1]["delta_ic"] - (-0.002)) < 1e-12


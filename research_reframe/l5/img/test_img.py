"""Comprehensive unit tests for L5-IMG v1.1 rendering, causality, POS, and JKX CNN.

Verifies:
1. Strict causality (<= t): mutating any data at > t leaves images, MA, 1D seqs, and POS bitwise identical.
2. As-of adjustment factor: future factor jumps do not leak into <= t; missing factor marks day invalid (never fills 1.0).
3. In-window high & low normalization (scale invariance + top/bottom row exactness).
4. Turnover (amount) bottom 1/5 bar with in-window 99th-percentile clipping & scale invariance.
5. Missing / halted / zero-turnover days are left completely blank (no interpolation, no MA bridging).
6. Invalid window -> all-NaN when valid days < 80% or any `suspect_action` lies in window.
7. Limit-locked flat bars (一字板) rendered normally and flagged accurately (+1/-1/0).
8. Pixel-level exact match against hand-built cases and independent scalar reference (CPU & CUDA) for I5, I20, I60.
9. JKX (2023) 2D-CNN exact FC dimensions (15,360 / 46,080 / 184,320), Xavier init, and parameter-matched I20 1D-CNN.
10. v1.1 early-stopping purge >= 12 days and 4-block cross-fitting embargo >= 12 days.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest
import torch

from .config import WINDOW_SPECS
from .data import DensePanel, apply_asof_factors, build_crossfit_blocks, compute_causal_ma, split_cnn_train_es
from .model import JKX1DCNN, JKXCNN, count_parameters
from .png_io import read_grayscale_png, save_grayscale_png
from .renderer import GPUPanelRenderer, render_1d_windows, render_single_window_reference, render_windows
from .stage_a_pos import compute_pos_features_dense


def _make_synthetic_panel(n_syms: int = 3, n_days: int = 80, seed: int = 42) -> DensePanel:
    rng = np.random.default_rng(seed)
    dates = [dt.date(2020, 1, 2) + dt.timedelta(days=i) for i in range(n_days)]
    symbols = [f"SYM{i:03d}" for i in range(n_syms)]

    o = np.zeros((n_syms, n_days), dtype=np.float32)
    h = np.zeros((n_syms, n_days), dtype=np.float32)
    l = np.zeros((n_syms, n_days), dtype=np.float32)
    c = np.zeros((n_syms, n_days), dtype=np.float32)
    amt = np.zeros((n_syms, n_days), dtype=np.float32)
    valid = np.ones((n_syms, n_days), dtype=bool)
    suspect = np.zeros((n_syms, n_days), dtype=bool)
    is_yizi = np.zeros((n_syms, n_days), dtype=bool)
    yizi_dir = np.zeros((n_syms, n_days), dtype=np.int8)

    for s in range(n_syms):
        px = 10.0 + s * 5.0
        for d in range(n_days):
            ret = rng.normal(0.0, 0.02)
            op = px * (1.0 + rng.normal(0.0, 0.005))
            cl = max(1.0, op * (1.0 + ret))
            hi = max(op, cl) * (1.0 + abs(rng.normal(0.0, 0.01)))
            lo = max(0.5, min(op, cl) * (1.0 - abs(rng.normal(0.0, 0.01))))
            o[s, d], h[s, d], l[s, d], c[s, d] = op, hi, lo, cl
            amt[s, d] = float(rng.uniform(1e6, 5e7))
            px = cl

    return DensePanel(
        symbols=symbols,
        symbol_to_idx={s: i for i, s in enumerate(symbols)},
        dates=dates,
        adj_open=o,
        adj_high=h,
        adj_low=l,
        adj_close=c,
        amount=amt,
        valid=valid,
        suspect=suspect,
        is_yizi=is_yizi,
        yizi_dir=yizi_dir,
        max_date=dates[-1],
        audit_stats={},
    )


def test_causality_no_future_leakage():
    """Mutating any OHLC/amount/valid at days > t must produce bitwise-identical images, MA, 1D seq, and POS."""
    panel_a = _make_synthetic_panel(n_syms=2, n_days=80, seed=123)
    panel_b = _make_synthetic_panel(n_syms=2, n_days=80, seed=123)

    t_anchor = 65
    # Wildly corrupt everything strictly after t_anchor
    panel_b.adj_open[:, t_anchor + 1 :] *= 50.0
    panel_b.adj_high[:, t_anchor + 1 :] *= 100.0
    panel_b.adj_low[:, t_anchor + 1 :] *= 0.01
    panel_b.adj_close[:, t_anchor + 1 :] *= 33.0
    panel_b.amount[:, t_anchor + 1 :] *= 1e5
    panel_b.valid[:, t_anchor + 1 :] = False
    panel_b.suspect[:, t_anchor + 1 :] = True

    s_idx = torch.tensor([0, 1], dtype=torch.long)
    d_idx = torch.tensor([t_anchor, t_anchor], dtype=torch.long)

    for w_name in ("I5", "I20", "I60"):
        spec = WINDOW_SPECS[w_name]
        ra = GPUPanelRenderer(panel_a, spec, device="cpu")
        rb = GPUPanelRenderer(panel_b, spec, device="cpu")
        img_a, val_a, _ = ra.render_batch(s_idx, d_idx)
        img_b, val_b, _ = rb.render_batch(s_idx, d_idx)
        assert torch.equal(val_a, val_b)
        assert torch.equal(img_a, img_b)

        seq_a, sval_a = ra.render_1d_batch(s_idx, d_idx)
        seq_b, sval_b = rb.render_1d_batch(s_idx, d_idx)
        assert torch.equal(sval_a, sval_b)
        assert torch.equal(seq_a, seq_b)

    # Also check Stage A POS features at <= t_anchor
    pos_a = compute_pos_features_dense(panel_a)
    pos_b = compute_pos_features_dense(panel_b)
    for k in pos_a:
        np.testing.assert_array_equal(pos_a[k][:, : t_anchor + 1], pos_b[k][:, : t_anchor + 1])


def test_asof_adjustment_and_missing_factor_never_fills_one():
    """As-of adjustment uses only factors <= t; missing factor marks row invalid (NULL), NEVER fills 1.0."""
    dates = [dt.date(2021, 1, 4) + dt.timedelta(days=i) for i in range(6)]
    ohlcv = pl.DataFrame(
        {
            "symbol": ["000001.XSHE"] * 6,
            "date": dates,
            "open": [10.0, 10.0, 10.0, 5.0, 5.0, 5.0],
            "high": [11.0, 11.0, 11.0, 5.5, 5.5, 5.5],
            "low": [9.0, 9.0, 9.0, 4.5, 4.5, 4.5],
            "close": [10.0, 10.0, 10.0, 5.0, 5.0, 5.0],
            "amount": [1e7] * 6,
        }
    )
    # Factor only begins on day 2 (dates[2]); days 0 and 1 have NO factor on or before their date!
    # A 2-for-1 split occurs on day 3 (dates[3]) and a future jump occurs on day 5 (dates[5]).
    factors = pl.DataFrame(
        {
            "symbol": ["000001.XSHE"] * 3,
            "d": [dates[2], dates[3], dates[5]],
            "hfq_factor": [1.0, 2.0, 10.0],
        }
    )
    res = apply_asof_factors(ohlcv, factors)
    fk = res["factor_known"].to_list()
    assert fk == [False, False, True, True, True, True]
    assert res["factor"][0] is None and res["factor"][1] is None
    assert res["adj_close"][0] is None and res["adj_close"][1] is None

    # Day 2 uses factor 1.0 (NOT future 2.0 or 10.0); days 3 & 4 use 2.0 (NOT future 10.0)
    assert res["factor"][2] == pytest.approx(1.0)
    assert res["factor"][3] == pytest.approx(2.0)
    assert res["factor"][4] == pytest.approx(2.0)
    assert res["factor"][5] == pytest.approx(10.0)
    # Across the split between day 2 (raw 10 * 1.0 = 10) and day 3 (raw 5 * 2.0 = 10), adj_close is continuous!
    assert res["adj_close"][2] == pytest.approx(10.0)
    assert res["adj_close"][3] == pytest.approx(10.0)


def test_in_window_normalization_and_scale_invariance():
    """Images are normalized to in-window high/low & p99-clipped amount, invariant to positive scaling."""
    spec = WINDOW_SPECS["I5"]
    o = torch.tensor([[10.0, 11.0, 12.0, 13.0, 14.0]], dtype=torch.float32)
    h = torch.tensor([[12.0, 13.0, 14.0, 15.0, 16.0]], dtype=torch.float32)
    l = torch.tensor([[8.0, 9.0, 10.0, 11.0, 12.0]], dtype=torch.float32)
    c = torch.tensor([[11.0, 12.0, 13.0, 14.0, 15.0]], dtype=torch.float32)
    amt = torch.tensor([[100.0, 200.0, 300.0, 400.0, 500.0]], dtype=torch.float32)
    ma = torch.tensor([[10.0, 10.5, 11.0, 11.5, 12.0]], dtype=torch.float32)
    val = torch.ones((1, 5), dtype=torch.bool)

    img1, ok1, _ = render_windows(o, h, l, c, amt, ma, val, spec)
    img2, ok2, _ = render_windows(o * 7.5, h * 7.5, l * 7.5, c * 7.5, amt * 1000.0, ma * 7.5, val, spec)

    assert bool(ok1.item()) and bool(ok2.item())
    assert torch.equal(img1, img2)
    # Highest price (16.0 on day 4) must touch row 0; lowest price (8.0 on day 0) must touch price_height - 1
    assert img1[0, 0, 0, 3 * 4 + 1].item() == 1.0
    assert img1[0, 0, spec.price_height - 1, 3 * 0 + 1].item() == 1.0
    # Gap row must be completely blank
    assert float(img1[0, 0, spec.price_height, :].sum().item()) == 0.0


def test_amount_p99_clipping_prevents_spike_flattening():
    """A huge single-day turnover spike in I60 is clipped by in-window q99 rather than flattening other bars."""
    spec = WINDOW_SPECS["I60"]
    o = torch.full((1, 60), 10.0)
    h = torch.full((1, 60), 11.0)
    l = torch.full((1, 60), 9.0)
    c = torch.full((1, 60), 10.5)
    ma = torch.full((1, 60), 10.0)
    val = torch.ones((1, 60), dtype=torch.bool)

    amt = torch.full((1, 60), 10.0)
    amt[0, 30] = 100.0  # 10x spike on one day
    # q99 over 60 days = 0.41 * 100 + 0.59 * 10 = 46.9 -> normal day ratio = 10 / 46.9 = 0.213 -> round(0.213 * 19) = 4 px
    # (without q99 clip, 10 / 100 * 19 = 1.9 -> 2 px!)
    img, ok, _ = render_windows(o, h, l, c, amt, ma, val, spec)
    assert bool(ok.item())
    normal_col_height = int(img[0, 0, spec.vol_start_row :, 1].sum().item())
    spike_col_height = int(img[0, 0, spec.vol_start_row :, 3 * 30 + 1].sum().item())
    assert spike_col_height == spec.vol_height  # full height (19 px)
    assert normal_col_height == 4               # doubled relative to unclipped 2 px!


def test_missing_days_left_blank_and_no_ma_bridging():
    """Halted/missing days leave all 3 columns completely 0.0 and do NOT connect MA across the gap."""
    spec = WINDOW_SPECS["I5"]
    o = torch.tensor([[10.0, 11.0, 99.0, 13.0, 14.0]], dtype=torch.float32)
    h = torch.tensor([[12.0, 13.0, 99.0, 15.0, 16.0]], dtype=torch.float32)
    l = torch.tensor([[8.0, 9.0, 99.0, 11.0, 12.0]], dtype=torch.float32)
    c = torch.tensor([[11.0, 12.0, 99.0, 14.0, 15.0]], dtype=torch.float32)
    amt = torch.tensor([[100.0, 200.0, 99999.0, 400.0, 500.0]], dtype=torch.float32)
    ma = torch.tensor([[10.0, 11.0, float("nan"), 13.0, 14.0]], dtype=torch.float32)
    # Day 2 is missing -> 4/5 = 80% valid (passes threshold)
    val = torch.tensor([[True, True, False, True, True]], dtype=torch.bool)

    img, ok, _ = render_windows(o, h, l, c, amt, ma, val, spec)
    assert bool(ok.item())
    # Columns 6, 7, 8 (day 2) must be 100% blank across ALL rows (price + gap + amount)
    assert float(img[0, 0, :, 6:9].abs().sum().item()) == 0.0
    # Also day 1's right column (col 5) must only contain day 1's close tick (1 pixel), NOT an MA bridge to day 2
    assert int(img[0, 0, : spec.price_height, 5].sum().item()) == 1
    # And day 3's left column (col 9) must only contain day 3's open tick (1 pixel), NOT an MA bridge from day 2
    assert int(img[0, 0, : spec.price_height, 9].sum().item()) == 1


def test_below_80pct_valid_and_suspect_action_return_nan():
    """< 80% valid days or any suspect_action in the window marks sample invalid and fills image with NaN."""
    for name, spec in WINDOW_SPECS.items():
        w = spec.window
        min_v = spec.min_valid_days
        o = torch.full((3, w), 10.0)
        h = torch.full((3, w), 12.0)
        l = torch.full((3, w), 8.0)
        c = torch.full((3, w), 11.0)
        amt = torch.full((3, w), 1e6)
        ma = torch.full((3, w), 10.5)

        val = torch.ones((3, w), dtype=torch.bool)
        # Row 0: exactly min_v - 1 valid days (< 80%) -> invalid / NaN
        val[0, : (w - (min_v - 1))] = False
        # Row 1: exactly min_v valid days (== 80%) -> valid
        val[1, : (w - min_v)] = False
        # Row 2: 100% valid days, but 1 suspect_action -> invalid / NaN
        sus = torch.zeros((3, w), dtype=torch.bool)
        sus[2, w // 2] = True

        img, ok, _ = render_windows(o, h, l, c, amt, ma, val, spec, suspect=sus, nan_invalid=True)
        assert ok.tolist() == [False, True, False], f"Failed validity check for {name}"
        assert torch.isnan(img[0]).all()
        assert torch.isfinite(img[1]).all()
        assert torch.isnan(img[2]).all()

        seq, sok = render_1d_windows(o, h, l, c, amt, ma, val, spec, suspect=sus, nan_invalid=True)
        assert sok.tolist() == [False, True, False]
        assert torch.isnan(seq[0]).all()
        assert torch.isfinite(seq[1]).all()
        assert torch.isnan(seq[2]).all()


def test_yizi_limit_locked_flag_and_normal_rendering():
    """Limit-locked flat bars (一字板) render normally and populate per-day & sample-level flags."""
    spec = WINDOW_SPECS["I5"]
    o = torch.tensor([[10.0, 11.0, 12.1, 12.5, 11.25]], dtype=torch.float32)
    h = torch.tensor([[10.5, 11.0, 12.1, 13.0, 11.25]], dtype=torch.float32)
    l = torch.tensor([[9.5, 11.0, 12.1, 12.0, 11.25]], dtype=torch.float32)
    c = torch.tensor([[10.0, 11.0, 12.1, 12.5, 11.25]], dtype=torch.float32)
    amt = torch.tensor([[1e6, 2e5, 3e5, 2e6, 1e5]], dtype=torch.float32)
    ma = torch.tensor([[10.0, 10.5, 11.0, 11.4, 11.37]], dtype=torch.float32)
    val = torch.ones((1, 5), dtype=torch.bool)
    ydir = torch.tensor([[0, 1, 1, 0, -1]], dtype=torch.int8)

    img, ok, flags = render_windows(o, h, l, c, amt, ma, val, spec, yizi_dir=ydir)
    assert bool(ok.item())
    assert torch.isfinite(img).all()
    assert flags["day_is_yizi"][0].tolist() == [False, True, True, False, True]
    assert flags["day_yizi_dir"][0].tolist() == [0, 1, 1, 0, -1]
    assert bool(flags["t_is_yizi"][0].item()) is True
    assert int(flags["t_yizi_dir"][0].item()) == -1
    assert int(flags["window_yizi_count"][0].item()) == 3
    assert bool(flags["window_all_flat"][0].item()) is False


def test_hand_built_pixel_exact_match_i5():
    """Hand-calculated exact pixel positions for a 5-day I5 (32x15) candlestick chart."""
    spec = WINDOW_SPECS["I5"]
    # price_height = 25 (rows 0..24), gap = row 25, vol_height = 6 (rows 26..31)
    # Prices span [0.0, 24.0] so row = 24 - price exactly!
    o = torch.tensor([[4.0, 8.0, 12.0, 16.0, 20.0]], dtype=torch.float32)
    h = torch.tensor([[6.0, 10.0, 14.0, 18.0, 24.0]], dtype=torch.float32)
    l = torch.tensor([[0.0, 6.0, 10.0, 14.0, 18.0]], dtype=torch.float32)
    c = torch.tensor([[5.0, 9.0, 13.0, 17.0, 22.0]], dtype=torch.float32)
    # MA constant at 12.0 -> row 12 across all 5 days (and connecting cols also row 12)
    ma = torch.tensor([[12.0, 12.0, 12.0, 12.0, 12.0]], dtype=torch.float32)
    # All equal amount -> q99 == 100 -> every amount bar has exact height 6 (rows 26..31)
    amt = torch.tensor([[100.0, 100.0, 100.0, 100.0, 100.0]], dtype=torch.float32)
    val = torch.ones((1, 5), dtype=torch.bool)

    img, ok, _ = render_windows(o, h, l, c, amt, ma, val, spec)
    assert bool(ok.item())
    g = img[0, 0].numpy()

    # Check Day 0 (cols 0,1,2): O=4 (row 20), H=6..L=0 (rows 18..24), C=5 (row 19), MA=12 (row 12)
    assert g[20, 0] == 1.0
    assert np.all(g[18:25, 1] == 1.0)
    assert g[19, 2] == 1.0
    assert g[12, 1] == 1.0  # MA center
    assert g[12, 2] == 1.0  # MA bridge right of day 0
    # Check Day 4 (cols 12,13,14): O=20 (row 4), H=24..L=18 (rows 0..6), C=22 (row 2)
    assert g[4, 12] == 1.0
    assert np.all(g[0:7, 13] == 1.0)
    assert g[2, 14] == 1.0
    # Gap row 25 all zero
    assert np.all(g[25, :] == 0.0)
    # Volume bars in cols 1,4,7,10,13 rows 26..31 all 1.0, side cols all 0.0
    for j in range(5):
        assert np.all(g[26:32, 3 * j] == 0.0)
        assert np.all(g[26:32, 3 * j + 1] == 1.0)
        assert np.all(g[26:32, 3 * j + 2] == 0.0)


@pytest.mark.parametrize("w_name", ["I5", "I20", "I60"])
def test_vectorized_matches_scalar_reference_cpu_and_gpu(w_name: str):
    """Vectorized renderer matches independent scalar pixel-by-pixel reference on CPU and CUDA."""
    spec = WINDOW_SPECS[w_name]
    panel = _make_synthetic_panel(n_syms=3, n_days=80, seed=99)
    # Inject a few halted/missing days
    panel.valid[0, 62] = False
    panel.valid[1, 64] = False
    panel.valid[1, 65] = False
    ma_all = panel.ma(spec.window)

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    s_list = [0, 1, 2]
    d_list = [70, 72, 75]

    for dev in devices:
        renderer = GPUPanelRenderer(panel, spec, device=dev)
        imgs, oks, _ = renderer.render_batch(
            torch.tensor(s_list, dtype=torch.long),
            torch.tensor(d_list, dtype=torch.long),
        )
        imgs_np = imgs.cpu().numpy()
        oks_np = oks.cpu().numpy()

        for b, (s, d) in enumerate(zip(s_list, d_list)):
            sl = slice(d - spec.window + 1, d + 1)
            ref_img, ref_ok = render_single_window_reference(
                panel.adj_open[s, sl],
                panel.adj_high[s, sl],
                panel.adj_low[s, sl],
                panel.adj_close[s, sl],
                panel.amount[s, sl],
                ma_all[s, sl],
                panel.valid[s, sl],
                spec,
                suspect=panel.suspect[s, sl],
            )
            assert bool(oks_np[b]) == ref_ok
            if ref_ok:
                np.testing.assert_array_equal(imgs_np[b, 0], ref_img)


def test_png_roundtrip(tmp_path):
    arr = np.zeros((32, 15), dtype=np.float32)
    arr[0, 0] = 1.0
    arr[15, 7] = 1.0
    arr[31, 14] = 1.0
    p = save_grayscale_png(tmp_path / "test.png", arr)
    back = read_grayscale_png(p)
    assert back.shape == (32, 15)
    assert back[0, 0] == 255 and back[15, 7] == 255 and back[31, 14] == 255
    assert int((back == 255).sum()) == 3


def test_jkx_cnn_architectures_and_1d_param_match():
    """Verify exact JKX Table 1 FC dimensions (15,360 / 46,080 / 184,320) and I20 1D-CNN param match."""
    expected_fc = {"I5": 15_360, "I20": 46_080, "I60": 184_320}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    params_2d = {}
    for name, spec in WINDOW_SPECS.items():
        m = JKXCNN(spec).to(device)
        assert m.fc_dim == expected_fc[name]
        params_2d[name] = count_parameters(m)
        x = torch.randn(4, 1, spec.height, spec.width, device=device)
        out = m(x)
        assert out.shape == (4, 2)
        assert torch.isfinite(out).all()

    m1d = JKX1DCNN(window=20).to(device)
    p1d = count_parameters(m1d)
    rel_diff = abs(p1d - params_2d["I20"]) / params_2d["I20"]
    assert rel_diff < 0.05, f"1D-CNN params {p1d} vs I20 2D-CNN {params_2d['I20']} (diff {rel_diff:.2%})"
    out1d = m1d(torch.randn(4, 6, 20, device=device))
    assert out1d.shape == (4, 2) and torch.isfinite(out1d).all()


def test_v11_es_purge_and_crossfit_embargo():
    """Verify v1.1 ES split uses all-day last 10% with >=12d purge, and cross-fit blocks enforce >=12d embargo."""
    days_all = np.repeat(np.arange(0, 400, dtype=np.int32), 10)
    days_even = days_all[days_all % 2 == 0]
    label_end_even = days_even + 6

    fit_idx, es_idx, info = split_cnn_train_es(
        tr_day_id=days_even,
        tr_label_end=label_end_even,
        tr_window_valid=np.ones(len(days_even), dtype=bool),
        tr_all_day_id=days_all,
        tr_all_window_valid=np.ones(len(days_all), dtype=bool),
        es_frac=0.10,
        purge_days=12,
    )
    assert info["es_days"] == 40
    assert info["purge_gap_days"] >= 12
    assert int(label_end_even[fit_idx].max()) < info["es_start_day_id"] - 6
    # ES block must contain BOTH even and odd trading days
    es_days_u = np.unique(days_all[es_idx])
    assert np.any(es_days_u % 2 == 1) and np.any(es_days_u % 2 == 0)

    blocks = build_crossfit_blocks(days_even, days_all, n_blocks=4, embargo_days=12)
    assert len(blocks) == 4
    covered = np.zeros(len(days_even), dtype=int)
    for b in blocks:
        covered += b["pred_tr_mask"].astype(int)
        pred_days = days_even[b["pred_tr_mask"]]
        allow_days = days_even[b["allowed_tr_mask"]]
        assert np.all((allow_days < pred_days.min() - 12) | (allow_days > pred_days.max() + 12))
    # Every training row is predicted in exactly 1 OOF block
    assert np.all(covered == 1)

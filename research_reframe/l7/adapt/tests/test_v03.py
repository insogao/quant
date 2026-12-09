"""E063 / ADAPT v0.3 §3 unit tests (written before any fit). CPU, fp32, randomly initialised model in eval mode."""
from __future__ import annotations

import copy
import dataclasses
import datetime as dt

import numpy as np
import pytest
import torch

from research_reframe.l7.adapt.gate_v2 import TUNING_BASE_SEED
from research_reframe.l7.adapt.v03.engine_v03 import build_day_cache, refresh_m
from research_reframe.l7.adapt.v03.model_v03 import AdaptV03, SlotCompressor, V03Config
from research_reframe.l7.adapt.v03.timing import TimingSpec, assert_skip_before_entry
from research_reframe.l7.adapt.train import _get_m_past
from research_reframe.nullmarket import adapt_worlds as gen

CPU = torch.device("cpu")
TIME_KEYS = ("g2_daily", "g2_context_mask", "g2_sw_id", "g3_session", "g3_valid", "g1_macro", "g1_ind", "g1_ind_mask",
             "g1_etf", "g1_etf_mask", "y_hold_resid5", "loss_mask", "label_end_idx", "oracle_score", "dates")
FULL = V03Config()


@pytest.fixture(scope="module")
def panel():
    return gen.generate_world_panel(gen.WorldConfig(world_id="W3", panel_idx=0, base_seed=TUNING_BASE_SEED))


def _model(panel, cfg=FULL, seed=0):
    torch.manual_seed(seed)
    m = AdaptV03(cfg, max_sw_vocab=64, max_etf_vocab=64, seed=seed).to(CPU)
    m.eval()
    return m


@torch.no_grad()
def _outputs(model, panel, days, t_lo: int = 370):
    """Per day t: gather tokens, skip tokens, filter-bank features, c~ (with causal stop-grad memory).
    The m-bank refresh range is pinned so both runs batch the same days (batch composition is tested in test 3)."""
    cache = build_day_cache(panel, CPU, t_lo, max(days) + 1)
    m_bank = refresh_m(model, cache, list(range(t_lo, max(days) + 1)), CPU, False, torch.float32)
    out = {}
    for t in days:
        b = cache[t]
        fb = model.g2.fb.features(b["x_g2"], b["v_g2"], [len(b["idx"])])
        o = model.forward_day(b, _get_m_past(m_bank, t, model.d_m, CPU, 59))
        out[t] = {"gather": b["gather"].clone(), "skip": b["skip_etf"].clone(), "skip_ind": b["skip_ind"].clone(),
                  "fb": fb.clone(), "c_tilde": o["c_tilde"].clone(), "mu": o["mu"].clone()}
    return out


def _same(a, b):
    for t in a:
        for k in a[t]:
            assert torch.equal(a[t][k], b[t][k]), f"day {t} key {k} changed"


# 1 -------------------------------------------------------------------------------------------------------- leakage
def test_context_inputs_ignore_future_and_labels(panel):
    days = [440, 470, 500]
    model = _model(panel)
    base = _outputs(model, panel, days)
    rng = np.random.default_rng(0)
    for t in days:
        p = copy.deepcopy(panel)
        # post-t suspension / limit / delisting flags and inputs
        p["g2_context_mask"][t + 1 :] = rng.random(p["g2_context_mask"][t + 1 :].shape) < 0.5
        p["g2_daily"][t + 1 :] = rng.normal(size=p["g2_daily"][t + 1 :].shape).astype(np.float32)
        p["g1_ind"][t + 1 :] += 1.0
        p["g1_etf"][t + 1 :] += 1.0
        p["g1_macro"][t + 1 :] += 1.0
        # labels and loss_mask everywhere (they are forward-looking even at t)
        p["y_hold_resid5"] = rng.normal(size=p["y_hold_resid5"].shape).astype(np.float32)
        p["loss_mask"] = rng.random(p["loss_mask"].shape) < 0.3
        pert = _outputs(model, p, [t])
        _same({t: base[t]}, pert)


def test_leakage_hskip_nopatch(panel):
    cfg = dataclasses.replace(FULL, h_skip="on", g2_patch="off")
    t = 470
    model = _model(panel, cfg)
    base = _outputs(model, panel, [t])
    p = copy.deepcopy(panel)
    rng = np.random.default_rng(1)
    p["g2_context_mask"][t + 1 :] = rng.random(p["g2_context_mask"][t + 1 :].shape) < 0.5
    p["g2_daily"][t + 1 :] = rng.normal(size=p["g2_daily"][t + 1 :].shape).astype(np.float32)
    p["y_hold_resid5"] = rng.normal(size=p["y_hold_resid5"].shape).astype(np.float32)
    p["loss_mask"] = rng.random(p["loss_mask"].shape) < 0.3
    _same(base, _outputs(model, p, [t]))


# 2 -------------------------------------------------------------------------------------------------- append-invariance
def test_append_future_days_invariant(panel):
    days = [450, 480]
    model = _model(panel)
    full = _outputs(model, panel, days)
    T2 = 490
    p = copy.deepcopy(panel)
    for k in TIME_KEYS:
        p[k] = p[k][:T2]
    p["T"] = T2
    _same(full, _outputs(model, p, days))


# 3 -------------------------------------------------------------------------------------------------------- batching
def test_multiday_batch_matches_per_day(panel):
    model = _model(panel)
    cache = build_day_cache(panel, CPU, 440, 448)
    days = list(range(440, 448))
    with torch.no_grad():
        per_day = torch.cat([model.g2.fb.features(cache[t]["x_g2"], cache[t]["v_g2"], [len(cache[t]["idx"])]) for t in days])
        sizes = [len(cache[t]["idx"]) for t in days]
        batched = model.g2.fb.features(torch.cat([cache[t]["x_g2"] for t in days]), torch.cat([cache[t]["v_g2"] for t in days]), sizes)
        wrong = model.g2.fb.features(torch.cat([cache[t]["x_g2"] for t in days]), torch.cat([cache[t]["v_g2"] for t in days]), [sum(sizes)])
    torch.testing.assert_close(batched, per_day, rtol=0, atol=1e-6)
    assert not torch.allclose(wrong, per_day, atol=1e-4), "pooled normalisation should differ (guards the test itself)"


# 4 -------------------------------------------------------------------------------------------------------- gradients
def test_filter_and_bilinear_gradients_nonzero(panel):
    model = _model(panel)
    model.train()
    cache = build_day_cache(panel, CPU, 440, 450)
    b = cache[445]
    out = model.forward_day(b, torch.zeros(1, model.d_m))
    from research_reframe.l7.adapt.model import listnet_loss
    loss = listnet_loss(out["mu"], b["y"], b["loss_mask"])
    loss.backward()
    fb = model.g2.fb
    for name in ("log_hl", "alpha", "exp_ch", "short_k"):
        g = getattr(fb, name).grad
        assert g is not None and float(g.abs().sum()) > 0, name
    for name in ("a", "b"):
        g = getattr(model.head, name).weight.grad
        assert g is not None and float(g.abs().sum()) > 0, name


# 5 ---------------------------------------------------------------------------------------------------- head structure
@torch.no_grad()
def test_head_structure(panel):
    cache = build_day_cache(panel, CPU, 440, 446)
    b = cache[445]
    n = len(b["idx"])
    # (a) R = 0, gather off: changing c~ shifts every score by the same constant
    m0 = _model(panel, dataclasses.replace(FULL, rank_r=0, gather="off"))
    s_long, s_short = m0.encode(b, [n])
    c1, c2 = torch.randn(m0.d_ctx), torch.randn(m0.d_ctx)
    d = m0.head(s_long, s_short, None, c1)["mu"] - m0.head(s_long, s_short, None, c2)["mu"]
    assert float((d - d.mean()).abs().max()) < 1e-6
    # (b) R = 8: no term depends on c~ alone -> the c~-induced change has zero cross-sectional mean (no day-constant term)
    for cfg in (FULL, dataclasses.replace(FULL, h_skip="on"), dataclasses.replace(FULL, h_skip="on", g2_patch="off")):
        m8 = _model(panel, cfg)
        s_long, s_short = m8.encode(b, [n])
        gh = m8.gather(b["gather"])
        lin = torch.cat([m8.g2.last_fbz, b["gather"] * 40.0], -1) if cfg.h_skip == "on" else None
        d = m8.head(s_long, s_short, gh, c1, lin=lin)["mu"] - m8.head(s_long, s_short, gh, c2, lin=lin)["mu"]
        assert abs(float(d.mean())) < 1e-5 and float(d.abs().max()) > 1e-4, cfg


# 6 --------------------------------------------------------------------------------------------------------------- slots
@torch.no_grad()
def test_slot_normalisation_and_duplication_invariance():
    torch.manual_seed(0)
    q, keys, vals = torch.randn(8, 16), torch.randn(50, 16), torch.randn(50, 16)
    tau = torch.tensor(0.5)
    slots, A = SlotCompressor.compete(q, keys, vals, tau)
    torch.testing.assert_close(A.sum(0), torch.ones(50))
    slots2, _ = SlotCompressor.compete(q, torch.cat([keys, keys]), torch.cat([vals, vals]), tau, eps=0.0)
    slots1, _ = SlotCompressor.compete(q, keys, vals, tau, eps=0.0)
    torch.testing.assert_close(slots2, slots1, rtol=1e-5, atol=1e-6)


# 7 ------------------------------------------------------------------------------------------------- real-data timing
def test_timing_assert():
    assert_skip_before_entry(TimingSpec())
    with pytest.raises(AssertionError):
        assert_skip_before_entry(TimingSpec(entry_day_offset=0, entry_time=dt.time(14, 55)))


# 8 ------------------------------------------------------------------------------------- E064: MSE loss (v0.3.1)
def test_daily_mse_loss_definition():
    from research_reframe.l7.adapt.v03.engine_v03 import daily_mse_loss, rank_loss
    y = torch.tensor([0.01, -0.02, 0.03, 0.0, 0.05, -0.01])
    m = torch.ones(6, dtype=torch.bool)
    z = (y - y.mean()) / y.std()
    assert float(daily_mse_loss(z, y, m)) < 1e-10                       # perfect score -> 0
    assert float(daily_mse_loss(z * 2 + 7, y, m)) > 1.0                 # unscaled / shifted scores are penalised
    assert torch.equal(rank_loss("mse", z, y, m), daily_mse_loss(z, y, m))


def test_l2_linear_reproduces_ridge_w1_p0():
    """Pre-declared (E064): L2-on-linear in the engine loop reproduces ridge within 0.05 of oracle on W1 p0
    (3-seed ensemble on the E063b captured filter-bank features)."""
    from research_reframe.l7.adapt.v03 import e063b as E
    from research_reframe.l7.adapt.run_stage0 import _rank_average_ensemble
    from research_reframe.l7.adapt.v03.run_unit import make_panel
    cap = E.OUT / "capture"
    if not all((cap / f"W1_p0_s{s}.npz").exists() for s in (101, 202, 303)):
        pytest.skip("E063b captured features not present")
    pan = make_panel({"world": "W1", "panel": 0})
    T, N = pan["T"], pan["N"]
    sl = slice(pan["t_split"], T - 6)
    r0, r2 = [], []
    for s in (101, 202, 303):
        fb = np.load(cap / f"W1_p0_s{s}.npz")["fb_feats"].astype(np.float32)
        days, tr, te = E.build_xy(pan, fb, "W1", None)
        d = next(iter(days.values()))[1].shape[1]
        r0.append(E.predict(days, te, E.ridge_L0(days, tr), T, N))
        f, _ = E.loop_fit(days, tr, d, seed=s, loss="mse")
        r2.append(E.predict(days, te, f, T, N))
    o = pan["audit"]["oracle_ic_test_mean"]
    ratio = lambda pl: float(np.nanmean(gen.compute_daily_rank_ic_matrix(
        _rank_average_ensemble(pl, pan["g2_context_mask"])[sl], pan["y_hold_resid5"][sl], pan["loss_mask"][sl]))) / o
    a, b = ratio(r0), ratio(r2)
    assert abs(a - b) <= 0.05, (a, b)

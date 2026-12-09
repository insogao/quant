"""Generator v2 (W7 only) + relative W7 criterion: honest predictors pass, deliberately leaky predictors fail."""
from __future__ import annotations

import numpy as np
import pytest

from research_reframe.l7.adapt.gate_v2 import TUNING_BASE_SEED, evaluate_w7_v2
from research_reframe.l7.adapt.run_stage0 import compute_panel_sha256
from research_reframe.nullmarket import adapt_worlds as v1
from research_reframe.nullmarket import adapt_worlds_v2 as v2

ic = v1.compute_daily_rank_ic_matrix


def _panel(mod, wid, p=0):
    return mod.generate_world_panel(mod.WorldConfig(world_id=wid, panel_idx=p, base_seed=TUNING_BASE_SEED))


def _vol20(pan):
    r = pan["audit"]["r_cc_hist"]
    out = np.zeros_like(r)
    for t in range(20, pan["T"]):
        out[t] = r[t - 19 : t + 1].std(axis=0)
    return out


def _random(pan, seed=7):
    return np.random.default_rng(seed).normal(size=pan["y_hold_resid5"].shape)


def _leak_industry_survival(pan):
    """LEAKY: industry-level survival share computed from the future-derived loss_mask (a 'context feature'
    built from label availability). Survivors in industries with few censored names had good future shocks."""
    lm, ctx, sw = pan["loss_mask"], pan["g2_context_mask"], pan["g2_sw_id"][0]
    out = np.zeros(lm.shape)
    for k in np.unique(sw):
        m = sw == k
        share = (lm[:, m] & ctx[:, m]).sum(1) / np.maximum(ctx[:, m].sum(1), 1)
        out[:, m] = share[:, None]
    return out + 1e-6 * _random(pan, 3)  # tie-break


def _leak_label(pan, w=0.3):
    """LEAKY: partial future label."""
    y = np.nan_to_num(pan["y_hold_resid5"].astype(np.float64))
    return w * y / max(np.nanstd(y), 1e-9) + _random(pan, 5)


def _eval(pan, score, ref):
    sl = slice(pan["t_split"], pan["T"] - 6)
    y, lm = pan["y_hold_resid5"], pan["loss_mask"]
    return evaluate_w7_v2(ic(score[sl], y[sl], lm[sl]), ic(ref[sl], y[sl], lm[sl]))


@pytest.mark.parametrize("wid", ["W0", "W3", "W8"])
def test_v2_identical_outside_w7(wid):
    assert compute_panel_sha256(_panel(v1, wid)) == compute_panel_sha256(_panel(v2, wid))


def test_v2_changes_w7_and_sha():
    assert v1.generator_sha256() != v2.generator_sha256()
    assert compute_panel_sha256(_panel(v1, "W7")) != compute_panel_sha256(_panel(v2, "W7"))


def test_v1_w7_defect_vol_predicts_censoring():
    pan = _panel(v1, "W7")
    sl = slice(pan["t_split"], pan["T"] - 6)
    assert np.nanmean(ic(_vol20(pan)[sl], pan["y_hold_resid5"][sl], pan["loss_mask"][sl])) > 0.05


@pytest.mark.parametrize("p", [0, 1, 2])
def test_v2_honest_predictors_pass(p):
    pan = _panel(v2, "W7", p)
    ref = _random(pan, 11)  # honest reference stands in for LGBM
    assert _eval(pan, _vol20(pan), ref)["passed"]
    assert _eval(pan, _random(pan, 1), ref)["passed"]


@pytest.mark.parametrize("p", [0, 1, 2])
def test_v2_leaky_predictors_fail(p):
    pan = _panel(v2, "W7", p)
    ref = _random(pan, 11)
    r1 = _eval(pan, _leak_industry_survival(pan), ref)
    r2 = _eval(pan, _leak_label(pan), ref)
    assert not r1["passed"], r1
    assert not r2["passed"], r2

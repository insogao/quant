"""Unit tests for IND1 Part C (`I049` / `E052`: Theme Contagion Cori R_t, causality, and report contract)."""
from __future__ import annotations

import json

import numpy as np

from research_reframe.l7.ind1.audit_a import PROTOCOL_SENTENCE
from research_reframe.l7.ind1.study_c import (
    REPORT_C_MD,
    STUDY_C_JSON,
    compute_cori_and_hawkes_rt,
    geometric_serial_interval,
)


def test_cori_rt_steady_growth_decay_and_strict_causality() -> None:
    w = geometric_serial_interval(mean_days=2.0, max_lag=14)
    assert abs(w.sum() - 1.0) < 1e-12
    assert w[0] > w[1] > w[2]

    # 1. Steady incidence -> R_t converges to 1.0
    inc_flat = np.full(60, 5.0)
    r_c, r_h, sum_i = compute_cori_and_hawkes_rt(inc_flat)
    assert abs(r_c[-1] - 1.0) < 1e-3
    assert abs(r_h[-1] - 1.0) < 1e-3
    assert abs(sum_i[-1] - 35.0) < 1e-9

    # 2. Growing epidemic -> R_t > 1.0; decaying epidemic -> R_t < 1.0
    inc_grow = 1.4 ** np.arange(30, dtype=np.float64)
    r_grow, _, _ = compute_cori_and_hawkes_rt(inc_grow)
    assert r_grow[-1] > 1.3

    inc_dec = 1000.0 * (0.6 ** np.arange(15, dtype=np.float64))
    r_dec, _, _ = compute_cori_and_hawkes_rt(inc_dec)
    assert r_dec[10] < 0.7

    # 3. Strict causality: perturbing day t+1 NEVER changes R_t on day <= t
    inc_a = np.array([0, 1, 2, 0, 3, 5, 2, 1, 0, 4, 2, 1, 0, 0, 2], dtype=np.float64)
    inc_b = inc_a.copy()
    inc_b[10:] = 999.0
    ra_c, ra_h, _ = compute_cori_and_hawkes_rt(inc_a)
    rb_c, rb_h, _ = compute_cori_and_hawkes_rt(inc_b)
    assert np.allclose(ra_c[:10], rb_c[:10], atol=0.0)
    assert np.allclose(ra_h[:10], rb_h[:10], atol=0.0)


def test_study_c_outputs_exist_and_complete() -> None:
    assert STUDY_C_JSON.exists() and REPORT_C_MD.exists()
    md = REPORT_C_MD.read_text(encoding="utf-8")
    assert PROTOCOL_SENTENCE in md
    assert "EXEC_v2_VWAP5" in md and "EXEC_v2_NearLimit50" in md
    s = json.loads(STUDY_C_JSON.read_text(encoding="utf-8"))
    assert s["meta"]["max_date_read"] == "2024-12-31"
    assert abs(s["diagnostics"]["null_shuffled_disc"]["t"]) < 2.5

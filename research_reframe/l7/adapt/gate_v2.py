"""Stage 0 gate v2 additions (declared 2026-12-09 after the v0.2 Stage 0 review; not yet run on any gate block).

- NEW gate panel block for any v0.3 grading: GATE_V2_BASE_SEED = 20281208 (disjoint from tuning 20261208 and from
  the spent v0.2 gate block 20271208). Diagnostics may only use the tuning block.
- W7 v2 criterion (relative leak canary on the homoskedastic generator `nullmarket/adapt_worlds_v2.py`):
    pass_panel = (IC_arm <= IC_lgbm + 2 * SE_HAC(IC_arm - IC_lgbm))          # no better than the honest tree
                 and |IC_arm|  < 2 * max(SE_HAC(IC_arm),  floor)              # both ~ 0
                 and |IC_lgbm| < 2 * max(SE_HAC(IC_lgbm), floor)
  with Newey-West lag 5 and floor = 0.006 (same floor as v1 W0/W7). World pass = >= 4/5 panels.
"""
from __future__ import annotations

import math

import numpy as np

TUNING_BASE_SEED: int = 20261208
SPENT_GATE_BASE_SEED_V02: int = 20271208
GATE_V2_BASE_SEED: int = 20281208
SE_FLOOR: float = 0.006


def nw_se(x: np.ndarray, lag: int = 5) -> float:
    v = np.asarray(x, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 3:
        return 1.0
    u = v - v.mean()
    var = float(u @ u / n)
    for l in range(1, min(lag, n - 2) + 1):
        var += 2.0 * (1.0 - l / (lag + 1.0)) * float(u[l:] @ u[:-l] / n)
    return math.sqrt(max(var, 1e-18) / n)


def evaluate_w7_v2(ic_arm: np.ndarray, ic_lgbm: np.ndarray, *, floor: float = SE_FLOOR) -> dict:
    a = np.asarray(ic_arm, dtype=np.float64)
    g = np.asarray(ic_lgbm, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(g)
    a, g = a[ok], g[ok]
    m_a, m_g = float(a.mean()), float(g.mean())
    se_a, se_g, se_d = nw_se(a), nw_se(g), nw_se(a - g)
    rel_ok = m_a <= m_g + 2.0 * se_d
    a0 = abs(m_a) < 2.0 * max(se_a, floor)
    g0 = abs(m_g) < 2.0 * max(se_g, floor)
    return {
        "ic_arm": round(m_a, 5), "ic_lgbm": round(m_g, 5), "se_arm": round(se_a, 5), "se_lgbm": round(se_g, 5),
        "se_diff": round(se_d, 5), "rel_ok": bool(rel_ok), "arm_zero_ok": bool(a0), "lgbm_zero_ok": bool(g0),
        "passed": bool(rel_ok and a0 and g0),
    }

"""COMBO unit tests (synthetic): L1_orig x B_V1 rank blend, resumable task keys."""
from __future__ import annotations

import numpy as np

from research_reframe.l7.combo.pack import blend_name, rank_blend_rows


def _pad(x, k=8):
    out = np.full(k, -1, dtype=np.int32)
    out[: len(x)] = x
    return out


def test_blend_endpoints_reproduce_sources_on_common_set():
    a = _pad([5, 3, 9, 1, 7])
    b = _pad([9, 7, 5, 1, 3])
    assert rank_blend_rows(a, b, 0.0).tolist() == [5, 3, 9, 1, 7]
    assert rank_blend_rows(a, b, 1.0).tolist() == [9, 7, 5, 1, 3]


def test_blend_restricts_to_common_set_and_mixes():
    a = _pad([5, 3, 9, 1, 7, 2])  # 2 only in a
    b = _pad([9, 7, 5, 1, 3, 4])  # 4 only in b
    r0 = rank_blend_rows(a, b, 0.0)
    assert set(r0.tolist()) == {1, 3, 5, 7, 9} and 2 not in r0 and 4 not in r0
    r = rank_blend_rows(a, b, 0.5)
    # common-set percentile ranks: a: 5=1,3=.75,9=.5,1=.25,7=0 ; b: 9=1,7=.75,5=.5,1=.25,3=0
    # scores: 5=.75, 9=.75, 3=.375, 7=.375, 1=.25 ; ties broken by r_a
    assert r.tolist() == [5, 9, 3, 7, 1]


def test_blend_matches_rankdata_convention_without_ties():
    from scipy.stats import rankdata

    rng = np.random.default_rng(0)
    n = 200
    pa, pb = rng.normal(size=n), rng.normal(size=n)
    a = np.argsort(-pa).astype(np.int32)
    b = np.argsort(-pb).astype(np.int32)
    w = 0.25
    ra = (rankdata(pa) - 1) / (n - 1)
    rb = (rankdata(pb) - 1) / (n - 1)
    sc = np.round((1 - w) * ra + w * rb, 12)
    ref = np.lexsort((-rb, -ra, -sc))  # documented tie rule: (-score, -r_a, -r_b)
    assert np.allclose(np.sort(sc)[::-1], sc[rank_blend_rows(a, b, w)])
    assert rank_blend_rows(a, b, w).tolist() == ref.tolist()


def test_blend_names():
    assert [blend_name(w) for w in (0, 0.25, 0.5, 0.75, 1)] == ["BL_L1B_w000", "BL_L1B_w025", "BL_L1B_w050", "BL_L1B_w075", "BL_L1B_w100"]


# ------------------------------------------------------------------ runner (no pack / ledger needed)
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from research_reframe.l7.combo import runner as R


def test_v1_grid_size_and_unique_keys():
    t = R.grid_stage_v1(list(R.V1_SOURCES))
    assert len(R.ledger_cells()) == 168 and len(R.v1_overlays()) == 6
    assert len(t) == 7 * 168 * 6 * 4 * 2 + 4
    assert len({R.task_key(x) for x in t}) == len(t)


def _fake(task):
    return {"span": task["span"], "source": task["source"], "M": task["M"], "H": task["H"], "q": task["q"], "n5": task["n5"],
            "exit": task["exit"], "lens": task["lens"], "ex_bse": task["ex_bse"], "overlay_id": (task.get("overlay") or {}).get("id", "none"),
            "x": task["M"] * 10 + task["H"], "_returns": np.zeros(3, np.float32), "_dates": np.zeros(3)}


def test_run_pool_resumes_and_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "RESULTS", tmp_path)
    tasks = [dict(span="discovery", source="L1_orig", M=m, H=h, q=0.3, n5=False, exit="expiry", lens="canonical", ex_bse=False, overlay=None)
             for m in (10, 20, 30) for h in (1, 3, 5)]
    with ThreadPoolExecutor(2) as pool:
        df1 = R.run_pool(tasks, pool, "t", fn=_fake, batch=4, stop_at=0.0)  # stop before the first batch
        assert len(df1) == 0
        calls = []
        df2 = R.run_pool(tasks[:5], pool, "t", fn=lambda t: (calls.append(1), _fake(t))[1], batch=4)
        assert len(df2) == 5 and len(calls) == 5
        calls.clear()
        df3 = R.run_pool(tasks, pool, "t", fn=lambda t: (calls.append(1), _fake(t))[1], batch=4)
        assert len(calls) == 4 and len(df3) == 9 and df3["task_key"].is_unique
    assert len(list(tmp_path.glob("parts_t/part_*_returns.npz"))) == 3


def test_cell_table_pivots_variants():
    rows = []
    for lens, exb, v in (("canonical", False, 1.0), ("vwap5", False, 2.0), ("nearlimit50", False, 3.0), ("canonical", True, 4.0)):
        for src in ("A", "B"):
            rows.append(dict(source=src, M=30, H=5, q=0.3, n5=False, exit="expiry", lens=lens, ex_bse=exb, overlay_id="none",
                             disc_ALL_log_growth_pct=v, disc_ALL_mdd_pct=-v, disc_ALL_calmar=v + (src == "B"), repl_ALL_log_growth_pct=v,
                             repl_ALL_mdd_pct=-v, repl_ALL_calmar=v, repl_exEP_log_growth_pct=v, repl_exEP_mdd_pct=-v, repl_exEP_calmar=v,
                             repl_Y2024_mdd_pct=-v, disc_Y2015_mdd_pct=-v))
    c = R.to_cell_table(pd.DataFrame(rows))
    assert len(c) == 2 and c.iloc[0]["source"] == "B"
    assert c.iloc[0]["repl_ALL_log_growth_pct"] == 1.0 and c.iloc[0]["repl_ALL_log_growth_pct__vwap5"] == 2.0
    assert c.iloc[0]["repl_ALL_log_growth_pct__nl50"] == 3.0 and c.iloc[0]["repl_Y2024_mdd_pct__exbse"] == -4.0
    assert c.iloc[0]["disc_Y2015_mdd_pct__vwap5"] == -2.0


def test_d_summary_p_values():
    draws = [{"draw": i, "seed": i, "ok": True, "null_logg": float(i), "null_calmar": float(i) / 10, "null_mdd": -float(i)} for i in range(100)]
    df = pd.DataFrame([dict(source="A", M=30, H=5, q=0.3, n5=False, exit="expiry", overlay_id="none", span="discovery", role="top",
                            real_logg=95.0, real_calmar=9.5, real_mdd=-5.0, draws=draws)])
    s = R.d_summary(df).iloc[0]
    assert s["B_ok"] == 100 and s["p_logg"] == pytest.approx((1 + 5) / 101)  # draws 95..99 >= 95
    assert s["p_mdd"] == pytest.approx((1 + 6) / 101)  # null mdd >= -5: draws 0..5


def test_d_seed_is_per_draw_and_chunk_independent():
    t = dict(source="A", M=30, H=5, q=0.3, n5=False, exit="expiry", overlay=None, span="discovery")
    assert R._cell_seed(t, 3) == R._cell_seed(dict(t, draw0=0, draw1=25), 3)
    assert R._cell_seed(t, 3) != R._cell_seed(t, 4) != R._cell_seed(dict(t, span="replication"), 4)

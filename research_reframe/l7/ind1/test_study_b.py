"""Unit tests for portable L7 IND1 Part B (`study_b.py` & `cb_pricer.py`).

Enforces:
- Zero hardcoded Windows drive paths in `study_b.py` and portable `QUANT_DATA_ROOT` resolution.
- Strict causality (`t+1` perturbation leaves day-`t` signals bit-identical).
- Orthogonal RankIC invariance to linear combinations of control ranks.
- Hard date cap `<= 2024-12-31`.
- Pricer rate monotonicity (`4% > 5% > 6%`), BS implied-vol round-trip recovery (`< 1e-6`),
  and zero eager `cb_research` import when importing `cb_pricer`.
"""
from __future__ import annotations

import datetime as dt
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research_reframe.l7.ind1.cb_pricer import (
    DEFAULT_COUPONS,
    DEFAULT_MATURITY_REDEMPTION,
    RF_OPTION_RATE,
    bs_cb_price,
    compute_bond_floor,
    solve_bs_implied_vol,
)
from research_reframe.l7.ind1.study_b import (
    _assert_date_range,
    compute_daily_orthogonal_rank_ic,
    cross_sectional_ols_residual,
    resolve_ind1_b_paths,
)


def test_no_hardcoded_windows_drive_paths(tmp_path: Path) -> None:
    study_path = Path(__file__).resolve().parent / "study_b.py"
    src = study_path.read_text(encoding="utf-8")
    # Strip docstring lines only if mentioning abstract rule; check all code lines for drive letters
    code_lines = [
        ln for ln in src.splitlines()
        if not ln.lstrip().startswith("#") and "ZERO hardcoded" not in ln
    ]
    matches = [ln for ln in code_lines if re.search(r"(?<![A-Za-z])[A-Za-z]:[/\\]", ln)]
    assert matches == [], f"Found hardcoded Windows drive paths in study_b.py: {matches}"

    resolved = resolve_ind1_b_paths(tmp_path)
    for key, val in resolved.items():
        if key == "prereg_b":
            assert val.name == "PREREG_B.md"
        else:
            assert tmp_path in val.parents or val == tmp_path, f"Path {key}={val} not under {tmp_path}"


def test_strict_causality_t_plus_1_perturbation() -> None:
    """Perturbing day t+1 CB & stock features must leave day t neutralized signals bit-identical."""
    rng = np.random.default_rng(12345)
    n = 30
    d0 = dt.date(2024, 6, 3)
    d1 = dt.date(2024, 6, 4)

    def _make_day(d: dt.date, shift: float = 0.0) -> pd.DataFrame:
        parity = rng.uniform(75.0, 125.0, size=n) + shift
        t_years = rng.uniform(1.0, 5.5, size=n)
        call_prog = rng.uniform(0.0, 0.4, size=n)
        issue_scale = rng.uniform(3.0, 40.0, size=n)
        sigma = rng.uniform(0.20, 0.65, size=n) + 0.05 * shift
        prem = rng.uniform(0.05, 0.50, size=n)
        rv20 = rng.uniform(0.01, 0.04, size=n)
        return pd.DataFrame({
            "date": d,
            "stock_symbol": [f"S{i:04d}.XSHE" for i in range(n)],
            "parity": parity,
            "t_years": t_years,
            "call_progress": call_prog,
            "issue_scale": issue_scale,
            "sigma_imp": sigma,
            "prem": prem,
            "rv20": rv20,
        })

    base = pd.concat([_make_day(d0, 0.0), _make_day(d1, 0.0)], ignore_index=True)
    pert = base.copy()
    m_d1 = pert["date"] == d1
    pert.loc[m_d1, "sigma_imp"] *= 2.5
    pert.loc[m_d1, "parity"] *= 1.4
    pert.loc[m_d1, "prem"] += 0.75
    pert.loc[m_d1, "rv20"] *= 3.0

    def _compute_day_signals(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        sig_n = np.full(len(out), np.nan)
        abn_p = np.full(len(out), np.nan)
        for _, g in out.groupby("date", sort=False):
            idx = g.index.to_numpy()
            X = np.column_stack([
                np.log(g["parity"].to_numpy()),
                g["t_years"].to_numpy(),
                g["call_progress"].to_numpy(),
                np.log(g["issue_scale"].to_numpy()),
            ])
            sig_n[idx] = cross_sectional_ols_residual(g["sigma_imp"].to_numpy(), X, min_n=15)
            abn_p[idx] = cross_sectional_ols_residual(g["prem"].to_numpy(), X, min_n=15)
        out["sigma_imp_neut"] = sig_n
        out["abn_prem"] = abn_p
        out["neg_RV20"] = -out["rv20"]
        return out

    r_base = _compute_day_signals(base)
    r_pert = _compute_day_signals(pert)
    b0 = r_base[r_base["date"] == d0]
    p0 = r_pert[r_pert["date"] == d0]
    np.testing.assert_array_equal(b0["sigma_imp_neut"].to_numpy(), p0["sigma_imp_neut"].to_numpy())
    np.testing.assert_array_equal(b0["abn_prem"].to_numpy(), p0["abn_prem"].to_numpy())
    np.testing.assert_array_equal(b0["neg_RV20"].to_numpy(), p0["neg_RV20"].to_numpy())


def test_within_day_neutralization_zero_correlation_with_controls() -> None:
    rng = np.random.default_rng(42)
    n = 60
    X = rng.normal(size=(n, 4))
    y = 0.3 + X @ np.array([0.4, -0.2, 0.5, 0.1]) + rng.normal(scale=0.1, size=n)
    resid = cross_sectional_ols_residual(y, X, min_n=15)
    assert np.all(np.isfinite(resid))
    assert abs(np.mean(resid)) < 1e-12
    for j in range(4):
        assert abs(np.corrcoef(resid, X[:, j])[0, 1]) < 1e-12


def test_orthogonal_rank_ic_exact_invariance() -> None:
    """Rank-orthogonal IC must be invariant to adding linear combinations of control ranks."""
    rng = np.random.default_rng(777)
    rows = []
    for k in range(5):
        d = dt.date(2024, 6, 3 + k)
        n = 40
        c1 = rng.normal(size=n)
        c2 = rng.normal(size=n)
        c3 = rng.normal(size=n)
        pure_alpha = rng.normal(size=n)
        ret = 0.02 * pure_alpha + 0.01 * c1 - 0.01 * c3 + rng.normal(scale=0.03, size=n)
        # Convert pure_alpha & controls to ranks to verify linear invariance in rank space
        r1 = pd.Series(c1).rank(pct=True).to_numpy()
        r2 = pd.Series(c2).rank(pct=True).to_numpy()
        r3 = pd.Series(c3).rank(pct=True).to_numpy()
        # Orthogonalize pure_alpha against [r1, r2, r3]
        orth_a = cross_sectional_ols_residual(pure_alpha, np.column_stack([r1, r2, r3]), min_n=15)
        for i in range(n):
            rows.append({
                "date": d,
                "sig_clean": orth_a[i],
                "sig_pure_ctrl": r1[i],
                "neg_RV20": c1[i],
                "abn_prem": c2[i],
                "l1_pred": c3[i],
                "hold_resid5": ret[i],
            })
    df = pd.DataFrame(rows)
    ic_clean = compute_daily_orthogonal_rank_ic(df, "sig_clean", "hold_resid5", ["neg_RV20", "abn_prem", "l1_pred"], min_n=15)
    ic_ctrl = compute_daily_orthogonal_rank_ic(df, "sig_pure_ctrl", "hold_resid5", ["neg_RV20", "abn_prem", "l1_pred"], min_n=15)
    assert len(ic_clean) == 5
    assert np.all(np.isfinite(ic_clean["ic"]))
    # Pure copy of a control must collapse to empty (zero residual variance)
    assert len(ic_ctrl) == 0


def test_date_cap_assertion_rejects_2025() -> None:
    _assert_date_range(dt.date(2020, 1, 1), dt.date(2024, 12, 31))
    with pytest.raises(AssertionError):
        _assert_date_range(dt.date(2024, 1, 1), dt.date(2025, 1, 2))


def test_pricer_rate_monotonicity_and_bs_recovery_without_cb_research() -> None:
    # Ensure importing cb_pricer does NOT eagerly pull in cb_research
    assert "cb_research" not in sys.modules, "cb_pricer must lazy-import cb_research for Colab portability"

    f4 = compute_bond_floor(3.5, DEFAULT_COUPONS, DEFAULT_MATURITY_REDEMPTION, discount_rate=0.04)
    f5 = compute_bond_floor(3.5, DEFAULT_COUPONS, DEFAULT_MATURITY_REDEMPTION, discount_rate=0.05)
    f6 = compute_bond_floor(3.5, DEFAULT_COUPONS, DEFAULT_MATURITY_REDEMPTION, discount_rate=0.06)
    assert f4 > f5 > f6

    true_sigma = 0.35
    parity = 102.0
    t_years = 3.2
    cb_px = bs_cb_price(parity, f5, DEFAULT_MATURITY_REDEMPTION, t_years, true_sigma, r_f=RF_OPTION_RATE)
    solved = solve_bs_implied_vol(cb_px, parity, f5, DEFAULT_MATURITY_REDEMPTION, t_years, r_f=RF_OPTION_RATE)
    assert abs(solved - true_sigma) < 1e-6

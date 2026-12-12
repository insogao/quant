"""Frozen B_V1 50/50 daily cross-sectional rank blend (`L_V1` + `N_V1`, V1-CONVERGE §3 & §9 A1).

Semantics (explicitly frozen for F03):
- Universe alignment: strict inner join on `(symbol, date)` over rows where BOTH `L_V1` and `N_V1`
  are finite. Any row with NaN/Inf on either leg is dropped (never silently filled with 0.5 or 1-leg).
- Missing-day guard (fail-closed): if `require_all_l_dates=True` (default), every date present in
  `L_V1` must also be present in `N_V1` (using the latest quarterly `N_V1` model as of `t`), and
  per-day inner coverage must be `>= min_day_coverage` (default `0.99`), else raises `ValueError`.
- Rank definition: within each trading day `t` over the `m >= 2` common finite stocks,
  `r(i, t) = (rankdata(p[:, t], method="average") - 1.0) / (m - 1)` in `[0, 1]` (identical to
  `run_preds._daily_rank_average`), then `B_V1(i, t) = 0.5 * r_L(i, t) + 0.5 * r_N(i, t)`.
- Date cap (fail-closed): asserts `max(date) <= max_date` (default `2024-12-31`); exam mode must
  pass an explicit `max_date`.
"""
from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import rankdata

from research_reframe.l7.noise.study_noise import REP_CAP, assert_date_le


def blend_b_v1(
    l_preds: pl.DataFrame,
    n_preds: pl.DataFrame,
    *,
    w_l: float = 0.5,
    w_n: float = 0.5,
    max_date: dt.date | None = REP_CAP,
    require_all_l_dates: bool = True,
    min_day_coverage: float = 0.99,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Compute the frozen 50/50 daily cross-sectional rank blend `B_V1 = 0.5*rank(L_V1) + 0.5*rank(N_V1)`.

    Returns `(blended_df, info_dict)` where `blended_df` has columns `["symbol", "date", "prediction"]`.
    """
    if not (np.isclose(w_l + w_n, 1.0, atol=1e-9) and w_l >= 0.0 and w_n >= 0.0):
        raise ValueError(f"Blend weights must be non-negative and sum to 1.0, got w_l={w_l}, w_n={w_n}")

    lf = (
        l_preds.select(["symbol", pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float64).alias("p_l")])
        .filter(pl.col("p_l").is_finite())
    )
    nf = (
        n_preds.select(["symbol", pl.col("date").cast(pl.Date), pl.col("prediction").cast(pl.Float64).alias("p_n")])
        .filter(pl.col("p_n").is_finite())
    )
    if max_date is not None:
        assert_date_le(lf["date"], "blend_b_v1.l_preds", max_date)
        assert_date_le(nf["date"], "blend_b_v1.n_preds", max_date)

    # Guard against duplicate (symbol, date) keys
    if lf.select(["symbol", "date"]).is_duplicated().any():
        raise ValueError("Duplicate (symbol, date) rows in l_preds")
    if nf.select(["symbol", "date"]).is_duplicated().any():
        raise ValueError("Duplicate (symbol, date) rows in n_preds")

    jn = lf.join(nf, on=["symbol", "date"], how="inner").sort(["date", "symbol"])
    if jn.height == 0:
        raise ValueError("Empty intersection between l_preds and n_preds in blend_b_v1")

    l_dates = set(lf["date"].unique().to_list())
    j_dates = set(jn["date"].unique().to_list())
    missing_dates = sorted(l_dates - j_dates)
    if require_all_l_dates and missing_dates:
        raise ValueError(
            f"blend_b_v1 missing N_V1 predictions on {len(missing_dates)} L_V1 date(s), "
            f"first={missing_dates[0]}, last={missing_dates[-1]}"
        )

    cov_df = (
        lf.group_by("date").len().rename({"len": "n_l"})
        .join(jn.group_by("date").len().rename({"len": "n_j"}), on="date", how="left")
        .with_columns((pl.col("n_j").fill_null(0) / pl.col("n_l")).alias("cov"))
    )
    min_cov = float(cov_df["cov"].min())
    if min_cov < float(min_day_coverage):
        worst = cov_df.sort("cov").head(1).to_dicts()[0]
        raise ValueError(
            f"blend_b_v1 day coverage {min_cov:.4f} < {min_day_coverage:.4f} on {worst['date']} "
            f"(n_j={worst['n_j']}, n_l={worst['n_l']})"
        )

    dates_np = jn["date"].to_numpy().astype("datetime64[D]")
    p_l = jn["p_l"].to_numpy()
    p_n = jn["p_n"].to_numpy()
    n = len(dates_np)
    splits = np.flatnonzero(dates_np[1:] != dates_np[:-1]) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, n]

    blend = np.empty(n, dtype=np.float32)
    for st, en in zip(starts, ends):
        m = int(en - st)
        if m >= 2:
            rl = (rankdata(p_l[st:en], method="average") - 1.0) / float(m - 1)
            rn = (rankdata(p_n[st:en], method="average") - 1.0) / float(m - 1)
            blend[st:en] = (w_l * rl + w_n * rn).astype(np.float32)
        else:
            blend[st:en] = 0.5

    out_df = jn.select(["symbol", "date"]).with_columns(pl.Series("prediction", blend, dtype=pl.Float32))
    info = {
        "n_l_rows": int(lf.height),
        "n_n_rows": int(nf.height),
        "n_blended_rows": int(out_df.height),
        "n_dates": int(len(starts)),
        "min_day_coverage": round(min_cov, 6),
        "w_l": float(w_l),
        "w_n": float(w_n),
        "rank_scale": "[0, 1]",
        "join_policy": "inner_finite",
    }
    return out_df, info

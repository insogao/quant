"""Block G: intraday daily features (44) + 20-day means + cross-sectional ranks.

Spec: `research_reframe/l7_design/DAYTOKEN_BLOCKG_SPEC.md` (2026-12-11).
Data: read-only via `research_reframe.l7.daytoken.cache_api` (blocks/index) and 1m bars through
`common.load_1m` + `cache_api.densify_minutes` (see `load_month_minutes`: the shipped
`cache_api.load_minute_dense` drops the `symbol` column before the join and therefore always raises;
this module reproduces it exactly with the same helpers instead of touching files outside our directory).

Conventions (from CACHE_API.md):
  R[b]  = r_open[b]                 log(block close / official open P0), b = 0..47
  rb[b] = R[b] - R[b-1], R[-1] = 0  block log return
  rm[i] = log(c[i]/c[i-1]), c[-1]=P0, i = 0..239 over bars 931..1500 (930 dropped)
  zero-volume bars carry the last traded price forward; before the first trade the price is P0.

Every per-day quantity uses only data of day t; rolling windows end at t and include t.
No return / IC quantity is computed anywhere in this module.
"""
from __future__ import annotations

import datetime as dt
import gc
import warnings
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import polars as pl

from research_reframe.common.config import RESEARCH_POLICY, assert_policy_date
from research_reframe.l7.daytoken.cache_api import MINUTE_HHMM

HARD_END = dt.date(2024, 12, 31)
MINUTE_FIELDS: tuple[str, ...] = ("open", "high", "low", "close", "volume", "amount")
TICK_TOL = 0.005          # 涨跌停容差
N_MINUTES = 240           # 931..1500
N_BLOCKS = 48
ROLL_W = 20               # 20 日窗口
ROLL_MIN = 10             # 至少 10 个有效值

# (id, name) in spec order. G01..G37, then the 20-day statistics G38..G42, then the A-share extras G43, G44.
FEATURE_ORDER: list[tuple[str, str]] = [
    ("G01", "r_open30"),
    ("G02", "r_am"),
    ("G03", "r_pm"),
    ("G04", "r_close30"),
    ("G05", "gap"),
    ("G06", "close_pos"),
    ("G07", "t_high"),
    ("G08", "t_low"),
    ("G09", "t_hl_diff"),
    ("G10", "path_eff"),
    ("G11", "max_dd"),
    ("G12", "max_runup"),
    ("G13", "rv_day"),
    ("G14", "semivar_ratio"),
    ("G15", "skew_1m"),
    ("G16", "kurt_1m"),
    ("G17", "jump_share"),
    ("G18", "ushape"),
    ("G19", "updown_vol"),
    ("G20", "signed_vol"),
    ("G21", "vwap_dev"),
    ("G22", "pv_corr"),
    ("G23", "bigflow"),
    ("G24", "tail15_share"),
    ("G25", "touch_up"),
    ("G26", "first_touch_t"),
    ("G27", "n_open_board"),
    ("G28", "sealed_frac"),
    ("G29", "close_sealed"),
    ("G30", "auction_vol_ratio"),
    ("G31", "r_tail3"),
    ("G32", "close_auction_jump"),
    ("G33", "midday_gap"),
    ("G34", "dump_depth"),
    ("G35", "recover_ratio"),
    ("G36", "path_eff_resid"),
    ("G37", "smart_money"),
    ("G38", "on_id_tug"),
    ("G39", "intraday_beta"),
    ("G40", "var_ratio"),
    ("G41", "style_stab_eff"),
    ("G42", "style_stab_tail"),
    ("G43", "touch_down"),
    ("G44", "one_price"),
]
COL: dict[str, str] = {fid: f"{fid}_{name}" for fid, name in FEATURE_ORDER}
ALL_FEATURES: list[str] = [COL[f] for f, _ in FEATURE_ORDER]

# Daily values computed inside the per-month pass (G30 and G38..G42 need the cross-day panel).
MONTH_FEATURES: list[str] = [
    COL[f] for f, _ in FEATURE_ORDER if f not in {"G30", "G38", "G39", "G40", "G41", "G42"}
]
# 20-day statistics (not themselves 20-day averaged).
STAT_FEATURES: list[str] = [COL[f] for f in ("G38", "G39", "G40", "G41", "G42")]
# Exempt from the anomaly_any NaN mask.
ANOMALY_EXEMPT: tuple[str, ...] = (COL["G25"], COL["G29"], COL["G43"], COL["G44"])
# 20-day means required by spec §2.1.
M20_FEATURES: list[str] = [COL[f] for f, _ in FEATURE_ORDER if f not in {"G38", "G39", "G40", "G41", "G42", "G44"}]
RANK_ORDER: list[str] = ALL_FEATURES + [f"{c}_m20" for c in M20_FEATURES]
# Column names carrying the post-close-auction regime bit for the split ranks.
SPLIT_RANK_FEATURES: tuple[str, ...] = (COL["G31"], COL["G32"])

AUX_COLS = ("_r47", "_v930", "_var_ratio", "_sx", "_sy", "_sxy", "_sxx")

_HHMM2COL = np.full(1501, -1, dtype=np.int16)
_HHMM2COL[MINUTE_HHMM] = np.arange(len(MINUTE_HHMM), dtype=np.int16)


def col_of(hhmm: int) -> int:
    """Column index in the (G, 241) minute arrays for a Beijing HHMM stamp."""
    c = int(_HHMM2COL[hhmm])
    if c < 0:
        raise ValueError(f"bad hhmm {hhmm}")
    return c


# ------------------------------------------------------------------ small numeric helpers
def _first_occurrence(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First True index along axis 1, and a has-any flag."""
    has = mask.any(axis=1)
    first = np.where(has, mask.argmax(axis=1), -1).astype(np.int32)
    return first, has


def _tail_mean(x: np.ndarray, first: np.ndarray) -> np.ndarray:
    """Mean of x[:, first_i:] per row (NaN where first_i < 0)."""
    cs = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)
    last = cs[:, -1]
    take = np.clip(first, 0, x.shape[1])
    head = cs[np.arange(x.shape[0]), take]
    n = x.shape[1] - take
    out = np.full(x.shape[0], np.nan, dtype=np.float64)
    ok = (first >= 0) & (n > 0)
    out[ok] = (last[ok] - head[ok]) / n[ok]
    return out


def _ffill_minute_close(close: np.ndarray, volume: np.ndarray, p0: np.ndarray) -> np.ndarray:
    """(G, 241) ffilled close: column 0 = P0, columns 1..240 = bars 931..1500.

    Zero-volume / missing bars carry the last traded price forward; before the first trade the price is P0.
    """
    c = close[:, 1:].astype(np.float64).copy()
    v = volume[:, 1:]
    traded = (v > 0) & np.isfinite(c) & (c > 0)
    c[~traded] = np.nan
    c = np.concatenate([p0[:, None].astype(np.float64), c], axis=1)
    idx = np.where(np.isfinite(c), np.arange(c.shape[1], dtype=np.int64)[None, :], 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    out = np.take_along_axis(c, idx, axis=1)
    out[:, 0] = p0
    return out


def _skew_kurt(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample skewness / excess kurtosis with the pandas bias corrections (ddof=1 style)."""
    n = x.shape[1]
    d = x - x.mean(axis=1, keepdims=True)
    m2 = (d * d).mean(axis=1)
    m3 = (d**3).mean(axis=1)
    m4 = (d**4).mean(axis=1)
    s2 = m2
    with np.errstate(divide="ignore", invalid="ignore"):
        g1 = m3 / s2**1.5
        g2 = m4 / (s2 * s2) - 3.0
        skew = g1 * np.sqrt(n * (n - 1)) / (n - 2)
        kurt = (n - 1) / ((n - 2) * (n - 3)) * ((n + 1) * g2 + 6.0)
    bad = ~(m2 > 0) | ~np.isfinite(s2)
    skew[bad] = np.nan
    kurt[bad] = np.nan
    return skew, kurt


def _corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Row-wise Pearson correlation of two (G, n) arrays; NaN when either side has zero variance."""
    xm = x - x.mean(axis=1, keepdims=True)
    ym = y - y.mean(axis=1, keepdims=True)
    num = (xm * ym).sum(axis=1)
    den = np.sqrt((xm * xm).sum(axis=1) * (ym * ym).sum(axis=1))
    out = np.full(x.shape[0], np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


# ------------------------------------------------------------------ per-day features
def daily_from_arrays(index: pl.DataFrame, blocks: np.ndarray, md: dict[str, np.ndarray]) -> pl.DataFrame:
    """All features that depend on day t only, from index rows + block tensor + dense minutes.

    `blocks` is (G, 48, 5) aligned to `index`; `md` holds (G, 241) minute arrays (col 0 = 930 bar).
    Returns a frame with symbol, date, every `MONTH_FEATURES` column (G30 left NaN by design), the
    aux columns needed downstream, and the flags used for masking / ranking.
    """
    G = index.height
    blk = np.asarray(blocks, dtype=np.float32)
    R = blk[:, :, 0]
    rv = blk[:, :, 1]
    vs = blk[:, :, 2]
    resid = blk[:, :, 4]
    rb = np.diff(np.concatenate([np.zeros((G, 1), dtype=np.float32), R], axis=1), axis=1)

    p0 = index["official_open"].to_numpy().astype(np.float32)
    oc = index["official_close"].to_numpy().astype(np.float32)
    oh = index["official_high"].to_numpy().astype(np.float32)
    ol = index["official_low"].to_numpy().astype(np.float32)
    ref = index["ref_prev_close"].to_numpy().astype(np.float32)
    lu = index["limit_up_px"].to_numpy().astype(np.float32)
    ld = index["limit_down_px"].to_numpy().astype(np.float32)
    day_vol = index["volume"].to_numpy().astype(np.float64)
    day_amt = index["amount"].to_numpy().astype(np.float64)
    v930_share = index["v930_share"].to_numpy().astype(np.float32)
    rca = index["r_close_auction"].to_numpy().astype(np.float32)
    post = index["post_close_auction"].to_numpy().astype(bool)
    one_price = index["one_price"].to_numpy().astype(bool)
    anom = index["anomaly_any"].to_numpy().astype(bool)

    close = md["close"]
    high = md["high"]
    low = md["low"]
    mopen = md["open"]
    vol = md["volume"].astype(np.float64)[:, 1:]
    amt = md["amount"].astype(np.float64)[:, 1:]
    c_ff = _ffill_minute_close(close, md["volume"], p0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rm = np.diff(np.log(c_ff), axis=1)                     # (G, 240)
    high_m = high[:, 1:]
    low_m = low[:, 1:]

    out: dict[str, np.ndarray] = {}

    # --- 节奏与路径 -----------------------------------------------------
    out[COL["G01"]] = R[:, 5].astype(np.float64)
    out[COL["G02"]] = R[:, 23].astype(np.float64)
    out[COL["G03"]] = (R[:, 47] - R[:, 23]).astype(np.float64)
    out[COL["G04"]] = (R[:, 47] - R[:, 41]).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[COL["G05"]] = np.where((ref > 0) & (p0 > 0), np.log(p0 / ref), np.nan)
    rng = (oh - ol).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[COL["G06"]] = np.where(rng > 0, (oc - ol) / rng, np.nan)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mx = np.nanmax(high_m, axis=1)
        mn = np.nanmin(low_m, axis=1)
    first_hi, has_hi = _first_occurrence(high_m == mx[:, None])
    first_lo, has_lo = _first_occurrence(low_m == mn[:, None])
    th = np.where(has_hi, first_hi / 239.0, np.nan)
    tl = np.where(has_lo, first_lo / 239.0, np.nan)
    out[COL["G07"]] = th
    out[COL["G08"]] = tl
    out[COL["G09"]] = th - tl

    absum = np.abs(rb).sum(axis=1).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[COL["G10"]] = np.where(absum > 0, np.abs(R[:, 47].astype(np.float64)) / absum, np.nan)

    path = np.concatenate([np.zeros((G, 1), dtype=np.float64), R.astype(np.float64)], axis=1)  # [0, R0..R47]
    out[COL["G11"]] = (path - np.maximum.accumulate(path, axis=1)).min(axis=1)
    out[COL["G12"]] = (path - np.minimum.accumulate(path, axis=1)).max(axis=1)

    # --- 波动 -----------------------------------------------------------
    out[COL["G13"]] = np.sqrt((rv.astype(np.float64) ** 2).sum(axis=1))
    rm64 = rm
    pos = np.where(rm64 > 0, rm64 * rm64, 0.0).sum(axis=1)
    neg = np.where(rm64 < 0, rm64 * rm64, 0.0).sum(axis=1)
    out[COL["G14"]] = np.log((pos + 1e-12) / (neg + 1e-12))
    skew, kurt = _skew_kurt(rm64)
    out[COL["G15"]] = skew
    out[COL["G16"]] = kurt
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sigma = 1.4826 * np.nanmedian(np.abs(rm64), axis=1)
    tot = pos + neg
    big = np.where(np.abs(rm64) > 4.0 * sigma[:, None], rm64 * rm64, 0.0).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[COL["G17"]] = np.where((sigma > 0) & (tot > 0), big / tot, np.nan)

    # --- 量价 -----------------------------------------------------------
    out[COL["G18"]] = vs[:, :6].sum(axis=1).astype(np.float64) + vs[:, 42:].sum(axis=1).astype(np.float64)
    sgn = np.sign(rm64)
    upv = np.where(rm64 > 0, vol, 0.0).sum(axis=1)
    dnv = np.where(rm64 < 0, vol, 0.0).sum(axis=1)
    out[COL["G19"]] = np.log((upv + 1.0) / (dnv + 1.0))
    vtot = vol.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[COL["G20"]] = np.where(vtot > 0, (sgn * vol).sum(axis=1) / vtot, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[COL["G21"]] = np.log((day_amt / day_vol) / oc)
    out[COL["G22"]] = _corr(rm64, vol)

    # bigflow: top 24 minutes by amount
    k = 24
    sel = np.argpartition(-amt, k, axis=1)[:, :k]
    a_sel = np.take_along_axis(amt, sel, axis=1)
    s_sel = np.take_along_axis(sgn, sel, axis=1)
    a_tot = a_sel.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[COL["G23"]] = np.where(a_tot > 0, (s_sel * a_sel).sum(axis=1) / a_tot, np.nan)
    out[COL["G24"]] = vs[:, 45:].sum(axis=1).astype(np.float64)

    # --- A 股特有 -------------------------------------------------------
    lu_thr = lu.astype(np.float64) - TICK_TOL
    ld_thr = ld.astype(np.float64) + TICK_TOL
    hi_touch = np.isfinite(lu_thr)[:, None] & (high_m >= lu_thr[:, None])
    lo_touch = np.isfinite(ld_thr)[:, None] & (low_m <= ld_thr[:, None])
    first_up, has_up = _first_occurrence(hi_touch)
    _first_dn, has_dn = _first_occurrence(lo_touch)
    out[COL["G25"]] = has_up.astype(np.float64)
    out[COL["G26"]] = np.where(has_up, first_up / 239.0, np.nan)
    sealed = np.isfinite(lu_thr)[:, None] & (c_ff[:, 1:] >= lu_thr[:, None])
    # 开板 = 封板状态由 1 变 0，且发生时刻晚于首次触板分钟
    drop = np.zeros_like(sealed)
    drop[:, 1:] = sealed[:, 1:] < sealed[:, :-1]
    after = np.arange(N_MINUTES)[None, :] > first_up[:, None]
    out[COL["G27"]] = (drop & after).sum(axis=1).astype(np.float64)
    out[COL["G28"]] = _tail_mean(sealed.astype(np.float64), first_up)
    out[COL["G29"]] = (np.isfinite(lu_thr) & (oc >= lu_thr)).astype(np.float64)
    out[COL["G43"]] = has_dn.astype(np.float64)

    c1500 = c_ff[:, col_of(1500)]
    c1457 = c_ff[:, col_of(1457)]
    with np.errstate(divide="ignore", invalid="ignore"):
        out[COL["G31"]] = np.log(c1500 / c1457)
    out[COL["G32"]] = np.where(post, rca.astype(np.float64), np.nan)

    o1301 = mopen[:, col_of(1301)].astype(np.float64)
    v1301 = md["volume"][:, col_of(1301)]
    c1130 = c_ff[:, col_of(1130)]
    with np.errstate(divide="ignore", invalid="ignore"):
        out[COL["G33"]] = np.where(
            (v1301 > 0) & np.isfinite(o1301) & (o1301 > 0) & np.isfinite(c1130) & (c1130 > 0),
            np.log(o1301 / c1130),
            np.nan,
        )

    out[COL["G34"]] = np.minimum(0.0, R.min(axis=1).astype(np.float64))
    dd = out[COL["G34"]]
    with np.errstate(divide="ignore", invalid="ignore"):
        rec = (R[:, 47].astype(np.float64) - dd) / (-dd)
    out[COL["G35"]] = np.where(dd < -TICK_TOL, np.clip(rec, -1.0, 3.0), np.nan)

    rabsum = np.abs(resid).sum(axis=1).astype(np.float64)
    rsum = resid.sum(axis=1).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[COL["G36"]] = np.where(rabsum > 0, np.abs(rsum) / rabsum, np.nan)

    # smart money: |rm| / sqrt(vol), accumulate volume to 20% of the day, log VWAP ratio
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(vol > 0, np.abs(rm64) / np.sqrt(vol), -1.0)
    order = np.argsort(-score, axis=1, kind="stable")
    v_s = np.take_along_axis(vol, order, axis=1)
    a_s = np.take_along_axis(amt, order, axis=1)
    cumv = np.cumsum(v_s, axis=1)
    target = 0.2 * vtot
    hit = cumv >= target[:, None]
    kk = np.where(hit.any(axis=1), hit.argmax(axis=1), N_MINUTES - 1)
    mask = np.arange(N_MINUTES)[None, :] <= kk[:, None]
    v_smart = np.where(mask, v_s, 0.0).sum(axis=1)
    a_smart = np.where(mask, a_s, 0.0).sum(axis=1)
    atot_m = amt.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[COL["G37"]] = np.log((a_smart / v_smart) / (atot_m / vtot))

    # --- G44 one_price with direction -----------------------------------
    direction = np.where(oc > ref, 1.0, np.where(oc < ref, -1.0, 0.0))
    out[COL["G44"]] = np.where(one_price, direction, 0.0)

    # --- cross-day auxiliaries ------------------------------------------
    out["_r47"] = R[:, 47].astype(np.float64)
    out["_v930"] = (v930_share.astype(np.float64) * day_vol)
    var_rb = rb.astype(np.float64).var(axis=1, ddof=1)
    var_rm = rm64.var(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["_var_ratio"] = np.where(var_rm > 0, var_rb / (5.0 * var_rm), np.nan)

    # market block return per (day, block): median over meta_eligible & ~anomaly rows
    date_codes = _codes(index["date"].to_numpy())
    mkt = _market_block_median(rb.astype(np.float64), date_codes,
                               index["meta_eligible"].to_numpy().astype(bool) & ~anom)
    x = mkt[date_codes]                                     # (G, 48) market block return
    bad = ~np.isfinite(x) | ~np.isfinite(rb)
    xs = np.where(bad, 0.0, x)
    ys = np.where(bad, 0.0, rb.astype(np.float64))
    ok = (~bad).sum(axis=1).astype(np.float64)
    out["_sx"] = np.where(ok > 0, xs.sum(axis=1), np.nan)
    out["_sy"] = np.where(ok > 0, ys.sum(axis=1), np.nan)
    out["_sxy"] = np.where(ok > 0, (xs * ys).sum(axis=1), np.nan)
    out["_sxx"] = np.where(ok > 0, (xs * xs).sum(axis=1), np.nan)

    # --- anomaly mask ---------------------------------------------------
    mask = anom
    for c in MONTH_FEATURES + ["_r47", "_var_ratio", "_sx", "_sy", "_sxy", "_sxx"]:
        if c in ANOMALY_EXEMPT:
            continue
        arr = np.asarray(out[c], dtype=np.float64).copy()
        arr[mask] = np.nan
        out[c] = arr

    data = {"symbol": index["symbol"], "date": index["date"]}
    for c in MONTH_FEATURES:
        data[c] = pl.Series(c, np.asarray(out[c], dtype=np.float64), dtype=pl.Float64)
    for c in AUX_COLS:
        data[c] = pl.Series(c, np.asarray(out[c], dtype=np.float64), dtype=pl.Float64)
    df = pl.DataFrame(data)
    return df.with_columns(
        pl.Series("in_meta", index["in_meta"].to_numpy().astype(bool)),
        pl.Series("meta_eligible", index["meta_eligible"].to_numpy().astype(bool)),
        pl.Series("anomaly_any", anom),
        pl.Series("post_close_auction", post),
    )


def _codes(dates: np.ndarray) -> np.ndarray:
    """Dense integer codes for sorted-per-day date arrays (order of first appearance)."""
    _, inv = np.unique(dates, return_inverse=True)
    return inv.astype(np.int64)


def _market_block_median(rb: np.ndarray, date_codes: np.ndarray, sample: np.ndarray) -> np.ndarray:
    """(n_days, 48) median block return over `sample` rows, per day."""
    n_days = int(date_codes.max()) + 1 if date_codes.size else 0
    out = np.full((n_days, rb.shape[1]), np.nan)
    order = np.argsort(date_codes, kind="stable")
    dc = date_codes[order]
    bounds = np.searchsorted(dc, np.arange(n_days + 1))
    for d in range(n_days):
        rows = order[bounds[d]:bounds[d + 1]]
        smp = rows[sample[rows]]
        if smp.size:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[d] = np.nanmedian(rb[smp], axis=0)
    return out


# ------------------------------------------------------------------ loading
def load_month_minutes(ms) -> dict[str, np.ndarray]:
    """(G, 241) dense minute arrays for a month slice, via `cache_api.load_minute_dense`.

    NOTE (2026-12-11): the shipped helper used to call `load_1m(columns=fields)` without `symbol`, so its
    inner join always raised `ColumnNotFoundError`; while waiting for the shared fix this module used a
    local equivalent (`load_1m` without a column filter + `cache_api.densify_minutes`). The shared file has
    since been fixed and is now called directly.

    Memory: one call for a whole month peaks at ~5-6 GiB RSS (the 1m read dominates, see CACHE_API §2), so
    production code does not call this on a full month; `month_slices` splits the month first.
    """
    from research_reframe.l7.daytoken.cache_api import load_minute_dense

    assert_policy_date(ms.index["date"].max(), "blockg_load_minute", RESEARCH_POLICY)
    return load_minute_dense(ms, MINUTE_FIELDS)


def month_slices(ms, slice_days: int = 8):
    """Yield MonthSlice objects covering `slice_days` calendar-trading dates each (row order preserved).

    `load_minute_dense` materialises one month of 1m bars at once (~5-6 GiB peak); slicing keeps the peak
    near 2-3 GiB. All Block G features are day-local, so the split is neutral for the per-day pass.
    """
    from research_reframe.l7.daytoken.cache_api import MonthSlice

    dates = np.unique(ms.index["date"].to_numpy())
    for i in range(0, len(dates), slice_days):
        win = dates[i:i + slice_days]
        sel = ms.index["date"].is_in(list(win)).to_numpy()
        rows = np.flatnonzero(sel)
        idx = ms.index.filter(pl.Series(sel)).with_columns(
            pl.Series("row", np.arange(rows.size, dtype=np.uint32))
        )
        yield MonthSlice(ms.year, ms.month, idx, np.asarray(ms.blocks[rows]))


def process_month(ms, *, slice_days: int = 8) -> pl.DataFrame:
    """Per-day features for one MonthSlice (row order = ms.index order), streamed in date slices."""
    frs = []
    for sub in month_slices(ms, slice_days=slice_days):
        md = load_month_minutes(sub)
        frs.append(daily_from_arrays(sub.index, sub.blocks, md))
        del md
        gc.collect()
    if not frs:
        return pl.DataFrame()
    return pl.concat(frs, how="vertical_relaxed")


# ------------------------------------------------------------------ rolling helpers (per symbol)
def _group_bounds(symbols: np.ndarray) -> np.ndarray:
    """Start offsets of each symbol run in a (symbol, date)-sorted array, plus the end."""
    if symbols.size == 0:
        return np.array([0], dtype=np.int64)
    change = np.flatnonzero(symbols[1:] != symbols[:-1]) + 1
    return np.concatenate([[0], change, [symbols.size]]).astype(np.int64)


def roll_mean_valid(x: np.ndarray, w: int = ROLL_W, min_c: int = ROLL_MIN) -> np.ndarray:
    """Mean of the last `w` non-NaN values (at or before t, including t); NaN if fewer than `min_c`."""
    x = np.asarray(x, dtype=np.float64)
    v = np.isfinite(x)
    xv = x[v]
    out = np.full(x.size, np.nan)
    n = xv.size
    if n == 0:
        return out
    cs = np.concatenate([[0.0], np.cumsum(xv)])
    k = np.arange(n)
    lo = np.maximum(0, k - w + 1)
    cnt = k - lo + 1
    res = (cs[k + 1] - cs[lo]) / cnt
    res = np.where(cnt >= min_c, res, np.nan)
    out[v] = res
    return out


def roll_std_valid(x: np.ndarray, w: int = ROLL_W, min_c: int = ROLL_MIN, ddof: int = 1) -> np.ndarray:
    """Sample std of the last `w` non-NaN values; NaN if fewer than `min_c`."""
    x = np.asarray(x, dtype=np.float64)
    v = np.isfinite(x)
    xv = x[v]
    out = np.full(x.size, np.nan)
    n = xv.size
    if n <= ddof:
        return out
    cs = np.concatenate([[0.0], np.cumsum(xv)])
    cs2 = np.concatenate([[0.0], np.cumsum(xv * xv)])
    k = np.arange(n)
    lo = np.maximum(0, k - w + 1)
    cnt = k - lo + 1
    s = cs[k + 1] - cs[lo]
    s2 = cs2[k + 1] - cs2[lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (s2 - s * s / cnt) / (cnt - ddof)
    res = np.where((cnt >= min_c) & (var >= 0), np.sqrt(var), np.nan)
    out[v] = res
    return out


def roll_corr_valid(x: np.ndarray, y: np.ndarray, w: int = ROLL_W, min_c: int = ROLL_MIN) -> np.ndarray:
    """Pearson corr over the last `w` days where both are non-NaN."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    v = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[v], y[v]
    out = np.full(x.size, np.nan)
    n = xv.size
    if n < min_c:
        return out
    csx = np.concatenate([[0.0], np.cumsum(xv)])
    csy = np.concatenate([[0.0], np.cumsum(yv)])
    csxy = np.concatenate([[0.0], np.cumsum(xv * yv)])
    csxx = np.concatenate([[0.0], np.cumsum(xv * xv)])
    csyy = np.concatenate([[0.0], np.cumsum(yv * yv)])
    k = np.arange(n)
    lo = np.maximum(0, k - w + 1)
    cnt = (k - lo + 1).astype(np.float64)
    sx = csx[k + 1] - csx[lo]
    sy = csy[k + 1] - csy[lo]
    sxy = csxy[k + 1] - csxy[lo]
    sxx = csxx[k + 1] - csxx[lo]
    syy = csyy[k + 1] - csyy[lo]
    num = cnt * sxy - sx * sy
    den = (cnt * sxx - sx * sx) * (cnt * syy - sy * sy)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = num / np.sqrt(np.where(den > 0, den, np.nan))
    res = np.where((cnt >= min_c) & (den > 0), res, np.nan)
    out[v] = res
    return out


def roll_slope_48(sx: np.ndarray, sy: np.ndarray, sxy: np.ndarray, sxx: np.ndarray,
                  nb: int = N_BLOCKS, w: int = ROLL_W, min_c: int = ROLL_MIN) -> np.ndarray:
    """Pooled slope of rb on market rb over the last `w` valid days x `nb` blocks.

    Per day the four sufficient statistics are summed over blocks; the pooled OLS slope follows from
    the window sums with N = nb * #days.
    """
    sx, sy, sxy, sxx = (np.asarray(a, dtype=np.float64) for a in (sx, sy, sxy, sxx))
    v = np.isfinite(sx) & np.isfinite(sy) & np.isfinite(sxy) & np.isfinite(sxx)
    a_sx, a_sy, a_sxy, a_sxx = sx[v], sy[v], sxy[v], sxx[v]
    out = np.full(sx.size, np.nan)
    n = a_sx.size
    if n < min_c:
        return out
    cs = [np.concatenate([[0.0], np.cumsum(a)]) for a in (a_sx, a_sy, a_sxy, a_sxx)]
    k = np.arange(n)
    lo = np.maximum(0, k - w + 1)
    cnt = k - lo + 1
    Sx = cs[0][k + 1] - cs[0][lo]
    Sy = cs[1][k + 1] - cs[1][lo]
    Sxy = cs[2][k + 1] - cs[2][lo]
    Sxx = cs[3][k + 1] - cs[3][lo]
    N = nb * cnt.astype(np.float64)
    num = Sxy - Sx * Sy / N
    den = Sxx - Sx * Sx / N
    with np.errstate(divide="ignore", invalid="ignore"):
        res = num / np.where(den > 1e-18, den, np.nan)
    out[v] = np.where(cnt >= min_c, res, np.nan)
    return out


def roll_prev_median(x: np.ndarray, n_prev: int = 5, min_c: int = 3) -> np.ndarray:
    """log-median ratio helper: median of the previous `n_prev` non-NaN values, excluding t."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.size, np.nan)
    n = x.size
    if n <= 1:
        return out
    shifts = []
    for k in range(1, n_prev + 1):
        s = np.full(n, np.nan)
        if k < n:
            s[k:] = x[: n - k]
        shifts.append(s)
    M = np.stack(shifts, axis=1)
    cnt = np.isfinite(M).sum(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(M, axis=1)
    out = np.where(cnt >= min_c, med, np.nan)
    return out


def add_cross_day_features(df: pl.DataFrame) -> pl.DataFrame:
    """G30, G38..G42 and every `_m20` column, on a (symbol, date)-sorted frame."""
    df = df.sort(["symbol", "date"])
    sym = df["symbol"].to_numpy()
    bounds = _group_bounds(sym)

    cols: dict[str, np.ndarray] = {}
    n = df.height
    for c in (COL["G30"], COL["G38"], COL["G39"], COL["G40"], COL["G41"], COL["G42"]):
        cols[c] = np.full(n, np.nan)
    for c in M20_FEATURES:
        cols[f"{c}_m20"] = np.full(n, np.nan)

    arrays = {c: df[c].to_numpy().astype(np.float64) for c in
              {COL["G05"], COL["G10"], COL["G04"], "_r47", "_v930", "_var_ratio", "_sx", "_sy", "_sxy", "_sxx"}}
    for c in M20_FEATURES:
        if c == COL["G30"]:      # G30 only exists after the cross-day pass, handled in the loop below
            continue
        arrays[c] = df[c].to_numpy().astype(np.float64)

    for gi in range(len(bounds) - 1):
        a, b = int(bounds[gi]), int(bounds[gi + 1])
        sl = slice(a, b)
        # G30 auction volume ratio: v930 vs median of the previous 5 days (>=3 required)
        v930 = arrays["_v930"][sl]
        with np.errstate(divide="ignore", invalid="ignore"):
            prev = roll_prev_median(v930, 5, 3)
            ratio = np.where((v930 > 0) & np.isfinite(prev) & (prev > 0), np.log(v930 / prev), np.nan)
        cols[COL["G30"]][sl] = ratio
        cols[f"{COL['G30']}_m20"][sl] = roll_mean_valid(ratio)
        # G38 gap vs intraday
        cols[COL["G38"]][sl] = roll_corr_valid(arrays[COL["G05"]][sl], arrays["_r47"][sl])
        # G39 pooled intraday beta (20 days x 48 blocks)
        cols[COL["G39"]][sl] = roll_slope_48(
            arrays["_sx"][sl], arrays["_sy"][sl], arrays["_sxy"][sl], arrays["_sxx"][sl]
        )
        cols[COL["G40"]][sl] = roll_mean_valid(arrays["_var_ratio"][sl])
        cols[COL["G41"]][sl] = roll_std_valid(arrays[COL["G10"]][sl])
        cols[COL["G42"]][sl] = roll_std_valid(arrays[COL["G04"]][sl])
        for c in M20_FEATURES:
            if c == COL["G30"]:
                continue
            cols[f"{c}_m20"][sl] = roll_mean_valid(arrays[c][sl])

    # anomaly rows carry no daily feature, hence no _m20 / no 20-day statistic
    anom = df["anomaly_any"].to_numpy().astype(bool)
    for c in cols:
        cols[c][anom] = np.nan

    return df.with_columns([pl.Series(c, v, dtype=pl.Float64) for c, v in cols.items()])


# ------------------------------------------------------------------ cross-sectional ranks
def rank_all(df: pl.DataFrame, *, eligible_col: str = "meta_eligible", date_col: str = "date") -> pl.DataFrame:
    """Rank every feature (daily and _m20) inside `date` x `meta_eligible`, mapped to [-0.5, 0.5].

    G31 / G32 are ranked inside `date` x `post_close_auction` (regime split, DATA_NOTES §3.2).
    Rows outside the rank universe stay null; null inputs stay null.
    """
    exprs = []
    for c in RANK_ORDER:
        if c not in df.columns:
            continue
        by = [date_col, "post_close_auction"] if c in SPLIT_RANK_FEATURES else [date_col]
        # rank only inside the eligible universe: non-eligible rows are masked to null before ranking
        v = (
            pl.when(pl.col(eligible_col) & pl.col(c).is_not_null())
            .then(pl.col(c))
            .otherwise(pl.lit(None, dtype=pl.Float64))
        )
        r = v.rank("average").over(by)
        n = v.count().over(by)
        exprs.append(((r - 0.5) / n.cast(pl.Float64) - 0.5).alias(c))
    return df.select([pl.col("symbol"), pl.col(date_col)] + exprs)


# ------------------------------------------------------------------ output schema helpers
def raw_columns() -> list[str]:
    return ALL_FEATURES + [f"{c}_m20" for c in M20_FEATURES]


def output_frame(df: pl.DataFrame) -> pl.DataFrame:
    return df.select(["symbol", "date"] + raw_columns())

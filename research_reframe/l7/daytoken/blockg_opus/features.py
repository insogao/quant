"""E072 DAYTOKEN Block G (L8 / Opus implementation of `l7_design/DAYTOKEN_BLOCKG_SPEC.md`).

Pass 1 (per cache month): daily features G01-G37, G43, G44 + per-day inputs for the 20-day statistics.
Pass 2 (whole panel, per symbol): G30, G38-G42, `_m20` means, anomaly masking, cross-sectional ranks.
Data access only via `research_reframe.l7.daytoken.cache_api`. No returns / IC are computed here.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from research_reframe.l7.daytoken.cache_api import MonthSlice, load_minute_dense

TOL = 0.005
COL_1130, COL_1301, COL_1457, COL_1500 = 120, 121, 237, 240  # columns in the (G, 241) minute arrays
DAILY_IDS = [f"G{i:02d}" for i in range(1, 38)] + ["G43", "G44"]
NAMES = {
    "G01": "r_open30", "G02": "r_am", "G03": "r_pm", "G04": "r_close30", "G05": "gap", "G06": "close_pos", "G07": "t_high",
    "G08": "t_low", "G09": "t_hl_diff", "G10": "path_eff", "G11": "max_dd", "G12": "max_runup", "G13": "rv_day",
    "G14": "semivar_ratio", "G15": "skew_1m", "G16": "kurt_1m", "G17": "jump_share", "G18": "ushape", "G19": "updown_vol",
    "G20": "signed_vol", "G21": "vwap_dev", "G22": "pv_corr", "G23": "bigflow", "G24": "tail15_share", "G25": "touch_up",
    "G26": "first_touch_t", "G27": "n_open_board", "G28": "sealed_frac", "G29": "close_sealed", "G30": "auction_vol_ratio",
    "G31": "r_tail3", "G32": "close_auction_jump", "G33": "midday_gap", "G34": "dump_depth", "G35": "recover_ratio",
    "G36": "path_eff_resid", "G37": "smart_money", "G38": "on_id_tug", "G39": "intraday_beta", "G40": "var_ratio",
    "G41": "style_stab_eff", "G42": "style_stab_tail", "G43": "touch_down", "G44": "one_price",
}
ANOMALY_EXEMPT = {"G25", "G29", "G43", "G44"}
M20_IDS = [f"G{i:02d}" for i in range(1, 38)] + ["G43"]
ROLL_IDS = ["G38", "G39", "G40", "G41", "G42"]


def col(gid: str) -> str:
    return f"{gid}_{NAMES[gid]}"


def _ffill_close(c: np.ndarray, v: np.ndarray, p0: np.ndarray) -> np.ndarray:
    """(G, 240) minute closes -> forward-filled over zero-volume / missing bars, seeded with P0."""
    x = np.where((v > 0) & np.isfinite(c) & (c > 0), c, np.nan).astype(np.float64)
    x = np.concatenate([p0[:, None].astype(np.float64), x], axis=1)
    idx = np.where(np.isfinite(x), np.arange(x.shape[1])[None, :], 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    return np.take_along_axis(x, idx, axis=1)[:, 1:]


def _first_true(mask: np.ndarray) -> np.ndarray:
    """Index of the first True per row, -1 if none."""
    any_ = mask.any(axis=1)
    return np.where(any_, mask.argmax(axis=1), -1)


def _row_corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xm = x - x.mean(axis=1, keepdims=True)
    ym = y - y.mean(axis=1, keepdims=True)
    sxx, syy = (xm**2).sum(axis=1), (ym**2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (xm * ym).sum(axis=1) / np.sqrt(sxx * syy)
    return np.where((sxx > 0) & (syy > 0), r, np.nan)


def daily_features(blocks: np.ndarray, idx: pl.DataFrame, mins: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Pure function: (G, 48, 5) float32 blocks + month index + (G, 241) minute arrays -> daily features and the
    per-day inputs of the 20-day statistics. Anomaly masking is NOT applied here (pass 2 does it)."""
    G = blocks.shape[0]
    b = blocks.astype(np.float32).astype(np.float64)
    R = b[:, :, 0]
    rvb = b[:, :, 1]
    vs = b[:, :, 2]
    resid = b[:, :, 4]
    rb = np.diff(np.concatenate([np.zeros((G, 1)), R], axis=1), axis=1)
    f: dict[str, np.ndarray] = {}
    g = lambda k: idx[k].to_numpy().astype(np.float64)  # noqa: E731
    p0, cls, hi, lo = g("official_open"), g("official_close"), g("official_high"), g("official_low")
    ref, lu, ld = g("ref_prev_close"), g("limit_up_px"), g("limit_down_px")

    # --- rhythm & path
    f["G01"], f["G02"] = R[:, 5], R[:, 23]
    f["G03"] = R[:, 47] - R[:, 23]
    f["G04"] = R[:, 47] - R[:, 41]
    with np.errstate(divide="ignore", invalid="ignore"):
        f["G05"] = np.log(p0 / ref)
        f["G06"] = np.where(hi > lo, (cls - lo) / (hi - lo), np.nan)
    v = mins["volume"][:, 1:].astype(np.float64)
    a = mins["amount"][:, 1:].astype(np.float64)
    traded = v > 0
    mh = np.where(traded, mins["high"][:, 1:], np.nan)
    ml = np.where(traded, mins["low"][:, 1:], np.nan)
    any_tr = traded.any(axis=1)
    with np.errstate(invalid="ignore"):
        th = np.where(any_tr, np.nanargmax(np.where(np.isfinite(mh), mh, -np.inf), axis=1), -1)
        tl = np.where(any_tr, np.nanargmin(np.where(np.isfinite(ml), ml, np.inf), axis=1), -1)
    f["G07"] = np.where(th >= 0, th / 239.0, np.nan)
    f["G08"] = np.where(tl >= 0, tl / 239.0, np.nan)
    f["G09"] = f["G07"] - f["G08"]
    den = np.abs(rb).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f["G10"] = np.where(den > 0, np.abs(R[:, 47]) / den, np.nan)
    path = np.concatenate([np.zeros((G, 1)), R], axis=1)
    f["G11"] = (path - np.maximum.accumulate(path, axis=1)).min(axis=1)
    f["G12"] = (path - np.minimum.accumulate(path, axis=1)).max(axis=1)

    # --- volatility (minute returns, 930 dropped, ffilled closes seeded with P0)
    cf = _ffill_close(mins["close"][:, 1:], v, p0)
    with np.errstate(divide="ignore", invalid="ignore"):
        lc = np.log(np.concatenate([p0[:, None], cf], axis=1))
    rm = np.diff(lc, axis=1)  # (G, 240)
    f["G13"] = np.sqrt((rvb**2).sum(axis=1))
    up2 = (rm**2 * (rm > 0)).sum(axis=1)
    dn2 = (rm**2 * (rm < 0)).sum(axis=1)
    f["G14"] = np.log((up2 + 1e-12) / (dn2 + 1e-12))
    n = rm.shape[1]
    mu = rm.mean(axis=1, keepdims=True)
    d = rm - mu
    m2 = (d**2).mean(axis=1)
    m3 = (d**3).mean(axis=1)
    m4 = (d**4).mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        g1 = m3 / m2**1.5
        g2 = m4 / m2**2 - 3.0
        # bias-corrected sample skewness / excess kurtosis (scipy bias=False)
        f["G15"] = np.where(m2 > 0, g1 * np.sqrt(n * (n - 1)) / (n - 2), np.nan)
        f["G16"] = np.where(m2 > 0, ((n + 1) * g2 + 6.0) * (n - 1) / ((n - 2) * (n - 3)), np.nan)
    sig = 1.4826 * np.median(np.abs(rm), axis=1)
    tot2 = (rm**2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        jump = (rm**2 * (np.abs(rm) > 4.0 * sig[:, None])).sum(axis=1)
        f["G17"] = np.where((sig > 0) & (tot2 > 0), jump / tot2, np.nan)

    # --- volume / price
    f["G18"] = vs[:, 0:6].sum(axis=1) + vs[:, 42:48].sum(axis=1)
    f["G19"] = np.log(((v * (rm > 0)).sum(axis=1) + 1.0) / ((v * (rm < 0)).sum(axis=1) + 1.0))
    vt = v.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f["G20"] = np.where(vt > 0, (np.sign(rm) * v).sum(axis=1) / vt, np.nan)
        dv, da = g("volume"), g("amount")
        f["G21"] = np.where((dv > 0) & (da > 0) & (cls > 0), np.log((da / dv) / cls), np.nan)
    f["G22"] = _row_corr(rm, v)
    top = np.argsort(-a, axis=1, kind="stable")[:, :24]
    at = np.take_along_axis(a, top, axis=1)
    st = np.sign(np.take_along_axis(rm, top, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        f["G23"] = np.where(at.sum(axis=1) > 0, (st * at).sum(axis=1) / at.sum(axis=1), np.nan)
    f["G24"] = vs[:, 45:48].sum(axis=1)

    # --- A-share specific (limit prices from the index; tolerance 0.005 CNY)
    has_lu = np.isfinite(lu)
    touch = np.where(has_lu[:, None], mh >= (lu - TOL)[:, None], False)
    touch = np.where(np.isfinite(mh), touch, False)
    ft = _first_true(touch)
    f["G25"] = np.where(has_lu, (ft >= 0).astype(np.float64), np.nan)
    f["G26"] = np.where(ft >= 0, ft / 239.0, np.nan)
    sealed = np.where(has_lu[:, None], cf >= (lu - TOL)[:, None], False)
    pos = np.arange(240)[None, :]
    after = (pos >= ft[:, None]) & (ft[:, None] >= 0)
    opens = sealed[:, :-1] & ~sealed[:, 1:] & after[:, 1:]  # sealed at i-1 -> unsealed at i, i after first touch
    f["G27"] = np.where(has_lu, opens.sum(axis=1).astype(np.float64), np.nan)
    n_after = after.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f["G28"] = np.where(ft >= 0, (sealed & after).sum(axis=1) / n_after, np.nan)
    f["G29"] = np.where(has_lu, (cls >= lu - TOL).astype(np.float64), np.nan)
    f["v930"] = g("v930_share") * g("volume")  # input of G30 (pass 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        f["G31"] = np.log(cf[:, COL_1500 - 1] / cf[:, COL_1457 - 1])
    pca = idx["post_close_auction"].to_numpy()
    f["G32"] = np.where(pca, g("r_close_auction"), np.nan)
    o1301 = mins["open"][:, COL_1301].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        f["G33"] = np.where(mins["volume"][:, COL_1301] > 0, np.log(o1301 / cf[:, COL_1130 - 1]), np.nan)
    f["G34"] = np.minimum(0.0, R.min(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        f["G35"] = np.where(f["G34"] < -0.005, np.clip((R[:, 47] - f["G34"]) / (-f["G34"]), -1.0, 3.0), np.nan)
    rden = np.abs(resid).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f["G36"] = np.where(rden > 0, np.abs(resid.sum(axis=1)) / rden, np.nan)
    # smart money: S = |rm|/sqrt(vol) over traded minutes, descending; take minutes until cum vol >= 20% of day vol
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.where(v > 0, np.abs(rm) / np.sqrt(v), -np.inf)
    order = np.argsort(-S, axis=1, kind="stable")
    vo = np.take_along_axis(v, order, axis=1)
    ao = np.take_along_axis(a, order, axis=1)
    cum_prev = np.cumsum(vo, axis=1) - vo
    take = (cum_prev < 0.2 * vt[:, None]) & (vo > 0)
    sv, sa = (vo * take).sum(axis=1), (ao * take).sum(axis=1)
    at_all = a.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f["G37"] = np.where((sv > 0) & (vt > 0) & (at_all > 0), np.log((sa / sv) / (at_all / vt)), np.nan)
    ld_ok = np.isfinite(ld)
    tdn = np.where(ld_ok[:, None] & np.isfinite(ml), ml <= (ld + TOL)[:, None], False)
    f["G43"] = np.where(ld_ok, tdn.any(axis=1).astype(np.float64), np.nan)
    op = idx["one_price"].to_numpy()
    f["G44"] = np.where(op & (cls > ref), 1.0, np.where(op & (cls < ref), -1.0, 0.0))

    # --- per-day inputs of the 20-day statistics
    f["R47"] = R[:, 47]
    with np.errstate(divide="ignore", invalid="ignore"):
        vr1 = rm.var(axis=1, ddof=1)
        f["vr_daily"] = np.where(vr1 > 0, rb.var(axis=1, ddof=1) / (5.0 * vr1), np.nan)
    f["_rb"] = rb  # (G, 48), used for the intraday-beta sufficient statistics
    return f


def market_block_returns(rb: np.ndarray, date_codes: np.ndarray, sample: np.ndarray) -> np.ndarray:
    """(G, 48) market block return per row = same-day median rb over `sample` rows (meta_eligible & ~anomaly)."""
    out = np.full_like(rb, np.nan)
    for dcode in np.unique(date_codes):
        rows = np.flatnonzero(date_codes == dcode)
        s = rows[sample[rows]]
        if len(s):
            out[rows] = np.nanmedian(rb[s], axis=0)
    return out


def beta_suff_stats(rb: np.ndarray, mkt: np.ndarray) -> dict[str, np.ndarray]:
    ok = np.isfinite(rb) & np.isfinite(mkt)
    x, y = np.where(ok, mkt, 0.0), np.where(ok, rb, 0.0)
    return {"b_n": ok.sum(axis=1).astype(np.float64), "b_sx": x.sum(axis=1), "b_sy": y.sum(axis=1),
            "b_sxx": (x * x).sum(axis=1), "b_sxy": (x * y).sum(axis=1)}


def month_frame(ms: MonthSlice) -> pl.DataFrame:
    """Pass-1 output for one cache month: symbol, date, flags, daily features, and 20-day-stat inputs."""
    idx = ms.index
    mins = load_minute_dense(ms, fields=("open", "high", "low", "close", "volume", "amount"))
    f = daily_features(np.asarray(ms.blocks), idx, mins)
    del mins
    rb = f.pop("_rb")
    anom = idx["anomaly_any"].to_numpy()
    sample = idx["meta_eligible"].to_numpy() & ~anom
    dcodes = idx["date"].rank("dense").to_numpy().astype(np.int64)
    mkt = market_block_returns(rb, dcodes, sample)
    bs = beta_suff_stats(rb, mkt)
    cols = {col(k) if k.startswith("G") else k: v for k, v in f.items()}
    cols.update(bs)
    out = idx.select(["symbol", "date", "in_meta", "meta_eligible", "anomaly_any", "post_close_auction"]).with_columns(
        [pl.Series(k, np.asarray(v, dtype=np.float64)) for k, v in cols.items()]
    )
    return out

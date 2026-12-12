"""E070 Amendment B7 (spec `L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md` §9), step 1: export per-trade swing returns.

Same pipeline as B6 (`study_b6_level.main`): 14:55 first-red-brick events, B3 swing (14:55 entry -> first green brick
14:55 exit, T+1, 60d cap, user fees), 1-to-1 same-day 2c control. Added for B7:
  - a RANDOM-DAY control per event: same stock, a random non-event eligible day in the same span, same entry/exit rule;
  - swings are simulated for ALL events (2013-01..) so the causal B5 personality features (L5, W5) can be computed;
  - attributes: V0, V0 fixed bucket, V0 causal yearly tercile, pos250 (+ tercile), Top (high position + high volume),
    B4 state, L5, W5 (+ n_hist), year, span.
Output: `<out-dir>/b7_trades.parquet` long table (set in {event, c2c, rand}), one row per simulated trade, attributes of
the parent event on every row. Heavy (full daily matrices, ~6.5 GB): runs as an ops job under `tools/ops/heavy_lock.py`.
No new outcome metric is computed here.
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "12")
os.environ.setdefault("OMP_NUM_THREADS", "12")

import argparse
import datetime as dt
import gc
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from research_reframe.common.exec_v2 import statutory_limit_price
from research_reframe.common.resources import tree_rss_gib
from research_reframe.l7.patterns.run_patterns import _load_daily_matrices
from research_reframe.l7.patterns.study_b3_swing import (
    DISC_END,
    DISC_START,
    OUT_DIR,
    REP_END,
    REP_START,
    compute_1455_brick_and_states,
    load_or_build_1455_table,
    simulate_swing_trades,
)
from research_reframe.l7.patterns.study_b4_state import compute_b4_states_2d
from research_reframe.l7.patterns.study_b5_personality import assign_causal_yearly_terciles, compute_b5_personality_features
from research_reframe.l7.patterns.study_b6_level import assign_v0_fixed_buckets, compute_b6_level_matrices
from research_reframe.l7.patterns.study_b7_distribution import welch_dominant_period

SEED_RAND = 20261212


def build(out_dir: Path) -> dict:
    t0 = time.time()
    D = _load_daily_matrices()
    df1455 = load_or_build_1455_table()
    dates: list[dt.date] = D["dates"]
    symbols: list[str] = D["symbols"]
    d2i, s2i = D["d2i"], D["s2i"]
    T, S = D["close"].shape
    hi1455 = np.full((T, S), np.nan)
    lo1455 = np.full((T, S), np.nan)
    px1455 = np.full((T, S), np.nan)
    f = df1455.filter(pl.col("date").is_in(dates) & pl.col("symbol").is_in(symbols))
    di = f["date"].replace_strict(d2i).to_numpy().astype(np.int32)
    si = f["symbol"].replace_strict(s2i).to_numpy().astype(np.int32)
    hi1455[di, si], lo1455[di, si], px1455[di, si] = f["high_1455"].to_numpy(), f["low_1455"].to_numpy(), f["px_1455"].to_numpy()
    del df1455, f, di, si
    gc.collect()
    fac = D["factor"]
    hi_a, lo_a, px_a = hi1455 * fac, lo1455 * fac, px1455 * fac
    # causal 14:55 limit flags (identical to B6)
    lim_up = np.zeros((T, S), dtype=bool)
    lim_dn = np.zeros((T, S), dtype=bool)
    for t in range(1, T):
        ref_t, p_t = D["prev_close_on_t"][t], px1455[t]
        ratio = np.where(np.isfinite(ref_t) & (ref_t > 0.0) & np.isfinite(p_t), p_t / ref_t - 1.0, 0.0)
        for s in np.flatnonzero(ratio >= 0.045):
            lim = statutory_limit_price(symbols[s], dates[t], float(ref_t[s]), up=True, is_st=bool(D["is_st"][t, s]))
            if lim is not None and abs(float(p_t[s]) - lim) < 0.0051:
                lim_up[t, s] = True
        for s in np.flatnonzero(ratio <= -0.045):
            lim = statutory_limit_price(symbols[s], dates[t], float(ref_t[s]), up=False, is_st=bool(D["is_st"][t, s]))
            if lim is not None and abs(float(p_t[s]) - lim) < 0.0051:
                lim_dn[t, s] = True
    bs = compute_1455_brick_and_states(D["hi_adj"], D["lo_adj"], D["cl_adj"], hi_a, lo_a, px_a)
    st_b4 = compute_b4_states_2d(D["hi_adj"], D["lo_adj"], D["cl_adj"], D["amount"])
    lvl = compute_b6_level_matrices(bs["brick_eod"], bs["brick_1455"], D["elig_base"])
    log_mcap = np.where(np.isfinite(D["pit_mcap"]) & (D["pit_mcap"] > 0.0), np.log(D["pit_mcap"]), np.nan)
    ret1 = np.where(np.isfinite(D["prev_close_on_t"]) & (D["prev_close_on_t"] > 0.0) & np.isfinite(px1455), px1455 / D["prev_close_on_t"] - 1.0, np.nan)
    ret5 = np.full((T, S), np.nan)
    ok5 = np.isfinite(D["cl_adj"][:-6]) & np.isfinite(D["cl_adj"][5:-1]) & (D["cl_adj"][:-6] > 0.0)
    ret5[6:][ok5] = D["cl_adj"][5:-1][ok5] / D["cl_adj"][:-6][ok5] - 1.0
    elig_entry = D["elig_base"] & np.isfinite(px_a) & (px_a > 0.0) & (~lim_up)
    ev_mask = bs["first_red_1455"] & elig_entry
    in_full = np.array([dt.date(2013, 1, 1) <= d <= REP_END for d in dates], dtype=bool)
    in_full[-1] = False
    ts_ev, ss_ev = (x.astype(np.int32) for x in np.nonzero(ev_mask & in_full[:, None]))
    N = len(ts_ev)
    ev_dates = [dates[int(t)] for t in ts_ev]
    sim = dict(dates=dates, entry_px_adj=px_a, exit_px_adj=px_a, hi_adj=D["hi_adj"], lo_adj=D["lo_adj"], is_green_exit=bs["is_green_1455"],
               tradable=D["tradable"], exit_blocked_dn=lim_dn)
    print(f"[B7] events {N:,}; simulating swings for all events ...", flush=True)
    sw = simulate_swing_trades(ts_ev, ss_ev, **sim)
    r_ev, hd_ev = sw["r_net"], sw["hold_days"]
    feat5 = compute_b5_personality_features(ts_ev, ss_ev, hd_ev, r_ev, T, S)
    v0 = lvl["V0"][ts_ev, ss_ev]
    v0_terc, _ = assign_causal_yearly_terciles(v0, np.ones(N, dtype=np.int32), ev_dates)
    pos = st_b4["pos250"][ts_ev, ss_ev]
    pos_terc, _ = assign_causal_yearly_terciles(pos, np.ones(N, dtype=np.int32), ev_dates)
    in_eval = np.array([d >= DISC_START for d in ev_dates])
    # 1-to-1 same-day 2c (identical to B6)
    match_s = np.full(N, -1, dtype=np.int32)
    by_t: dict[int, list[int]] = {}
    for i in np.flatnonzero(in_eval):
        by_t.setdefault(int(ts_ev[i]), []).append(int(i))
    for t, idxs in by_t.items():
        ia = np.array(idxs, dtype=np.int32)
        es = ss_ev[ia]
        ok = np.isfinite(log_mcap[t, es]) & np.isfinite(ret1[t, es]) & np.isfinite(ret5[t, es]) & np.isfinite(D["vol20"][t, es])
        if not ok.any():
            continue
        ia, es = ia[ok], es[ok]
        ps = np.flatnonzero(elig_entry[t] & (~bs["first_red_1455"][t]) & np.isfinite(log_mcap[t]) & np.isfinite(ret1[t]) & np.isfinite(ret5[t]) & np.isfinite(D["vol20"][t]))
        if len(ps) < 20:
            continue
        al = np.concatenate([es, ps])
        F = np.column_stack([log_mcap[t, al], ret1[t, al], ret5[t, al], D["vol20"][t, al]])
        Z = (F - F.mean(axis=0)) / np.maximum(F.std(axis=0), 1e-8)
        d2 = np.sum((Z[: len(es), None, :] - Z[None, len(es):, :]) ** 2, axis=2)
        match_s[ia] = ps[np.argmin(d2, axis=1)].astype(np.int32)
    has2c = match_s >= 0
    sw2c = simulate_swing_trades(ts_ev[has2c], match_s[has2c], **sim)
    # random-day control: same stock, random eligible non-event day in the same span (seeded, reproducible)
    rng = np.random.default_rng(SEED_RAND)
    span_of_t = np.where(np.array([DISC_START <= d <= DISC_END for d in dates]), 0, np.where(np.array([REP_START <= d <= REP_END for d in dates]), 1, -1))
    span_of_t[-1] = -1
    cand = elig_entry & (~bs["first_red_1455"])
    rand_t = np.full(N, -1, dtype=np.int32)
    for s in np.unique(ss_ev[in_eval]):
        ev_i = np.flatnonzero(in_eval & (ss_ev == s))
        for sp in (0, 1):
            pool = np.flatnonzero(cand[:, s] & (span_of_t == sp))
            sel = ev_i[span_of_t[ts_ev[ev_i]] == sp]
            if len(pool) and len(sel):
                rand_t[sel] = pool[rng.integers(0, len(pool), len(sel))]
    hasr = rand_t >= 0
    swr = simulate_swing_trades(rand_t[hasr], ss_ev[hasr], **sim)
    span = np.where(np.array([DISC_START <= d <= DISC_END for d in ev_dates]), "discovery", np.where(np.array([REP_START <= d <= REP_END for d in ev_dates]), "replication", "warmup"))
    base = pl.DataFrame({
        "event_id": np.arange(N, dtype=np.int64), "date": ev_dates, "symbol": [symbols[s] for s in ss_ev], "span": span,
        "V0": v0, "V0_fixed": assign_v0_fixed_buckets(v0).astype(np.int8), "V0_tercile": v0_terc.astype(np.int8),
        "pos250": pos, "pos250_tercile": pos_terc.astype(np.int8), "top": st_b4["top_high_vol"][ts_ev, ss_ev],
        "b4_state": st_b4["state_b4"][ts_ev, ss_ev], "L5": feat5["L5"], "W5": feat5["W5"], "n_hist": feat5["n_hist"],
    })
    ev = base.with_columns(pl.lit("event").alias("set"), pl.Series("r_net", r_ev), pl.Series("hold_days", hd_ev),
                           pl.Series("trade_date", ev_dates), pl.Series("trade_symbol", [symbols[s] for s in ss_ev]))
    c2 = base.filter(pl.Series(has2c)).with_columns(pl.lit("c2c").alias("set"), pl.Series("r_net", sw2c["r_net"]), pl.Series("hold_days", sw2c["hold_days"]),
                                                     pl.Series("trade_date", [ev_dates[i] for i in np.flatnonzero(has2c)]),
                                                     pl.Series("trade_symbol", [symbols[s] for s in match_s[has2c]]))
    rd = base.filter(pl.Series(hasr)).with_columns(pl.lit("rand").alias("set"), pl.Series("r_net", swr["r_net"]), pl.Series("hold_days", swr["hold_days"]),
                                                    pl.Series("trade_date", [dates[t] for t in rand_t[hasr]]),
                                                    pl.Series("trade_symbol", [symbols[s] for s in ss_ev[hasr]]))
    out = pl.concat([ev, c2, rd], how="vertical")
    # N005 lens: B6 (the anchor) kept pre-BSE NEEQ-era rows; flag them so the analysis can report ex-pre-BSE
    from research_reframe.common.reference import load_pre_bse_cutoffs, pre_bse_flag

    cut = load_pre_bse_cutoffs()
    out = out.with_columns((pre_bse_flag(out, cutoffs=cut) | pre_bse_flag(out, symbol_col="trade_symbol", date_col="trade_date", cutoffs=cut)).alias("pre_bse"))
    assert out["trade_date"].max() <= REP_END and out["date"].max() <= REP_END
    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_parquet(out_dir / "b7_trades.parquet")
    # per-stock Welch dominant period of the EOD brick-value series, per span (stocks with >= 250 finite days)
    prow = []
    for sp_name, (a, b) in (("discovery", (DISC_START, DISC_END)), ("replication", (REP_START, REP_END))):
        tm = np.array([a <= d <= b for d in dates], dtype=bool)
        blk = bs["brick_eod"][tm]
        for s in range(S):
            prow.append({"symbol": symbols[s], "span": sp_name, **welch_dominant_period(blk[:, s])})
    pl.DataFrame(prow).write_parquet(out_dir / "b7_periodogram.parquet")
    meta = {"n_events": N, "n_eval_events": int(in_eval.sum()), "n_2c": int(has2c.sum()), "n_rand": int(hasr.sum()), "n_rows_pre_bse": int(out["pre_bse"].sum()), "seed_rand": SEED_RAND,
            "b6_anchor_counts": {"events_total": 1051112, "eval_events": 1037903, "matched_2c": 1033545}, "elapsed_s": round(time.time() - t0, 1),
            "rss_gib": round(tree_rss_gib(), 2)}
    (out_dir / "b7_trades_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR / "b7")
    a = ap.parse_args(argv)
    m = build(a.out_dir)
    print(f"[B7] export done: {m}", flush=True)


if __name__ == "__main__":
    from tools.ops.heavy_lock import heavy_job

    with heavy_job("E070_B7_export", session=os.environ.get("QUANT_SESSION"), job=os.environ.get("QUANT_JOB")):
        main()

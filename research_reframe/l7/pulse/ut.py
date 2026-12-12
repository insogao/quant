"""E073 modes U (ideal T+0, reference only) and T (trading around the base book) on one trading day.

U: the first event of each stock-day per cell (M12: "first event", executable), round trip per the cell's exit, account
   layer = 300k CNY, ticket 10k (30 slots) / 30k (10 slots), FCFS by entry time, <= 2 entries per minute.
T: only shares held at the close of t-1 AND still held by the base book at the close of t (after its t+1-open rebalance),
   price <= 100. "Expect down" -> sell-first then buy back; "expect up" -> buy-first with reserve cash c, then sell old
   shares. A recovery leg that cannot fill by the close is completed at the NEXT-DAY OPEN (spec §1).
Outputs are additive daily CNY P&L per (cell, variant); costs are kept per component so cost lenses can be applied later.
"""
from __future__ import annotations

import numpy as np

from research_reframe.l7.pulse import costs as C
from research_reframe.l7.pulse.daydata import N_MIN, Day
from research_reframe.l7.pulse.execution import bucket_of, portfolio_select, random_control_entries, simulate_trades

COST_LENSES = {"main": {"comm": "user", "cs": False, "imp": 1.0}, "c25min5": {"comm": "c25min5", "cs": False, "imp": 1.0},
               "cs": {"comm": "user", "cs": True, "imp": 1.0}, "imp2": {"comm": "user", "cs": False, "imp": 2.0},
               "imp3": {"comm": "user", "cs": False, "imp": 3.0}}
VARIANTS = {"main": ("next_vwap", 1, 10000.0, 30), "open": ("next_open", 1, 10000.0, 30), "worst": ("worst", 1, 10000.0, 30),
            "lat3": ("next_vwap", 3, 10000.0, 30), "lat5": ("next_vwap", 5, 10000.0, 30), "t30k": ("next_vwap", 1, 30000.0, 10)}


def map_action(up: np.ndarray, dn: np.ndarray, action: str) -> tuple[np.ndarray, np.ndarray]:
    """(G, 240) masks -> first event per row: (m_sig, side); m_sig = -1 if none. follow: up -> +1, down -> -1; fade: reversed."""
    anyev = up | dn
    has = anyev.any(axis=1)
    m = np.where(has, anyev.argmax(axis=1), -1)
    first_up = has & up[np.arange(len(m)), np.clip(m, 0, N_MIN - 1)]
    side = np.where(first_up, 1, -1)
    if action == "fade":
        side = -side
    return m, np.where(has, side, 0)


def cs_at_signal(d: Day, window: int = 30) -> np.ndarray:
    """Corwin-Schultz spread averaged over the trailing `window` bars up to the signal bar (G, 240); NaN-safe."""
    cs = C.corwin_schultz(d.h, d.lo)
    x = np.nan_to_num(cs)
    n = np.isfinite(cs).astype(np.float64)
    cx, cn = np.cumsum(x, axis=1), np.cumsum(n, axis=1)
    sx, sn = cx.copy(), cn.copy()
    sx[:, window:] -= cx[:, :-window]
    sn[:, window:] -= cn[:, :-window]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sn >= 5, sx / sn, np.nan)


def round_trip_costs(d: Day, tr: dict, ticket: float, cs_sig: np.ndarray, date) -> dict[str, np.ndarray]:
    """Per-trade total cost (CNY) under each cost lens; entry leg sells iff short, exit leg sells iff long."""
    g, side = tr["g"], tr["side"]
    out = {}
    q = ticket / np.where(tr["p_in"] > 0, tr["p_in"], np.nan)
    v_in = np.full(len(g), ticket)
    v_out = q * tr["p_out"]
    sig, amt = d.sigma_d[g], d.amt20[g]
    cs = cs_sig[g, np.clip(tr["m_sig"], 0, N_MIN - 1)]
    for name, L in COST_LENSES.items():
        csl = cs if L["cs"] else None
        c_in = C.total(C.leg_cost(v_in, tr["p_in"], side < 0, date, sig, amt, comm=L["comm"], cs_spread=csl, impact_mult=L["imp"]))
        c_out = C.total(C.leg_cost(v_out, tr["p_out"], side > 0, date, sig, amt, comm=L["comm"], cs_spread=csl, impact_mult=L["imp"]))
        out[name] = np.where(tr["filled"], c_in + c_out, 0.0)
    return out


def u_day(d: Day, sigs: dict, cells: list[dict], rng: np.random.Generator, day_code: int, keep_trades: bool = True):
    """Mode U for one day. Returns (agg_rows, trade_rows)."""
    cs_sig = cs_at_signal(d)
    agg, trades = [], []
    for cell in cells:
        up, dn, sig1_full = sigs[cell["sid"]]
        m, side = map_action(up, dn, cell["action"])
        g = np.flatnonzero(m >= 0)
        if len(g) == 0:
            continue
        m_g, side_g = m[g], side[g]
        sig1 = sig1_full[g, m_g] if sig1_full is not None else np.full(len(g), np.nan)
        k_win = int(cell.get("k", 5))
        for vname, (lens, lat, ticket, slots) in VARIANTS.items():
            tr = simulate_trades(d, g, m_g, side_g, sig1, cell["exit"], ticket=ticket, lens=lens, latency=lat)
            costs = round_trip_costs(d, tr, ticket, cs_sig, d.date)
            pnl_gross = np.where(tr["filled"], ticket * tr["gross_ret"], 0.0)
            acc = portfolio_select(np.full(len(g), day_code), tr["entry_bar"], tr["exit_bar"], g, slots=slots)
            row = {"cell": cell["cell"], "variant": vname, "date": d.date, "n_ev": len(g), "n_fill": int(tr["filled"].sum()),
                   "n_no_trade": int((tr["why_in"] == 1).sum()), "n_thin": int((tr["why_in"] == 2).sum()),
                   "n_blocked": int((tr["why_in"] == 3).sum()), "n_acc": int(acc.sum()),
                   "gross": float(pnl_gross[acc].sum()), "turnover": float(2 * ticket * acc.sum())}
            for cname, cvec in costs.items():
                row[f"cost_{cname}"] = float(cvec[acc].sum())
            if vname == "main":
                # matched random control: same stock-day, same session bucket, outside the event window, same exit / side
                lo_blk = m_g - k_win + 1
                hi_blk = np.where(tr["exit_bar"] >= 0, tr["exit_bar"], m_g + 1)
                m_c = random_control_entries(d, g, m_g, lo_blk, hi_blk, rng)
                okc = m_c >= 0
                ex_c = cell["exit"]
                if ex_c["kind"] in ("close", "at"):
                    # spec "same holding period": the control holds as many minutes as its event did (close -> bar 240)
                    hold_len = np.maximum(np.where(tr["filled"], tr["exit_bar"] - tr["entry_bar"], 1), 1)
                    ex_c = {"kind": "hold", "h": hold_len[okc], "m": 0}
                trc = simulate_trades(d, g[okc], m_c[okc], side_g[okc], sig1[okc], ex_c, ticket=ticket, lens=lens, latency=lat)
                cc = round_trip_costs(d, trc, ticket, cs_sig, d.date)
                cg = np.zeros(len(g))
                cm = np.zeros(len(g))
                cf = np.zeros(len(g), dtype=bool)
                cg[okc] = np.where(trc["filled"], ticket * trc["gross_ret"], 0.0)
                cm[okc] = cc["main"]
                cf[okc] = trc["filled"]
                both = acc & cf
                row.update({"n_ctrl": int(both.sum()), "gross_ev_matched": float(pnl_gross[both].sum()), "cost_ev_matched": float(costs["main"][both].sum()),
                            "gross_ctrl": float(cg[both].sum()), "cost_ctrl": float(cm[both].sum())})
                near = np.isfinite(d.lu[g]) & (d.cff[g, m_g] >= 0.98 * d.lu[g])
                row["n_near_limit"] = int((acc & near).sum())
                ex = cell["exit"]
                store = (ex["kind"] in ("close", "at")) or (ex["kind"] == "hold" and ((ex["h"] == 15 and ex["m"] == 0) or cell["family"] == "period"))
                if keep_trades and store:  # per-trade rows only for representative exits (size); all exits are in the aggregates
                    with np.errstate(invalid="ignore", divide="ignore"):
                        amp = np.abs(np.log(d.cff[g, m_g] / np.where(m_g - k_win >= 0, d.cff[g, np.clip(m_g - k_win, 0, None)], d.p0[g])))
                    for j in np.flatnonzero(tr["filled"] & acc):  # account-level accepted trades only
                        trades.append((cell["cell"], d.date, d.symbols[g[j]], int(side_g[j]), int(m_g[j]), int(tr["exit_bar"][j]),
                                       float(tr["p_in"][j]), float(tr["p_out"][j]), float(tr["gross_ret"][j]), float(costs["main"][j] / ticket),
                                       bool(acc[j]), int(bucket_of(np.array([m_g[j]]))[0]), bool(near[j]), float(amp[j]),
                                       bool(tr["stop"][j]), bool(tr["take"][j]), bool(tr["exit_close"][j]),
                                       float(cg[j] / ticket) if cf[j] else np.nan))
            agg.append(row)
    return agg, trades


TRADE_COLS = ["cell", "date", "symbol", "side", "m_sig", "exit_bar", "p_in", "p_out", "gross_ret", "cost_ret_main", "accepted", "bucket",
              "near_limit", "amp", "stop", "take", "exit_close", "ctrl_gross_ret"]


def t_day(d: Day, sigs: dict, cells: list[dict], hold: dict[str, tuple[float, float]], next_open: dict[str, float],
          reserves_cny: dict[str, float]):
    """Mode T for one day. `hold`: symbol -> (T-able shares, base price) for positions held at close t-1 AND close t.
    Returns per-cell rows with T P&L (CNY) for sell-first (expect down) and buy-first (expect up, uses reserve cash FCFS)."""
    rows = []
    if not hold:
        return rows
    pos = {s: i for i, s in enumerate(d.symbols)}
    held = [(pos[s], q, s) for s, (q, _) in hold.items() if s in pos and q > 0]
    if not held:
        return rows
    gh = np.array([h[0] for h in held])
    qh = np.array([h[1] for h in held], dtype=np.float64)
    sh = [h[2] for h in held]
    for cell in cells:
        up, dn, sig1_full = sigs[cell["sid"]]
        m, side = map_action(up[gh], dn[gh], cell["action"])
        sel = np.flatnonzero(m >= 0)
        res = {"cell": cell["cell"], "date": d.date, "n_table": len(gh), "n_ev": len(sel)}
        pnl_sf, n_sf, n_fail, cost_sf = 0.0, 0, 0, 0.0
        if len(sel):
            g = gh[sel]
            mm, ss, q = m[sel], side[sel], qh[sel]
            sig1 = sig1_full[g, mm] if sig1_full is not None else np.full(len(g), np.nan)
            ticket = q * d.cff[g, mm]
            # first leg direction = side (expect down -> sell first = side -1)
            tr = simulate_trades(d, g, mm, ss, sig1, cell["exit"], ticket=ticket)  # participation checked per position size
            fail = tr["filled"] & tr["exit_close"] & (np.where(ss < 0, d.close_off[g] >= d.lu[g] - 0.005, d.close_off[g] <= d.ld[g] + 0.005))
            nxt = np.array([next_open.get(sh[sel[j]], np.nan) for j in range(len(sel))])
            p_out = np.where(fail & np.isfinite(nxt), nxt, tr["p_out"])
            gross = np.where(tr["filled"], q * ss * (p_out - tr["p_in"]), 0.0)
            v = q * tr["p_in"]
            c_in = C.total(C.leg_cost(v, tr["p_in"], ss < 0, d.date, d.sigma_d[g], d.amt20[g]))
            c_out = C.total(C.leg_cost(q * p_out, p_out, ss > 0, d.date, d.sigma_d[g], d.amt20[g]))
            cst = np.where(tr["filled"], c_in + c_out, 0.0)
            sf = tr["filled"] & (ss < 0)
            bf = tr["filled"] & (ss > 0)
            pnl_sf, cost_sf, n_sf = float(gross[sf].sum()), float(cst[sf].sum()), int(sf.sum())
            n_fail = int(fail.sum())
            # buy-first needs reserve cash: FCFS by entry bar, one budget per reserve level
            order = np.argsort(np.where(bf, tr["entry_bar"], 10**6), kind="stable")
            for rname, rcny in reserves_cny.items():
                used, bf_ok = 0.0, np.zeros(len(sel), dtype=bool)
                for j in order:
                    if bf[j] and used + v[j] <= rcny:
                        bf_ok[j] = True
                        used += v[j]
                res[f"n_buy_first_{rname}"] = int(bf_ok.sum())
                res[f"gross_buy_first_{rname}"] = float(gross[bf_ok].sum())
                res[f"cost_buy_first_{rname}"] = float(cst[bf_ok].sum())
        else:
            for rname in reserves_cny:
                res.update({f"n_buy_first_{rname}": 0, f"gross_buy_first_{rname}": 0.0, f"cost_buy_first_{rname}": 0.0})
        res.update({"n_sell_first": n_sf, "gross_sell_first": pnl_sf, "cost_sell_first": cost_sf, "n_recovery_fail": n_fail})
        rows.append(res)
    return rows

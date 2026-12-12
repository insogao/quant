"""E073 frozen grid (spec v0.2 §3, §1). `python -m research_reframe.l7.pulse.grid` writes grid.json + its sha256 and logs
the sha256 to the attempts ledger BEFORE any run (the runner refuses to start if grid.json's sha256 differs).

Cells
- signals (distinct specs, evaluated once per day):
    pulse  k in {3,5,15,30} x theta in {3,4} x v in {1.5,3}                       16
    lm     Lee-Mykland 1-min jump (alpha 1%)                                          1
    mom    Gao et al. market intraday momentum, use in {mkt, own}                     2
    period Heston-Korajczyk-Sadka, n in {5,20} x gran in {5,30} min                   4
    vwapdev theta in {2,3}                                                            2
    bvc    w in {3,6} blocks x theta in {0.5,0.7}                                     4
- actions: pulse / lm / bvc: {follow, fade}; vwapdev: fade; mom, period: follow (their literature direction)
- U / T cells = signal x action x exit; exits = {hold h in {5,15,30,60} min} x {stop/take m in {0,1}} + {close} (9),
  except mom (exit at 14:56 bar or close: 2) and period (exit at slot end: 1).
- E policies (execution timing of ledger trades): controls {open, dayvwap, twap} + signal x action x deadline in {10:30, 14:56}
  (a sell executes at the first "expect down" event, a buy at the first "expect up" event, else at the deadline bar).
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRID_PATH = HERE / "grid.json"
EXITS = [{"kind": "hold", "h": h, "m": m} for h in (5, 15, 30, 60) for m in (0, 1)] + [{"kind": "close"}]


def signal_specs() -> list[dict]:
    s = []
    for k, th, v in itertools.product((3, 5, 15, 30), (3.0, 4.0), (1.5, 3.0)):
        s.append({"sid": f"pulse_k{k}_t{th:g}_v{v:g}", "family": "pulse", "k": k, "theta": th, "v": v})
    s.append({"sid": "lm_a1", "family": "lm"})
    for use in ("mkt", "own"):
        s.append({"sid": f"mom_{use}", "family": "mom", "use": use})
    for n, gran in itertools.product((5, 20), (5, 30)):
        s.append({"sid": f"period_n{n}_g{gran}", "family": "period", "n": n, "gran": gran})
    for th in (2.0, 3.0):
        s.append({"sid": f"vwapdev_t{th:g}", "family": "vwapdev", "theta": th})
    for w, th in itertools.product((3, 6), (0.5, 0.7)):
        s.append({"sid": f"bvc_w{w}_t{th:g}", "family": "bvc", "w": w, "theta": th})
    return s


def actions_for(family: str) -> tuple[str, ...]:
    return {"pulse": ("follow", "fade"), "lm": ("follow", "fade"), "bvc": ("follow", "fade"), "vwapdev": ("fade",),
            "mom": ("follow",), "period": ("follow",)}[family]


def exits_for(sp: dict) -> list[dict]:
    if sp["family"] == "mom":
        return [{"kind": "at", "m_exit": 235}, {"kind": "close"}]
    if sp["family"] == "period":
        return [{"kind": "hold", "h": sp["gran"], "m": 0}]
    return EXITS


def exit_id(e: dict) -> str:
    if e["kind"] == "hold":
        return f"h{e['h']}m{e['m']}"
    if e["kind"] == "at":
        return f"at{e['m_exit']}"
    return "close"


def build_grid() -> dict:
    specs = signal_specs()
    ut = []
    for sp in specs:
        for act in actions_for(sp["family"]):
            for e in exits_for(sp):
                ut.append({"cell": f"{sp['sid']}|{act}|{exit_id(e)}", "sid": sp["sid"], "family": sp["family"], "action": act, "exit": e})
    epol = [{"policy": c, "kind": "control"} for c in ("open", "dayvwap", "twap")]
    for sp in specs:
        if sp["family"] == "mom":
            continue  # fires only at 14:30 for everyone: not a timing policy
        for act in actions_for(sp["family"]):
            for dl in (89, 235):  # deadline minute index: 89 = 10:30 bar, 235 = 14:56 bar
                epol.append({"policy": f"{sp['sid']}|{act}|dl{dl}", "kind": "signal", "sid": sp["sid"], "action": act, "deadline": dl})
    lenses = {
        "fill": ["next_vwap", "next_open", "worst"], "latency_min": [1, 3, 5], "participation_max": 0.20, "min_bar_amount_mult": 10.0,
        "comm": ["user", "c25min5"], "spread": ["tick5bp", "cs"], "impact_mult": [1.0, 2.0, 3.0],
        "ticket_cny": [10000.0, 30000.0], "slots": {"10000": 30, "30000": 10}, "max_entries_per_minute": 2, "capital_cny": 300000.0,
        "t_mode": {"order": ["sell_first", "buy_first"], "reserve_cash": [0.10, 0.20], "price_max": 100.0},
        "e_mode": {"latency_min": [1, 3], "worked_order_lens": "w1: VWAP over consecutive unblocked bars from the order bar until "
                   "cumulative amount >= 10 x ticket (ledger orders can be split); added 2026-12-12 before any outcome run",
                   "scopes": ["sell", "both"], "account_scale": "COMBO packs, CFG_LOT_USER, ticket 300k / M"},
    }
    return {"version": "E073_grid_v1.1", "spec": "L7_INTRADAY_PULSE_SYNTHESIS_v0.2.md", "signals": specs, "ut_cells": ut,
            "e_policies": epol, "lenses": lenses, "n_ut_cells": len(ut), "n_e_policies": len(epol)}


def grid_sha256(path: Path = GRID_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_grid(path: Path = GRID_PATH) -> str:
    g = build_grid()
    path.write_text(json.dumps(g, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    return grid_sha256(path)


def load_grid(path: Path = GRID_PATH, expect_sha: str | None = None) -> dict:
    if expect_sha is not None and grid_sha256(path) != expect_sha:
        raise RuntimeError(f"grid.json sha256 mismatch (frozen {expect_sha[:12]}...)")
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    sha = write_grid()
    g = load_grid()
    print(f"grid.json written: {g['n_ut_cells']} U/T cells, {g['n_e_policies']} E policies, sha256={sha}")

"""Write the QMT v4.1 ETF universe file (schema identical to universe_all_a_shares.json).

Codes = instrument master rows with in_current_lists == True (no liquidity filter, no sealed stats).
    python make_qmt_universe.py [--output PATH] [--codes 510300,159915]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd

INST = Path(r"D:\quant\research_reframe\data\etf\instruments.parquet")
DEFAULT_OUT = Path(r"D:\quant\qmt_data\backfill_20261201\universe_etf.json")


def qmt_code(c: str) -> str:
    return f"{c}.SZ" if c.startswith("1") else f"{c}.SH"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(DEFAULT_OUT))
    ap.add_argument("--codes", default=None, help="explicit comma list (test runs)")
    a = ap.parse_args()
    if a.codes:
        codes = sorted(qmt_code(c.strip()) for c in a.codes.split(",") if c.strip())
        scope = "etf_test"
    else:
        inst = pd.read_parquet(INST, columns=["code", "in_current_lists"])
        codes = sorted(qmt_code(c) for c in inst.loc[inst["in_current_lists"].astype(bool), "code"])
        scope = "etf"
    uni = {
        "schema": "qmt-v41-universe-v1",
        "scope_mode": scope,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "codes": codes,
        "counts": {"total_etfs": len(codes), "total_securities": len(codes)},
        "provenance": {"instrument_master": str(INST), "rule": "in_current_lists == True"},
    }
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(uni, ensure_ascii=True), encoding="ascii")
    tmp.replace(out)
    print(out, len(codes))


if __name__ == "__main__":
    main()

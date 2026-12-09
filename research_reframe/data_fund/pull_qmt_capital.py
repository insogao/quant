"""QMT CAPITALSTRUCTURE (share capital history) for all A-shares via the existing read-only v4.1 bridge.

Phase A: download_history_data(code, 'Capital', '20090101', today) per code (one bridge request each).
Phase B: get_raw_financial_data(CAPITALSTRUCTURE.*, 50 codes, report_type='report_time') per batch.
Raw rows -> holdout/data/fund/_raw/qmt_capital/ (build_capital.py splits research / local / sealed).

Guards: never runs bridge requests on Mon-Fri from 14:45 until max(16:30, today's 15:35 capture logged
[DONE]/[ABORT]/[PAUSE]); requests whose state is not 'returned' are recorded and NEVER resent automatically.
Uses only allowlisted data_call functions; the bridge spools every response under the sealed tree.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from fund_common import RAW, log, save_parquet, write_progress

ADAPTER = Path(r"D:\quant\qmt\adapter_v41")
CAPTURE_LOG = ADAPTER / "daily_capture_v41.log"
OUT = RAW / "qmt_capital"
REQ = OUT / "requests"
DONE_DL = OUT / "done_download"
BAD = OUT / "not_returned"
NAME = "qmt_capital"
FIELDS = ["total_capital", "circulating_capital", "free_float_capital", "restrict_circulating_capital", "m_timetag", "m_anntime"]
TODAY = dt.date.today().strftime("%Y%m%d")


def window_ok() -> tuple[bool, str]:
    now = dt.datetime.now()
    if now.weekday() >= 5:
        return True, "weekend"
    t = now.time()
    if t < dt.time(14, 45):
        return True, "before 14:45"
    if t < dt.time(16, 30):
        return False, "14:45-16:30 protected window"
    tag = f"[{now:%Y%m%d}]"
    try:
        lines = CAPTURE_LOG.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except FileNotFoundError:
        lines = []
    if any(tag in ln and any(k in ln for k in ("[DONE]", "[ABORT]", "[PAUSE]")) for ln in lines):
        return True, "capture finished"
    return False, "waiting for today's capture to finish"


def wait_window():
    while True:
        ok, why = window_ok()
        if ok:
            return
        log(NAME, f"paused: {why}")
        time.sleep(300)


def call(job: str, func: str, args: list, kwargs: dict, timeout: int = 180) -> dict | None:
    wait_window()
    REQ.mkdir(parents=True, exist_ok=True)
    out = REQ / f"{job}.json"
    cmd = ["py", "-3.11", str(ADAPTER / "client.py"), "data_call", "--job", job, "--func", func,
           "--args-json", json.dumps(args), "--kwargs-json", json.dumps(kwargs), "--timeout", str(timeout), "--output", str(out)]
    p = subprocess.run(cmd, cwd=str(ADAPTER), capture_output=True, text=True, timeout=timeout + 120)
    try:
        r = json.loads(out.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        r = {"state": "no_output", "stdout": p.stdout[-300:], "stderr": p.stderr[-300:]}
    if r.get("state") != "returned":
        BAD.mkdir(parents=True, exist_ok=True)
        (BAD / f"{job}.json").write_text(json.dumps(r, ensure_ascii=False)[:5000], encoding="utf-8")
        log(NAME, f"NOT RETURNED {job}: state={r.get('state')} err={str(r.get('error'))[:150]} (recorded, not resent)")
        return None
    return r


def universe() -> list[str]:
    codes = []
    for f in (RAW / "em" / "done").glob("*.json"):
        j = json.loads(f.read_text(encoding="utf-8"))
        if j.get("income", 0) > 0:
            codes.append(f.stem)
    return sorted(codes)


def phase_download(codes):
    DONE_DL.mkdir(parents=True, exist_ok=True)
    t0, n = time.time(), 0
    for c in codes:
        if (DONE_DL / f"{c}.ok").exists() or (BAD / f"capdl_{c}.json").exists():
            continue
        r = call(f"capdl_{c}", "download_history_data", [c, "Capital", "20090101", TODAY], {})
        if r is not None:
            (DONE_DL / f"{c}.ok").write_text(dt.datetime.now().isoformat(), encoding="utf-8")
        n += 1
        if n % 100 == 0:
            done = len(list(DONE_DL.glob("*.ok")))
            log(NAME, f"download {done}/{len(codes)} ({n / (time.time() - t0) * 3600:.0f}/h this run)")
            write_progress(NAME, phase="download", done=done, total=len(codes))


def phase_read(codes):
    ok = [c for c in codes if (DONE_DL / f"{c}.ok").exists()]
    batches = [ok[i:i + 50] for i in range(0, len(ok), 50)]
    for i, b in enumerate(batches):
        p = OUT / "rows" / f"batch_{i:04d}_{b[0]}_{b[-1]}.parquet"
        if p.exists():
            continue
        r = call(f"capread_{i:04d}_{b[0]}_{b[-1]}", "get_raw_financial_data",
                 [[f"CAPITALSTRUCTURE.{f}" for f in FIELDS], b, "20090101", TODAY], {"report_type": "report_time"}, timeout=300)
        if r is None:
            continue
        data = json.loads(gzip.open(r["payload"]["file"]).read().decode())["data"]
        rows = []
        for code, cols in data.items():
            keys = cols.get("CAPITALSTRUCTURE.m_timetag", {})
            for k in keys:
                row = {"secucode": code, "key": k}
                for f in FIELDS:
                    row[f] = cols.get(f"CAPITALSTRUCTURE.{f}", {}).get(k)
                rows.append(row)
        df = pd.DataFrame(rows)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p, index=False)  # raw (may include sealed dates) stays under holdout
        log(NAME, f"read batch {i + 1}/{len(batches)}: {len(df)} rows")
        write_progress(NAME, phase="read", batch=i + 1, batches=len(batches))


def main():
    codes = universe()
    log(NAME, f"universe {len(codes)} codes")
    if "read" not in sys.argv[1:]:
        phase_download(codes)
    phase_read(codes)
    log(NAME, "ALL DONE")


if __name__ == "__main__":
    main()

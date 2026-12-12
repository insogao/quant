"""E073 Colab queues (ops ticket J006): one process per VM runs its queue sequentially under ONE heavy-job lock.

    cd /content/quant && source quant_env.sh
    POLARS_MAX_THREADS=3 nice -n 10 python -m research_reframe.l7.pulse.colab_jobs --queue a --root /content/quant

Queue a: U/T year shards 2013..2018, then mode E replication.
Queue b: U/T year shards 2019..2024, then mode E discovery.
Each step is idempotent (U/T months with existing outputs are skipped; E writes E_<span>.parquet at the end), so a
preempted VM simply re-runs the same command. Every year shard has its own 2-month warm-up (history rings).
"""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")

import argparse
import datetime as dt
import gc
import json
import time
import traceback
from pathlib import Path

GRID_SHA = "0c08e6e28f8766794ea4947bb0e2e277770ab233811887d2ff3f8cc6276fc4e0"
QUEUES = {"a": [("ut", y) for y in range(2013, 2019)] + [("e", "replication")],
          "b": [("ut", y) for y in range(2019, 2025)] + [("e", "discovery")]}


def ut_args(year: int, root: Path) -> list[str]:
    span = "discovery" if year <= 2021 else "replication"
    hold = root / "research_reframe" / "l7" / "pulse" / "out_holdings"
    start = "2013-04-01" if year == 2013 else f"{year}-01-01"
    return ["--start", start, "--end", f"{year}-12-31", "--warm-months", "2", "--grid-sha", GRID_SHA,
            "--holdings", f"L1orig={hold / f'holdings_L1_orig_M30_H5_q0.3_{span}.parquet'}", f"LV1={hold / f'holdings_L_V1_M30_H5_q0.3_{span}.parquet'}",
            "--out-dir", str(root / "research_reframe" / "l7" / "pulse" / "out" / f"ut_{year}")]


def e_args(span: str, root: Path) -> list[str]:
    return ["--span", span, "--grid-sha", GRID_SHA, "--ledgers", "L1_orig:30:5:0.3,L_V1:30:5:0.3",
            "--pack-dir", str(root / "research_reframe" / "l7" / "combo" / "cache"),
            "--out-dir", str(root / "research_reframe" / "l7" / "pulse" / "out" / "e")]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", choices=sorted(QUEUES), required=True)
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("QUANT_DATA_ROOT", "/content/quant")))
    ap.add_argument("--only", default=None, help="comma-separated step ids (e.g. ut2015,e_discovery) to re-run selectively")
    a = ap.parse_args(argv)
    from research_reframe.l7.pulse import e_mode, run

    log = a.root / "research_reframe" / "l7" / "pulse" / "out" / f"queue_{a.queue}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    only = set(a.only.split(",")) if a.only else None
    for kind, arg in QUEUES[a.queue]:
        sid = f"ut{arg}" if kind == "ut" else f"e_{arg}"
        if only and sid not in only:
            continue
        done = a.root / "research_reframe" / "l7" / "pulse" / "out" / ("e" if kind == "e" else f"ut_{arg}") / (f"E_{arg}.parquet" if kind == "e" else "run_meta.json")
        if done.exists() and not only:
            print(f"[queue {a.queue}] {sid} already done, skip", flush=True)
            continue
        t0 = time.time()
        rec = {"step": sid, "start": dt.datetime.now().isoformat(timespec="seconds")}
        try:
            (run.main(ut_args(arg, a.root)) if kind == "ut" else e_mode.main(e_args(arg, a.root)))
            rec["status"] = "ok"
        except Exception as exc:  # keep the queue going; the step is re-run by the next invocation
            rec["status"] = "failed"
            rec["error"] = repr(exc)
            traceback.print_exc()
        rec["elapsed_s"] = round(time.time() - t0, 1)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[queue {a.queue}] {rec}", flush=True)
        gc.collect()


if __name__ == "__main__":
    from tools.ops.heavy_lock import heavy_job

    with heavy_job(f"E073_colab_queue", session=os.environ.get("QUANT_SESSION", "ops"), job=os.environ.get("QUANT_JOB", "J006"),
                   min_free_commit_gib=float(os.environ.get("HEAVY_MIN_FREE_GIB", "16")), resident_reserve_gib=0.0):
        main()

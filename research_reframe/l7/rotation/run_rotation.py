"""CLI runner for L7 ROTATION (I084 / E067) Step 0 (event counts & MDE80 only).

Spec: `research_reframe/l7_design/L7_ROTATION_SYNTHESIS_v0.2.md` §6 & §10.
- Strictly enforces R005 version-tagged SW membership (`sw_member_2014.parquet` for 2013-2021).
- Step 0 computes ONLY event counts, C availability, clustered MDE80, and handover recognition
  (ZERO returns or outcome metrics!).
- Single pre-declared fallback path: if `a=0.08` fails (`A-episodes < 25` or `primary_sig < 80`),
  re-counts once at `a=0.06`.
- Refuses to run discovery returns without an explicit `--prereg-hash` (not enabled in Step 0).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from research_reframe.common.daily_source import daily_source, daily_year_path, load_adj_factors
from research_reframe.common.paths import quant_root
from research_reframe.common.reference import REFERENCE_DIR, SW_MAX_RESEARCH_DATE, load_share_capital, load_sw_members
from research_reframe.l7.rotation.events import (
    DISCOVERY_START_DATE,
    RotationParams,
    detect_rotation_events,
    summarize_step0_counts_only,
)
from research_reframe.l7.rotation.sectors import build_sector_indices_streaming

OUT_STEP0_DIR: Path = quant_root() / "research_reframe" / "l7" / "rotation" / "results" / "step0"


def check_r005_ready() -> tuple[bool, list[str]]:
    needed = [REFERENCE_DIR / "sw_member_2014.parquet", REFERENCE_DIR / "sw_member_2021.parquet"]
    missing = [str(p) for p in needed if not p.exists()]
    return (len(missing) == 0), missing


def run_step0_real() -> None:
    ready, missing = check_r005_ready()
    if not ready:
        raise FileNotFoundError(
            "R005 version-tagged SW membership not yet delivered; missing:\n  - " + "\n  - ".join(missing)
        )

    members_2014 = load_sw_members("SW2014", max_date=dt.date(2021, 12, 31))
    cap = load_share_capital(max_date=dt.date(2022, 1, 1))
    yr_files = [p for p in (daily_year_path(yr) for yr in range(2011, 2022)) if p.exists()]
    if not yr_files:
        raise FileNotFoundError(
            f"No yearly 1d parquet files found for QUANT_DAILY_SOURCE={daily_source()} (2011..2021)"
        )

    sec_df = build_sector_indices_streaming(
        yr_files, members_2014, cap, version="SW2014", sector_col="l2_code", max_date=dt.date(2021, 12, 31),
        adj_df=load_adj_factors(max_date=dt.date(2021, 12, 31)),
    )

    # Constituent count diagnostics for 801013.SI and thin sectors (< 10 valid t-1 mcap members) on 2014-03-03..2021-12-31
    import polars as pl

    disc_sec = sec_df.filter((pl.col("date") >= DISCOVERY_START_DATE) & (pl.col("date") <= dt.date(2021, 12, 31)))
    const_stats = (
        disc_sec.group_by("sector")
        .agg(
            pl.col("n_constituents").min().alias("min_n"),
            pl.col("n_constituents").median().alias("med_n"),
            pl.col("n_constituents").max().alias("max_n"),
            (pl.col("n_constituents") < 10).mean().alias("frac_lt_10"),
            pl.len().alias("n_days"),
        )
        .sort("med_n")
    )
    s801013 = const_stats.filter(pl.col("sector") == "801013.SI").to_dicts()
    thin_sectors = const_stats.filter(pl.col("med_n") < 10).to_dicts()

    # 1. Without thin-sector rule (min_constituents=1) — baseline reference on 2014-03-03..2021-12-31
    s0_no_rule = summarize_step0_counts_only(
        detect_rotation_events(sec_df, RotationParams(a_dd=0.08, v_mult=2.0, min_constituents=1)),
        start_date=DISCOVERY_START_DATE,
        end_date=dt.date(2021, 12, 31),
    )

    # 2. With §12 thin-sector rule (min_constituents=10) on 2014-03-03..2021-12-31
    p_center = RotationParams(a_dd=0.08, v_mult=2.0, min_constituents=10)
    ev_c = detect_rotation_events(sec_df, p_center)
    s0_c = summarize_step0_counts_only(ev_c, start_date=DISCOVERY_START_DATE, end_date=dt.date(2021, 12, 31))

    out = {
        "discovery_start": str(DISCOVERY_START_DATE),
        "discovery_end": "2021-12-10",
        "warmup_window": "2011-01-04..2014-02-28",
        "thin_sector_diag": {
            "sector_801013": s801013[0] if s801013 else None,
            "n_sectors_median_lt_10": len(thin_sectors),
            "thin_sectors_median_lt_10": thin_sectors,
        },
        "without_rule_min1_a008_v20": s0_no_rule,
        "with_rule_min10_a008_v20": s0_c,
        "fallback_used": False,
        "fallback_min10_a006_v20": None,
        "without_rule_min1_a006_v20": None,
    }
    if not s0_c["meets_step0_gate"]:
        # Single pre-declared fallback path (§6.3): lower center a to 0.06 once
        p_fb = RotationParams(a_dd=0.06, v_mult=2.0, min_constituents=10)
        ev_fb = detect_rotation_events(sec_df, p_fb)
        out["fallback_used"] = True
        out["fallback_min10_a006_v20"] = summarize_step0_counts_only(
            ev_fb, start_date=DISCOVERY_START_DATE, end_date=dt.date(2021, 12, 31)
        )
        out["without_rule_min1_a006_v20"] = summarize_step0_counts_only(
            detect_rotation_events(sec_df, RotationParams(a_dd=0.06, v_mult=2.0, min_constituents=1)),
            start_date=DISCOVERY_START_DATE,
            end_date=dt.date(2021, 12, 31),
        )

    OUT_STEP0_DIR.mkdir(parents=True, exist_ok=True)
    out_p = OUT_STEP0_DIR / "step0_counts.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Step 0 counts (zero returns) to {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="L7 ROTATION (E067) runner.")
    ap.add_argument("--mode", choices=["check_data", "step0"], required=True)
    args = ap.parse_args()
    if args.mode == "check_data":
        ready, missing = check_r005_ready()
        print(json.dumps({"r005_ready": ready, "missing": missing}, indent=2))
    elif args.mode == "step0":
        run_step0_real()


if __name__ == "__main__":
    main()

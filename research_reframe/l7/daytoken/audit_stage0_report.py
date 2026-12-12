"""E072 DAYTOKEN stage 0, pass 2: coverage / auction-bar / anomaly / universe audit -> JSON.

Inputs: pass-1 digests `cache/audit/sd_<YYYY>.parquet`, `hhmm_<YYYY>.parquet`; official 1d bars
(`datahub/stock/1d/<YYYY>.parquet`, <= 2024 only, hard-asserted); hfq factors; PIT reference tables via
`common.reference` loaders (max_date=2024-12-31); V1 universe meta (`symbol, date, eligible, is_bse` ONLY,
label columns are never projected).

No returns over any horizon and no label are computed; `range/ATR20` uses same-day and past bars only.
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
from typing import Any

import numpy as np
import polars as pl

from research_reframe.common.config import MAX_ALLOWED_DATE, assert_max_date_le_2024
from research_reframe.common.paths import quant_root
from research_reframe.common.reference import load_securities_master
from research_reframe.common.resources import tree_rss_gib
from research_reframe.l7.daytoken.daily_ctx import CB_DAYS, YEARS, attach_reference, load_1d, load_meta

STUDY_DIR = Path(__file__).resolve().parent
ROOT = quant_root()
PX_TOL = 0.0051  # price equality tolerance (0.01 CNY tick / 2)
SH_BREAK_REF = dt.date(2018, 8, 20)


def rate(num: pl.Expr, den: pl.Expr | None = None) -> pl.Expr:
    return (num.sum() / (den.sum() if den is not None else pl.len())).round(5)


def tab(df: pl.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.write_json())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-dir", type=Path, default=STUDY_DIR / "cache" / "audit")
    ap.add_argument("--out", type=Path, default=STUDY_DIR / "results" / "stage0_audit.json")
    a = ap.parse_args(argv)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    R: dict[str, Any] = {"generated_at": dt.datetime.now().isoformat(timespec="seconds"), "max_date": str(MAX_ALLOWED_DATE)}

    sd = pl.concat([pl.read_parquet(a.audit_dir / f"sd_{y}.parquet") for y in YEARS]).with_columns(pl.lit(True).alias("in_1m"))
    assert_max_date_le_2024(sd, "sd_1m")
    d1 = attach_reference(load_1d()).with_columns(pl.lit(True).alias("in_1d"))
    print(f"[rep] loaded sd={sd.height:,} 1d={d1.height:,} rss={tree_rss_gib():.2f}", flush=True)

    # ---------------- bar grid ----------------
    hh = pl.concat([pl.read_parquet(a.audit_dir / f"hhmm_{y}.parquet") for y in YEARS])
    grid = hh.group_by("hhmm_bj").agg(pl.col("n").sum()).sort("hhmm_bj")
    R["bar_grid"] = {
        "n_distinct_hhmm": grid.height,
        "hhmm_min_max": [int(grid["hhmm_bj"].min()), int(grid["hhmm_bj"].max())],
        "unexpected_hhmm": grid.filter(~(pl.col("hhmm_bj").is_between(930, 1130) | pl.col("hhmm_bj").is_between(1301, 1500)) | ((pl.col("hhmm_bj") % 100) >= 60))["hhmm_bj"].to_list(),
        "n_bars_dist_by_year": tab(
            sd.group_by(pl.col("date").dt.year().alias("year")).agg(
                rate(pl.col("n_bars") == 241).alias("pct_241"), rate(pl.col("n_bars") < 241).alias("pct_lt241"),
                rate(pl.col("n_hhmm") != pl.col("n_bars")).alias("pct_dup_hhmm"), pl.len().alias("n"),
            ).sort("year")
        ),
    }

    # ---------------- coverage ----------------
    j = d1.join(sd, on=["symbol", "date"], how="full", coalesce=True).with_columns(
        pl.col("in_1d").fill_null(False), pl.col("in_1m").fill_null(False), pl.col("date").dt.year().alias("year")
    )
    del sd
    gc.collect()
    sm = load_securities_master(MAX_ALLOWED_DATE).select(["symbol", pl.col("board").alias("board_sm"), pl.col("list_date").alias("ld"), pl.col("delist_date").alias("dd"), pl.col("pre_bse_cutoff_date").alias("pbc")])
    j = j.join(sm, on="symbol", how="left").with_columns(
        pl.coalesce("board", "board_sm").fill_null("unknown").alias("board"),
        pl.coalesce("list_date", "ld").alias("list_date"), pl.coalesce("delist_date", "dd").alias("delist_date"),
        pl.coalesce("pre_bse_cutoff_date", "pbc").alias("pre_bse_cutoff_date"),
    ).drop(["board_sm", "ld", "dd", "pbc"])
    j = j.with_columns(
        (pl.col("board").eq("bse") & (pl.col("date") < pl.col("pre_bse_cutoff_date"))).fill_null(False).alias("pre_bse")
    ).filter(pl.col("board") != "b_share")
    R["coverage_by_year"] = tab(
        j.group_by("year").agg(
            pl.col("in_1d").sum().alias("n_1d"), pl.col("in_1m").sum().alias("n_1m"),
            (pl.col("in_1d") & pl.col("in_1m")).sum().alias("n_both"),
            (pl.col("in_1d") & ~pl.col("in_1m")).sum().alias("n_1d_only"),
            (~pl.col("in_1d") & pl.col("in_1m")).sum().alias("n_1m_only"),
        ).with_columns((pl.col("n_both") / pl.col("n_1d")).round(5).alias("cov_1m_given_1d"), (pl.col("n_1m") / pl.col("n_1d")).round(4).alias("ratio_1m_1d")).sort("year")
    )
    jd = j.filter(pl.col("in_1d"))
    R["coverage_year_board"] = tab(jd.group_by(["year", "board"]).agg(pl.len().alias("n_1d"), rate(pl.col("in_1m")).alias("cov")).sort(["year", "board"]))
    R["coverage_year_st"] = tab(jd.group_by(["year", "is_st"]).agg(pl.len().alias("n_1d"), rate(pl.col("in_1m")).alias("cov")).sort(["year", "is_st"]))
    R["coverage_year_mcapq"] = tab(jd.group_by(["year", "mcap_q"]).agg(pl.len().alias("n_1d"), rate(pl.col("in_1m")).alias("cov")).sort(["year", "mcap_q"]))
    R["coverage_cells_below_99pct"] = tab(
        jd.group_by(["year", "board", "is_st", "mcap_q"]).agg(pl.len().alias("n_1d"), rate(pl.col("in_1m")).alias("cov"))
        .filter((pl.col("cov") < 0.99) & (pl.col("n_1d") >= 200)).sort(["year", "board", "is_st", "mcap_q"])
    )
    # 1d-only (missing 1m): who?
    miss = jd.filter(~pl.col("in_1m"))
    R["missing_1m_by_year_board"] = tab(miss.group_by(["year", "board"]).len().sort(["year", "board"]))
    R["missing_1m_top_symbols"] = tab(miss.group_by("symbol").agg(pl.len().alias("n"), pl.col("date").min().alias("first"), pl.col("date").max().alias("last")).sort("n", descending=True).head(25))
    R["missing_1m_runlength"] = tab(
        miss.group_by("symbol").agg(pl.len().alias("n")).select(
            (pl.col("n") == 1).sum().alias("symbols_1day"), (pl.col("n").is_between(2, 20)).sum().alias("symbols_2_20"),
            (pl.col("n") > 20).sum().alias("symbols_gt20"), pl.col("n").sum().alias("rows"),
        )
    )
    # delisting window: last 250 1d rows before delist_date
    jd = jd.with_columns(pl.col("date").rank("ordinal", descending=True).over("symbol").alias("k_from_last"))
    dl = jd.filter(pl.col("delist_date").is_not_null() & (pl.col("delist_date") <= MAX_ALLOWED_DATE))
    R["delist"] = {
        "n_delisted_symbols": int(dl["symbol"].n_unique()),
        "cov_last_250d": float(dl.filter(pl.col("k_from_last") <= 250)["in_1m"].mean() or float("nan")),
        "cov_last_20d": float(dl.filter(pl.col("k_from_last") <= 20)["in_1m"].mean() or float("nan")),
        "cov_delisted_earlier": float(dl.filter(pl.col("k_from_last") > 250)["in_1m"].mean() or float("nan")),
        "cov_never_delisted": float(jd.filter(pl.col("delist_date").is_null())["in_1m"].mean()),
        "by_year_last250": tab(dl.filter(pl.col("k_from_last") <= 250).group_by("year").agg(pl.len().alias("n"), rate(pl.col("in_1m")).alias("cov")).sort("year")),
    }
    # 1m-only (no official 1d row): who?
    only = j.filter(~pl.col("in_1d") & pl.col("in_1m"))
    R["onlyin_1m"] = {
        "by_year_board": tab(only.group_by(["year", "board"]).len().sort(["year", "board"])),
        "pre_bse_rows": int(only["pre_bse"].sum()),
        "zero_volume_rows": int((only["vol_1m"] <= 0).sum()),
        "before_list_rows": int((only["date"] < only["list_date"]).sum()),
        "after_delist_rows": int((only["date"] > only["delist_date"]).sum()),
        "n": only.height,
    }
    del only, miss, dl
    gc.collect()

    # ---------------- reconciliation & auction semantics (rows in both) ----------------
    b = j.filter(pl.col("in_1d") & pl.col("in_1m")).with_columns(
        pl.when(pl.col("board").is_in(["star", "chinext", "bse"])).then(pl.col("board")).otherwise(pl.col("exchange").fill_null("?")).alias("seg")
    )
    del j, jd
    gc.collect()
    liquid = pl.col("n_vpos_cont") >= 200
    R["reconcile_by_year"] = tab(
        b.group_by("year").agg(
            rate(((pl.col("vol_1m") / pl.col("volume")) - 1).abs() < 1e-3).alias("pct_vol_match_1e3"),
            (pl.col("vol_1m") / pl.col("volume")).median().round(5).alias("med_vol_ratio"),
            rate(((pl.col("amt_1m") / pl.col("amount")) - 1).abs() < 1e-3).alias("pct_amt_match_1e3"),
            rate((pl.col("c1500") - pl.col("close")).abs() < PX_TOL).alias("pct_c1500_eq_close"),
            rate((pl.max_horizontal("h930", "hi_ex930") - pl.col("high")).abs() < PX_TOL).alias("pct_high_match"),
            rate((pl.min_horizontal("l930", "lo_ex930") - pl.col("low")).abs() < PX_TOL).alias("pct_low_match"),
        ).sort("year")
    )
    R["auction_by_year_seg"] = tab(
        b.group_by(["year", "seg"]).agg(
            pl.len().alias("n"),
            rate((pl.col("o930") == pl.col("h930")) & (pl.col("h930") == pl.col("l930")) & (pl.col("l930") == pl.col("c930"))).alias("pct_930_single_print"),
            rate((pl.col("o930") - pl.col("open")).abs() < PX_TOL).alias("pct_0930_eq_official_open"),
            rate((pl.col("o931") - pl.col("open")).abs() < PX_TOL).alias("pct_0931open_eq_official_open"),
            (pl.col("v930") / pl.col("vol_1m")).median().round(5).alias("med_v930_share"),
            rate(liquid & (pl.col("v1458") + pl.col("v1459") == 0), liquid).alias("pct_zero_1458_59_liquid"),
            rate(pl.col("v1500") > 0).alias("pct_v1500_pos"),
            (pl.col("v1500") / pl.col("vol_1m")).median().round(5).alias("med_v1500_share"),
            rate((pl.col("o1500") == pl.col("h1500")) & (pl.col("h1500") == pl.col("l1500")) & (pl.col("l1500") == pl.col("c1500"))).alias("pct_1500_single_print"),
            rate((pl.col("c1500") - pl.col("close")).abs() < PX_TOL).alias("pct_c1500_eq_close"),
            rate((pl.col("c930") - pl.col("o930")).abs() < PX_TOL).alias("pct_c930_eq_o930"),
            (pl.col("v1458") + pl.col("v1459")).truediv(pl.col("vol_1m")).filter(pl.col("v1458") + pl.col("v1459") > 0).median().round(6).alias("med_v1458_59_share_if_pos"),
        ).sort(["year", "seg"])
    )
    # daily break detection per segment
    daily = (
        b.filter(liquid).group_by(["seg", "date"]).agg(
            rate(pl.col("v1458") + pl.col("v1459") == 0).alias("frac_zero_1458_59"),
            rate((pl.col("o1500") == pl.col("h1500")) & (pl.col("h1500") == pl.col("l1500")) & (pl.col("l1500") == pl.col("c1500"))).alias("frac_1500_single"),
            pl.len().alias("n"),
        ).sort(["seg", "date"])
    )
    brk: dict[str, Any] = {}
    for seg in daily["seg"].unique().sort().to_list():
        s = daily.filter(pl.col("seg") == seg).with_columns(
            pl.col("frac_zero_1458_59").rolling_min(window_size=20).shift(-19).alias("fwd20_min"),
            pl.col("frac_1500_single").rolling_min(window_size=20).shift(-19).alias("fwd20_min_single"),
        )
        first = s.filter(pl.col("fwd20_min") > 0.9).head(1)
        first_single = s.filter(pl.col("fwd20_min_single") > 0.9).head(1)
        win = s.filter(pl.col("date").is_between(dt.date(2018, 8, 13), dt.date(2018, 8, 24)))
        brk[seg] = {
            "first_date_fwd20_frac_zero_gt_0.9": str(first["date"][0]) if first.height else None,
            "frac_zero_1458_59_first_day": float(s["frac_zero_1458_59"][0]),
            "first_date_fwd20_frac_1500_single_gt_0.9": str(first_single["date"][0]) if first_single.height else None,
            "frac_1500_single_first_day": float(s["frac_1500_single"][0]),
            "around_2018_08_20": tab(win.select(["date", "frac_zero_1458_59", "frac_1500_single", "n"])),
            "mean_frac_zero_by_year": tab(s.group_by(pl.col("date").dt.year().alias("year")).agg(pl.col("frac_zero_1458_59").mean().round(4), pl.col("frac_1500_single").mean().round(4)).sort("year")),
        }
    R["close_auction_break"] = brk

    # ---------------- anomalous days ----------------
    one_price = pl.col("high") == pl.col("low")
    lowrange = (pl.col("range_atr") < 0.15).fill_null(False)
    lowbars = pl.col("n_vpos") < 200
    up = pl.col("close") > pl.col("close_prev_raw")
    R["anomaly_by_year"] = tab(
        b.group_by("year").agg(
            pl.len().alias("n"),
            rate(one_price & up).alias("one_price_up"), rate(one_price & ~up).alias("one_price_down_or_flat"),
            rate(lowrange & ~one_price).alias("lowrange_not_oneprice"), rate(lowbars).alias("lowbars_lt200"),
            rate(lowbars & ~one_price & ~lowrange).alias("lowbars_only"),
            rate(one_price | lowrange | lowbars).alias("excluded_any"),
            rate(pl.col("range_atr").is_null()).alias("atr_warmup_null"),
            rate(pl.col("is_st")).alias("st_share"),
        ).sort("year")
    )
    trunc = (pl.col("last_cont_trade_hhmm") < 1430) | (pl.col("first_trade_hhmm") > 1000) | pl.col("last_cont_trade_hhmm").is_null()
    R["anomaly_alt_by_year"] = tab(
        b.group_by("year").agg(
            rate(one_price).alias("one_price"), rate(lowrange & ~one_price).alias("lowrange_not_oneprice"),
            rate(trunc & ~one_price).alias("truncated_session"), rate(pl.col("cb_day")).alias("cb_day"),
            rate(one_price | lowrange | (trunc & ~one_price) | pl.col("cb_day")).alias("excluded_any_alt"),
            pl.col("n_vpos").median().alias("med_n_vpos"), pl.col("n_vpos").quantile(0.1).alias("p10_n_vpos"),
        ).sort("year")
    )
    R["lowbars_by_year_mcapq"] = tab(b.group_by(["year", "mcap_q"]).agg(rate(lowbars).alias("lowbars_lt200")).sort(["year", "mcap_q"]))
    R["excluded_by_year_board"] = tab(b.group_by(["year", "board"]).agg(pl.len().alias("n"), rate(one_price | lowrange | lowbars).alias("excluded_any")).sort(["year", "board"]))
    cb = {}
    for d in CB_DAYS:
        x = b.filter(pl.col("date") == d)
        cb[str(d)] = {
            "n": x.height, "median_last_cont_trade_hhmm": float(x["last_cont_trade_hhmm"].median() or float("nan")),
            "median_n_bars": float(x["n_bars"].median()), "pct_lowbars_lt200": float((x["n_vpos"] < 200).mean()),
            "pct_v1500_pos": float((x["v1500"] > 0).mean()),
        }
    R["circuit_breaker_days"] = cb
    R["truncated_session_by_year"] = tab(
        b.filter(~one_price).group_by("year").agg(rate(pl.col("last_cont_trade_hhmm") < 1430).alias("pct_last_trade_before_1430"), rate(pl.col("first_trade_hhmm") > 1000).alias("pct_first_trade_after_1000")).sort("year")
    )

    # ---------------- universe alignment (V1 meta) ----------------
    meta = load_meta()
    u = meta.join(b.select(["symbol", "date", "board", "is_st", "pre_bse"]).with_columns(pl.lit(True).alias("has_1m_1d")), on=["symbol", "date"], how="left").with_columns(pl.col("has_1m_1d").fill_null(False), pl.col("date").dt.year().alias("year"))
    R["meta_alignment"] = {
        "by_year": tab(u.group_by("year").agg(pl.len().alias("n_meta"), rate(pl.col("meta_eligible")).alias("eligible_rate"), rate(pl.col("has_1m_1d")).alias("cov_all")).sort("year")),
        "eligible_cov_by_year": tab(u.filter(pl.col("meta_eligible")).group_by("year").agg(pl.len().alias("n_elig"), rate(pl.col("has_1m_1d")).alias("cov")).sort("year")),
        "meta_rows_pre_bse": int(u["pre_bse"].fill_null(False).sum()),
        "meta_bse_by_year": tab(u.group_by("year").agg((pl.col("board") == "bse").sum().alias("n_bse_with_1m"), ((pl.col("board") == "bse") & pl.col("meta_eligible")).sum().alias("n_bse_elig")).sort("year")),
        "meta_eligible_st_rows": int((u["meta_eligible"] & u["is_st"].fill_null(False)).sum()),
        "meta_eligible_missing_1m_by_year": tab(u.filter(pl.col("meta_eligible") & ~pl.col("has_1m_1d")).group_by("year").len().sort("year")),
        "meta_eligible_missing_1m_examples": tab(u.filter(pl.col("meta_eligible") & ~pl.col("has_1m_1d")).group_by("symbol").agg(pl.len().alias("n"), pl.col("date").min().alias("first"), pl.col("date").max().alias("last")).sort("n", descending=True).head(15)),
    }
    in_b_not_meta = b.join(meta.select(["symbol", "date"]), on=["symbol", "date"], how="anti")
    R["meta_alignment"]["rows_1m1d_not_in_meta_by_board"] = tab(in_b_not_meta.group_by(["board"]).agg(pl.len().alias("n"), pl.col("pre_bse").sum().alias("pre_bse"), pl.col("is_st").sum().alias("st")).sort("board"))
    R["meta_alignment"]["rows_1m1d_not_in_meta_by_year"] = tab(in_b_not_meta.group_by("year").len().sort("year"))

    R["elapsed_s"] = round(time.time() - t0, 1)
    R["peak_rss_gib_end"] = round(tree_rss_gib(), 2)
    a.out.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[rep] wrote {a.out} in {R['elapsed_s']}s rss={R['peak_rss_gib_end']}", flush=True)


if __name__ == "__main__":
    # machine-wide heavy-job lock + commit gate (tools/ops/heavy_lock.py, rule 2026-12-11)
    from tools.ops.heavy_lock import heavy_job

    with heavy_job("E072_audit_pass2", session=os.environ.get("QUANT_SESSION"), job=os.environ.get("QUANT_JOB")):
        main()

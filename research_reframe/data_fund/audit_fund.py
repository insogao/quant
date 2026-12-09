"""Write research_reframe/data/fund/DATA_AUDIT.md from the built tables.

Statistics come from the research partition only (ann_date <= 2024-12-31). The local-only 2025-2026
partition gets row counts and date coverage only.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from fund_common import OUT, OUT_LOCAL, OUT_RESEARCH, RAW


def board_of(sym: str) -> str:
    if sym.startswith(("920", "43", "83", "87", "88")):
        return "BSE"
    if sym.startswith(("688", "689")):
        return "STAR"
    if sym.startswith(("300", "301")):
        return "ChiNext"
    if sym.startswith(("200", "900")):
        return "B-share"
    return "Main"


def md_table(df: pd.DataFrame, floatfmt="{:.1f}") -> str:
    df = df.copy()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        vals = [floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else ("" if pd.isna(v) else str(v)) for v in row]
        lines.append("| " + " | ".join([str(idx)] + vals) + " |")
    return "\n".join(lines)


def main():
    R = {t: pd.read_parquet(OUT_RESEARCH / f"{t}.parquet") for t in ("announcements", "fin_first", "fin_latest", "forecasts")}
    L = {t: pd.read_parquet(OUT_LOCAL / f"{t}.parquet", columns=["ann_date"]) for t in R}
    uni = pd.read_parquet(RAW / "bs" / "universe.parquet")
    emu = pd.read_parquet(RAW / "em" / "universe.parquet")
    bs_done = len(list((RAW / "bs" / "done").glob("*.json")))
    em_done = len(list((RAW / "em" / "done").glob("*.json")))
    s = []
    s.append("# I075 point-in-time fundamentals — DATA_AUDIT\n")
    s.append(f"Built from `research_reframe/data_fund/build_fund.py`; loader `research_reframe/common/fund_data.py`. "
             f"All statistics below are on the **research partition (ann_date ≤ 2024-12-31)**; the local-only 2025-01..2026-09 "
             f"partition is reported as counts and date coverage only. Nothing announced ≥ 2026-10-01 was requested or written.\n")
    s.append("## Completion\n")
    s.append(f"- BaoStock symbols done: {bs_done}/{len(uni)} (SH/SZ; {int((uni['status'] == '0').sum())} delisted in universe)")
    s.append(f"- Eastmoney F10 symbols done: {em_done}/{len(emu)} (incl. {int((emu['board_src'] == 'cninfo_bj').sum())} BSE codes)")
    cn_counts = {d.name: len(list(d.glob('*.parquet'))) for d in (RAW / 'cninfo').iterdir() if d.is_dir()}
    s.append(f"- cninfo windows per category: {cn_counts}\n")
    s.append("## Partitions (rows)\n")
    rows = []
    for t in R:
        rows.append({"table": t, "research_rows": len(R[t]), "research_symbols": R[t]["symbol"].nunique(),
                     "research_ann_date_min": str(R[t]["ann_date"].min().date()) if len(R[t]) else "",
                     "research_ann_date_max": str(R[t]["ann_date"].max().date()) if len(R[t]) else "",
                     "local_rows": len(L[t]),
                     "local_ann_date_max": str(L[t]["ann_date"].max().date()) if len(L[t]) else ""})
    s.append(md_table(pd.DataFrame(rows).set_index("table")) + "\n")

    # ---- coverage by year x board
    for t, label in (("fin_first", "BaoStock fin_first: symbols with ≥1 report announced in year"),
                     ("fin_latest", "Eastmoney fin_latest: symbols with ≥1 report announced in year")):
        d = R[t].copy()
        d["board"] = d["symbol"].map(board_of)
        d["year"] = d["ann_date"].dt.year
        cov = d.groupby(["year", "board"])["symbol"].nunique().unstack(fill_value=0)
        s.append(f"## {label}\n")
        s.append(md_table(cov, "{:.0f}") + "\n")

    # ---- delisted counts
    dl = uni[uni["status"] == "0"]["code"].str[3:]
    ff = R["fin_first"]
    fl = R["fin_latest"]
    s.append("## Delisted coverage\n")
    s.append(f"- **fin_first GAP**: BaoStock first-published values exist for {ff['symbol'].nunique()} symbols only "
             f"(BaoStock blacklisted the client on 2026-12-08 ~23:00; gentle single-session resume from 2026-12-10 00:41, "
             f"priority = bottom-2 size terciles first). Rebuild incrementally as it progresses.")
    s.append(f"- Delisted SH/SZ stocks in BaoStock universe: {len(dl)}; with ≥1 fin_first row: {ff['symbol'].isin(dl).groupby(ff['symbol']).first().sum()}; "
             f"with ≥1 fin_latest row: {fl['symbol'].isin(dl).groupby(fl['symbol']).first().sum()}\n")

    # ---- restatement flags (Eastmoney)
    s.append("## Restatement flags (fin_latest, Eastmoney)\n")
    fl["year"] = fl["ann_date"].dt.year
    comp = fl["bs_netprofit"].notna() & fl["NETPROFIT"].notna()
    s.append(f"- Rows: {len(fl)}; comparable to BaoStock first-published total net profit: {int(comp.sum())}")
    s.append(f"- `em_updated_gt30d` (stored only, not used for filtering): {fl['em_updated_gt30d'].mean() * 100:.1f}% of rows — "
             f"Eastmoney re-touches nearly every row ~1 year later when the next report republishes it as a comparative.")
    s.append(f"- (a) `disagrees_with_first` (|EM / BaoStock − 1| > 0.1%): {fl.loc[comp, 'disagrees_with_first'].mean() * 100:.2f}% of comparable rows "
             f"({int(fl['disagrees_with_first'].sum())} rows, {fl.loc[fl['disagrees_with_first'], 'symbol'].nunique()} symbols)")
    s.append(f"- (b) `restated_cninfo` (cninfo correction notice; knowable from `restated_cninfo_from`): {fl['restated_cninfo'].mean() * 100:.2f}% of all rows "
             f"({int(fl['restated_cninfo'].sum())} rows, {fl.loc[fl['restated_cninfo'], 'symbol'].nunique()} symbols); scope: "
             f"{fl['restated_cninfo_scope'].value_counts().to_dict()}")
    s.append(f"- `may_be_restated` = (a) OR (b): {fl['may_be_restated'].mean() * 100:.2f}%\n")
    # overlap of (a) and (b) on rows where BaoStock exists
    ov = fl[comp]
    if len(ov):
        tab = pd.crosstab(ov["disagrees_with_first"].rename("(a) disagrees"), ov["restated_cninfo"].rename("(b) cninfo"))
        tab.index = tab.index.map(str)
        tab.columns = tab.columns.map(str)
        s.append(f"Overlap on the {ov['symbol'].nunique()} BaoStock symbols ({len(ov)} symbol-periods):\n")
        s.append(md_table(tab, "{:.0f}") + "\n")
        a_n = int(ov["disagrees_with_first"].sum())
        b_n = int(ov["restated_cninfo"].sum())
        both = int((ov["disagrees_with_first"] & ov["restated_cninfo"]).sum())
        s.append(f"- Recall of (b) on (a): {both}/{a_n} = {both / a_n * 100 if a_n else float('nan'):.1f}% of BaoStock-confirmed value changes have a cninfo correction notice")
        s.append(f"- Precision of (b): {both}/{b_n} = {both / b_n * 100 if b_n else float('nan'):.1f}% of cninfo-flagged periods show a net-profit change (many corrections fix text/other items)\n")
    by = fl[comp].groupby("year")["disagrees_with_first"].mean().mul(100).to_frame("disagree_pct")
    by["rows"] = fl[comp].groupby("year").size()
    s.append(md_table(by, "{:.2f}") + "\n")
    big = fl[fl["disagrees_with_first"]].sort_values("bs_np_rel_diff", ascending=False).head(15)
    s.append("Largest disagreements (EM latest vs BaoStock first-published total net profit):\n")
    s.append(md_table(big[["symbol", "period", "ann_date", "update_date", "NETPROFIT", "bs_netprofit", "bs_np_rel_diff"]].assign(
        period=lambda x: x["period"].dt.date, ann_date=lambda x: x["ann_date"].dt.date, update_date=lambda x: x["update_date"].dt.date).set_index("symbol"), "{:.4g}") + "\n")

    # ---- date cross-checks
    s.append("## Announcement-date cross-checks (vs cninfo first non-revision, non-summary periodic report)\n")
    out = []
    for name, df, col in (("BaoStock pubDate", ff, "bs_vs_cn_days"), ("Eastmoney NOTICE_DATE", fl, "em_vs_cn_days")):
        if col not in df:
            continue
        x = df[col].dropna()
        out.append({"source": name, "n_matched": len(x), "exact_%": (x == 0).mean() * 100, "earlier_than_cninfo": int((x < 0).sum()),
                    "later_than_cninfo": int((x > 0).sum()), "abs_gt_7d": int((x.abs() > 7).sum()), "p99_abs_days": x.abs().quantile(0.99)})
    s.append(md_table(pd.DataFrame(out).set_index("source"), "{:.2f}") + "\n")
    s.append("Negative = source date earlier than the official first publication (**lookahead**); listed in `qc/date_early_*.csv`.\n")
    qc = OUT / "qc"
    qc.mkdir(exist_ok=True)
    for name, df, col in (("baostock", ff, "bs_vs_cn_days"), ("eastmoney", fl, "em_vs_cn_days")):
        if col in df:
            df[df[col] < 0][["symbol", "period", "ann_date", "cn_ann_date", col]].to_csv(qc / f"date_early_{name}.csv", index=False, encoding="utf-8-sig")
    # BaoStock vs Eastmoney dates directly
    if "ann_date_vs_bs_days" in fl:
        x = fl["ann_date_vs_bs_days"].dropna()
        s.append(f"- Eastmoney vs BaoStock date: n={len(x)}, exact {(x == 0).mean() * 100:.2f}%, EM earlier {int((x < 0).sum())}, EM later {int((x > 0).sum())}\n")

    # ---- forecasts
    fc = R["forecasts"]
    s.append("## Forecasts / express (BaoStock, all revisions)\n")
    k = fc.groupby("kind").agg(rows=("symbol", "size"), symbols=("symbol", "nunique"))
    k["periods_with_revisions"] = fc.groupby(["kind"]).apply(lambda g: int((g.groupby(["symbol", "period"]).size() > 1).sum()))
    s.append(md_table(k, "{:.0f}") + "\n")
    f2 = fc[fc["kind"] == "forecast"]
    s.append(f"- Forecast amount parsed from text (np_parent_low/high): {f2['np_parent_low'].notna().mean() * 100:.1f}% of forecast rows\n")
    ann = R["announcements"]
    s.append("## announcements (cninfo)\n")
    s.append(md_table(ann.groupby("type").agg(rows=("symbol", "size"), symbols=("symbol", "nunique"),
                                              period_parsed_pct=("period", lambda p: p.notna().mean() * 100),
                                              revisions=("is_revision", "sum")), "{:.1f}") + "\n")
    # ---- date rule
    if "ann_date_source" in fl.columns:
        s.append("## Date rule applied in the tables\n")
        s.append(f"- fin_latest `ann_date` source: {fl['ann_date_source'].value_counts().to_dict()} "
                 f"(cninfo first publication where it exists — never an earlier Eastmoney date; otherwise Eastmoney NOTICE_DATE + 1 trading day). "
                 f"Original vendor dates kept in `em_notice_date` / `bs_pub_date`.")
        if "ann_date_source" in ff.columns:
            s.append(f"- fin_first `ann_date` source: {ff['ann_date_source'].value_counts().to_dict()}\n")
    # ---- restructuring contamination
    ev_p = OUT_RESEARCH / "restructure_events.parquet"
    if ev_p.exists() and "restructure_contaminated" in fl.columns:
        ev = pd.read_parquet(ev_p)
        s.append("## Restructuring / backdoor-listing contamination (fin_latest)\n")
        s.append(f"- Completion events (cninfo, research partition): {len(ev)} across {ev['symbol'].nunique()} symbols; "
                 f"backdoor/重组上市 events: {int(ev['is_backdoor'].sum())}")
        c = fl["restructure_contaminated"].fillna(False)
        s.append(f"- `restructure_contaminated` rows: {c.mean() * 100:.1f}% of fin_latest ({int(c.sum())} rows, "
                 f"{fl.loc[c, 'symbol'].nunique()} symbols) — values returned as NaN by `load_fund` unless `mask_contaminated=False`.")
        if "restructure_years_to_completion" in fl.columns:
            import importlib.util as _ilu
            _spec = _ilu.spec_from_file_location("fund_data", OUT.parents[1] / "common" / "fund_data.py")
            _fd = _ilu.module_from_spec(_spec)
            _spec.loader.exec_module(_fd)
            RESTRUCTURE_WINDOW_YEARS, restructure_mask = _fd.RESTRUCTURE_WINDOW_YEARS, _fd.restructure_mask
            w = restructure_mask(fl, RESTRUCTURE_WINDOW_YEARS)
            s.append(f"- **Default mask (architect 2026-12-09): {RESTRUCTURE_WINDOW_YEARS:g}-year pre-completion window** — masks only periods "
                     f"ending within {RESTRUCTURE_WINDOW_YEARS:g} years before a completion (and not covered by fin_first): {w.mean() * 100:.1f}% of rows "
                     f"({int(w.sum())} rows, {fl.loc[w, 'symbol'].nunique()} symbols) vs {c.mean() * 100:.1f}% for the full mask. "
                     f"Rationale: the table below shows EM-vs-first-published disagreement of ~20–24% at 0–1 years and ~9–10% at 2–3 years "
                     f"before completion, falling to the ~3–7% background beyond 3 years (post-completion baseline ~9%). Post-completion "
                     f"periods are never masked. Full mask: `load_fund(..., restructure_window_years=None)`; raw: `mask_contaminated=False`.")
        byb = fl.assign(b=fl["symbol"].map(board_of)).groupby("b")["restructure_contaminated"].mean().mul(100).round(1).to_dict()
        s.append(f"- Contaminated share by board (%): {byb}")
        # empirical depth: where BaoStock exists, how far before completion do EM values actually differ?
        x = fl[fl["bs_netprofit"].notna() & fl["restructure_last_completion"].notna()].copy()
        if len(x):
            x["yrs_before"] = ((x["restructure_last_completion"] - x["period"]).dt.days / 365.25).clip(lower=-1).round().astype(int)
            t = x.groupby("yrs_before")["disagrees_with_first"].agg(["mean", "size"]).rename(columns={"mean": "disagree_rate", "size": "rows"})
            t["disagree_rate"] *= 100
            s.append("\nEmpirical depth (BaoStock-covered symbols with a completed restructuring): EM-vs-first-published disagreement "
                     "by years between period end and completion (negative = after completion):\n")
            s.append(md_table(t, "{:.1f}") + "\n")
            s.append("If disagreement is concentrated within ~1–2 years before completion, the blanket 'all periods before completion' "
                     "mask could be narrowed to that window (architect decision).\n")
    qcp = OUT / "qc" / "capital_qc.json"
    s.append("## capital (QMT CAPITALSTRUCTURE, point-in-time share counts)\n")
    if qcp.exists():
        q = json.loads(qcp.read_text(encoding="utf-8"))
        p = q["partitions"]
        s.append(f"- Rows: research {p['research_rows']}, local-only {p['local_rows']}, sealed {p['sealed_rows']} "
                 f"(holdout/data/fund/sealed/capital.parquet); symbols {p['symbols']}; first change date {q.get('first_change_date')}")
        s.append(f"- **change_date vs ann_date** (research rows): ann = change {q['ann_eq_change_pct']}%, ann before change "
                 f"{q['ann_before_change_pct']}% (announced in advance, effective later), ann AFTER change {q['ann_after_change_pct']}% "
                 f"(p50/p90/p99 lag days {q['ann_after_change_days_p50_p90_p99']}).")
        s.append("- So `change_date` is the **effective date** of the share change, and `ann_date` the announcement date; a change "
                 "with ann_date > change_date was not knowable on its effective date. Using change_date alone would leak those rows "
                 "early. The table therefore carries `available_date = max(change_date, ann_date)` and `fund_data.shares_asof` only uses "
                 "rows with available_date ≤ t.")
        s.append(f"- Quarter-end rows: {q['quarter_end_rows_pct']}% of rows; {q['quarter_end_rows_with_ann_eq_change_pct']}% of them carry "
                 f"ann_date = change_date (periodic snapshots); share counts change on "
                 f"{q['quarter_end_ann_eq_change_rows_that_change_counts_pct']}% of those (residual risk: a snapshot that reflects a "
                 f"report published later but is dated at quarter-end).")
        x = q["em_crosscheck"]
        s.append(f"- Cross-check vs Eastmoney SHARE_CAPITAL (period-end, {x['stocks']} stocks, {x.get('comparable')} comparable of "
                 f"{x['periods']} periods — pre-IPO / NEEQ-era periods have no QMT row): total_shares match within 0.1% on "
                 f"{x['match_pct']}%, within 1% on {x.get('match_1pct_pct')}% (`qc/capital_vs_em_20.csv`). Worst: {x.get('worst')}. "
                 f"EM SHARE_CAPITAL is share capital in RMB at par, so it equals the share count only for par-1 stocks "
                 f"(688981 SMIC, a HK-incorporated issuer, differs by design).\n")
    else:
        s.append("- (pending: Capital pull not finished)\n")
    s.append("## ⚠ Warning for anyone using QMT financial-statement dates\n")
    s.append("QMT `get_raw_financial_data` / `get_financial_data` keep ONE (latest) version per report period, and its `m_anntime` is "
             "the date the period's figures were LAST published — including unchanged comparatives in the next year's report. In a "
             "probe (600519, 000961, 600823) ~35% of periods were re-dated to the following year's report date with identical values "
             "(e.g. 000961 FY2016: 2018-04-27 instead of 2017-04-25), and restated periods carry the restatement date (Kangmei FY2017: "
             "2.15bn dated 2019-04-30; the first-published 4.09bn is absent). Joining on QMT financial dates is lookahead-free but makes "
             "~1/3 of reports appear up to a year late and drops first-published values. Do not use QMT statement dates for event "
             "timing (SUE/PEAD). Details: `research_reframe/data_fund/QMT_FUND_PROBE.md`. (The `capital` table is unaffected: share "
             "changes carry their own change and announcement dates.)\n")
    s.append("## Known limitations\n")
    s.append("- fin_first (BaoStock) has no BSE, no deducted net profit, and absolute values only for total net profit, main-business revenue (MBRevenue) and shares; revenue_proxy = netProfit/npMargin and ocf_proxy = CFOToNP × netProfit are derived.")
    s.append("- fin_latest (Eastmoney) values are latest/restated; first-published 扣非 / OCF / equity cannot be reconstructed from free sources (QMT extension deferred; Tushare pending user).")
    s.append("- Usage rule: values become visible strictly after ann_date (next trading day) — enforced by `fund_data.asof_join`.")
    (OUT / "DATA_AUDIT.md").write_text("\n".join(s), encoding="utf-8")
    print("\n".join(s)[:3000])


if __name__ == "__main__":
    main()

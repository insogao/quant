# QMT financial-data probe (I075, option D) — 2026-12-09 02:00–02:15

**Verdict: QMT cannot replace BaoStock as the `fin_first` source, and a bulk pull is not recommended.**
- QMT stores **one version per report period: the latest values**. Its `m_anntime` is **the last date that period's figures were published**, and that includes unchanged comparatives in the following year's report.
- So QMT is free of lookahead, but it is neither first-published nor versioned. For about a third of periods its dates are needlessly late, often by a year.

## How it was probed (read-only, existing v4.1 bridge, no changes)

- **Bridge:** `client.py probe` → `full_v41`, protocol 41. No bridge, client or QMT restart was needed or done, and no code was changed. Every call ran outside 15:00–16:30.
- **Calls used:** only the allowlisted `data_call` functions:
  - `download_history_data(code, '<Table>', start, end)`. QMT's financial download is the history download with the table name as the period, the same mechanism `xtdata.download_financial_data` uses.
  - `get_raw_financial_data(fields, codes, start, end, report_type)`.
  - `get_financial_data(...)`.
- **Volume:** 10 downloads and 5 reads in total.
- **Storage:** the bridge spools every `data_call` response to the sealed tree (`holdout/data/qmt_adapter_v41/spool`). Evidence requests and outputs are in `D:\quant\qmt\evidence\fund_probe\` (local only).
- **Python and pandas:** the "pandas fault" no longer applies. The Python 3.12 runtime (v4.1) returns `get_financial_data` DataFrames, which the bridge serialises, and `get_raw_financial_data` returns nested dicts. Financial data must be downloaded first; the initial read was empty until `download_history_data(…, 'Income', …)` ran.

## What QMT offers

| Item | Finding |
|---|---|
| Tables | ASHAREINCOME, ASHAREBALANCESHEET, ASHARECASHFLOW, CAPITALSTRUCTURE (share-capital change history), PERSHAREINDEX (EPS, BPS, ROE, **扣非 EPS**, growth rates incl. 扣非), TOP10HOLDER / TOP10FLOWHOLDER, SHAREHOLDER (holder count). Download names: Income, Balance, CashFlow, Capital, PershareIndex, Top10Holder, Top10FlowHolder, HolderNum |
| Keys | `m_timetag` (report period) and `m_anntime` (announcement). `report_type='announce_time'` keys and filters by `m_anntime`; `'report_time'` keys by period |
| Coverage | 2010Q1 onward. **Delisted: yes** (600432, delisted 2018; 600823 and 000961, delisted 2024: full 2010+ history). **BSE: from BSE listing (2021-12) onward**, under both the 920xxx code and the old code (old-code series ends 2025-06); NEEQ-era periods are absent |
| Speed | `download_history_data` takes about 3–4 s per stock per table through the bridge (2 s minimum interval). Reads are fast and can batch many stocks |
| Full-pull estimate | 5 tables × about 5,800 stocks × about 4 s ≈ **32 h**, spread outside the 15:00–16:30 window |

## Versioning behaviour

**Kangmei 600518, `report_type='report_time'`:**

| Period | QMT value (parent net profit) | QMT `m_anntime` | First publication | Note |
|---|---|---|---|---|
| FY2017 | **2.150bn** (restated) | **2019-04-30** | 2018-04-26 at **4.09bn** | The first-published value is gone. Before 2019-04-30, FY2017 is simply absent in announce_time mode |
| FY2016 | 3.340bn | 2018-04-26 | 2017-04 | Re-dated to the next year's report |
| H1 2017 | 2.152bn | 2018-08-29 | 2017-08 | Re-dated |
| FY2018 | 0.374bn (restated) | 2020-06-18 | 2019-04-30 at about 1.14bn | Restated value under the restatement date |

**Non-restated controls against Eastmoney and cninfo (research dates only):**

| Symbol | Periods | QMT date = original notice | QMT date later | QMT date earlier | Net profit = Eastmoney |
|---|---|---|---|---|---|
| 600519 | 59 | 38 | **21** | 0 | 59 of 59 |
| 000961 | 57 | 36 | **21** | 0 | 57 of 57 |
| 600823 | 57 | 34 | **22** | 1 | 57 of 57 |
| 600432 | 33 | 24 | 5 | 4 | 33 of 33 |

The "later" cases are next-year comparative republications **with unchanged values**. For example, 000961 FY2016 is dated 2018-04-27 instead of 2017-04-25, with the same 0.339bn.

## Implications

- **No first-published values and no version history.** QMT holds the same latest-restated values as Eastmoney (identical in every case checked).
- **Dates are conservative but distorted.** Joining on `m_anntime` never leaks the future, but about 35% of periods would become visible up to a year late. That biases anything built on report freshness (SUE/PEAD, momentum-in-fundamentals).
- **Not usable as a restatement detector.** "QMT date later than the original" fires on unchanged comparatives too, so it doesn't isolate real restatements.
- **Possibly useful later:** CAPITALSTRUCTURE (exact share-capital change dates) for a point-in-time market cap, and PERSHAREINDEX 扣非 EPS. Both are latest-version values, so they add field coverage but not point-in-time-ness. Pulling just Capital for all stocks would take about 6–7 hours, if wanted.

## Recommendation

- Keep `fin_latest` = Eastmoney (with its original `NOTICE_DATE` as the date the period was first reported, plus the restatement flags) and `fin_first` = BaoStock (slow, gentle resume).
- Do not bulk-pull QMT financials for I075.
- Optional: pull QMT `Capital` only, for share-capital history.

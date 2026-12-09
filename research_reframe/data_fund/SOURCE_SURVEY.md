# I075 — Point-in-time A-share fundamentals: source survey (phase 1)

Date: 2026-12-08. Status: survey plus a 20-stock sample only. **Nothing has been bulk-downloaded.**

- Code: `research_reframe/data_fund/sample_pull.py` and `sample_check.py`.
- Sample data: `research_reframe/data/fund_sample/` (git-ignored). Check outputs are in `check/`: `coverage.csv`, `date_compare.csv`, `value_compare_bs_vs_em.csv` and `check_summary.json`.

## TL;DR

1. **Eastmoney overwrites history silently** (this applies to AkShare `stock_yjbb_em` and the F10 statements, which use the same backend).
   - Values are replaced by the later restated comparatives, while `NOTICE_DATE` keeps the original date. Only `UPDATE_DATE` (typically NOTICE_DATE + about 365 days) betrays it.
   - Proven on Kangmei 600518 FY2017. Eastmoney shows revenue of 17.58bn and parent net profit of 2.15bn, both restated in 2019. The report first published on 2018-04-26 said 26.4bn and 4.09bn.
   - In the 20-stock sample, **7 of 208 stock-quarters** have Eastmoney values that differ from the first-published ones (BOE 2021Q1–Q4 by 1.5–3.6%, Kangmei 2019Q1 and 2020, 计通 2021).
2. **BaoStock is genuinely point-in-time.** It keeps first-published values (Kangmei FY2017 = 4.09bn).
   - Its `pubDate` equals the official first-publication date in **193 of 193** comparable cases. Five apparent mismatches turned out to be my own ground-truth artefact; see §3.
   - It keeps every forecast revision and covers delisted stocks.
   - **But** it has no BSE, no deducted net profit (扣非), and only ratios for cash flow and balance sheet. At about 1 second per call, a full pull is days long.
3. **Eastmoney dates and survivorship have problems too.**
   - One sampled `NOTICE_DATE` is **49 days early**. Kangmei FY2019 shows 2020-04-30, but the real annual report came out on 2020-06-18. That is lookahead.
   - Eastmoney's bulk datacenter tables (业绩报表, 业绩预告 and probably 业绩快报) **contain no rows for delisted stocks**, so they are survivorship-biased.
   - 业绩预告 keeps **only the latest revision**. The first forecast is lost, and with it its date.
4. **cninfo (巨潮)**, the official disclosure platform, is the authoritative source for announcement dates and correction notices (补充/更正). It is free and needs no login.
5. **Recommendation:** a hybrid source design, set out in §6.
   - Dates come from cninfo, cross-checked against BaoStock `pubDate`.
   - First-published core values (net profit, revenue proxy, total shares) come from BaoStock.
   - Field-rich values (deducted net profit, operating cash flow, equity, revenue) come from Eastmoney F10, with a restatement flag.
   - Forecasts and express reports come from BaoStock, which keeps revisions and covers delisted stocks.

## 1. Sources evaluated

| | **BaoStock** | **Eastmoney via AkShare** (datacenter `RPT_LICO_FN_CPD` 业绩报表, `RPT_PUBLIC_OP_NEWPREDICT` 预告, `RPT_FCI_PERFORMANCEE` 快报; F10 `RPT_F10_FINANCE_G{INCOME,BALANCE,CASHFLOW}`) | **cninfo (巨潮)** `hisAnnouncement/query` | **QMT / xtquant** (国金, via the read-only bridge) | **Tushare Pro** |
|---|---|---|---|---|---|
| Access | Free; anonymous `bs.login()`, no account | Free public web API, no login | Free public web API | User's terminal | **Token required.** None in the environment, and we do not use the AlphaGPT repo token |
| Coverage years | About 2007 onward (all quarterly reports) | 1990s onward | 2000s onward (announcement PDFs and metadata) | Vendor-dependent, unverified | 1990s onward |
| SH/SZ/STAR/ChiNext | Yes | Yes | Yes | Yes | Yes |
| **BSE** | **No** (`bj.` rejected) | Yes. The bulk table uses the new **920xxx** codes; F10 uses **`<old code>.NQ`**. NEEQ-era reports go back to at least 2019 (half-year and annual only) | Yes from BSE listing (Nov 2021) in the `szse` column. NEEQ-era reports would be in the `third` column, not tested | Unverified | Yes (with points) |
| **Delisted** | Yes. 344 delisted in the stock list; all 3 delisted names in the sample were fully covered | **F10 per stock: yes. Bulk 业绩报表 and 业绩预告: no rows at all for delisted names** (000961, 300330, 600823) | Yes | Unverified | Yes |
| Fields | Profit: net profit (total, not parent), main-business revenue (MBRevenue), margins, ROE, EPS TTM, total and float shares. Growth: YoY equity, assets, net profit, EPS and parent net profit. Cash/balance: **ratios only** (CFO/NP, CFO/OR, asset/equity…). Forecast: type, range %, text. Express: YoY. **No deducted net profit, no absolute operating cash flow or equity** | Everything needed: total and operating revenue, parent net profit, **deducted net profit**, every YoY, **operating cash flow** (NETCASH_OPERATE), total and parent equity, share capital. Forecasts give amount ranges for parent net profit, deducted net profit and revenue | Titles, dates and PDFs only (no numbers) | Balance, Income, CashFlow, Capital, PershareIndex… with `m_timetag` (period) and `m_anntime` (announcement time) | All statements plus `fina_indicator`, forecast, express |
| **Announcement date** | `pubDate` on every row; forecasts have their own publication date | `NOTICE_DATE` plus `UPDATE_DATE` plus `EITIME` (entry timestamp, usually the evening before NOTICE_DATE) | Exact publication time (ms) | `m_anntime` | `ann_date`, `f_ann_date` |
| **First publication?** | **Yes** (193 of 193 equal to cninfo; never earlier) | Mostly (160 of 161 equal). **1 of 161 was 49 days early** (Kangmei FY2019). Pre-IPO periods carry pre-listing dates (prospectus data) | Yes. This is the ground truth | Claimed as "by announcement time". Unverified | `f_ann_date` = first, per the docs |
| **Restatement behaviour** | **Keeps first-published values** (Kangmei FY2017 original; BOE 2021 original) | **Silently overwrites** with later restated values. `UPDATE_DATE` is about one year after notice for most rows; 35.6% of sampled rows were updated more than 365 days after notice. Forecasts: **latest version only** (`IS_LATEST` = T for all 83 sampled rows; Kangmei's first 2019 and 2020 forecasts are missing) | Restatements show up as separate 补充/更正 announcements (for example Kangmei 2019 annual report 补充稿, 2020-10-29) | Unknown (needs testing) | Multiple versions via `update_flag` (point-in-time capable) |
| Rate / speed (measured) | **About 1.05 seconds per call**, one stock-quarter per call, single session | About 0.8–1.2 seconds per request with polite throttling. The bulk table returns 500 rows per page | About 1.2 seconds per request at 30 rows per page | Bridge limit: 1 request per 2 seconds | Points-based quotas |
| Full 2010–2024 pull (single process) | 5,346 stocks × about 205k stock-quarters: **about 2.5 days per table**. Profit only ≈ 2.5 days; profit + growth + cash + balance ≈ 10 days. Forecast and express: about 3 hours | Bulk 业绩报表: about 60 quarters × ~12 pages ≈ **15 minutes**. F10 three statements: about 5,700 stocks × 3 tables × ≤2 requests ≈ **9–10 hours**. 预告/快报 bulk: about 20 minutes | Bulk by category and date (no stock filter): about 300k periodic-report announcements / 30 per page ≈ 10k pages ≈ **3.5 hours**. Corrections and forecasts: a few more hours | n/a until the bridge is extended | n/a |
| Licence / terms | Free for personal research. Data redistribution not addressed; keep local | Web data, terms of use unclear. Personal research only, no redistribution. Rate-limits aggressive clients (the push2 quote host already drops this IP) | Official disclosure platform with public content; be polite | Broker terminal data under broker terms; personal use | Requires a paid or points account |

## 2. The QMT / xtquant option (no changes made)

- **What exists today:** the read-only bridge's `data_call` allowlist already contains `get_financial_data` and `get_raw_financial_data`.
- **What is missing:**
  1. There is no `download_financial_data` / `download_financial_data2` in the allowlist, so the local financial cache cannot be filled.
  2. `qmt/docs/ARCHITECTURE_REVIEW.md` marks the raw-financial and Capital methods as **unsupported** because of the pandas fault inside QMT's built-in Python. `get_financial_data` returns pandas objects.
- **What it would need** (architect review required):
  - Add the financial download to the allowlist.
  - Add a pandas-free reader in the worker that serialises the tables as raw records with `m_timetag` and `m_anntime`.
  - Run a one-stock test (for example 600518 for FY2017–2019) to see whether QMT keeps the original values next to the restated ones, and whether delisted and BSE names are present.
- **Why it might be worth it:** if QMT keys values by announcement time with versions, it could be the only free source with point-in-time **absolute** values for all fields.
- **Current status:** unverified, and not touched.

## 3. Sample (20 stocks, report periods 2019Q1–2021Q4)

**The 20 stocks**
- Large and mid caps across all boards (14): 600519, 000001, 600036, 000858, 601318, 300750, 002594, 600276, 688981, 688111, 601857, 000725, 603259, 002415.
- Known restatement case: 600518 Kangmei.
- Delisted (3): 300330 (2023-05), 600823 (2024-06), 000961 (2024-07).
- BSE (2): 430047 and 833819 (BSE-listed since 2021-11).

**Coverage** (`check/coverage.csv`)
- **BaoStock:** all 18 SH/SZ names have 12 of 12 quarters, except the two STAR names, which have 8 of 12 because they listed in 2019 and 2020. There is **no BSE**.
- **Eastmoney F10 income:** all 18 have 12 of 12. Two pre-IPO periods for the STAR names come with prospectus-era dates.
- **Eastmoney F10 balance and cash flow:** **missing for the 3 financials** (000001, 600036, 601318). Banks and insurers use different F10 report types, so they need the bank and insurance variants. To do.
- **Eastmoney bulk 业绩报表:** no rows for the 3 delisted names.
- **BSE:** available via the bulk table under 920047/920819 and via F10 `.NQ`. NEEQ-era periods are half-year and annual only.

**Announcement dates against cninfo first publication** (non-revision periodic report, earliest)
- BaoStock: 193 exact out of 198. Eastmoney F10: 193 out of 199. Eastmoney bulk: 160 out of 166.
- **Five gaps, all 601318, are an artefact.** cninfo's result list for 601318 also contains Ping An **Bank's** (000001) quarterly reports. Ping An Bank publishes about a week earlier, and my parser took them as the earliest date. All three sources agree with each other, so the true gap count for BaoStock is 0.
- **Real error:** Eastmoney FY2019 600518 is `NOTICE_DATE` 2020-04-30, against the actual report on **2020-06-18** (49 days early). BaoStock has 2020-06-18.
- **BSE dates** match cninfo after listing (430047 FY2021 = 2022-04-26; 833819 FY2021 = 2022-03-18).

**Values: BaoStock first-published net profit against Eastmoney F10 net profit**
- 201 of 208 agree within 0.1%.
- Mismatches:
  - BOE (000725) 2021Q1–Q4: −1.5% to −3.6%. Eastmoney rows were updated in 2022–23, consistent with restated comparatives after a common-control merger.
  - Kangmei 2019Q1: BaoStock 218M against Eastmoney 63M.
  - Kangmei FY2020: −10.8%.
  - 300330 FY2021: −0.4%.
- In every case Eastmoney's `UPDATE_DATE` is about a year after `NOTICE_DATE`, which means a later report overwrote the value.

**Forecasts**
- Eastmoney 业绩预告: 83 rows covering 10 names, with **no delisted names and no revisions**.
- BaoStock: 92 rows covering 14 names, including delisted ones, with revisions kept (Kangmei 2019: 2020-01-23 and 2020-06-04; FY2020: 2021-01-30 and 2021-04-17).
- Only 55 of 92 BaoStock forecast dates match cninfo's 业绩预告 category exactly. 74 of 92 match some cninfo announcement in the categories I pulled.
  - Many forecasts are disclosed **inside** Q3 or half-year reports, or under other categories.
  - So forecast dates need a cninfo pull across all categories before they are trusted as exact.
- Express reports (快报): 30 rows from each source.

**Sealing**
- No values dated on or after 2025-01-01 were pulled for the sample, and no sampled row has an Eastmoney `UPDATE_DATE` on or after 2025.
- One unfiltered BSE probe (`430047.NQ`, 5 rows, metadata only) returned 2026 report periods, including a notice dated 2026-10-28. It was **not saved**, and every later query carried a date filter.

## 4. Lookahead risks found

1. **Restated values under original dates (Eastmoney).** This is the main one. A backtest would "know" a restated FY t figure on FY t's original notice date.
   - Mitigation: prefer BaoStock first-published values where they exist.
   - Treat Eastmoney rows with `UPDATE_DATE − NOTICE_DATE > ~300 days` as "possibly restated". Accept them only where they agree with BaoStock, or flag them.
2. **Wrong early notice dates** (Eastmoney Kangmei FY2019, 49 days early, most likely a delay notice). Mitigation: take dates from cninfo, falling back to BaoStock `pubDate`; never use Eastmoney alone.
3. **Forecast revisions lost** (Eastmoney keeps the latest only). Using it would attach the final forecast's content to the period and drop the first surprise. Mitigation: BaoStock forecasts, plus the cninfo forecast list.
4. **Survivorship** (the Eastmoney bulk tables drop delisted names). Mitigation: per-stock F10 plus BaoStock.
5. **Pre-IPO periods** (Eastmoney has prospectus figures with pre-listing dates). Mitigation: mask any period before the listing date.
6. **Timing within the day.** Reports are released after the close or in the evening (`EITIME` is mostly the evening before `NOTICE_DATE`). The safe rule is: usable from the **open of the trading day after `ann_date`**, or from `ann_date` itself when the cninfo timestamp is before 09:30. cninfo has times in ms.
7. **Code changes.** BSE codes became 920xxx in Eastmoney's bulk table, while F10 keeps `.NQ` with the old codes. A mapping table is needed.
8. **Eastmoney pagination.** Sorting on a non-unique column (`UPDATE_DATE` alone) gave **exact duplicate rows across pages** in a 2020Q4 probe, and therefore probably missed some rows. Always sort on a unique compound key (`SECURITY_CODE,REPORTDATE`).

## 5. What about the "first-published value as of each date" requirement?

- **Fully achievable from free sources for:** net profit (total), revenue (as net profit / net margin, or MBRevenue), total shares, the YoY growth figures and ROE, all via BaoStock. It also holds for forecasts and express reports (BaoStock).
- **Not achievable for:** parent net profit as an absolute value, deducted net profit, operating cash flow and equity. These exist only in Eastmoney, which is latest-restated, so they can be **flagged** but not reconstructed.
  - About 3% of sampled stock-quarters differ. The rest are identical, because most companies never restate.
  - A partial reconstruction is possible from cninfo 更正/补充 announcements (dates only; the numbers are in the PDFs).
- QMT (if versioned) or Tushare (`update_flag`) could close this gap. Both are unverified or need a token.

## 6. Recommendation

**Primary build (all free; about 3–4 days of single-process wall time, mostly BaoStock)**

| Layer | Source | Cost |
|---|---|---|
| Date backbone | cninfo periodic-report, forecast, express and correction lists (bulk by category and date) | About 4–6 hours |
| First-published core values (SH/SZ) | BaoStock `query_profit_data` for every listed stock-quarter, plus `query_growth_data`; optionally cash and balance ratios | About 2.5 days per table |
| Forecasts and express reports | BaoStock `query_forecast_report` and `query_performance_express_report` per stock | About 3 hours |
| Field-rich values | Eastmoney F10 income, balance and cash flow per stock (bank and insurance variants for financials; `.NQ` for BSE) | About 10 hours |

**Rules**
- **Eastmoney row flag:** each Eastmoney row gets `notice_date`, `update_date` and `possibly_restated = (update − notice > 300d) and (value ≠ BaoStock first-published, where comparable)`.
- **BSE:** Eastmoney only, plus cninfo dates. This matters from 2021-11 onward.
- **Storage:** partition research (announcements up to 2024-12-31) from test, the same way as the ETF set. Never request periods whose announcement would fall on or after 2026-10-01.

**Options that need a decision**
- Spend about 2 hours of architect review on a QMT financial-table extension (§2), which could give versioned absolute values.
- Tushare, if the user has a token with enough points.

**Next step** if approved: the bulk pull in the order cninfo → BaoStock profit + forecast → Eastmoney F10. It would be resumable, single-process and throttled, with a ledger like the ETF build.

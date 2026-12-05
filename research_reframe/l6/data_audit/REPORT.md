# L6 Step 3 — Data Prep Audit Report: 2018–2019 Daily Availability, Fixed Corporate-Action Detector, and Factor-Date Semantics

- **Date:** 2026-12-03
- **Binding authority:** `D:\quant\research_reframe\l5_design\L6_SYNTHESIS_v1.0.md` (§1 Rulings 3 & 4; §2 Step 3)
- **Strict boundaries observed:**
  - Zero training; zero modification to existing pipelines (`dataset.py` and all L5 scripts untouched).
  - Read-only file inspection of `D:\国金证券QMT交易端` (never launched or communicated with QMT or QMT bridge; `D:\quant\qmt` untouched).
  - Never read price/return rows dated `>= 2025-01-01` (test years) or `>= 2026-10-01` (sealed holdout).
  - No interpolation; no file deletion.
- **Machine-readable outputs:**
  - `D:\quant\research_reframe\l6\data_audit\results\audit_2018_2019.json`
  - `D:\quant\research_reframe\l6\data_audit\results\audit_corporate_actions.json`
- **New code & unit tests:**
  - `D:\quant\research_reframe\l6\data_audit\corporate_actions.py` (`board_price_limit_expr`, `detect_unadjusted_corporate_actions`, `window_contaminated_by_suspect`)
  - `D:\quant\research_reframe\l6\data_audit\test_corporate_actions.py` (**8 / 8 pytest passed**)

---

## Executive Summary

1. **2018–2019 A-share daily bars do NOT exist locally for the full universe.**
   - `panel.parquet` and root minute parquets start on `2020-01-02`.
   - `D:\quant\qmt_data\raw\parquet\daily` contains only 459 convertible bonds (`11*.SH`, `12*.SZ`) from `2025-12-01` onward (`0` A-share stocks, `0` files in 2018–2019).
   - `D:\国金证券QMT交易端\datadir\{SH,SZ,BJ}\86400\*.DAT` contains 6,056 daily `.DAT` files (5,582 A-share), but **0 files start `<= 2019-12-31`** — the earliest A-share daily bar cached in QMT datadir is `2024-08-16` (`SZ/86400/300131.DAT`), with median ~300 trading days (~1.2 years). `userdata_mini\datadir` has no `86400` folder.
   - `D:\quant\cb_quant_db\data\parquet\stock_daily\source=pytdxdata` contains 2018–2019 daily bars for only **185 convertible-bond underlying stocks** (`165` in 2018, `185` in 2019) — just **4.4%** of the 4,194 A-share symbols active in 2020 (`3,751` on `2020-01-02`).
   - **Good news on adjustment factors:** `D:\quant\复权因子\all.parquet` ALREADY has **100% (4,194 / 4,194)** coverage of 2020-active A-share symbols through `<= 2019-12-31` (`44,186` rows `<= 2019-12-31`, including `6,206` ex-rights events in `2018-01-01..2019-12-31` across `3,378` symbols).
   - **What needs to be downloaded (only if 250-day horizon is retained after A0):** Raw unadjusted daily OHLC + `amount` for `2018-01-01..2019-12-31` (~487 trading days) across the `4,194` A-share symbols active in 2020 (~2.0M rows, ~25–40 MiB as zstd Parquet), via QMT `download_history_data(..., period='1d')` or Tushare `daily` (487 date-batch API calls), to be used **strictly as input lookback only** (labels and training dates unchanged). If A0 shrinks R1 to 60 days, 2018–2019 backfill becomes low-priority (or unnecessary beyond the first ~60 days of 2020).
2. **Fixed corporate-action detector (`detect_unadjusted_corporate_actions`) works cleanly and caught a prefix bug in `dataset.py:74`.**
   - Old `dataset.py:76` `suspect_action = gap_flag & ~factor_known` flags **0 / 5,756,879 rows** (dead code because `factor_known` is 100% True via the `1900-01-01` baseline rows).
   - New `suspect_action_v2` (`|adj_close_gap| > board_limit + 0.015` with `factor_unchanged`, `amount > 0`) flags **343 rows across 276 symbols** in `2020-01-02..2024-12-31`:
     - `210` early post-2020 IPO first-5-day rows (uncapped / +44% initial listing moves).
     - `102` seasoned post-halt resumptions (delisting consolidation period `退市整理期` first-day `-50%..-96%` crashes, long-halt relistings like `000670.XSHE` +488% / `000792.XSHE` +306%, and NEEQ-to-BSE transitions).
     - `31` seasoned contiguous days (`15` ultra-penny stock 0.01-yuan tick-rounding days at `close = 0.11..0.29`, `15` pre-BSE NEEQ `920*.XBSE` uncapped/50–100% moves, and **1 vendor closing-price glitch** on `300178.XSHE` `2020-07-09/10`).
     - **0 missing corporate-action splits** were detected across all 5,746,106 active stock-days!
     - During inspection, we also discovered that `dataset.py:74`'s ChiNext prefix rule (`300* | 301*`) omits `302*` (`302132.XSHE`, 中航电测/中航成飞, which hit `+20%` repeatedly). Our new `board_price_limit_expr` fixes this (`300* | 301* | 302*`), eliminating 19 false positives while leaving `dataset.py` untouched.
3. **Factor-date semantics are 100% verified as EX-DATE (除权除息日), NOT announcement date.**
   - All `20,165` factor events in `2020–2024` fall on trading days (`0` non-trading days).
   - Across all `18,052` contiguous `actual_action` days (`4,735` symbols), `2,079` (`11.52%`) exceed board limits on `raw_open_gap` and `2,114` (`11.71%`) on `raw_cc_ret`, whereas **0 / 18,052 (`0.000%`)** exceed board limits after adjustment (`adj_open_gap` or `adj_close_gap`).
   - Across all `2,184` large corporate actions (`|factor_ratio - 1| >= 15%`), median `raw_open_gap = -29.18%` collapses to median `adj_open_gap = +0.04%`, with **0 violations** on `t`, `t - 1` (`0 / 2,184`), and `t + 1` (`0 / 2,203`).

---

## 1. Availability Audit for 2018–2019 A-Share Daily Bars

### 1.1 Local Directories & QMT Datadir Inventory

| Location | Format / Contents | Date Range Observed | 2018–2019 A-Share Daily Coverage | Notes |
|---|---|---|---|---|
| `D:\quant\*.parquet` | Raw 1-min vendor parquets (`2020.parquet`..`2026-09.parquet`) | `2020-01` .. `2026-09` (filenames only) | **None (0 files)** | Starts strictly in 2020 |
| `D:\quant\research_reframe\data\panel.parquet` | Aggregated daily research panel | `2020-01-02` .. `2024-12-31` (audited pre-2025) | **None (0 rows)** | `5,560` symbols in 2020–2024; `4,194` active in 2020; `3,751` on `2020-01-02` |
| `D:\quant\qmt_data\raw\parquet\daily` | Per-symbol daily parquet dirs | `20251201` .. `20260930` (filenames only) | **None (0 files)** | 459 dirs, exclusively convertible bonds (`11*.SH`, `12*.SZ`) |
| `D:\quant\cb_quant_db\data\parquet\stock_daily\source=pytdxdata` | Hive-partitioned pytdxdata daily parquets (`year=2017..2024`) | `2018-01-02` .. `2019-12-31` (audited subset) | **Partial: 185 symbols only** (`165` in 2018, `185` in 2019; `113,132` rows across 483 trading days) | Only 4.4% of 2020 active A-share universe (CB underlyings only); unusable as full-market backfill |
| `D:\国金证券QMT交易端\datadir\SH\86400\*.DAT` | QMT binary daily cache (8B header + 64B records) | Earliest any: `2023-09-12` (`110081.DAT`); earliest A-share: `2024-08-26` (`688165.DAT`) | **None (0 / 2,318 A-share files start `<= 2019-12-31`)** | 2,547 files (48.4 MB), median 298 records (~1.2y) |
| `D:\国金证券QMT交易端\datadir\SZ\86400\*.DAT` | QMT binary daily cache | Earliest any: `2023-11-10` (`127095.DAT`); earliest A-share: `2024-08-16` (`300131.DAT`) | **None (0 / 2,907 A-share files start `<= 2019-12-31`)** | 3,152 files (60.4 MB), median 308 records |
| `D:\国金证券QMT交易端\datadir\BJ\86400\*.DAT` | QMT binary daily cache | Earliest A-share: `2024-09-05` (`920961.DAT`) | **None (0 / 357 A-share files start `<= 2019-12-31`)** | 357 files (6.3 MB), median 274 records (BSE itself launched Nov 2021) |
| `D:\国金证券QMT交易端\userdata_mini\datadir` | MiniQMT metadata (`DividData`, `Sector`, `Weight`, `increase`) | N/A | **None (`has_86400 = False`)** | No daily OHLCV cache stored here |
| `D:\quant\复权因子\all.parquet` | Backward adjustment factors (`hfq_factor`) | `1900-01-01` .. `2019-12-31` (audited subset) | **100% factor coverage (4,194 / 4,194 2020-active symbols)** | `44,186` rows `<= 2019-12-31` (`6,028` symbols); `6,206` factor events in 2018–2019 across `3,378` symbols |

### 1.2 QMT `datadir/*/86400/*.DAT` First-Record Year Distribution (Read-Only Timestamp Scan)

| Exchange | Total `.DAT` | A-Share `.DAT` | Start Year = 2023 | Start Year = 2024 | Start Year = 2025 | Start Year = 2026 | Start `<= 2019` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SH` | 2,547 | 2,318 | 6 | 396 | 1,359 | 786 | **0** |
| `SZ` | 3,152 | 2,907 | 13 | 510 | 1,660 | 968 | **0** |
| `BJ` | 357 | 357 | 0 | 49 | 169 | 139 | **0** |
| **Total** | **6,056** | **5,582** | **19** | **955** | **3,188** | **1,893** | **0** |

### 1.3 What Would Need to Be Downloaded (If 250-Day Lookback Is Retained)

- **Exact gap:** Raw unadjusted daily `open`, `high`, `low`, `close`, `amount` (plus `volume` optionally, though L6 excludes raw `volume`) for `2018-01-01..2019-12-31` (~487 A-share trading days) covering the `4,194` A-share symbols active in 2020 (especially the `3,751` symbols present on `2020-01-02`; for complete 250-day trailing lookback on `2020-01-02`, only `2018-12..2019-12` — 250 trading days — is strictly needed, while full `2018-01..2019-12` also covers 250-day rolling + 250-day history).
- **Adjustment factors:** Already 100% present locally in `D:\quant\复权因子\all.parquet` (`4,194 / 4,194` 2020-active symbols covered, `6,206` ex-rights events in 2018–2019). No factor download is required, though spot-checking 2018–2019 raw prices against `all.parquet` via `detect_unadjusted_corporate_actions` is mandatory upon download.
- **Estimated size & effort:** ~2.0M rows → ~25–40 MiB as ZSTD Parquet (negligible against 92.5 GiB free on `D:`).
  - **Option A (QMT):** Download `period='1d'`, `start_time='20180101'`, `end_time='20191231'` for the 4,194 symbols (note: check whether QMT returns historical bars for stocks delisted between 2020 and 2026!).
  - **Option B (Tushare `daily`):** ~487 date-batch calls (`trade_date='20180102'..'20191231'`), which automatically includes symbols that later delisted in 2020–2024 (avoiding survivorship bias on 2020–2021 training rows).
- **Fallback (per `L6_SYNTHESIS_v1.0.md` Ruling 3):** If 2018–2019 is not downloaded (or if A0 shrinks R1 to 60 days), use minimum history 20 days, a separate channel flagging genuinely new listings vs data-start truncation, and random left-crop augmentation in training.

---

## 2. Fixed Corporate-Action Detector (`suspect_action_v2`)

### 2.1 Why Existing `dataset.py:76` Was Dead Code

In `D:\quant\research_reframe\dataset.py:66-76`:
- `factor_known = hfq_factor.is_not_null()` after backward `join_asof` to `all.parquet`.
- Because `all.parquet` inserts a `1900-01-01` placeholder (`hfq_factor = 1.0`) for every symbol, `factor_known` is `True` for **5,756,879 / 5,756,879 (100.00%)** pre-2025 rows.
- Consequently, `suspect_action = gap_flag & ~factor_known` evaluates to `False` on **100.00% of rows (`0` flagged)**.

### 2.2 New Detector Specification & Unit Tests

Implemented as standalone functions in `D:\quant\research_reframe\l6\data_audit\corporate_actions.py` (existing pipelines untouched):

- `board_price_limit_expr(symbol_col, date_col)`: strictly as-of A-share board limits (no current ST list):
  - BSE (`.XBSE` / `.BJ`): `30%`
  - STAR (`688*` / `689*`): `20%`
  - ChiNext (`300*` / `301*` / `302*`): `20%` on or after `2020-08-24`, `10%` before `2020-08-24` (**fixes a prefix omission in `dataset.py:74`, which missed `302132.XSHE`**)
  - Main board: `10%`
- `detect_unadjusted_corporate_actions(df, tol=0.015, factor_change_eps=1e-6, require_contiguous=False, exclude_first_n_obs=0, min_active_amount=None)`:
  - Computes consecutive active adjusted close-to-close return `adj_close_gap = adj_close_t / adj_close_{t-1} - 1` strictly causally per symbol.
  - Flags `suspect_action_v2 = (|adj_close_gap| > board_limit + tol) & (|factor_ratio - 1| <= factor_change_eps)` (plus `~factor_known` whenever a `factor_known` column is False).
- `window_contaminated_by_suspect(suspect, window)`: vectorized `[S, T]` mask marking any trailing `window`-day window containing a flagged day as contaminated (`NaN` in L6 inputs).
- Unit test suite `test_corporate_actions.py` (**8 / 8 passed**): verifies unadjusted -50% split detection when `factor_known=True`, proper ex-rights non-flagging, all 4 board rules including ChiNext `2020-08-24` regime change and `302*`, 0.01-yuan tick-rounding tolerance, halt-resumption handling (`require_contiguous`), missing-factor flagging, strict causality on unsorted inputs, and exact trailing window contamination.

### 2.3 Empirical Counts on `panel.parquet` (`2020-01-02` .. `2024-12-31`, `5,756,879` Rows)

#### Tolerance Sensitivity (`min_active_amount=0.0`, active rows = `5,746,106`)

| Tolerance `tol` | Total Flagged | Unique Symbols | Early IPO (`obs < 5`, post-2020-01-02) | Seasoned Total | Seasoned Contiguous (`Δday=1`) | Seasoned Post-Halt (`Δday>1`) | Seasoned Negative Drops | Seasoned Positive Jumps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.000` (exact) | 51,208 | 4,872 | 1,000 | 50,208 | 49,795 | 413 | 9,753 | 40,455 |
| `0.005` (+0.5pp) | 467 | 325 | 238 | 229 | 123 | 106 | 157 | 72 |
| **`0.015` (default)** | **343** | **276** | **210** | **133** | **31** | **102** | **99** | **34** |
| `0.030` (+3.0pp) | 283 | 234 | 171 | 112 | 12 | 100 | 88 | 24 |
| `0.050` (+5.0pp) | 239 | 196 | 130 | 109 | 10 | 99 | 86 | 23 |

*Why `tol = 0.000` yields 51,208 rows:* A-share tick size is 0.01 yuan; on any stock priced under ~10 yuan hitting its exact ±10%/±20% limit, half-up rounding to 0.01 yuan produces `|ret| = 10.01%..10.5%`. Adding `tol = 0.015` (matching `dataset.py:75`) eliminates 99.3% of tick-rounding noise while preserving every genuine extreme discontinuity.

#### Breakdown of Default `tol = 0.015` (`343` Flagged Rows)

By board:

| Board | Total | Early IPO (5d) | Seasoned | Seasoned Contiguous | Seasoned Neg | Seasoned Pos |
|---|---:|---:|---:|---:|---:|---:|
| `Main_10pct` | 116 | 53 | 63 | 10 | 55 | 8 |
| `ChiNext_20pct` | 109 | 87 | 22 | 2 | 21 | 1 |
| `BSE_30pct` | 59 | 18 | 41 | 14 | 17 | 24 |
| `STAR_20pct` | 54 | 52 | 2 | 0 | 2 | 0 |
| `ChiNext_preAug2020_10pct` | 5 | 0 | 5 | 5 | 4 | 1 |
| **Total** | **343** | **210** | **133** | **31** | **99** | **34** |

By calendar year:

| Year | Total | Early IPO (5d) | Seasoned | Seasoned Contiguous |
|---|---:|---:|---:|---:|
| 2020 | 44 | 35 | 9 | 9 |
| 2021 | 60 | 56 | 4 | 3 |
| 2022 | 86 | 28 | 58 | 11 |
| 2023 | 94 | 53 | 41 | 3 |
| 2024 | 59 | 38 | 21 | 5 |

#### Root-Cause Audit of All 133 Seasoned Flagged Rows (`tol = 0.015`)

Manual inspection of the 133 seasoned flagged rows (102 post-halt + 31 contiguous) finds **zero missing corporate-action splits in `all.parquet`**:

1. **Delisting consolidation period (`退市整理期`) first-day crashes (~85 of 102 post-halt rows):** Concentrated in May–June of 2022–2024 after 19–36 trading-day halts (e.g., `600766.XSHG` 2024-06-05 `-96.4%`, `600870.XSHG` 2022-06-02 `-89.6%`, `600767.XSHG` 2023-05-31 `-89.2%`, `002147.XSHE` 2022-06-01 `-87.6%`, `300526.XSHE` 2023-06-19 `-82.6%`). First day of delisting consolidation has no price limit.
2. **Long-halt relisting / NEEQ-to-BSE resumption surges (~17 post-halt rows):** E.g., `000670.XSHE` (`+488.4%` on 2022-08-22 after 590d halt, 盈方微 resumed listing), `000792.XSHE` (`+306.1%` on 2021-08-10 after 312d halt, 盐湖股份 resumed listing), and `920*.XBSE` stocks resuming after 58–341d halts with uncapped day-1 moves.
3. **Pre-BSE NEEQ trading on `920*.XBSE` (`14` of 31 contiguous rows):** In 2022-07..2023-05, several NEEQ Innovation Layer stocks (later retroactively renumbered to `920*.XBSE`) traded under 50%/100% call-auction limits (`920496.XBSE` `-49.1%` / `+82.0%`, `920931.XBSE` `+97.0%`, `920006.XBSE` `+47.9%`).
4. **Ultra-penny stock 0.01-yuan tick rounding (`16` of 31 contiguous rows):** Stocks trading at `0.11–0.29` yuan where a single 0.01-yuan tick exceeds `1.5%` (e.g., `0.26 -> 0.23 = -11.54%` on Main board, `0.18 -> 0.14 = -22.22%` on ChiNext `300116.XSHE`).
5. **One single-day vendor closing-price glitch (`1` of 31 contiguous rows):** `300178.XSHE` on `2020-07-10` jumped from `close = 4.33` to `4.87` (`+12.47%` on a 10% ChiNext board), whereas the `2020-07-09` intraday `high` was `4.43` (`4.43 × 1.10 = 4.873 → 4.87`), indicating the vendor's `2020-07-09` minute feed missed the closing print.

#### Trailing Window Contamination Impact (Setting Window to NaN per Ruling 4)

| Flag Set | Window `w = 20` | Window `w = 60` | Window `w = 250` |
|---|---:|---:|---:|
| All flagged (`343` rows) | 5,127 / 5,746,106 (**0.089%**) | 12,556 / 5,746,106 (**0.219%**) | 45,367 / 5,746,106 (**0.790%**) |
| Seasoned-only (`133` rows, `exclude_first_n_obs=5`) | 1,739 / 5,746,106 (**0.030%**) | 2,605 / 5,746,106 (**0.045%**) | 6,462 / 5,746,106 (**0.112%**) |

Even under the strictest setting (masking all 343 flagged days across 250-day windows), fewer than `0.8%` of active rows are masked, while protecting 250-day min-max channels from delisting crashes, NEEQ regime shifts, and closing-price glitches.

---

## 3. Factor-Date Semantics Audit (Ex-Date vs Announcement Date)

Audited across all `20,165` factor events in `D:\quant\复权因子\all.parquet` dated `2020-01-02..2024-12-31`, joined to `panel.parquet`:

### 3.1 Aggregate Alignment Tests

| Subset | Event Count | Unique Symbols | Median `raw_open_gap` | Median `adj_open_gap` | Raw Open Gaps > Limit+1.5% | **Adj Open Gaps > Limit+1.5%** | Raw Close-Close > Limit+1.5% | **Adj Close-Close > Limit+1.5%** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All `actual_action` rows | 18,131 | 4,756 | -1.19% | +0.20% | 2,100 (11.58%) | 1* (0.006%) | 2,136 (11.78%) | 1* (0.006%) |
| **Contiguous `actual_action` (`Δday=1`)** | **18,052** | **4,735** | **-1.19%** | **+0.19%** | **2,079 (11.52%)** | **0 (0.000%)** | **2,114 (11.71%)** | **0 (0.000%)** |
| **Large contiguous actions (`\|ratio-1\| >= 15%`)** | **2,184** | **1,480** | **-29.18%** | **+0.04%** | **2,047 (93.73%)** | **0 (0.000%)** | **2,035 (93.18%)** | **0 (0.000%)** |

*\*The single non-contiguous `actual_action` row exceeding the board limit occurred on a post-halt resumption (`Δday > 1`), not a contiguous trading day.*

- **Calendar alignment:** `20,165 / 20,165 (100.00%)` of factor dates in `2020–2024` fall on exact A-share trading days (`0` weekend/holiday dates).
- **±1-Day Shift Check on Large Actions (`|factor_ratio - 1| >= 15%`):**
  - Day `t - 1` (`2,184` rows): **0** exceed board limit on `adj_open_gap` or `adj_close_gap`.
  - Day `t` (`2,184` rows): **0** exceed board limit on `adj_open_gap` or `adj_close_gap`.
  - Day `t + 1` (`2,203` rows): **0** exceed board limit on `adj_open_gap` or `adj_close_gap`.

### 3.2 Sample of Known Blue-Chip & Large-Split Ex-Rights Events

| Symbol | Factor Date `d` | `prev_raw_close` | `raw_open` | `raw_close` | `factor_ratio` | `raw_open_gap` | `adj_open_gap` | `adj_close_gap` | Event Verification |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `300750.XSHE` (宁德时代) | `2023-04-26` | 385.90 | 213.00 | 224.50 | 1.81182 | **-44.80%** | **+0.005%** | +5.40% | Exact ex-rights date for 10转8派25.2元 |
| `300750.XSHE` (宁德时代) | `2024-04-30` | 209.63 | 205.76 | 202.60 | 1.02448 | -1.85% | +0.56% | -0.99% | Exact 2023 annual dividend ex-date |
| `600519.XSHG` (贵州茅台) | `2024-06-19` | 1,521.50 | 1,497.99 | 1,501.00 | 1.02072 | -1.55% | +0.49% | +0.70% | Exact 2023 annual dividend ex-date |
| `600519.XSHG` (贵州茅台) | `2024-12-20` | 1,551.01 | 1,531.13 | 1,522.00 | 1.01564 | -1.28% | +0.26% | -0.34% | Exact 2024 interim dividend ex-date |
| `601318.XSHG` (中国平安) | `2024-07-26` | 42.57 | 41.15 | 41.09 | 1.03627 | -3.34% | +0.17% | +0.02% | Exact final dividend ex-date |
| `000858.XSHE` (五粮液) | `2024-07-12` | 130.48 | 126.68 | 127.40 | 1.03712 | -2.91% | +0.69% | +1.26% | Exact annual dividend ex-date |
| `002594.XSHE` (比亚迪) | `2024-07-29` | 254.95 | 252.93 | 249.10 | 1.01231 | -0.79% | +0.43% | -1.09% | Exact annual dividend ex-date |
| `920729.XBSE` (largest split) | `2021-05-13` | 43.98 | 12.29 | 12.60 | 3.58143 | **-72.06%** | **+0.08%** | +2.61% | Exact ex-rights date (~3.58x split) |
| `920808.XBSE` | `2023-05-31` | 184.60 | 75.00 | 68.00 | 2.51601 | **-59.37%** | +2.22% | -7.32% | Exact ex-rights date (~2.52x split) |
| `300765.XSHE` | `2020-04-29` | 47.01 | 22.01 | 22.34 | 2.10618 | **-53.18%** | -1.39% | +0.09% | Exact ex-rights date (~2.11x split) |
| `301077.XSHE` | `2022-05-25` | 56.90 | 26.80 | 25.78 | 2.07286 | **-52.90%** | -2.37% | -6.08% | Exact ex-rights date (~2.07x split) |

**Conclusion on factor-date semantics:** Every audited event confirms that `d` in `all.parquet` is the **exact ex-rights / ex-dividend date (除权除息日)**, never the announcement date and never shifted by ±1 day. Backward `join_asof(on='date', by='symbol', strategy='backward')` therefore applies the factor on the exact day the raw market price steps down, with zero lookahead in factor timing (subject only to the previously documented caveat in `DATA_AUDIT.md:48` that `all.parquet` is a 2026 vendor snapshot without historical revision timestamps).

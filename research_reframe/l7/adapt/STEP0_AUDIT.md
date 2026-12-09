# L7 ADAPT (I042 + I073 + I076 / E062) — Step 0 Data Audit (`STEP0_AUDIT.md`)

- **Generated:** `2026-12-08T22:13:32` (elapsed `129.8s`, peak RSS `3.27 GiB`).
- **Zero-label guarantee:** Strictly ZERO label columns read (`hold_resid*`, `y_rank*`, `resid*`, `future_vol*`, `label_end` asserted absent); ZERO model training, IC, or return evaluation.
- **Hard date cap:** `<= 2024-12-31` asserted on every input; explicit `2011..2024` minute allow-list (no glob).
- **Spec:** `research_reframe/l7_design/L7_ADAPT_SYNTHESIS_v0.2.md` §1 (blocking data contract).

## 1. Publication-Lag Table (Every G1 / G2 / G3 Input)
| Input | Source | Known At | Enforced Lag | Contract Notes |
|---|---|---|---|---|
| Stock daily OHLCV + hfq adj_factor | `panel_2011_2021 + panel_trunc_2024-12-31` | T close (15:00) | **0d (T)** | Backward PIT hfq_factor only; zero qfq; log returns & rolling/CS ranks only. |
| Stock 5-min intraday bars (47 bars -> 4 session patches) | `data_quark/minute/2011..2020 + 2021..2024.parquet` | T 14:55 (before close) | **0d (T, cut <= 14:55)** | 09:35..11:30 (24) + 13:05..14:55 (23) = 47 bars; excludes 09:30 & 15:00 auctions; denominators over 47 bars only; CB days 2016-01-04/07 masked. |
| Broad market breadth / dispersion / limits / suspension / EW & AW ret | `market_daily_2011_2024.parquet (scopes ALL & EX_BSE) + t-known context` | T close (15:00) | **0d (T)** | Computed strictly from t-known tradable/listed context (never label-filtered); EX_BSE scope used for ex-BSE re-runs. |
| PIT SW-L1 industry EW returns (variable active tokens) | `sw_industry_pit.parquet (start_date <= t) + daily returns` | T close (15:00) | **0d (T, start_date <= t)** | Inherits NOISE Step 0: 23 codes (<2014-02-21), 28 codes (2014-02-21..2021-07-29), 31 codes (>=2021-07-30). Active set present at t with learned industry-code embedding (no fixed 31, zero SW2021 backfill). |
| ETF daily OHLCV & adj_factor | `research_reframe/data/etf/research/daily.parquet + load_instruments(as_of=t)` | T close (15:00) | **0d (T, PIT listed <= t)** | PIT listing/delisting filter per date t via load_instruments(as_of=t); backward PIT adj_factor only. |
| ETF shares / creation-redemption flow | `research_reframe/data/etf/research/shares.parquet` | T+1 pre-open (CSDC evening clearing) | **1d (T-1 shares used at day T)** | Mandatory T+1 publication lag: at day T close, only shares dated <= T-1 are visible (`d_shares = log(shares[t-1]/shares[t-2])`). Coverage begins 2012-01-04 (masked in 2011). |
| Equity float shares / PIT market cap | `ABSENT in local equity stores (audited across all 6 stores)` | N/A (not used) | **N/A — omitted; replaced by amount-weighted proxy** | Zero PIT float-share table exists locally (and backfilled float shares would leak). Cap/turnover weighting uses strictly causal `size_proxy = amt20` and `aw_ret` from t-known daily turnover. |

### 1.1 Float Shares Availability Audit
- Checked all 6 local equity stores (`panel_2011_2021`, `panel_2020_2024`, `daily_ext_2011_2019`, `market_daily_2011_2024`, `stock_adjustment_factors`, `cb_quant_db/stock_daily`):
  - `panel_2011_2021`: exists=`True`, float/mcap cols=`['down_share', 'open_volume_share', 'close_volume_share']`.
  - `panel_2020_2024`: exists=`True`, float/mcap cols=`[]`.
  - `daily_ext_2011_2019`: exists=`True`, float/mcap cols=`['is_circuit_breaker']`.
  - `market_daily_2011_2024`: exists=`True`, float/mcap cols=`['suspension_share', 'is_circuit_breaker']`.
  - `stock_adjustment_factors`: exists=`True`, float/mcap cols=`[]`.
  - `cb_quant_db_stock_daily`: exists=`True`, float/mcap cols=`['share_ratio']`.
- **Decision (§1.1):** No PIT equity float-share table exists locally (and back-filled vendor float shares would leak). Cap/turnover aggregates use strictly causal `size_proxy = amt20` and `aw_ret` from `t`-known turnover.

### 1.2 ETF Daily & T+1 Lagged Shares Coverage (`<= 2024-12-31`, PIT `load_instruments`)
- Total PIT ETF instruments listed `<= 2024-12-31`: **`1147`**.
- **Mandatory T+1 lag on shares:** CSDC ETF share counts clear after market close; day `t` inputs only ever observe `shares[t-1]` (`log(shares[t-1]/shares[t-2])`). In `2011`, shares table has `0` rows (masked with missingness indicator).

| Year | ETF Daily Rows | Active ETF Codes | ETF Shares Rows | Shares Codes (`%` of Daily) | Valid `adj_factor` (%) |
|---:|---:|---:|---:|---:|---:|
| 2011 | 6,348 | 37 | 0 | 0 (0.0%) | 100.0% |
| 2012 | 9,858 | 46 | 6,199 | 29 (63.0%) | 100.0% |
| 2013 | 15,053 | 79 | 9,417 | 47 (59.5%) | 100.0% |
| 2014 | 20,100 | 88 | 13,250 | 61 (69.3%) | 100.0% |
| 2015 | 25,719 | 128 | 16,755 | 74 (57.8%) | 100.0% |
| 2016 | 30,924 | 142 | 18,751 | 131 (92.3%) | 100.0% |
| 2017 | 35,193 | 161 | 32,856 | 143 (88.8%) | 100.0% |
| 2018 | 39,746 | 189 | 37,138 | 171 (90.5%) | 100.0% |
| 2019 | 49,915 | 262 | 47,323 | 246 (93.9%) | 100.0% |
| 2020 | 77,627 | 373 | 74,452 | 355 (95.2%) | 100.0% |
| 2021 | 120,186 | 649 | 116,262 | 626 (96.5%) | 100.0% |
| 2022 | 168,336 | 772 | 164,667 | 755 (97.8%) | 100.0% |
| 2023 | 194,612 | 910 | 190,692 | 892 (98.0%) | 100.0% |
| 2024 | 231,151 | 1053 | 226,874 | 1030 (97.8%) | 100.0% |

## 2. PIT SW-L1 Taxonomy by Era & Universe Hygiene (§1.1, §1.3)
- **Inherits NOISE `STEP0_AUDIT.md`:** `0` duplicate `(symbol, start_date)` keys, `0` mixed-taxonomy days, `0` overlap mismatches (`2020–2021`).
- **Unique PIT `sw_l1` codes across `2011–2024`:** **`38`** (variable active set at date `t` with learned industry-code embedding; **never** fixed `31`, **zero** SW2021 backfill).
- **Universe hygiene:** B-share rows purged from context = `0`; spurious pre-`2021-11-15` BSE/NEEQ rows purged = `0`; invalid `factor` rows = `0`.
- **Context set vs loss set (§1.3):** `context_t` uses strictly `t`-known `listed & not suspended (volume>0, close>0, open>0, factor>0) & non-B-share & (non-BSE before 2021-11-15)`. The label set (`isfinite(hold_resid5)`) **never** feeds G1/compressor inputs. `ex-BSE` is executed as a separate run masking BSE out of K-slot keys/values and G1 aggregates.

| Era | Trading Days | Min Active Codes | Median Active Codes | Max Active Codes |
|---|---:|---:|---:|---:|
| `SW2003_pre_2014-02-21` | 756 | 23 | 23 | 23 |
| `SW2014_2014-02-21_to_2021-07-29` | 1815 | 28 | 28 | 28 |
| `SW2021_post_2021-07-30` | 830 | 31 | 31 | 31 |

## 3. Short-History Handling (`< 250` Days) & Daily Context Coverage (`2011–2024`, §1.5)
- Names with `< 250` trading days of history keep a learned G2 mask token on missing weekly patches and **stay in the exact `(date, symbol)` intersection** with LightGBM (preventing IPO survivorship/universe mismatch).
- **Price convention (§1.6):** All G2 inputs are strictly PIT `hfq`-adjusted log returns and causal rolling/cross-sectional ranks in `[0, 1]` (250-day price-range position is a causal `[0, 1]` rank, never a raw price level). All z-scores use statistics dated `<= t` (append-invariant).

| Year | Days | `context_t` Rows | Mean Names/Day | BSE `context_t` | SW-L1 Cov (%) | `< 250d` Hist (%) | `< 60d` Hist (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | 244 | 511,455 | 2096.1 | 0 | 100.00% | 100.00% | 26.21% |
| 2012 | 243 | 565,675 | 2327.9 | 0 | 100.00% | 14.84% | 1.96% |
| 2013 | 238 | 564,168 | 2370.5 | 0 | 100.00% | 3.41% | 0.15% |
| 2014 | 245 | 569,948 | 2326.3 | 0 | 99.93% | 2.83% | 1.10% |
| 2015 | 244 | 569,698 | 2334.8 | 0 | 99.98% | 8.35% | 2.28% |
| 2016 | 244 | 641,546 | 2629.3 | 0 | 99.97% | 6.69% | 1.81% |
| 2017 | 244 | 743,239 | 3046.1 | 0 | 100.00% | 12.90% | 3.61% |
| 2018 | 243 | 816,988 | 3362.1 | 0 | 99.99% | 8.06% | 0.97% |
| 2019 | 244 | 884,867 | 3626.5 | 0 | 100.00% | 3.67% | 1.17% |
| 2020 | 243 | 945,962 | 3892.8 | 0 | 99.98% | 7.39% | 2.35% |
| 2021 | 243 | 1,061,535 | 4368.5 | 2,673 | 99.98% | 11.35% | 2.95% |
| 2022 | 242 | 1,171,995 | 4843.0 | 25,733 | 99.88% | 10.73% | 2.34% |
| 2023 | 242 | 1,258,471 | 5200.3 | 49,004 | 99.97% | 7.99% | 1.62% |
| 2024 | 242 | 1,293,649 | 5345.7 | 60,447 | 99.99% | 3.73% | 0.48% |

## 4. 47-Bar Minute Grid, 4 Session Patches, Adjustment, Flat-Fills & Circuit-Breaker Days (§1.4)
- **Exact 47-bar grid:** Morning `09:35–11:30` (`24` 5-min bars from `09:31..11:30`, excluding `09:30` auction) + Afternoon `13:05–14:55` (`23` 5-min bars from `13:01..14:55`, excluding `15:00` closing auction) = **`47` bars/day**.
- **Pre-patched 4 session patches/day (memmap cache):** `open` (`09:35–10:15`, 9 bars) | `mid_morning` (`10:20–11:30`, 15 bars) | `afternoon` (`13:05–14:15`, 15 bars) | `close` (`14:20–14:55`, 8 bars) -> `5 days × 4 = 20` tokens/stock-day. All volume shares & VWAP deviations use denominators strictly over `09:35–14:55` (zero `15:00` leak).
- **Cross-day adjustment:** Multiply raw minute OHLC by daily PIT backward `hfq_factor(t)` (verified `0` mismatch across `2019-12-31 → 2020-01-02` seam in NOISE Step 0, `max_rel_err = 5.9e-8`).
- **Zero-volume flat fills:** Explicitly counted & flagged (`active_bar_frac` channel per session patch; bars with `volume == 0` excluded from VWAP & realized-vol variance, never treated as real zero-vol trades).

### 4.1 Circuit-Breaker Days (`2016-01-04`, `2016-01-07`)
| Date | Stock-Days | Mean Zero-Vol 5m Bars (/47) | Mean Flat-Fill 5m Bars (/47) | Afternoon `vol > 0` 1m Rows | Action |
|---|---:|---:|---:|---:|---|
| `2016-01-04` | 2,723 | 19.97 | 19.92 | 54,581 / 313,145 | `MASK_FULL_DAY_G3 (replace with learned G3 mask token)` |
| `2016-01-07` | 2,730 | 43.26 | 43.13 | 0 / 313,950 | `MASK_FULL_DAY_G3 (replace with learned G3 mask token)` |

### 4.2 Per-Year Minute Grid Coverage & Flat-Fill Audit (`2011–2024`)
| Year | Minute Stock-Days | Active-Vol Stock-Days | Cov vs `context_t` (%) | Exact 47-Bar (%) | Zero-Vol 5m Bars (%) | Flat-Fill 5m Bars (%) | Date Span |
|---:|---:|---:|---:|---:|---:|---:|---|
| 2011 | 536,492 | 511,935 | 100.09% | 100.00% | 5.33% | 5.31% | `2011-01-04..2011-12-30` |
| 2012 | 586,571 | 566,151 | 100.08% | 100.00% | 4.72% | 4.70% | `2012-01-04..2012-12-31` |
| 2013 | 587,668 | 564,642 | 100.08% | 100.00% | 4.32% | 4.31% | `2013-01-04..2013-12-31` |
| 2014 | 620,181 | 570,438 | 100.09% | 100.00% | 8.30% | 8.30% | `2014-01-02..2014-12-31` |
| 2015 | 597,376 | 570,065 | 100.06% | 100.00% | 5.20% | 5.20% | `2015-01-05..2015-12-31` |
| 2016 | 697,923 | 641,960 | 100.06% | 100.00% | 8.90% | 8.90% | `2016-01-04..2016-12-30` |
| 2017 | 799,076 | 743,693 | 100.06% | 100.00% | 7.32% | 7.32% | `2017-01-03..2017-12-29` |
| 2018 | 856,795 | 817,340 | 100.04% | 100.00% | 4.99% | 4.99% | `2018-01-02..2018-12-28` |
| 2019 | 888,784 | 885,332 | 100.05% | 100.00% | 0.64% | 0.64% | `2019-01-02..2019-12-31` |
| 2020 | 952,286 | 949,498 | 100.37% | 100.00% | 0.61% | 0.60% | `2020-01-02..2020-12-31` |
| 2021 | 1,074,333 | 1,072,500 | 101.03% | 100.00% | 0.66% | 0.64% | `2021-01-04..2021-12-31` |
| 2022 | 1,174,643 | 1,171,972 | 100.00% | 100.00% | 1.15% | 1.10% | `2022-01-04..2022-12-30` |
| 2023 | 1,272,834 | 1,271,092 | 101.00% | 100.00% | 1.88% | 1.81% | `2023-01-03..2023-12-29` |
| 2024 | 1,313,408 | 1,311,609 | 101.39% | 100.00% | 1.08% | 1.03% | `2024-01-02..2024-12-31` |

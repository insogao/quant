# L7 REARVIEW (I051 + Amendments v0.2a I060 & v0.2b I060b; E054) — Final Report

- **Verdict:** **`FAIL_CLOSED`** across all three arms: REARVIEW Primary (`I051`: **0 / 6** pass rules), Amendment v0.2a (`I060`: **0 / 6** pass rules), and Amendment v0.2b (`I060b`: **1 / 6** pass rules; passes only replication Rule 6 while failing Rules 1–5 and combined Romano–Wolf `rw_p44 = 0.9866`). In addition, the pre-declared discovery `MDE80_IR = 1.057 > 1.0` independently triggers the §6 **descriptive-only** label before any OOS result is inspected.
- **Experiment ID:** **`E054`** (`PREREG.md` was originally frozen under draft label `E053` prior to EXITLABEL k2 concurrently claiming `E053`).
- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/rearview/PREREG.md)
  - Original v0.2 + Amendment v0.2a (`I060`, frozen before touching any data): `sha256: e22c2ec01b0223b2a3984303149cc1ee90a6253d505500706ece4004a13facad`.
  - With Amendment v0.2b (`I060b`, timestamped `2026-12-07 ~20:30`, issued by coordinator while the main run was still in progress and before the architect saw any REARVIEW result; appended verbatim without modifying prior sections): `sha256: bc213079235fcc8ec45e66a3da7209771e608ef9bee1bd61435e85babb274da7`.
- **Authoritative Spec:** [`L7_REARVIEW_SYNTHESIS_v0.2.md`](file:///D:/quant/research_reframe/l7_design/L7_REARVIEW_SYNTHESIS_v0.2.md) + Amendment v0.2a (`I060`) + Amendment v0.2b (`I060b`, source [`ZGE_INSIGHTS_v0.2_addendum.md`](file:///D:/quant/research_reframe/zge/ZGE_INSIGHTS_v0.2_addendum.md)).
- **Execution Baseline:** Canonical **`EXEC_v2`** ([`research_reframe/common/exec_v2.py`](file:///D:/quant/research_reframe/common/exec_v2.py)), with mandatory **`VWAP5` (`09:31–09:35`)** and **`NearLimit50`** reporting lenses in every economic table. Hard date cap `<= 2024-12-31` asserted on every load; `D:\quant\qmt` untouched; CPU-only (`POLARS_MAX_THREADS=10`, `OMP_NUM_THREADS=8`).
- **Artifacts:** [`rearview_summary.json`](file:///D:/quant/research_reframe/l7/rearview/results/rearview_summary.json), [`rearview_oof_preds.parquet`](file:///D:/quant/research_reframe/l7/rearview/results/rearview_oof_preds.parquet), [`i060b_flags_2013_2024.parquet`](file:///D:/quant/research_reframe/l7/rearview/results/i060b_flags_2013_2024.parquet), [`run_rearview.py`](file:///D:/quant/research_reframe/l7/rearview/run_rearview.py), [`run_i060b_and_combined_rw.py`](file:///D:/quant/research_reframe/l7/rearview/run_i060b_and_combined_rw.py), [`data_prep.py`](file:///D:/quant/research_reframe/l7/rearview/data_prep.py), [`exits.py`](file:///D:/quant/research_reframe/l7/rearview/exits.py), [`test_rearview.py`](file:///D:/quant/research_reframe/l7/rearview/test_rearview.py) (`14 / 14` unit tests passed alongside `common/test_exec_v2.py`).
- **Protocol Notice (verbatim):**
  > 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

---

## 0. Executive Summary: Pre-Declared MDE80, 6-Part Pass Scorecard, & Headline Returns

### 0.1 Pre-Declared MDE80 (Computed Before Any OOS Strategy Evaluation)

On the `2013–2019` discovery calendar (`1,702` trading days = `7.033` years at `242` trading days/year), using `50` independent seeded draws of the `VolMatched_Rand` null portfolio (`N = 20`, `H = 10`, Time-stop exit under `EXEC_v2`, Newey–West HAC `lag = 10`):

| Metric | Pre-Declared Value (`2013–2019` Null) |
|---|---:|
| Sample length | `1,702` days (`7.033` yrs) |
| Daily excess SD (null single-draw vs 49-draw mean) | `10.89 bp/d` |
| HAC SE (`lag = 10`, LRV inflation `1.00`) | `0.44 bp/d` |
| **MDE80 (two-sided `α = 0.05`, power `80%`)** | **`1.23 bp/d` (`+2.99%/yr`)** |
| **Minimum Detectable Annualized IR (`MDE80_IR`)** | **`1.057` (`> 1.0` -> §6 descriptive-only)** |

Because `MDE80_IR = 1.057 > 1.0`, §6 requires the study to be labelled **descriptive-only** regardless of outcome. Empirically, both `I051` and `I060` fail cleanly on all 6 pass criteria anyway.

### 0.2 Six-Part Pass Rule Scorecard (`§6`)

| # | Pass Criterion (`Primary: H=10, U=15%, D=5%, N=20, Time-stop`, `EXEC_v2`) | REARVIEW Primary (`I051`) | v0.2a `I060` (`ABC`) | v0.2b `I060b` (`ABC_b`) | Verdict |
|---|---|---:|---:|---:|:---:|
| 1 | `2013–2019` net excess vs `VolMatched_Rand`: HAC `t > 2.0` **and** block-boot `p < 0.05` | `+0.21 bp/d`, `t=+0.20`, `boot_p=0.435` | `-1.29 bp/d`, `t=-1.62`, `boot_p=0.930` | `+0.14 bp/d`, `t=+0.34`, `boot_p=0.355` | **FAIL / FAIL / FAIL** |
| 2 | `2013–2019` excess `> 0` vs `MicroCap_Q1_Net` **and** vs `Const(e_bar)` | `-14.13` MC / `-7.62` Const | `-15.78` MC / `-8.83` Const | `-12.40` MC / `-2.60` Const | **FAIL / FAIL / FAIL** |
| 3 | `ex-2015` lens positive with HAC `t > 1.5` | `-0.58 bp/d` (`t=-0.49`) | `-0.74 bp/d` (`t=-0.92`) | `+0.46 bp/d` (`t=+1.05`) | **FAIL / FAIL / FAIL** |
| 4 | Up/Down lift ratio `> 1.25` (directionality against volatility confound) | `0.999` (disc) / `0.809` (rep) | `0.963` (disc) / `1.046` (rep) | `1.102` (disc) / `1.112` (rep) | **FAIL / FAIL / FAIL** |
| 5 | Deflated Sharpe `> 0` under honest full grid `M_full = 3,416` | `DSR_z = -3.381` (`p=0.0004`) | `DSR_z = -5.410` (`p<1e-7`) | `DSR_z = -3.204` (`p=0.0007`) | **FAIL / FAIL / FAIL** |
| 6 | `2020–2024` replication `> 0` & `t > 1.5` in **both** `ex-BSE` & `ex-2024-09..11` | `ex-BSE -6.99` / `ex-ep -6.02` | `ex-BSE +0.65` / `ex-ep +0.54` | `ex-BSE +1.68 (t=+2.29)` / `ex-ep +1.70 (t=+2.21)` | **FAIL / FAIL / PASS** |
| **ALL** | **Overall Disposition (`§6`)** | **`FAIL_CLOSED` (0 / 6)** | **`FAIL_CLOSED` (0 / 6)** | **`FAIL_CLOSED` (1 / 6)** | **CLOSED** |

> **Honest Trial Count (`M_full`):** `21 events (18 first-passage + 3 shape-family) × 3 N ({10, 20, 30}) × 6 exits × (1 + 8 archetypes) + 7 I060a + 7 I060b = 3,416` (`K_frozen = 8` selected once on 2012 BIC). `M_evaluated = 44` synchronized portfolio curves entered the combined Romano–Wolf surface (`min rw_p_adj_44 = 0.3089`, **0 / 44** significant; all 14 `I060a`/`I060b` specs have `rw_p_adj_44 >= 0.9660`).

### 0.3 Headline Primary Portfolio Returns Across All Execution & Period Lenses (`H=10, U=15%, D=5%, N=20, Time-stop`)

#### Discovery (`2013–2019`, 1,702 days)

| Execution Lens | Period Lens | Avg Exp | Fill Rate | Standalone LogG | MDD | Calmar | Excess vs `VolMatched_Rand` (bp/d, HAC `t`, IR) | Excess vs `Const(e_bar)` (bp/d) | Excess vs `MicroCap_Q1` (bp/d) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`EXEC_v2` (base)** | **Full (`2013–2019`)** | 0.900 | 0.986 | **-10.62%** | -87.69% | -0.115 | **`+0.21` (`t = +0.20`, IR `+0.08`)** | `-7.62` | `-14.13` |
| **`EXEC_v2` (base)** | **`ex-2015`** | 0.900 | 0.986 | **-17.27%** | -86.66% | -0.183 | **`-0.58` (`t = -0.49`)** | `-7.21` | `-13.55` |
| **`VWAP5` (`09:31–35`)** | **Full (`2013–2019`)** | 0.900 | 0.986 | **-11.93%** | -88.68% | -0.127 | **`-0.03` (`t = -0.03`, IR `-0.01`)** | `-8.18` | `-14.69` |
| **`VWAP5` (`09:31–35`)** | **`ex-2015`** | 0.900 | 0.986 | **-18.54%** | -87.69% | -0.193 | **`-0.83` (`t = -0.70`)** | `-7.76` | `-14.10` |
| **`NearLimit50`** | **Full (`2013–2019`)** | 0.900 | 0.986 | **-10.47%** | -87.57% | -0.114 | **`+0.24` (`t = +0.22`, IR `+0.09`)** | `-7.56` | `-14.07` |
| **`NearLimit50`** | **`ex-2015`** | 0.900 | 0.986 | **-17.13%** | -86.53% | -0.182 | **`-0.56` (`t = -0.47`)** | `-7.15` | `-13.49` |

#### Replication (`2020–2024`, 1,212 days; candidate-level)

| Execution Lens | Period Lens | Avg Exp | Fill Rate | Standalone LogG | MDD | Calmar | Excess vs `VolMatched_Rand` (bp/d, HAC `t`) | Excess vs `Const(e_bar)` (bp/d) | Excess vs `MicroCap_Q1` (bp/d) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`EXEC_v2` (base)** | **Full (`2020–2024`)** | 0.900 | 0.990 | **-23.24%** | -77.12% | -0.269 | **`-6.15` (`t = -3.44`)** | `-11.83` | `-16.70` |
| **`EXEC_v2` (base)** | **`ex-2024-09..11`** | 0.900 | 0.990 | **-26.90%** | -77.12% | -0.305 | **`-6.02` (`t = -3.25`)** | `-11.77` | `-16.37` |
| **`EXEC_v2` (base)** | **`ex-BSE`** | 0.896 | 0.990 | **-23.78%** | -77.52% | -0.273 | **`-6.99` (`t = -4.12`)** | `-11.96` | `-16.57` |
| **`VWAP5` (`09:31–35`)** | **Full (`2020–2024`)** | 0.900 | 0.990 | **-26.75%** | -80.42% | -0.292 | **`-7.38` (`t = -4.10`)** | `-13.41` | `-18.28` |
| **`VWAP5` (`09:31–35`)** | **`ex-2024-09..11`** | 0.900 | 0.990 | **-30.25%** | -80.42% | -0.325 | **`-7.24` (`t = -3.87`)** | `-13.34` | `-17.94` |
| **`VWAP5` (`09:31–35`)** | **`ex-BSE`** | 0.896 | 0.990 | **-27.25%** | -80.78% | -0.296 | **`-8.21` (`t = -4.80`)** | `-13.52` | `-18.14` |
| **`NearLimit50`** | **Full (`2020–2024`)** | 0.900 | 0.990 | **-23.08%** | -76.95% | -0.268 | **`-6.11` (`t = -3.44`)** | `-11.76` | `-16.63` |
| **`NearLimit50`** | **`ex-2024-09..11`** | 0.900 | 0.990 | **-26.75%** | -76.95% | -0.304 | **`-5.99` (`t = -3.24`)** | `-11.71` | `-16.31` |
| **`NearLimit50`** | **`ex-BSE`** | 0.896 | 0.990 | **-23.56%** | -77.31% | -0.272 | **`-6.93` (`t = -4.10`)** | `-11.87` | `-16.48` |

#### Per-Year Breakdown (`EXEC_v2`, Primary `N = 20`, Time-stop vs `VolMatched_Rand`)

| Year | Span | LogG (%) | MDD (%) | Excess vs `VolMatched_Rand` (bp/d) | HAC `t` |
|---:|---|---:|---:|---:|---:|
| 2013 | Discovery | `+22.73%` | `-14.69%` | `+5.49` | `+2.44` |
| 2014 | Discovery | `+28.47%` | `-15.69%` | `+5.12` | `+2.50` |
| 2015 | Discovery | `+38.33%` | `-56.18%` | `+4.95` | `+1.85` |
| 2016 | Discovery | `-44.04%` | `-35.99%` | `-3.21` | `-1.15` |
| 2017 | Discovery | `-42.07%` | `-36.96%` | `-1.76` | `-0.71` |
| 2018 | Discovery | `-57.15%` | `-46.92%` | `+0.51` | `+0.16` |
| 2019 | Discovery | `-20.13%` | `-37.51%` | `-9.49` | `-2.75` |
| 2020 | Replication | `-24.55%` | `-26.41%` | `-10.69` | `-3.08` |
| 2021 | Replication | `+5.84%` | `-19.35%` | `-0.92` | `-0.23` |
| 2022 | Replication | `-44.89%` | `-36.62%` | `-6.12` | `-2.10` |
| 2023 | Replication | `-20.72%` | `-32.92%` | `-7.19` | `-1.84` |
| 2024 | Replication | `-32.01%` | `-43.77%` | `-5.82` | `-1.02` |

**Key Structural Pattern:** Whatever mild outperformance appeared in the `2013–2015` speculative bull cycle (`+5.0` to `+5.5 bp/d`) reversed sharply after the 2015 crash (`2016–2019` negative in 3/4 years; `2020–2024` negative in **5/5** years, averaging `-6.15 bp/d`, `t = -3.44`).

---

## 1. Data Fixes, Causal ST Proxy Audit, & Unit Tests

- **Unified `2011–2024` Daily Panel:** `11,599,497` tradable non-B-share stock-days across `5,599` symbols (`2011-01-04` to `2024-12-31`, `adj_factor` verified continuous across `2019-12-31 -> 2020-01-02`, zero pre-launch NEEQ `.XBSE` rows). Hard date cap `<= 2024-12-31` asserted on every load.
- **No Market Cap Available:** Explicitly noted per §1 — `daily_ext_2011_2019.parquet` contains no market cap or share count; the size proxy throughout is `amount20` (20-day mean RMB turnover) plus raw `log(close)`.
- **Causal ST Proxy Audit (`st_proxy_v2`):** No dated historical ST name-prefix table exists on disk (confirmed in IND1-A `AUDIT.md` / `P1-19`). Applying the §1 strictly causal rule (`Main board`, `>= 3` closes at `±5% ± 0.01 RMB` over prior 60 non-split/non-IPO sessions AND `max(|ret_1d|) <= 5.5%` over prior 60 sessions):
  - Main-board ST rate: **`2.307%`** on `2011–2019`, **`3.479%`** on `2020–2024` (closely matching the historical ~3–4% A-share ST population).
  - Cross-check vs `l7/diag/data_loader.py`'s looser 1-hit/20d `st_proxy` (`10.357%` rate on `2020–2024` Main board, `n = 3,477,941`): precision = **`0.9830`**, recall = **`0.3301`**, F1 = **`0.4943`**. Limit prices were recomputed under `common/exec_v2.py` with ST at `5%`, ChiNext `302*` included (`20%` from `2020-08-24`), STAR `20%`, BSE `30%` from `2021-11-15`, and uncapped IPO days treated as uncapped.
- **Listing Age & Delisting-Arrangement Filter:** Seasoned stocks trading on `2011-01-04` are exempted from the `< 60` session IPO exclusion so Q1 2011 is not truncated. Seasoned stocks with a non-split uncapped crash (`ret_1d < -25%` Main/pre-2020 ChiNext, `< -35%` STAR/ChiNext-20/BSE) in the prior 30 sessions are causally excluded as delisting-arrangement days.
- **09:31–09:35 `VWAP5` Coverage:** Streamed `2013–2019` `m5_vwap` (`m5_vwap_2013_2019.parquet`, 5.05M stock-days) and merged with existing `2020–2024` caches (`m5_vwap_2020_2021.parquet` + `open_auction_2022_2024.parquet`).
- **Unit Tests (`14 / 14 PASSED`):** Verified synthetic paths in [`test_rearview.py`](file:///D:/quant/research_reframe/l7/rearview/test_rearview.py) (10 tests: T+1 no day-1 exit, gap-through SL fill at open, multi-day limit-down lock carry, 60-day suspension hold & `-50%` stale haircut, same-day `tau_U == tau_D` conservative non-event + onset deduplication, strictly prior-day trailing stop, no-backfill cash slot, exact Amendment v0.2a `I060` double-EMA/yellow-line formulas, exact Amendment v0.2b `I060b` up-day 倍量/天量-exclusion/yellow-slope/`J<13`/signal-day-exclusions formulas, and hard `> 2024-12-31` assertion failure) + [`common/test_exec_v2.py`](file:///D:/quant/research_reframe/common/test_exec_v2.py) (4 tests).

---

## 2. Full 21-Cell Event Base Rates, Mirror Down-Events, & Tie Shares

| Event Cell | Disc `2012–19` Up Rate | Disc Onsets | Disc Mirror Down | Disc Tie Share | `ex-2015` Up Rate | Rep `2020–24` Up Rate | Rep Mirror Down |
|---|---:|---:|---:|---:|---:|---:|---:|
| `H5_U10_D5` | 12.19% | 210,816 | 8.00% | 0.52% | 10.23% | 13.14% | 7.64% |
| `H5_U10_D8` | 12.95% | 214,859 | 8.76% | 0.11% | 10.71% | 14.02% | 8.29% |
| `H5_U15_D5` | 4.88% | 92,801 | 2.76% | 0.04% | 3.64% | 6.12% | 2.38% |
| `H5_U15_D8` | 5.18% | 94,446 | 3.10% | 0.00% | 3.81% | 6.53% | 2.59% |
| `H5_U25_D5` | 0.99% | 22,591 | 0.42% | 0.00% | 0.63% | 1.77% | 0.29% |
| `H5_U25_D8` | 1.05% | 22,970 | 0.48% | 0.00% | 0.66% | 1.89% | 0.31% |
| `H10_U10_D5` | 21.55% | 201,474 | 14.81% | 0.32% | 19.42% | 21.45% | 15.22% |
| `H10_U10_D8` | 23.91% | 205,577 | 16.71% | 0.06% | 21.24% | 24.07% | 17.18% |
| **`H10_U15_D5` (Primary)** | **10.64%** | **110,946** | **5.87%** | **0.02%** | **8.80%** | **11.86%** | **5.81%** |
| `H10_U15_D8` | 11.84% | 113,002 | 6.73% | 0.00% | 9.62% | 13.30% | 6.60% |
| `H10_U25_D5` | 3.09% | 37,419 | 1.17% | 0.00% | 2.17% | 4.49% | 0.93% |
| `H10_U25_D8` | 3.43% | 37,987 | 1.39% | 0.00% | 2.36% | 5.01% | 1.07% |
| `H20_U10_D5` | 30.92% | 152,645 | 22.59% | 0.23% | 29.15% | 29.12% | 23.91% |
| `H20_U10_D8` | 36.23% | 156,584 | 26.81% | 0.04% | 33.86% | 34.86% | 28.41% |
| `H20_U15_D5` | 18.92% | 104,992 | 11.14% | 0.01% | 16.88% | 18.79% | 11.71% |
| `H20_U15_D8` | 22.17% | 107,399 | 13.24% | 0.00% | 19.54% | 22.54% | 13.92% |
| `H20_U25_D5` | 7.56% | 49,342 | 2.48% | 0.00% | 5.90% | 8.78% | 2.70% |
| `H20_U25_D8` | 8.83% | 50,286 | 3.03% | 0.00% | 6.76% | 10.55% | 3.17% |
| `Shape_k3_10pct` | 2.04% | 68,340 | 1.37% | — | 1.45% | 2.30% | 1.50% |
| `Shape_k4_10pct` | 1.56% | 48,586 | 1.00% | — | 1.15% | 1.85% | 1.44% |
| `Shape_k5_10pct` | 1.02% | 30,874 | 0.65% | — | 0.78% | 1.25% | 1.07% |

Same-day barrier ties (`tau_U == tau_D`) are negligible (`0.02%` of primary hits; `< 0.55%` across all 18 cells).

---

## 3. Descriptive 5:1 Matched Case–Control Contrast (`2012–2019`, Primary Cell)

Matched on `(day, amount20 tercile, vol20 tercile, price tercile, PIT sw_l1)`: **`110,449`** onset cases matched (`49,011` exact 5:1 within `sw_l1`; `61,438` fallback to `(day, amt20, vol20, price)` terciles; `497` dropped with `< 5` controls). **Descriptive only:**

| Rank | Pre-Window Feature | Case Mean | Matched Ctrl Mean | Std Diff (`z`) | Univariate AUC | Interpretation |
|---:|---|---:|---:|---:|---:|---|
| 1 | `body_pct` | -0.0187 | -0.0084 | -0.283 | 0.4040 | Negative day-`t` candle body (short-term reversal) |
| 2 | `ret_1d` | -0.0215 | -0.0114 | -0.247 | 0.4153 | Prior-day pullback / dip |
| 3 | `c_over_ma5` | -0.0216 | -0.0113 | -0.210 | 0.4216 | Below 5-day MA |
| 4 | `ret_5d` | -0.0255 | -0.0104 | -0.145 | 0.4440 | 5-day short-term pullback |
| 5 | `abs_body_pct` | +0.0310 | +0.0271 | +0.149 | 0.5534 | Larger intraday candle range (higher residual volatility) |
| 6 | `rs_20_sw1` | -0.0051 | +0.0069 | -0.083 | 0.4651 | Lagging industry over 20d |
| 7 | `dd_from_60d_hi` | -0.2080 | -0.1887 | -0.137 | 0.4658 | Deeper drawdown from 60d high |
| 8 | `rs_20_mkt` | -0.0039 | +0.0084 | -0.081 | 0.4669 | Lagging market over 20d |
| 9 | `c_over_ma20` | -0.0190 | -0.0066 | -0.111 | 0.4681 | Below 20-day MA |
| 10 | `vol_60d` | +0.0343 | +0.0330 | +0.064 | 0.5287 | Higher 60d volatility even within `vol20` tercile |

Even after matching on `(vol20, amount20, price, sw_l1)`, univariate AUCs are modest (`|AUC - 0.5| <= 0.096`) and are dominated by classic 1–5d short-term reversal plus residual volatility (`abs_body_pct`, `vol_60d`).

---

## 4. Expanding Annual Walk-Forward GMM, Stability, & Descriptive DTW Archetypes

- **Model Selection on First Discovery Fold (`2012`):** Diagonal GMM BIC across `K ∈ {3..8}`: `K=3: 330,339.8`, `K=4: 319,324.6`, `K=5: 310,113.7`, `K=6: 307,572.5`, `K=7: 305,488.6`, **`K=8: 301,991.6`** → **`K_frozen = 8`** frozen once for all subsequent folds (`2014–2024`, 25-session embargo).
- **Cross-Fold Stability (Hungarian Alignment on Centroid L2 Distance):**

| Test Year | Train End (Embargo 25d) | Train Rows | Train Onsets | Overlap ARI vs Prior Fold | Mean Centroid L2 Drift |
|---:|---|---:|---:|---:|---:|
| 2013 | 2012-11-26 | 388,145 | 5,776 | — | — |
| 2014 | 2013-11-26 | 872,698 | 18,583 | 0.8151 | 0.5706 |
| 2015 | 2014-11-26 | 1,380,418 | 30,038 | **0.5036** | **1.1000** |
| 2016 | 2015-11-26 | 1,789,233 | 57,517 | **0.4837** | **1.1941** |
| 2017 | 2016-11-25 | 2,326,475 | 71,813 | 0.8207 | 0.2863 |
| 2018 | 2017-11-24 | 2,938,909 | 78,363 | 0.9261 | 0.1231 |
| 2019 | 2018-11-23 | 3,622,972 | 90,736 | 0.7968 | 0.4264 |
| 2020 | 2019-11-26 | 4,380,416 | 109,129 | 0.9198 | 0.1559 |
| 2021 | 2020-11-26 | 5,132,393 | 132,177 | 0.7775 | 0.2868 |
| 2022 | 2021-11-26 | 5,940,105 | 154,828 | 0.6670 | 0.5312 |
| 2023 | 2022-11-25 | 6,854,695 | 179,353 | 0.9162 | 0.1218 |
| 2024 | 2023-11-24 | 7,915,538 | 196,390 | 0.9309 | 0.0977 |

Archetype identity is stable in calm expanding windows (`ARI = 0.78–0.93`), but splits/drifts sharply across the 2015 regime transition (`ARI = 0.48–0.50`, `drift = 1.10–1.19`).

- **Descriptive DTW Naming (20-pt PAA, Sakoe–Chiba band `w=2`, `20,000` sampled discovery onsets; never used in scoring):**
  - Cross-tab agreement between pure 60d price-path DTW and 24-feature GMM is very low (`ARI(DTW, GMM) = 0.044`), showing that GMM separates events primarily by volatility, turnover, and return dispersion rather than pure price-curve geometry.
  - **Archetype Sleeves (`N = 20`, Time-stop, `EXEC_v2` vs `VolMatched_Rand`):**

| Arch | Descriptive DTW Label | Dominant Centroid Features (`z`) | Disc Up/Dn Lift Ratio (`up / dn`) | Disc Excess vs VM (bp/d, `t`) | Rep Up/Dn Lift Ratio | Rep Excess vs VM (bp/d, `t`) |
|---|---|---|---:|---:|---:|---:|
| `A1` | Sideways / Base Consolidation | `dd_from_60d_hi +0.10`, low vol | 1.158 (`1.12 / 0.96`) | `+1.10` (`t = +1.19`) | 1.162 | `+3.14` (`t = +2.79`) |
| `A2` | Uptrend / Breakout | `c_over_ma20 +1.71`, `ret_20d +1.54` | 0.875 (`1.65 / 1.89`) | `-13.16` (`t = -6.98`) | 0.784 | `-12.74` (`t = -4.77`) |
| `A3` | Uptrend / Breakout (High-Vol) | `vol_20d +1.53`, `ma20_over_ma60 +1.45` | 0.985 (`1.64 / 1.66`) | `-0.10` (`t = -0.07`) | 0.852 | `+0.55` (`t = +0.26`) |
| `A4` | Downtrend / Oversold Rebound | `down_vol_share +1.11`, `bb_width +0.95` | 0.850 (`1.49 / 1.75`) | `-1.33` (`t = -0.76`) | 0.670 | `-21.01` (`t = -6.31`) |
| `A5` | V-Shape / Transitional (Limit-Active) | `vol_20d +0.75`, `lu_cnt_20 +0.51` | 0.973 (`1.38 / 1.42`) | `-1.15` (`t = -0.96`) | 0.977 | `-1.56` (`t = -0.87`) |
| `A6` | V-Shape / Transitional (Wide Shadows) | `lower_shadow +1.01`, `ma20_ma60 +0.97` | 0.989 (`1.35 / 1.37`) | `+2.50` (`t = +2.22`) | 0.890 | `+1.56` (`t = +0.86`) |
| `A7` | V-Shape / Transitional (Mid-Strength) | `pos_in_60d +0.79`, `ret_20d +0.69` | 1.143 (`1.32 / 1.15`) | `+0.56` (`t = +0.46`) | 1.041 | `+1.46` (`t = +0.94`) |
| `A8` | Downtrend / Oversold (Quiet) | `down_vol_share +0.59`, low `bb_width` | 1.035 (`1.30 / 1.26`) | `+2.65` (`t = +2.01`) | 0.937 | `+1.67` (`t = +0.90`) |

**Zero of 8 archetypes** exceeds the `1.25` up/down lift ratio threshold in either discovery or replication, and **zero** survives Romano–Wolf FWER (`min rw_p_adj = 0.6211`). The strongest-momentum breakout archetype (`A2`) and high-vol downtrend archetype (`A4`) suffer catastrophic negative excess (`-12.7` to `-21.0 bp/d`).

---

## 5. Mechanism Diagnosis, Benchmarks, Exit Surface, & Romano–Wolf

### 5.1 Root Cause: Volatility Confound & Lottery-Stock Selection

| Portfolio / Group | Span | `vol20` Low (T0) | `vol20` Mid (T1) | **`vol20` High (T2)** | `amt20` Small (T0) | `amt20` Large (T2) | Up-Lift | Mirror Down-Lift | **Up/Dn Ratio** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Primary `P(event)` Top-20** | Disc `13–19` | 5.0% | 15.1% | **79.9%** | 15.4% | **56.3%** | `1.673` | **`1.675`** | **`0.999`** |
| **Primary `P(event)` Top-20** | Rep `20–24` | 2.4% | 14.1% | **83.5%** | 17.9% | **51.0%** | `1.691` | **`2.089`** | **`0.809`** |
| **Strawman (`-dist` to centroid)** | Disc `13–19` | 40.0% | 49.8% | **10.2%** | 41.2% | 11.2% | `1.023` | `0.833` | `1.228` |
| **Strawman (`-dist` to centroid)** | Rep `20–24` | 47.1% | 43.8% | **9.1%** | 46.0% | 9.7% | `0.918` | `0.753` | `1.219` |
| **I060 `ABC_Conjunction` (v0.2a)** | Disc `13–19` | 24.1% | 31.2% | 44.7% | 22.9% | 45.3% | `0.920` | `0.955` | `0.963` |
| **I060 `ABC_Conjunction` (v0.2a)** | Rep `20–24` | 22.7% | 30.2% | 47.0% | 23.1% | 43.7% | `0.999` | `0.955` | `1.046` |
| **I060b `ABC_b_Conjunction` (v0.2b)** | Disc `13–19` | 28.4% | 39.6% | 32.0% | 24.9% | 41.2% | `0.790` | `0.717` | `1.102` |
| **I060b `ABC_b_Conjunction` (v0.2b)** | Rep `20–24` | — | — | — | — | — | `0.858` | `0.772` | `1.112` |

This directly confirms the central objection raised by both reviewers: training a classifier to predict first-passage `P(+15% before -5% in 10d)` overwhelmingly sorts on **volatility** (`80%–84%` in `vol_T2`), lifting mirror crash incidence (`dn_lift = 1.68–2.09x`) at least as strongly as upside incidence (`up_lift = 1.67–1.69x`). In A-shares, high-volatility high-turnover stocks earn deeply negative long-run returns (`VolMatched_Rand = -10.73%/yr` disc, `-7.74%/yr` rep, vs `EW_Universe_Net = +9.57% / +5.35%`).

### 5.2 Stale-Haircut Sensitivity (`stale_days = 60`)

| Haircut | Disc `2013–19` LogG | Disc Stale Exits | Rep `2020–24` LogG | Rep Stale Exits |
|---|---:|---:|---:|---:|
| `0%` (zero write-off) | `-1.90%` | 203 | `-19.04%` | 64 |
| **`50%` (`EXEC_v2` default)** | **`-10.62%`** | **203** | **`-23.24%`** | **64** |
| `90%` (severe write-off) | `-18.61%` | 203 | `-26.87%` | 64 |

The `203` stale exits in `2013–2019` reflect multi-month M&A/restructuring halts common in high-volatility A-shares during `2013–2016`. Even at `0%` haircut, Primary loses money in both discovery (`-1.90%`) and replication (`-19.04%`).

### 5.3 Standalone Benchmarks (`EXEC_v2` / Price Indices, Note: Indices Exclude Dividends)

| Benchmark | Disc `2013–19` LogG | Disc MDD | Disc Calmar | Rep `2020–24` LogG | Rep MDD | Rep Calmar |
|---|---:|---:|---:|---:|---:|---:|
| `VolMatched_Rand` (`EXEC_v2`) | `-10.73%` | `-84.26%` | `-0.121` | `-7.74%` | `-56.27%` | `-0.132` |
| `EW_Universe_Net` (`H=10`) | `+9.57%` | `-64.12%` | `+0.157` | `+5.35%` | `-34.98%` | `+0.157` |
| `MicroCap_Q1_Net` (`H=10`) | `+24.16%` | `-51.87%` | `+0.527` | `+17.93%` | `-35.90%` | `+0.547` |
| `CSI300` (`sh000300`, from `2018-08-24`*) | `+15.34%*` | `-13.78%*` | `+1.203*` | `-0.80%` | `-45.60%` | `-0.018` |
| `CSI500` (`sh000905`, from `2018-08-24`*) | `+6.04%*` | `-21.65%*` | `+0.288*` | `+1.66%` | `-41.81%` | `+0.040` |
| `CSI1000` (`sh000852`, from `2018-08-24`*) | `+6.21%*` | `-22.21%*` | `+0.289*` | `+1.35%` | `-46.71%` | `+0.029` |

*\*Local `index_daily` archive begins `2018-08-24`; full `2020–2024` replication coverage is 100%.*

### 5.4 Full `N × Exit` Surface (`18` Cells, `EXEC_v2`) & Secondary Event Cells

| Spec (`EXEC_v2`) | Disc Avg Exp | Disc LogG | Disc Excess vs VM (bp/d, `t`) | Rep LogG | Rep Excess vs VM (bp/d, `t`) | RW `p_adj` |
|---|---:|---:|---:|---:|---:|---:|
| `Primary_N10_TimeStop` | 0.90 | `-13.08%` | `-0.73` (`-0.50`) | `-27.57%` | `-7.82` (`-3.07`) | 1.0000 |
| `Primary_N10_SL-6` | 0.65 | `-6.26%` | `+0.92` (`+0.34`) | `-22.03%` | `-6.61` (`-2.62`) | 0.9998 |
| `Primary_N10_SL-10` | 0.79 | `-7.84%` | `+0.70` (`+0.30`) | `-24.82%` | `-7.38` (`-3.41`) | 0.9998 |
| `Primary_N10_Trail-6` | 0.36 | `-7.47%` | `-0.23` (`-0.06`) | `-15.78%` | `-4.58` (`-1.30`) | 1.0000 |
| `Primary_N10_TP+12` (comp) | 0.76 | `-7.47%` | `+1.02` (`+0.67`) | `-19.32%` | `-5.06` (`-1.97`) | 0.9858 |
| `Primary_N10_TP+20` (comp) | 0.86 | `-9.78%` | `+0.43` (`+0.31`) | `-18.51%` | `-4.44` (`-1.81`) | 0.9998 |
| **`Primary_N20_TimeStop` (Primary)** | **0.90** | **`-10.62%`** | **`+0.21` (`+0.20`)** | **`-23.24%`** | **`-6.15` (`-3.44`)** | **1.0000** |
| `Primary_N20_SL-6` | 0.66 | `-6.58%` | `+0.76` (`+0.29`) | `-22.07%` | `-6.66` (`-3.03`) | 0.9998 |
| `Primary_N20_SL-10` | 0.80 | `-7.17%` | `+0.94` (`+0.43`) | `-23.27%` | `-6.79` (`-3.96`) | 0.9994 |
| `Primary_N20_Trail-6` | 0.37 | `-7.91%` | `-0.43` (`-0.11`) | `-16.10%` | `-4.73` (`-1.38`) | 1.0000 |
| `Primary_N20_TP+12` (comp) | 0.77 | `-3.62%` | `+2.58` (`+2.00`) | `-15.46%` | `-3.56` (`-1.75`) | 0.7493 |
| `Primary_N20_TP+20` (comp) | 0.86 | `-6.85%` | `+1.60` (`+1.51`) | `-14.39%` | `-2.84` (`-1.59`) | 0.8908 |
| `Primary_N30_TimeStop` | 0.90 | `-11.46%` | `-0.17` (`-0.17`) | `-24.89%` | `-6.86` (`-4.39`) | 1.0000 |
| `Primary_N30_SL-6` | 0.66 | `-9.08%` | `-0.28` (`-0.11`) | `-27.05%` | `-8.74` (`-4.11`) | 1.0000 |
| `Primary_N30_SL-10` | 0.80 | `-8.35%` | `+0.44` (`+0.21`) | `-27.33%` | `-8.49` (`-5.32`) | 0.9998 |
| `Primary_N30_Trail-6` | 0.37 | `-10.69%` | `-1.57` (`-0.42`) | `-19.94%` | `-6.31` (`-1.87`) | 1.0000 |
| `Primary_N30_TP+12` (comp) | 0.77 | `-4.12%` | `+2.35` (`+1.90`) | `-16.50%` | `-4.01` (`-2.10`) | 0.7708 |
| `Primary_N30_TP+20` (comp) | 0.86 | `-7.31%` | `+1.39` (`+1.49`) | `-15.32%` | `-3.26` (`-2.04`) | 0.8994 |
| *Secondary:* `H5_U10_D5` (`N=20, TS`) | — | — | `+2.30` (`+1.20`; `lift_r=1.005`) | — | `-58.87` (`-5.76`; `lift_r=0.745`) | 0.9120 |
| *Secondary:* `H10_U15_D8` (`N=20, TS`) | — | — | `-2.42` (`-1.49`; `lift_r=0.936`) | — | `-22.76` (`-8.53`; `lift_r=0.714`) | 1.0000 |
| *Secondary:* `H20_U25_D8` (`N=20, TS`) | — | — | `-4.04` (`-2.63`; `lift_r=0.733`) | — | `-13.19` (`-6.22`; `lift_r=0.568`) | 1.0000 |
| *Secondary:* `Shape_k4_10pct` (`N=20, TS`) | — | — | `+3.92` (`+1.95`; `lift_r=0.829`) | — | `-19.66` (`-5.87`; `lift_r=0.751`) | 0.6951 |

**18 / 18** `N × Exit` cells and **4 / 4** secondary event cells are negative on `2020–2024` replication, and **0 / 44** specs in the combined family (`18 N×Exit + 8 Archetypes + 4 Secondary Events + 7 I060a + 7 I060b`) survive Romano–Wolf FWER (`min rw_p_adj_44 = 0.3089` for `Archetype_A8`, `0.3675` for `Archetype_A6`, `0.4151` for `Shape_k4`, `0.5041` for `Primary_N20_TP+12`).

---

## 6. Amendments v0.2a (`I060`) & v0.2b (`I060b`) Side-by-Side: 7-Spec Conjunction Tests

Neither version is selected post hoc; both are reported side by side under the identical `EXEC_v2` (+ `VWAP5` + `NearLimit50`) realistic `N = 20` fixed-ticket pipeline (`5,000 RMB/ticket`, averaged over `15–30` deterministic `N = 20` draws when `k > 20`), with combined **44-spec Romano–Wolf FWER (`rw_p44`, `B = 5,000`, `L = 20`)** and **`M_full = 3,416`**.

### 6.1 Amendment v0.2a (`I060` — Original Frozen Thresholds)

| Spec (`v0.2a`) | Mean Picks/d (Disc / Rep) | Disc Exp | Disc Up/Dn Ratio (`up / dn`) | Disc `EXEC_v2` LogG | Disc Excess vs VM (`EXEC_v2` / `VWAP5` / `NL50`, bp/d) | Disc `ex-2015` vs VM (bp/d, `t`) | Rep Up/Dn Ratio | Rep `EXEC_v2` LogG | Rep Excess vs VM (`Full` / `ex-ep` / `ex-BSE`, bp/d) | Combined `rw_p44` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_Uptrend` | 1,222.8 / 1,903.1 | 0.90 | 1.027 (`1.14 / 1.11`) | `-7.75%` | `-1.36` (`t=-1.82`) / `-1.49` / `-1.36` | `-0.56` (`-0.77`) | 0.981 | `-9.32%` | `-1.00` (`-1.04`) / `-0.96` / `-0.92` | `1.0000` |
| `B_VolBurst20` | 1,631.0 / 2,582.7 | 0.90 | 1.077 (`1.03 / 0.96`) | `-5.90%` | `-0.85` (`t=-2.68`) / `-0.80` / `-0.85` | `-0.51` (`-1.53`) | 1.049 | `-4.25%` | `-0.08` (`-0.19`) / `+0.05` / `-1.13` | `1.0000` |
| `C_QuietPullback` | 148.4 / 237.6 | 0.85 | 0.905 (`0.93 / 1.02`) | `-13.05%` | `-1.97` (`t=-2.29`) / `-2.06` / `-1.96` | `-1.17` (`-1.48`) | 0.993 | `-6.93%` | `+0.50` (`+0.45`) / `+0.60` / `+0.71` | `1.0000` |
| `AB_Uptrend_VolBurst` | 914.9 / 1,414.8 | 0.90 | 1.146 (`1.15 / 1.01`) | `-10.22%` | `-1.43` (`t=-1.78`) / `-1.51` / `-1.43` | `-0.50` (`-0.62`) | 1.022 | `-9.41%` | `-0.28` (`-0.29`) / `-0.33` / `-1.12` | `1.0000` |
| `AC_Uptrend_Pullback` | 141.1 / 225.3 | 0.85 | 0.901 (`0.94 / 1.04`) | `-12.58%` | `-1.64` (`t=-1.85`) / `-1.74` / `-1.63` | `-0.90` (`-1.07`) | 0.991 | `-7.23%` | `+0.92` (`+0.79`) / `+1.05` / `+0.55` | `1.0000` |
| `BC_VolBurst_Pullback` | 109.2 / 173.6 | 0.83 | 0.967 (`0.91 / 0.94`) | `-12.37%` | `-1.67` (`t=-2.12`) / `-1.62` / `-1.65` | `-1.23` (`-1.57`) | 1.046 | `-8.14%` | `+0.70` (`+0.63`) / `+0.58` / `+0.58` | `1.0000` |
| **`ABC_Conjunction`** | **104.6 / 166.1** | **0.82** | **0.963 (`0.92 / 0.96`)** | **`-12.21%`** | **`-1.29` (`t=-1.62`) / `-1.29` / `-1.27`** | **`-0.74` (`-0.92`)** | **1.046** | **`-8.72%`** | **`+0.57` (`+0.51`) / `+0.54` / `+0.65`** | **`1.0000`** |

### 6.2 Amendment v0.2b (`I060b` — Full-Wiki Addendum Frozen Thresholds: Up-Day 倍量, No 天量/Down-Burst, Yellow Slope `>= 0`, `J < 13`, `vol <= 0.5×burst`, & 3 Exclusions)

| Spec (`v0.2b`) | Mean Picks/d (Disc / Rep) | Disc Exp | Disc Up/Dn Ratio (`up / dn`) | Disc `EXEC_v2` LogG | Disc Excess vs VM (`EXEC_v2` / `VWAP5` / `NL50`, bp/d) | Disc `ex-2015` vs VM (bp/d, `t`) | Rep Up/Dn Ratio | Rep `EXEC_v2` LogG | Rep Excess vs VM (`Full` / `ex-ep` / `ex-BSE`, bp/d) | Combined `rw_p44` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_b_UptrendSlope` | 704.4 / 1,080.8 | 0.89 | **1.415** (`1.03 / 0.73`) | `-7.55%` | `-1.54` (`t=-1.56`) / `-1.70` / `-1.54` | `-0.40` (`-0.44`) | 1.186 | `-3.28%` | `+0.73` (`+0.69`) / `+0.97` / `+0.72` | `1.0000` |
| `B_b_UpBeiliangClean` | 745.8 / 1,078.3 | 0.90 | 1.115 (`0.86 / 0.77`) | `+1.09%` | `+0.29` (`t=+0.61`) / `+0.22` / `+0.25` | `-0.01` (`-0.02`) | 1.108 | `-0.14%` | `+0.24` (`+0.58`) / `+0.15` / `+0.29` | `0.9660` |
| `C_b_QuietPullbackJ13` | 38.8 / 69.6 | 0.56 | 1.021 (`0.84 / 0.82`) | `-9.61%` | `-0.37` (`t=-0.64`) / `-0.41` / `-0.37` | `+0.10` (`+0.16`) | 1.089 | `-7.15%` | `+2.26` (`+2.17`) / `+2.44` (`+2.25`) / `+2.36` (`+2.23`) | `0.9998` |
| `AB_b_Uptrend_Beiliang` | 265.2 / 356.1 | 0.87 | **1.461** (`1.01 / 0.69`) | `-2.81%` | `+0.07` (`t=+0.07`) / `-0.09` / `+0.05` | `+0.20` (`+0.22`) | 1.133 | `+0.34%` | `+1.55` (`+1.38`) / `+1.73` / `+2.07` (`+1.82`) | `0.9938` |
| `AC_b_Uptrend_Pullback` | 37.4 / 66.2 | 0.55 | 1.019 (`0.84 / 0.83`) | `-9.02%` | `-0.11` (`t=-0.19`) / `-0.16` / `-0.12` | `+0.35` (`+0.55`) | 1.079 | `-6.96%` | `+2.07` (`+1.91`) / `+2.27` (`+2.02`) / `+2.07` (`+1.89`) | `0.9984` |
| `BC_b_Beiliang_Pullback` | 12.5 / 20.5 | 0.34 | 1.101 (`0.78 / 0.71`) | `-2.28%` | `+0.16` (`t=+0.39`) / `+0.09` / `+0.16` | `+0.42` (`+0.95`) | 1.131 | `-3.74%` | `+1.12` (`+1.51`) / `+1.33` / `+1.37` (`+1.83`) | `0.9860` |
| **`ABC_b_Conjunction`** | **12.0 / 19.6** | **0.33** | **1.102 (`0.79 / 0.72`)** | **`-2.09%`** | **`+0.14` (`t=+0.34`) / `+0.06` / `+0.14`** | **`+0.46` (`+1.05`)** | **1.112** | **`-3.24%`** | **`+1.49` (`+1.99`) / `+1.70` (`+2.21`) / `+1.68` (`+2.29`)** | **`0.9866`** |

### 6.3 Side-by-Side Comparison (`v0.2a` vs `v0.2b`, Descriptive)

1. **Both `v0.2a` and `v0.2b` FAIL §6 (`FAIL_CLOSED`):** `v0.2a ABC` passes **0 / 6** (`boot_p = 0.930`, `DSR_z = -5.410`, `rw_p44 = 1.0000`); `v0.2b ABC_b` passes **1 / 6** (Rule 6 replication only; fails Rules 1–5 with discovery `t = +0.34`, `boot_p = 0.355`, `ex-2015 t = +1.05`, `lift_r = 1.102 < 1.25`, `DSR_z = -3.204`, `vs Const(0.33) = -2.60 bp/d`, `vs MicroCap = -12.40 bp/d`, `rw_p44 = 0.9866`).
2. **Addendum's direction-bias diagnosis is confirmed, but does not create alpha:** Excluding 天量 (`>= 4× med60`), high-volume down days, gap-ups, long upper shadows, and `>= 75%` rallies sharply reduces crash exposure (`vol_T2` falls `44.7% -> 32.0%`; `dn_lift` falls `0.96 -> 0.72`; standalone `LogG` improves `-12.21% -> -2.09%` disc and `-8.72% -> -3.24%` rep; removing the 3 signal-day exclusions drops `ABC_b` lift ratio from `1.102 -> 0.872`). Yet even after filtering, `ABC_b` still loses money standalone in both spans and sits within noise of `VolMatched_Rand` over the 7-year discovery period (`+0.14 bp/d, t = +0.34`).
3. **No super-additive conjunction effect (`A × B × C`):** In discovery, `ABC_b` (`+0.14 bp/d`) trails `B_b` alone (`+0.29 bp/d`); in `2020–2024` replication, **`C_b_QuietPullbackJ13` alone (`+2.26 bp/d, t = +2.17`, `ex-BSE +2.36`)** outperforms `ABC_b` (`+1.49 bp/d`) — showing that the modest 2020–2024 replication excess comes from short-term oversold reversal (`KDJ J < 13`) rather than a super-additive three-way conjunction.

---

## 7. Three Mandatory Controls & `2022–2024` Incremental Check vs `L1_expanding_M`

### 7.1 Control 1 — Within-Stock Time Shuffle of Event Labels (`2013–2019`)

- `Excess vs VolMatched_Rand`: **`-0.60 bp/d`** (`t = -0.398`, `p = 0.6909`; LogG `-7.13%`).
- **Diagnostic revelation:** Even after randomly permuting event dates within each stock, the classifier still achieves **`up_lift = 1.628` and `dn_lift = 1.771` (`ratio = 0.919`)** — almost identical to the unshuffled primary model (`up_lift = 1.673, dn_lift = 1.675, ratio = 0.999`)! Because within-stock time shuffling destroys all temporal timing while preserving cross-stock volatility differences, this proves **conclusively** that the primary model's `1.67×` apparent up-event lift is purely cross-sectional volatility selection rather than chart-pattern timing.

### 7.2 Control 2 — Random Entry (`VolMatched_Rand`) With All 6 Exits (`2013–2019`)

| Exit on Random Entry | Avg Exp | LogG (%) | Excess vs Random TimeStop (bp/d) | HAC `t` |
|---|---:|---:|---:|---:|
| `TimeStop` (`H=10`) | 0.900 | `-10.67%` | `+0.02` | `+0.21` |
| `SL-6` | 0.681 | `-9.84%` | `-0.63` | `-0.25` |
| `SL-10` | 0.810 | `-8.43%` | `+0.34` | `+0.18` |
| `Trail-6` | 0.439 | `-12.86%` | `-2.44` | `-0.67` |
| `TP+12` (comp) | 0.804 | `-5.93%` | `+1.58` | `+1.76` |
| `TP+20` (comp) | 0.875 | `-8.13%` | `+0.96` | `+3.02` |

None of the stop-loss / trailing exits improves over random Time-stop (`|t| <= 0.67`). `TP+12` / `TP+20` reduce losses slightly on random high-vol picks purely by trimming exposure (`0.90 -> 0.80`) on a negative-drift (`-10.7%/yr`) asset class — confirming exits alone do not generate alpha (consistent with `I020`).

### 7.3 Control 3 — "Only Winners" Strawman (`-min_k ||z_t - mu_k||_2`, `p(x|Y=1)` Only)

- **Precision / Base-Rate Effect Demonstrated:** Ignoring `p(x|Y=0)` collapses event precision from **`18.37%` (disc) / `20.05%` (rep)** in the multinomial model down to **`11.23%` / `10.89%`** (indistinguishable from base rate `10.98% / 11.86%`; `up_lift = 1.023 / 0.918`).
- **Geometric Factor-Tilt Note (Transparently Reported):** Because minimum Euclidean distance to standardized GMM centroids selects stocks near the **interior** of feature space (`89.8% / 90.9%` low-or-mid volatility `T0+T1`, `88.8% / 90.4%` small-or-mid turnover `T0+T1`), the strawman avoids tail crashes (`dn_lift = 0.833 / 0.753`, `ratio = 1.228 / 1.219`) and realizes `+13.13%/yr` (`+5.17 bp/d vs VM, t=+6.43`) in discovery and `+8.79%/yr` (`+3.36 bp/d vs VM, t=+3.06`) in replication — still far below `MicroCap_Q1_Net` (`+24.16% / +17.93%`) and purely reflecting A-share low-vol/small-cap factor exposure rather than winner-pattern matching (`up_lift <= 1.02`).

### 7.4 `2022–2024` Incremental Signal Check vs `L1_expanding_M` (`720` days, `3,351,071` rows, target `hold_resid5`)

| Metric (`2022–2024` Dev Set) | Value | HAC `t` (`lag = 6`) | `p`-value |
|---|---:|---:|---:|
| Daily Cross-Sectional Rank Correlation `corr(REARVIEW, L1_expanding_M)` | **`-0.1595`** | — | — |
| Standalone `RankIC(REARVIEW)` | **`-0.03019`** | **`-2.90`** | `0.0037` |
| Standalone `RankIC(L1_expanding_M)` | `+0.11175` | `+11.88` | `< 1e-31` |
| 50/50 Rank Blend `RankIC` | `+0.06113` | `+7.30` | `< 1e-12` |
| Paired `ΔRankIC (Blend − L1_expanding_M)` | **`-0.05062`** | **`-6.02`** | `< 1e-8` |
| **Orthogonal `RankIC(REARVIEW | L1_expanding_M)`** | **`-0.01309`** | **`-1.43`** | `0.1540` |

REARVIEW has **significantly negative** standalone `RankIC` (`-0.0302, t = -2.90`), negative correlation with `L1_expanding_M` (`-0.160`), and **negative orthogonal `RankIC`** (`-0.0131, t = -1.43`) — actively hurting `L1_expanding_M` if blended.

---

## 8. Conclusions & Downstream Impact

1. **`I051` (REARVIEW) — `FAIL_CLOSED`:** Predicting first-passage upside events (`+15%` before `-5%` in 10d) via multinomial K-line archetype classification fails **0 / 6** pass criteria, fails **0 / 44** combined Romano–Wolf FWER checks (`min rw_p44 = 0.3089`), fails all `2020–2024` replication lenses (`-6.0` to `-8.2 bp/d`, `t = -3.2` to `-4.8`), and carries negative orthogonal `RankIC` vs `L1_expanding_M` (`-0.0131, t = -1.43`). The within-stock time-shuffle control (`up_lift = 1.63, dn_lift = 1.77`) proves that the model's `1.67×` raw up-event lift is an artifact of sorting into high-volatility lottery stocks (`80%–84%` in `vol_T2`) whose downside crash risk rises even faster (`up/dn lift ratio = 0.81–1.00`).
2. **`I060` (v0.2a) & `I060b` (v0.2b) Conjunctions — BOTH `FAIL_CLOSED`:** Neither version passes §6 (`v0.2a: 0/6, rw_p44 = 1.0000`; `v0.2b: 1/6, disc +0.14 bp/d t=+0.34, boot_p=0.355, DSR_z=-3.204, lift_r=1.102, rw_p44 = 0.9866`). While v0.2b's cleaner volume/exclusion rules reduce crash incidence (`LogG` `-12.2% -> -2.1%` disc, `-8.7% -> -3.2%` rep), neither achieves positive standalone returns, beats `Const(e_bar)` / `MicroCap_Q1`, or exhibits a super-additive three-way conjunction edge (`C_b` KDJ `J<13` alone outperforms `ABC_b` on 2020–2024 replication).
3. **Downstream Dependent Ideas:**
   - **`I054` (Janus dual-view):** Dependent on `I051` passing and adding orthogonal information to `L1_expanding_M`. Both premises are falsified (`orth_IC = -0.0131, t = -1.43`) → recommend closing `I054` at architect review.
   - **`I055` (Sector ignition × rearview prior):** Now lacks **both** validated components (`I049` closed in `E052`, `I051` closed in `E054`) → recommend closing `I055` at architect review.

---

## 9. Architect Review

> The rally-archetype signal is a volatility sort. Up-lift ≈ down-lift (ratio 1.00 in discovery, 0.81 in replication), and 80–84% of picks fall in the top-vol tercile. The time-shuffle control reproduces the lift, and replication is significantly negative, consistent with the lottery/MAX effect (Bali, Cakici & Whitelaw 2011). L1 already prices this (corr −0.16), and the orthogonal IC is n.s. Downstream: I054 (Janus) and I055 (ignition × rearview prior) are closed because their premise is lost. I064 (ETF ignition) stays parked at low priority.

*(Architect disposition recorded 2026-12-08: `FAIL_CLOSED` accepted for `I051` and `I060 v0.2a`; `I054` & `I055` closed in `ideas/ideas.csv`.)*

> v0.2b confirms that fixing the volume-direction strawman reduces the vol tilt and the losses, but it does not create edge. The conjunction is not super-additive. C_b (J<13 quiet pullback) is positive in replication only (t = 2.17) and slightly negative in discovery. That is a post-hoc single-spec observation inside a 44-curve family, so it is not actionable and is not to be followed up as a new test. REARVIEW is closed.

*(Architect v0.2b sign-off recorded 2026-12-08: `FAIL_CLOSED` accepted across all three arms; combined RW 0/44; REARVIEW formally closed.)*

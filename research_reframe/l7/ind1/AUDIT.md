# L7 IND1 Part A (I047) — Data-Integrity Audit (`AUDIT.md`)

> **Protocol (verbatim):** 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

- **Run timestamp:** 2026-12-07 18:19:01
- **Hard date cap:** `<= 2024-12-31` verified on ALL stock daily, minute (`2016–2024`), and CB loads (`cb_research.config.END` overridden to `'2024-12-31'`, `all_last` capped to `2024-12-31`). `D:\quant\qmt` untouched.
- **Universe:** BSE and STAR remain tradeable in the primary universe (user has both permissions); `ex-BSE` is a lens only.
- **Compute / Resources:** CPU-only (`POLARS_MAX_THREADS=10`, `POOL=8`), elapsed `65.7s`, peak RSS `1.93 GiB`.
- **Gate status:** **PASS & GO (2026-12-07)** — `EXEC_v2` extracted to [`common/exec_v2.py`](file:///D:/quant/research_reframe/common/exec_v2.py) (`9/9` pytest passed); proceeding to IND1 D → C → REARVIEW (I051) → B1–B3.

## Executive Summary & Re-Baseline Verdict (`|ΔLog-Growth| > 1.00 pp/yr`)

> [!IMPORTANT]
> **RE-BASELINE TRIGGERED (37 item-lens-arm cells exceed 1.00 pp/yr on Module B).** See the dedicated **Re-Baseline Note on E045/E046** immediately below before proceeding to IND1 Parts B–D.

### 0.1 Baseline Module B Reference (2022–2024, 726d, 1M RMB, 242d annualisation)

| Strategy | Full LogG / MDD / Cal | ex-BSE LogG / MDD / Cal | ex-ep LogG / MDD / Cal | 2022 | 2023 | 2024 | Ann.TO |
|---|---|---|---|---:|---:|---:|---:|
| `L1_expanding_M` [StdB] | +14.60% / -23.32% / +0.67 | +12.59% / -24.12% / +0.56 | +6.88% / -23.32% / +0.31 | +8.69% | +21.13% | +13.98% | 2.86x |
| `L1_expanding_M` [DR11_LiqBal] | +12.52% / -22.18% / +0.60 | +10.19% / -22.43% / +0.48 | +6.56% / -22.18% / +0.31 | -3.82% | +17.43% | +23.96% | 2.57x |
| `B1_50_50_blend` [StdB] | +16.87% / -27.56% / +0.67 | +14.53% / -26.98% / +0.58 | +8.76% / -27.56% / +0.33 | +14.55% | +24.05% | +11.99% | 3.09x |
| `B1_50_50_blend` [DR11_LiqBal] | +13.68% / -19.81% / +0.74 | +11.86% / -21.29% / +0.59 | +9.21% / -19.81% / +0.49 | +5.87% | +16.18% | +18.99% | 2.63x |

### 0.2 Audit Sensitivity Matrix — `ΔLog-Growth (pp/yr)` vs Baseline (`> 1.00 pp/yr` flagged `**FLAG**`)

| Audit Item / Variant | `L1` StdB (Full / ex-BSE / ex-ep) | `L1` LiqBal (Full / ex-BSE / ex-ep) | `B1` StdB (Full / ex-BSE / ex-ep) | `B1` LiqBal (Full / ex-BSE / ex-ep) | Max `|Δ|` | Gate |
|---|---|---|---|---|---:|---|
| A1: Stale60 (0% haircut) | +0.07 / +0.15 / -0.03 | +0.06 / +0.14 / -0.01 | -0.26 / +0.07 / -0.31 | +0.00 / +0.00 / +0.00 | 0.31 pp | ok |
| A1: Stale60 (-50% haircut) | -0.13 / -0.06 / -0.16 | -0.03 / -0.01 / -0.01 | -0.46 / +0.04 / -0.54 | +0.00 / +0.00 / +0.00 | 0.54 pp | ok |
| A1: Stale60 (-90% haircut) | -0.29 / -0.22 / -0.26 | -0.10 / -0.12 / -0.00 | -0.61 / +0.02 / -0.73 | +0.00 / +0.00 / +0.00 | 0.73 pp | ok |
| A2: Fixed `at_limit` rules | +0.11 / +0.37 / +0.13 | +0.34 / +0.86 / +0.22 | -0.22 / +0.00 / +0.07 | +0.20 / +0.39 / +0.10 | 0.86 pp | ok |
| A3: Fill blocked orders at limit | +4.42 / +4.77 / +4.79 | +5.72 / +7.47 / +5.50 | +4.07 / +4.46 / +4.00 | +3.63 / +5.02 / +3.39 | 7.47 pp | **> 1 pp/yr** |
| A3: Buy block 1-price only (not all open up) | -0.04 / -0.32 / -0.10 | -0.73 / +0.19 / -1.25 | +0.54 / -0.16 / +0.22 | -0.19 / -0.11 / -0.59 | 1.25 pp | **> 1 pp/yr** |
| A3: Block non-1p limit-down sells too | -0.50 / +0.29 / -0.50 | +0.69 / +1.25 / -0.16 | +0.09 / +0.10 / +0.09 | -0.04 / +1.30 / -0.41 | 1.30 pp | **> 1 pp/yr** |
| A3: 50% fill within 1% of limit | -0.11 / -0.68 / -0.06 | +0.60 / +0.47 / +0.19 | +0.23 / -0.27 / +0.12 | -0.99 / +0.15 / -1.34 | 1.34 pp | **> 1 pp/yr** |
| A4: Fill at 09:31–09:35 VWAP | -0.42 / -0.34 / -0.43 | -0.18 / -0.09 / -0.10 | -0.67 / -0.78 / -0.57 | -1.54 / +0.68 / -1.74 | 1.74 pp | **> 1 pp/yr** |
| A4: Exclude `st_proxy` | -1.86 / -0.33 / -1.28 | -0.66 / -0.52 / -0.73 | -1.64 / -1.55 / -0.42 | -2.29 / -2.23 / -2.64 | 2.64 pp | **> 1 pp/yr** |
| A4: Exclude `< 2 RMB` | +0.22 / +0.92 / +0.75 | +0.91 / +0.83 / +0.46 | +1.11 / +0.91 / +1.36 | +0.62 / +2.94 / +0.26 | 2.94 pp | **> 1 pp/yr** |
| A4: Exclude bottom `amount20` D1 | -0.47 / +1.43 / +2.35 | -0.73 / +0.57 / +0.16 | -0.48 / +0.24 / +1.64 | +0.14 / +1.40 / -0.65 | 2.35 pp | **> 1 pp/yr** |
| A4: Exclude ST + <2RMB + D1 | +0.62 / +3.04 / +3.66 | -0.62 / +0.65 / -0.10 | -1.06 / +0.09 / +1.60 | -0.14 / +1.63 / -0.48 | 3.66 pp | **> 1 pp/yr** |

### 0.3 Re-Baseline Note on E045 / E046

Per `L7_IND1_SYNTHESIS_v0.2.md` §A, any item changing Module B log-growth by `> 1.00 pp/yr` triggers an explicit re-baseline note on `E045`/`E046` before Parts B–D:

- **`A3_FillBlocked`** (12 cells > 1 pp/yr; largest shift `+7.47 pp/yr` on `L1_expanding_M [DR11_LiqBal]` `ex-BSE`: `+10.19%` → `+17.66%`, MDD `-22.43%` → `-20.24%`).
- **`A4_ExclST`** (7 cells > 1 pp/yr; largest shift `-2.64 pp/yr` on `B1_50_50_blend [DR11_LiqBal]` `ex-2024-09..11`: `+9.21%` → `+6.57%`, MDD `-19.81%` → `-20.62%`).
- **`A4_ExclAmtD1`** (4 cells > 1 pp/yr; largest shift `+2.35 pp/yr` on `L1_expanding_M [StdB]` `ex-2024-09..11`: `+6.88%` → `+9.23%`, MDD `-23.32%` → `-20.64%`).
- **`A4_ExclAll3`** (5 cells > 1 pp/yr; largest shift `+3.66 pp/yr` on `L1_expanding_M [StdB]` `ex-2024-09..11`: `+6.88%` → `+10.53%`, MDD `-23.32%` → `-21.24%`).
- **`A3_OnePriceBuyOnly`** (1 cells > 1 pp/yr; largest shift `-1.25 pp/yr` on `L1_expanding_M [DR11_LiqBal]` `ex-2024-09..11`: `+6.56%` → `+5.31%`, MDD `-22.18%` → `-22.42%`).
- **`A3_BlockOpenDownSell`** (2 cells > 1 pp/yr; largest shift `+1.30 pp/yr` on `B1_50_50_blend [DR11_LiqBal]` `ex-BSE`: `+11.86%` → `+13.15%`, MDD `-21.29%` → `-19.99%`).
- **`A4_ExclSub2`** (3 cells > 1 pp/yr; largest shift `+2.94 pp/yr` on `B1_50_50_blend [DR11_LiqBal]` `ex-BSE`: `+11.86%` → `+14.80%`, MDD `-21.29%` → `-19.58%`).
- **`A3_NearLimit50`** (1 cells > 1 pp/yr; largest shift `-1.34 pp/yr` on `B1_50_50_blend [DR11_LiqBal]` `ex-2024-09..11`: `+9.21%` → `+7.87%`, MDD `-19.81%` → `-19.61%`).
- **`A4_VWAP5Fill`** (2 cells > 1 pp/yr; largest shift `-1.74 pp/yr` on `B1_50_50_blend [DR11_LiqBal]` `ex-2024-09..11`: `+9.21%` → `+7.47%`, MDD `-19.81%` → `-19.79%`).

**Interpretation & Classification of Triggers:**
1. **Data-integrity / execution-rule fixes (`A1` stale write-off, `A2` fixed `at_limit`, `A3` blocking non-one-price limit-down sells / near-limit fills):** Separate genuine accounting/execution defects from universe-filter attribution (`A4` excluding D1/ST/`<2 RMB`, which intentionally drops a major slice of the small/low-turnover cross-section where the model has edge) and fill-timing alternatives (`A4_VWAP5Fill`, which tests 09:31–09:35 execution vs 09:30 open auction).
2. Every triggered item is quantified across all 3 lenses and 3 calendar years below so the architect can decide at the gate whether E045/E046 baselines should be restated under a stricter execution spec (e.g., `stale_days=60` with haircut, `at_limit_fixed`, `block_opening_limit_sell`, or `VWAP5` / liquidity floor) before launching IND1 Parts B–D.

### 0.4 Architect gate decision 2026-12-07

> **Verbatim decision (architect, 2026-12-07):**
>
> Gate review of AUDIT.md: PASS. GO, with the decisions below. Please record them verbatim in AUDIT.md §0.4 "Architect gate decision 2026-12-07".
>
> **(a) Execution baseline**
> E045/E046 are NOT invalidated. Keep their numbers as reported. Add one restated row per arm under the new **EXEC_v2** spec. Use EXEC_v2 as the baseline for ALL new work: IND1 B–D, REARVIEW, and the Kaggle EXITLABEL batch.
>
> **EXEC_v2 = genuine fixes plus conservative fills:**
> 1. The at_limit fixes:
>    - the 302* codes;
>    - board/ST-specific rates, not the [.05, .10] union;
>    - uncapped IPO days treated as no limit.
> 2. The NEEQ pre-launch .XBSE rows dropped in `l7/diag/data_loader.py`. This matters for any future training.
> 3. `stale_days=60` with a −50% haircut.
> 4. Block every open sell at the limit-down price, not only one-price bars. This is conservative: the queue is on the sell side.
> 5. Keep blocking every limit-up open buy, as now.
>
> Make this a single shared function or flag in the common ledger/loader so that every study imports it. Do not copy it.
>
> **Mandatory lenses** (in every returns table from now on, not the baseline):
> - `VWAP5` fill at 09:31–09:35. BSE has 28–30% zero-auction days, so open fills are unrealistic there.
> - NearLimit50.
>
> **(b) Universe exclusions (<2 RMB, D1, ST): NOT adopted**
> These were found on the 2022–2024 dev span after viewing results, so adopting them would be data snooping. Keep ST and D1 in the universe.
> I'm logging <2 RMB and D1 as a new idea (I057) to be pre-registered and validated on 2011–2019 and then the one-shot test. The <2 RMB case has an ex-ante rationale: the 1-RMB face-value delisting rule. Don't implement anything for I057 now.
>
> **(c) Order, revised**
> 1. IND1 **D**: CB→stock lead. It is quick.
> 2. IND1 **C**: theme contagion.
> 3. **REARVIEW I051**: released now, run it after C. C and REARVIEW together feed the user's new idea I055 (sector ignition × rearview prior for catch-up picks), so they come before B.
> 4. IND1 **B1 → B2/B3**: CB-implied vol.
>
> All of them run under EXEC_v2, and every study gets its own frozen spec. Use the next free E-numbers. Stop and report after each study.
>
> **(d) Hand-off**
> Before D, extract the EXEC_v2 limit/at_limit/stale logic into `research_reframe/common/` with the unit tests and tell me the module path. The Kaggle EXITLABEL batch (Opus, colab thread) will import it for its exit engine, `common/exits.py`, so both lines share one implementation.

#### Restated `EXEC_v2` Baseline Rows & Mandatory Lenses (2022–2024, 726d, 1M RMB, 242d annualisation)

Shared implementation: [`research_reframe/common/exec_v2.py`](file:///D:/quant/research_reframe/common/exec_v2.py) (unit tests [`common/test_exec_v2.py`](file:///D:/quant/research_reframe/common/test_exec_v2.py) + [`l7/ind1/test_ind1_part_a.py`](file:///D:/quant/research_reframe/l7/ind1/test_ind1_part_a.py): `9/9 PASSED`; pre-`2021-11-15` `.XBSE` rows purged in [`l7/diag/data_loader.py`](file:///D:/quant/research_reframe/l7/diag/data_loader.py); saved JSON: [`exec_v2_baselines.json`](file:///D:/quant/research_reframe/l7/ind1/results/exec_v2_baselines.json)).

| Strategy | Spec / Lens | Full LogG / MDD / Cal | ex-BSE LogG / MDD / Cal | ex-ep LogG / MDD / Cal | 2022 | 2023 | 2024 |
|---|---|---|---|---|---:|---:|---:|
| `L1_expanding_M` [StdB] | E045/E046 Reported (`EXEC_v1`) | +14.60% / -23.32% / +0.67 | +12.59% / -24.12% / +0.56 | +6.88% / -23.32% / +0.31 | +8.69% | +21.13% | +13.98% |
| `L1_expanding_M` [StdB] | **Restated `EXEC_v2` (New Baseline)** | **+14.15% / -23.32% / +0.65** | **+12.90% / -24.12% / +0.57** | **+6.40% / -23.32% / +0.28** | +8.67% | +21.14% | +12.64% |
| `L1_expanding_M` [StdB] | Lens: `EXEC_v2 + VWAP5` | +13.76% / -23.11% / +0.64 | +12.61% / -24.06% / +0.56 | +5.98% / -23.11% / +0.27 | +8.65% | +20.62% | +12.02% |
| `L1_expanding_M` [StdB] | Lens: `EXEC_v2 + NearLimit50` | +14.47% / -22.39% / +0.70 | +12.36% / -23.75% / +0.56 | +6.77% / -22.39% / +0.31 | +8.91% | +20.61% | +13.89% |
| `L1_expanding_M` [DR11_LiqBal] | E046 Reported (`EXEC_v1`) | +12.52% / -22.18% / +0.60 | +10.19% / -22.43% / +0.48 | +6.56% / -22.18% / +0.31 | -3.82% | +17.43% | +23.96% |
| `L1_expanding_M` [DR11_LiqBal] | **Restated `EXEC_v2` (New Baseline)** | **+12.83% / -21.98% / +0.62** | **+11.71% / -22.43% / +0.55** | **+6.43% / -21.98% / +0.30** | -2.86% | +16.75% | +24.60% |
| `L1_expanding_M` [DR11_LiqBal] | Lens: `EXEC_v2 + VWAP5` | +12.51% / -22.20% / +0.60 | +11.02% / -22.38% / +0.52 | +6.36% / -22.20% / +0.30 | -3.84% | +17.40% | +23.97% |
| `L1_expanding_M` [DR11_LiqBal] | Lens: `EXEC_v2 + NearLimit50` | +12.85% / -21.87% / +0.63 | +11.15% / -22.32% / +0.53 | +6.51% / -21.87% / +0.31 | -3.37% | +16.68% | +25.25% |
| `B1_50_50_blend` [StdB] | E045/E046 Reported (`EXEC_v1`) | +16.87% / -27.56% / +0.67 | +14.53% / -26.98% / +0.58 | +8.76% / -27.56% / +0.33 | +14.55% | +24.05% | +11.99% |
| `B1_50_50_blend` [StdB] | **Restated `EXEC_v2` (New Baseline)** | **+16.06% / -27.79% / +0.63** | **+14.08% / -27.01% / +0.56** | **+8.13% / -27.79% / +0.30** | +13.38% | +24.59% | +10.22% |
| `B1_50_50_blend` [StdB] | Lens: `EXEC_v2 + VWAP5` | +14.98% / -27.58% / +0.59 | +13.07% / -26.76% / +0.52 | +7.16% / -27.58% / +0.27 | +12.90% | +23.43% | +8.62% |
| `B1_50_50_blend` [StdB] | Lens: `EXEC_v2 + NearLimit50` | +16.33% / -27.71% / +0.64 | +13.45% / -27.14% / +0.53 | +8.40% / -27.71% / +0.32 | +13.39% | +24.34% | +11.27% |
| `B1_50_50_blend` [DR11_LiqBal] | E046 Reported (`EXEC_v1`) | +13.68% / -19.81% / +0.74 | +11.86% / -21.29% / +0.59 | +9.21% / -19.81% / +0.49 | +5.87% | +16.18% | +18.99% |
| `B1_50_50_blend` [DR11_LiqBal] | **Restated `EXEC_v2` (New Baseline)** | **+13.90% / -19.69% / +0.76** | **+12.32% / -20.51% / +0.64** | **+9.07% / -19.69% / +0.48** | +5.33% | +16.36% | +20.02% |
| `B1_50_50_blend` [DR11_LiqBal] | Lens: `EXEC_v2 + VWAP5` | +13.18% / -19.77% / +0.71 | +12.61% / -20.59% / +0.65 | +8.68% / -19.77% / +0.46 | +5.46% | +15.61% | +18.47% |
| `B1_50_50_blend` [DR11_LiqBal] | Lens: `EXEC_v2 + NearLimit50` | +12.43% / -20.10% / +0.66 | +12.74% / -20.43% / +0.67 | +7.65% / -20.10% / +0.40 | +5.32% | +13.65% | +18.31% |

## A1. Survivorship & Stale-Position Audit

### A1.1 External (Non-Panel) Delisting Roster Check & Data Request

- **Local external sources checked (`<= 2024-12-31`):** `cb_quant_db/data/exit_sources/p0_01_exit_candidates.parquet`, `verified_exit_facts.csv`, `bond_terms`. No independent full-market SSE/SZSE/BSE A-share official delisting roster exists locally on disk.
- **Data request logged:** Added **`P1-19`** to [`cb_research/DATA_REQUESTS.md`](file:///D:/quant/cb_research/DATA_REQUESTS.md) requesting official 2016–2024 A-share delisting dates, delisting-arrangement windows, and historical ST status (no account registration, no 403 bypass).
- **Independent external subset verified (4 CB-issuer A-share delistings in 2023–2024):** All 4 are present in BOTH the daily panel (`panel.parquet`) and the 1-minute parquets (`2020..2024.parquet`) down to sub-1-RMB distress prices:

| CB Code | CB Name | Stock Symbol | External Delist Date | External Note | Daily Last Date | Minute Last Date | Final Close (RMB) | Last-30d Ret | Min 1d Ret (Last 15d) |
|---|---|---|---|---|---|---|---:|---:|---:|
| `110072` | 广汇转债 | `600297.XSHG` | 2024-07-17 | 正股2024年8月27日退市 | 2024-07-17 | 2024-07-17 | 0.78 | -42.6% | -10.3% |
| `128085` | 鸿达转债 | `002002.XSHE` | 2024-03-18 | 正股退市 | 2024-01-18 | 2024-01-18 | 0.58 | -54.0% | -5.6% |
| `128100` | 搜特转债 | `002503.XSHE` | 2023-08-11 | 正股退市 | 2023-05-22 | 2023-05-22 | 0.42 | -59.2% | -5.7% |
| `123015` | 蓝盾转退 | `300297.XSHE` | 2023-07-28 | 正股退市 | 2023-07-28 | 2023-07-28 | 0.23 | -77.2% | -50.0% |

### A1.2 Full 2016–2024 Delisting Coverage (`CIRCULAR — last-trade-date proxy`)

- **Method (explicitly circular):** Symbols trading in `daily_ext_2011_2019.parquet` (`2016–2019`) + cleaned `panel.parquet` (`2020–2024`, `<= 2024-12-31`, excluding B-shares, pre-launch BSE, and 4 audited code-rename duplicates `300114/000043/000022/601313`) whose last observed trade date is `< 2024-12-01`: **`200`** names (`201` using `< 2024-12-20`).
- **Daily vs 1-Minute (`2016–2024`) consistency:** **`200 / 200`** (`100.0%`) exist in the 1-minute parquets (`data_quark/minute/2016..2019` + `D:\quant\2020..2024`), and **`197 / 200`** match the EXACT final trade date! Only **`0`** non-B/non-preBSE symbols appear in minute files without appearing in daily.

| Exit Year | Daily Vanished | In Minute Panel | Exact Last-Date Match | Final Close `<1 RMB` | Final Close `<2 RMB` | Last-30d `<= -30%` | Arr./Crash Tail Present | High-Px `>=5 RMB` (M&A/Halt) | Median Final Close | Median Last-30d Ret |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2016 | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 1 | 12.40 | -13.9% |
| 2017 | 4 | 4 | 4 | 0 | 2 | 2 | 1 | 1 | 2.71 | -28.3% |
| 2018 | 6 | 6 | 6 | 2 | 4 | 4 | 4 | 2 | 1.42 | -70.9% |
| 2019 | 9 | 9 | 9 | 8 | 8 | 8 | 8 | 1 | 0.26 | -55.2% |
| 2020 | 18 | 18 | 18 | 16 | 17 | 17 | 16 | 0 | 0.25 | -61.1% |
| 2021 | 19 | 19 | 19 | 14 | 15 | 13 | 14 | 3 | 0.35 | -50.0% |
| 2022 | 42 | 42 | 42 | 34 | 42 | 41 | 41 | 0 | 0.50 | -78.5% |
| 2023 | 48 | 48 | 48 | 43 | 45 | 43 | 46 | 2 | 0.42 | -69.7% |
| 2024 | 52 | 52 | 49 | 45 | 50 | 45 | 47 | 1 | 0.40 | -69.2% |

### A1.3 Stale-Position Forced-Exit Stress (`stale_days=60`, Haircuts `{0%, -50%, -90%}`)

In baseline E045/E046 (`stale_days=None`), `run_tercile_constrained_b_ledger` leaves halted/delisted positions frozen at their last known close (0% write-off) forever. Below we force-exit any untradable position after 60 market days without a trade and apply haircuts `{0%, -50%, -90%}`:

| Strategy | Variant | Stale Exits (Full / ex-BSE) | Stale Loss RMB (Full) | Full LogG (`Δ`) | Full MDD (`Δ`) | ex-BSE LogG (`Δ`) | ex-ep LogG (`Δ`) | ex-ep MDD (`Δ`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `L1_expanding_M` [StdB] | Baseline (`None`) | 0 / 0 | 0 | +14.60% (+0.00 pp) | -23.32% (+0.00 pp) | +12.59% (+0.00 pp) | +6.88% (+0.00 pp) | -23.32% (+0.00 pp) |
| `L1_expanding_M` [StdB] | Stale60 (`0%`) | 2 / 2 | 0 | +14.67% (+0.07 pp) | -23.32% (+0.00 pp) | +12.74% (+0.15 pp) | +6.85% (-0.03 pp) | -23.32% (+0.00 pp) |
| `L1_expanding_M` [StdB] | Stale60 (`-50%`) | 2 / 2 | 8,481 | +14.47% (-0.13 pp) | -23.32% (+0.00 pp) | +12.53% (-0.06 pp) | +6.71% (-0.16 pp) | -23.32% (+0.00 pp) |
| `L1_expanding_M` [StdB] | Stale60 (`-90%`) | 2 / 2 | 15,266 | +14.31% (-0.29 pp) | -23.32% (+0.00 pp) | +12.37% (-0.22 pp) | +6.61% (-0.26 pp) | -23.32% (+0.00 pp) |
| `L1_expanding_M` [DR11_LiqBal] | Baseline (`None`) | 0 / 0 | 0 | +12.52% (+0.00 pp) | -22.18% (+0.00 pp) | +10.19% (+0.00 pp) | +6.56% (+0.00 pp) | -22.18% (+0.00 pp) |
| `L1_expanding_M` [DR11_LiqBal] | Stale60 (`0%`) | 1 / 2 | 0 | +12.59% (+0.06 pp) | -22.18% (+0.00 pp) | +10.33% (+0.14 pp) | +6.56% (-0.01 pp) | -22.18% (+0.00 pp) |
| `L1_expanding_M` [DR11_LiqBal] | Stale60 (`-50%`) | 1 / 2 | 3,706 | +12.49% (-0.03 pp) | -22.18% (+0.00 pp) | +10.18% (-0.01 pp) | +6.56% (-0.01 pp) | -22.18% (+0.00 pp) |
| `L1_expanding_M` [DR11_LiqBal] | Stale60 (`-90%`) | 1 / 2 | 6,671 | +12.42% (-0.10 pp) | -22.18% (+0.00 pp) | +10.07% (-0.12 pp) | +6.56% (-0.00 pp) | -22.18% (+0.00 pp) |
| `B1_50_50_blend` [StdB] | Baseline (`None`) | 0 / 0 | 0 | +16.87% (+0.00 pp) | -27.56% (+0.00 pp) | +14.53% (+0.00 pp) | +8.76% (+0.00 pp) | -27.56% (+0.00 pp) |
| `B1_50_50_blend` [StdB] | Stale60 (`0%`) | 2 / 1 | 0 | +16.60% (-0.26 pp) | -27.69% (-0.13 pp) | +14.60% (+0.07 pp) | +8.46% (-0.31 pp) | -27.69% (-0.13 pp) |
| `B1_50_50_blend` [StdB] | Stale60 (`-50%`) | 2 / 1 | 7,718 | +16.41% (-0.46 pp) | -27.67% (-0.12 pp) | +14.57% (+0.04 pp) | +8.23% (-0.54 pp) | -27.67% (-0.12 pp) |
| `B1_50_50_blend` [StdB] | Stale60 (`-90%`) | 2 / 1 | 13,881 | +16.25% (-0.61 pp) | -27.68% (-0.12 pp) | +14.55% (+0.02 pp) | +8.04% (-0.73 pp) | -27.68% (-0.12 pp) |
| `B1_50_50_blend` [DR11_LiqBal] | Baseline (`None`) | 0 / 0 | 0 | +13.68% (+0.00 pp) | -19.81% (+0.00 pp) | +11.86% (+0.00 pp) | +9.21% (+0.00 pp) | -19.81% (+0.00 pp) |
| `B1_50_50_blend` [DR11_LiqBal] | Stale60 (`0%`) | 0 / 0 | 0 | +13.68% (+0.00 pp) | -19.81% (+0.00 pp) | +11.86% (+0.00 pp) | +9.21% (+0.00 pp) | -19.81% (+0.00 pp) |
| `B1_50_50_blend` [DR11_LiqBal] | Stale60 (`-50%`) | 0 / 0 | 0 | +13.68% (+0.00 pp) | -19.81% (+0.00 pp) | +11.86% (+0.00 pp) | +9.21% (+0.00 pp) | -19.81% (+0.00 pp) |
| `B1_50_50_blend` [DR11_LiqBal] | Stale60 (`-90%`) | 0 / 0 | 0 | +13.68% (+0.00 pp) | -19.81% (+0.00 pp) | +11.86% (+0.00 pp) | +9.21% (+0.00 pp) | -19.81% (+0.00 pp) |

**Concrete stale positions triggered (`stale_days=60`, Full universe, `-90%` haircut):**
- `L1_expanding_M` [StdB] (2 exits): `300495.XSHE` (last 2024-05-08, exit 2024-08-01, val 9,074 RMB), `300262.XSHE` (last 2024-06-18, exit 2024-09-10, val 7,888 RMB)
- `L1_expanding_M` [DR11_LiqBal] (1 exits): `300262.XSHE` (last 2024-06-18, exit 2024-09-10, val 7,412 RMB)
- `B1_50_50_blend` [StdB] (2 exits): `920522.XBSE` (last 2023-02-16, exit 2023-05-17, val 12,888 RMB), `300495.XSHE` (last 2024-05-08, exit 2024-08-01, val 2,535 RMB)
- `B1_50_50_blend` [DR11_LiqBal]: `0` stale exits triggered.

## A2. Rule-Regime Audit (Labels, Ledger, & `at_limit`)

### A2.1 Verification Matrix of All 8 Statutory A-Share Regimes

| # | Regime | Panel / Labels | Ledger & `decision_v2.at_limit` Audit | Quantitative Evidence (2020–2024) |
|---:|---|---|---|---|
| 1 | **ChiNext 20% (`>= 2020-08-24`)** | OK (`daily_ext`/`panel` accurate) | **OK** (`at_limit` switches on `2020-08-24`) | 2020 data check: pre-switch `|ret1|>11%` non-IPO = `7`/124,972; post-switch `11%<|ret1|<=21%` = `1,746` (`0` flagged `suspect_action`). |
| 2 | **STAR 20% (`688*/689*`)** | OK (`board=='star'`) | **OK** (`at_limit` uses `0.20`) | 2022–2024: `583` syms, `374,321` rows, `5,445` non-IPO days with `11%<|ret1|<=21%`. |
| 3 | **BSE 30% & pre-`2021-11-15` NEEQ** | **DEFECT in `load_truncated_panel` (`2020–2021`)**: `14,193` pre-launch `.XBSE` rows (`67` syms) remain in 2020–2021 training panel (`2022–2024` test clean) | **OK on `2022–2024`** (`'XBSE' in symbol` matches all `[{'sfx': '.XBSE', 'len': 152101}]` BSE rows; 30% applied) | 2022–2024 BSE non-IPO days with `21%<|ret1|<=31%` = `1,219`. Note `daily_ext` & `cleaning.py` purged pre-launch NEEQ, whereas `l7/diag/data_loader.py` did not filter `< 2021-11-15`. |
| 4 | **ST 5% on Main Board** | Causal `st_proxy` present (`223,218` rows, `5.99%`, `2654` syms in 2022–2024) | **DEFECT (`rates=[.05,.10]` union)**: `decision_v2.at_limit` falsely tags NON-ST main-board opens at exact `±5%` as at-limit! | 2022–2024 false non-ST `±5%` hits: `1,052` open-up (`85` one-price), `1,967` open-down (`1110` one-price). |
| 5 | **New-listing no-limit days** | `ipo_age_days` computed (`3,114` uncapped IPO rows in 2022–2024) | **DEFECT**: `at_limit` ignores IPO uncapped days; `0` uncapped IPO rows are flagged `suspect_action=True` (blocking buys/sells & dropping labels) | Fixed in `at_limit_fixed` (days `0..4` uncapped for STAR/ChiNext/2023-04+ Main; day `0` for BSE/pre-reg Main). |
| 6 | **`302*` codes (ChiNext)** | `classify_board_expr` classifies `302*` as `chinext` | **DEFECT**: `decision_v2.at_limit` only checks `('300','301')`, falling through to main-board `[.05,.10]`! | 2022–2024 `302*` symbols: `['302132.XSHE']` (`716` rows, `20` days with `|ret1|>11%`). |
| 7 | **Main-board reg IPOs (`>= 2023-04-10`)** | `61` new main-board IPOs (`302` rows in days 0–4) | **DEFECT**: `at_limit` treats days 0–4 as capped 10%; `0` rows flagged `suspect_action` | `58` of `302` rows had `|ret1| > 11%`. |
| 8 | **Stamp duty cut (`2023-08-28`)** | N/A | **OK** in both `decision_v2.fees` & `decision_v3.compute_fees` | Pre-`2023-08-28`: `0.10%` (10 bp sell); Post-`2023-08-28`: `0.05%` (5 bp sell). |

### A2.2 2022–2024 Split Analysis: Stamp-Duty Break (`2023-08-28`) & Per-Board Attribution

**Stamp-Duty Regime Break (`2022-01..2023-08-27` vs `2023-08-28..2024-12-31`):**

| Strategy | Pre-Cut LogG / MDD / Cal | Post-Cut Full LogG / MDD / Cal | Post-Cut ex-ep LogG / MDD / Cal | Pre-Cut RankIC (t) | Post-Cut RankIC (t) | Post ex-ep IC (t) |
|---|---|---|---|---:|---:|---:|
| `L1_expanding_M` [StdB] | +13.01% / -21.70% / +0.64 | +16.55% / -23.32% / +0.77 | -2.29% / -23.32% / -0.10 | 0.1192 (+11.9) | 0.1116 (+7.0) | 0.1182 (+6.9) |
| `L1_expanding_M` [DR11_LiqBal] | +5.90% / -22.18% / +0.27 | +20.65% / -14.73% / +1.56 | +7.56% / -14.73% / +0.53 | 0.1192 (+11.9) | 0.1116 (+7.0) | 0.1182 (+6.9) |
| `B1_50_50_blend` [StdB] | +16.72% / -19.46% / +0.94 | +17.04% / -27.56% / +0.67 | -3.11% / -27.56% / -0.11 | 0.1217 (+13.3) | 0.1134 (+7.1) | 0.1181 (+6.8) |
| `B1_50_50_blend` [DR11_LiqBal] | +12.23% / -19.81% / +0.66 | +15.46% / -17.73% / +0.94 | +4.70% / -17.73% / +0.27 | 0.1217 (+13.3) | 0.1134 (+7.1) | 0.1181 (+6.8) |

**Per-Board RankIC & Exact Module B Weight / P&L Attribution (2022–2024, Full Universe):**

| Model / Book | Board | Within-Board RankIC (HAC6 t) | Avg Daily N | Mean Port Wt | Full Ann. P&L Contrib | ex-ep Ann. P&L Contrib |
|---|---|---:|---:|---:|---:|---:|
| `L1_expanding_M` [StdB] | `MAIN` | 0.1158 (+12.45) | 3165 | 66.0% | +10.73% | +6.46% |
| `L1_expanding_M` [StdB] | `CHINEXT` | 0.1263 (+11.58) | 1260 | 13.4% | +2.00% | +1.54% |
| `L1_expanding_M` [StdB] | `STAR` | 0.0735 (+6.71) | 515 | 8.7% | +1.16% | +0.33% |
| `L1_expanding_M` [StdB] | `BSE` | 0.1157 (+12.35) | 185 | 3.1% | +2.70% | +0.32% |
| `L1_expanding_M` [DR11_LiqBal] | `MAIN` | 0.1158 (+12.45) | 3165 | 76.5% | +9.71% | +5.67% |
| `L1_expanding_M` [DR11_LiqBal] | `CHINEXT` | 0.1263 (+11.58) | 1260 | 9.6% | +1.36% | +0.77% |
| `L1_expanding_M` [DR11_LiqBal] | `STAR` | 0.0735 (+6.71) | 515 | 5.3% | +1.48% | +0.83% |
| `L1_expanding_M` [DR11_LiqBal] | `BSE` | 0.1157 (+12.35) | 185 | 1.8% | +1.45% | +0.55% |
| `B1_50_50_blend` [StdB] | `MAIN` | 0.1172 (+12.85) | 3165 | 56.3% | +12.87% | +8.61% |
| `B1_50_50_blend` [StdB] | `CHINEXT` | 0.1272 (+12.27) | 1260 | 15.1% | +2.17% | +1.75% |
| `B1_50_50_blend` [StdB] | `STAR` | 0.0756 (+7.31) | 515 | 12.1% | +0.26% | -0.67% |
| `B1_50_50_blend` [StdB] | `BSE` | 0.1313 (+13.74) | 185 | 5.5% | +3.89% | +1.19% |
| `B1_50_50_blend` [DR11_LiqBal] | `MAIN` | 0.1172 (+12.85) | 3165 | 73.8% | +11.41% | +7.91% |
| `B1_50_50_blend` [DR11_LiqBal] | `CHINEXT` | 0.1272 (+12.27) | 1260 | 9.7% | +2.98% | +2.78% |
| `B1_50_50_blend` [DR11_LiqBal] | `STAR` | 0.0756 (+7.31) | 515 | 5.8% | +0.12% | -0.73% |
| `B1_50_50_blend` [DR11_LiqBal] | `BSE` | 0.1313 (+13.74) | 185 | 2.1% | +0.79% | +0.67% |

### A2.3 Ledger Sensitivity to Fixing `at_limit` Bugs (`A2_FixedLimitRules` vs `Baseline`)

| Strategy | Full LogG (`Δ`) | ex-BSE LogG (`Δ`) | ex-ep LogG (`Δ`) | Blocked Buys (Base → Fixed) | Blocked Sells (Base → Fixed) |
|---|---:|---:|---:|---:|---:|
| `L1_expanding_M` [StdB] | +14.71% (+0.11 pp) | +12.96% (+0.37 pp) | +7.00% (+0.13 pp) | 50 → 49 | 57 → 44 |
| `L1_expanding_M` [DR11_LiqBal] | +12.86% (+0.34 pp) | +11.05% (+0.86 pp) | +6.78% (+0.22 pp) | 47 → 46 | 53 → 40 |
| `B1_50_50_blend` [StdB] | +16.65% (-0.22 pp) | +14.53% (+0.00 pp) | +8.83% (+0.07 pp) | 37 → 36 | 17 → 17 |
| `B1_50_50_blend` [DR11_LiqBal] | +13.88% (+0.20 pp) | +12.25% (+0.39 pp) | +9.31% (+0.10 pp) | 37 → 35 | 13 → 2 |

## A3. Limit-Fill Audit & Blocked-Order Sensitivity

### A3.1 Per-Year Blocked Orders & Flagged Limit-Down Sells (Baseline Module B, Full Universe)

| Strategy | Year | Buy Blk: 1-Price Up | Buy Blk: Open Up (Non-1p) | Buy Blk: Suspect | Sell Blk: 1-Price Dn | Sell Blk: Suspect | Sell Halted (No Quote) | Allowed Non-1p Open Limit-Dn Sells | Flagged Limit-Dn Close (Intraday Liq) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L1_expanding_M` [StdB] | 2022 | 36 | 3 | 0 | 18 | 0 | 123 | 1 | 6 |
| `L1_expanding_M` [StdB] | 2023 | 7 | 0 | 0 | 4 | 0 | 52 | 0 | 1 |
| `L1_expanding_M` [StdB] | 2024 | 2 | 2 | 0 | 35 | 0 | 379 | 6 | 12 |
| `L1_expanding_M` [DR11_LiqBal] | 2022 | 35 | 3 | 0 | 11 | 0 | 64 | 1 | 7 |
| `L1_expanding_M` [DR11_LiqBal] | 2023 | 7 | 0 | 0 | 4 | 0 | 32 | 0 | 1 |
| `L1_expanding_M` [DR11_LiqBal] | 2024 | 2 | 0 | 0 | 38 | 0 | 210 | 5 | 14 |
| `B1_50_50_blend` [StdB] | 2022 | 27 | 2 | 0 | 6 | 0 | 41 | 4 | 8 |
| `B1_50_50_blend` [StdB] | 2023 | 3 | 0 | 0 | 0 | 0 | 239 | 1 | 2 |
| `B1_50_50_blend` [StdB] | 2024 | 3 | 2 | 0 | 11 | 0 | 202 | 11 | 13 |
| `B1_50_50_blend` [DR11_LiqBal] | 2022 | 27 | 2 | 0 | 0 | 0 | 20 | 2 | 6 |
| `B1_50_50_blend` [DR11_LiqBal] | 2023 | 3 | 0 | 0 | 0 | 0 | 42 | 0 | 0 |
| `B1_50_50_blend` [DR11_LiqBal] | 2024 | 3 | 2 | 0 | 13 | 0 | 15 | 4 | 10 |

### A3.2 Limit-Fill P&L Sensitivities (2022–2024)

Note: Baseline Module B (`LoserExitPolicy.block_opening_limit=True`) blocks ALL limit-up open buys (both one-price and non-one-price) while blocking ONLY one-price limit-down open sells.

| Strategy | Variant | Full LogG (`Δ`) | Full MDD (`Δ`) | ex-BSE LogG (`Δ`) | ex-ep LogG (`Δ`) | Blk Buys / Sells |
|---|---|---:|---:|---:|---:|---:|
| `L1_expanding_M` [StdB] | FillBlocked (no buy/sell blocks) | +19.02% (+4.42 pp) | -23.24% (+0.08 pp) | +17.36% (+4.77 pp) | +11.67% (+4.79 pp) | 0 / 0 |
| `L1_expanding_M` [StdB] | OnePriceBuyOnly (block 1-price up buys only) | +14.56% (-0.04 pp) | -22.84% (+0.48 pp) | +12.27% (-0.32 pp) | +6.77% (-0.10 pp) | 46 / 57 |
| `L1_expanding_M` [StdB] | BlockOpenDownSell (block non-1p dn open too) | +14.10% (-0.50 pp) | -23.32% (-0.01 pp) | +12.88% (+0.29 pp) | +6.38% (-0.50 pp) | 50 / 68 |
| `L1_expanding_M` [StdB] | NearLimit50 (50% fill within 1% limit) | +14.49% (-0.11 pp) | -22.39% (+0.93 pp) | +11.91% (-0.68 pp) | +6.82% (-0.06 pp) | 51 / 57 |
| `L1_expanding_M` [DR11_LiqBal] | FillBlocked (no buy/sell blocks) | +18.24% (+5.72 pp) | -20.42% (+1.75 pp) | +17.66% (+7.47 pp) | +12.07% (+5.50 pp) | 0 / 0 |
| `L1_expanding_M` [DR11_LiqBal] | OnePriceBuyOnly (block 1-price up buys only) | +11.79% (-0.73 pp) | -22.42% (-0.24 pp) | +10.38% (+0.19 pp) | +5.31% (-1.25 pp) | 43 / 76 |
| `L1_expanding_M` [DR11_LiqBal] | BlockOpenDownSell (block non-1p dn open too) | +13.21% (+0.69 pp) | -21.98% (+0.20 pp) | +11.44% (+1.25 pp) | +6.41% (-0.16 pp) | 51 / 51 |
| `L1_expanding_M` [DR11_LiqBal] | NearLimit50 (50% fill within 1% limit) | +13.12% (+0.60 pp) | -21.87% (+0.31 pp) | +10.66% (+0.47 pp) | +6.75% (+0.19 pp) | 48 / 54 |
| `B1_50_50_blend` [StdB] | FillBlocked (no buy/sell blocks) | +20.94% (+4.07 pp) | -28.11% (-0.56 pp) | +18.99% (+4.46 pp) | +12.76% (+4.00 pp) | 0 / 0 |
| `B1_50_50_blend` [StdB] | OnePriceBuyOnly (block 1-price up buys only) | +17.41% (+0.54 pp) | -27.84% (-0.28 pp) | +14.37% (-0.16 pp) | +8.99% (+0.22 pp) | 33 / 17 |
| `B1_50_50_blend` [StdB] | BlockOpenDownSell (block non-1p dn open too) | +16.96% (+0.09 pp) | -27.90% (-0.34 pp) | +14.63% (+0.10 pp) | +8.85% (+0.09 pp) | 38 / 42 |
| `B1_50_50_blend` [StdB] | NearLimit50 (50% fill within 1% limit) | +17.10% (+0.23 pp) | -27.83% (-0.27 pp) | +14.26% (-0.27 pp) | +8.88% (+0.12 pp) | 38 / 29 |
| `B1_50_50_blend` [DR11_LiqBal] | FillBlocked (no buy/sell blocks) | +17.31% (+3.63 pp) | -20.59% (-0.78 pp) | +16.87% (+5.02 pp) | +12.60% (+3.39 pp) | 0 / 0 |
| `B1_50_50_blend` [DR11_LiqBal] | OnePriceBuyOnly (block 1-price up buys only) | +13.49% (-0.19 pp) | -19.84% (-0.02 pp) | +11.75% (-0.11 pp) | +8.62% (-0.59 pp) | 33 / 22 |
| `B1_50_50_blend` [DR11_LiqBal] | BlockOpenDownSell (block non-1p dn open too) | +13.64% (-0.04 pp) | -19.69% (+0.12 pp) | +13.15% (+1.30 pp) | +8.81% (-0.41 pp) | 38 / 42 |
| `B1_50_50_blend` [DR11_LiqBal] | NearLimit50 (50% fill within 1% limit) | +12.69% (-0.99 pp) | -19.61% (+0.20 pp) | +12.01% (+0.15 pp) | +7.87% (-1.34 pp) | 36 / 40 |

## A4. Open-Auction Liquidity, ST, Sub-2-RMB & Bottom Amount Decile Audit

### A4.1 Open-Auction (`09:30`) & First-5-Min (`09:31–09:35`) Capacity vs 1M RMB Module B Orders

| Strategy | Slice | Orders | Med Order (RMB) | Med 09:30 Auc (RMB) | Zero-Auc % | `Ord/Auc > 10%` | `Ord/Auc > 25%` | `Ord/Auc` p50 / p90 / p95 | `Ord/5m > 10%` | 5m-VWAP Slip (bp) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `L1_expanding_M` [StdB] | OVERALL | 1,810 | 10,612 | 201,227 | 5.75% | 37.79% | 21.93% | 4.41% / 50.0% / 131.3% | 3.31% | +7.9 |
| `L1_expanding_M` [StdB] | MAIN | 1,037 | 10,507 | 276,504 | 1.83% | 30.67% | 13.50% | 3.67% / 31.6% / 63.4% | 0.58% | -1.6 |
| `L1_expanding_M` [StdB] | CHINEXT | 341 | 10,668 | 314,537 | 4.11% | 29.33% | 15.84% | 2.78% / 33.4% / 81.7% | 0.29% | +14.4 |
| `L1_expanding_M` [StdB] | STAR | 230 | 9,881 | 48,736 | 20.00% | 63.48% | 47.39% | 12.10% / 91.4% / 150.0% | 3.04% | +24.0 |
| `L1_expanding_M` [StdB] | BSE | 202 | 12,442 | 67,101 | 12.38% | 59.41% | 46.53% | 11.54% / 220.9% / 652.0% | 22.77% | +29.5 |
| `L1_expanding_M` [StdB] | sg0 (low-amt) | 1,179 | 10,360 | 93,632 | 8.14% | 53.18% | 32.15% | 9.71% / 85.2% / 200.0% | 4.75% | +11.9 |
| `L1_expanding_M` [StdB] | sg2 (high-amt) | 159 | 11,620 | 3,062,336 | 2.52% | 3.14% | 2.52% | 0.32% / 2.6% / 4.5% | 2.52% | -0.7 |
| `L1_expanding_M` [DR11_LiqBal] | OVERALL | 1,642 | 9,600 | 485,744 | 2.92% | 20.65% | 10.84% | 1.88% / 19.3% / 42.3% | 1.34% | +3.3 |
| `L1_expanding_M` [DR11_LiqBal] | MAIN | 1,076 | 9,544 | 619,390 | 1.02% | 14.68% | 6.13% | 1.50% / 13.6% / 25.4% | 0.28% | -3.4 |
| `L1_expanding_M` [DR11_LiqBal] | CHINEXT | 308 | 9,476 | 556,057 | 2.27% | 16.23% | 8.77% | 1.65% / 14.3% / 33.3% | 0.00% | +7.7 |
| `L1_expanding_M` [DR11_LiqBal] | STAR | 140 | 9,375 | 76,066 | 15.00% | 55.71% | 38.57% | 8.33% / 53.5% / 150.0% | 0.00% | +29.4 |
| `L1_expanding_M` [DR11_LiqBal] | BSE | 118 | 11,295 | 153,498 | 7.63% | 44.92% | 26.27% | 5.66% / 50.0% / 228.0% | 16.10% | +23.6 |
| `L1_expanding_M` [DR11_LiqBal] | sg0 (low-amt) | 529 | 9,592 | 100,098 | 7.75% | 48.20% | 29.11% | 7.15% / 64.5% / 172.1% | 3.78% | +14.1 |
| `L1_expanding_M` [DR11_LiqBal] | sg2 (high-amt) | 484 | 9,205 | 1,526,219 | 0.41% | 0.62% | 0.41% | 0.57% / 2.4% / 3.6% | 0.41% | -11.1 |
| `B1_50_50_blend` [StdB] | OVERALL | 1,950 | 11,173 | 155,076 | 9.13% | 44.41% | 30.21% | 5.46% / 82.5% / 229.7% | 8.15% | +11.9 |
| `B1_50_50_blend` [StdB] | MAIN | 1,053 | 11,290 | 242,208 | 2.47% | 35.80% | 19.94% | 4.21% / 43.2% / 90.6% | 1.42% | +2.2 |
| `B1_50_50_blend` [StdB] | CHINEXT | 393 | 10,815 | 215,817 | 5.85% | 36.64% | 22.14% | 4.68% / 42.9% / 126.1% | 0.00% | +14.3 |
| `B1_50_50_blend` [StdB] | STAR | 257 | 10,204 | 63,974 | 21.01% | 57.98% | 43.58% | 8.92% / 100.0% / 198.9% | 3.50% | +37.1 |
| `B1_50_50_blend` [StdB] | BSE | 247 | 11,700 | 6,172 | 30.36% | 79.35% | 72.87% | 50.00% / 726.4% / 1300.0% | 54.66% | +25.7 |
| `B1_50_50_blend` [StdB] | sg0 (low-amt) | 1,435 | 11,022 | 79,605 | 11.78% | 56.52% | 39.58% | 10.37% / 134.2% / 331.4% | 10.66% | +18.3 |
| `B1_50_50_blend` [StdB] | sg2 (high-amt) | 120 | 12,543 | 1,704,755 | 5.00% | 5.00% | 5.00% | 0.65% / 4.1% / 5.5% | 5.00% | +22.5 |
| `B1_50_50_blend` [DR11_LiqBal] | OVERALL | 1,682 | 10,109 | 498,006 | 3.39% | 21.94% | 11.65% | 1.87% / 21.1% / 49.7% | 3.27% | +4.3 |
| `B1_50_50_blend` [DR11_LiqBal] | MAIN | 1,121 | 10,075 | 649,086 | 0.89% | 16.06% | 6.42% | 1.52% / 15.3% / 27.9% | 0.45% | +2.0 |
| `B1_50_50_blend` [DR11_LiqBal] | CHINEXT | 344 | 10,060 | 474,186 | 1.45% | 16.86% | 6.69% | 2.13% / 15.2% / 25.4% | 0.00% | +6.3 |
| `B1_50_50_blend` [DR11_LiqBal] | STAR | 135 | 10,131 | 86,645 | 14.07% | 49.63% | 31.11% | 7.22% / 50.7% / 80.4% | 3.70% | +27.8 |
| `B1_50_50_blend` [DR11_LiqBal] | BSE | 82 | 10,988 | 8,618 | 28.05% | 78.05% | 71.95% | 39.03% / 716.2% / 1170.1% | 54.88% | -16.3 |
| `B1_50_50_blend` [DR11_LiqBal] | sg0 (low-amt) | 485 | 10,204 | 87,461 | 10.93% | 52.37% | 34.64% | 7.60% / 98.9% / 260.7% | 10.93% | +8.3 |
| `B1_50_50_blend` [DR11_LiqBal] | sg2 (high-amt) | 554 | 9,959 | 1,535,219 | 0.36% | 1.44% | 0.54% | 0.65% / 2.7% / 4.2% | 0.36% | +2.6 |

### A4.2 Open-Auction Slippage Test (`09:31–09:35` VWAP Fill vs `09:30` Open)

| Strategy | Full LogG (`Δ`) | Full MDD (`Δ`) | ex-BSE LogG (`Δ`) | ex-ep LogG (`Δ`) | 2022 (`Δ`) | 2023 (`Δ`) | 2024 (`Δ`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L1_expanding_M` [StdB] | +14.18% (-0.42 pp) | -23.11% (+0.21 pp) | +12.25% (-0.34 pp) | +6.44% (-0.43 pp) | +8.66% (-0.03 pp) | +20.61% (-0.53 pp) | +13.27% (-0.70 pp) |
| `L1_expanding_M` [DR11_LiqBal] | +12.34% (-0.18 pp) | -22.22% (-0.04 pp) | +10.10% (-0.09 pp) | +6.46% (-0.10 pp) | -3.88% (-0.05 pp) | +17.29% (-0.14 pp) | +23.61% (-0.34 pp) |
| `B1_50_50_blend` [StdB] | +16.19% (-0.67 pp) | -27.38% (+0.18 pp) | +13.75% (-0.78 pp) | +8.19% (-0.57 pp) | +14.04% (-0.52 pp) | +23.76% (-0.29 pp) | +10.79% (-1.20 pp) |
| `B1_50_50_blend` [DR11_LiqBal] | +12.14% (-1.54 pp) | -19.79% (+0.02 pp) | +12.54% (+0.68 pp) | +7.47% (-1.74 pp) | +5.78% (-0.09 pp) | +13.58% (-2.60 pp) | +17.06% (-1.93 pp) |

### A4.3 Exact P&L Attribution & Causal Exclusion Sensitivity: ST, Sub-2-RMB, & Bottom `amount20` Decile (`D1`)

**Exact Additive P&L Attribution (Baseline Module B, Full Universe, 2022–2024):**

| Strategy | Bucket | Full Mean Wt | Full Ann. P&L | Share of Total | ex-ep Mean Wt | ex-ep Ann. P&L | 2022 P&L | 2023 P&L | 2024 P&L |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L1_expanding_M` [StdB] | ST (`st_proxy`) | 6.95% | +0.58% | 3.5% | 7.06% | -0.30% | -0.41% | +0.41% | +1.72% |
| `L1_expanding_M` [StdB] | Sub-2-RMB (`open<2`) | 1.66% | -1.83% | -11.0% | 1.70% | -2.11% | -2.43% | -0.52% | -2.53% |
| `L1_expanding_M` [StdB] | Bottom Amt Decile (`D1`) | 26.56% | +5.70% | 34.4% | 27.44% | +2.38% | +3.16% | +7.48% | +6.47% |
| `L1_expanding_M` [DR11_LiqBal] | ST (`st_proxy`) | 5.57% | -0.56% | -4.0% | 5.42% | -1.36% | -2.11% | -0.02% | +0.45% |
| `L1_expanding_M` [DR11_LiqBal] | Sub-2-RMB (`open<2`) | 1.41% | -1.63% | -11.7% | 1.44% | -1.91% | -1.68% | -0.58% | -2.64% |
| `L1_expanding_M` [DR11_LiqBal] | Bottom Amt Decile (`D1`) | 10.18% | +2.18% | 15.6% | 10.28% | +0.56% | +0.49% | +3.61% | +2.44% |
| `B1_50_50_blend` [StdB] | ST (`st_proxy`) | 6.12% | +0.72% | 3.8% | 6.14% | +0.19% | +0.68% | +1.08% | +0.41% |
| `B1_50_50_blend` [StdB] | Sub-2-RMB (`open<2`) | 0.68% | -1.31% | -6.8% | 0.72% | -1.37% | -0.78% | -0.67% | -2.47% |
| `B1_50_50_blend` [StdB] | Bottom Amt Decile (`D1`) | 38.77% | +6.66% | 34.7% | 39.67% | +2.35% | +3.81% | +12.23% | +3.95% |
| `B1_50_50_blend` [DR11_LiqBal] | ST (`st_proxy`) | 4.56% | +1.10% | 7.2% | 4.44% | +0.60% | +1.10% | +0.57% | +1.64% |
| `B1_50_50_blend` [DR11_LiqBal] | Sub-2-RMB (`open<2`) | 0.58% | -0.58% | -3.8% | 0.63% | -0.63% | -0.66% | -0.86% | -0.22% |
| `B1_50_50_blend` [DR11_LiqBal] | Bottom Amt Decile (`D1`) | 12.68% | +2.29% | 15.0% | 12.72% | +1.22% | +2.00% | +3.97% | +0.91% |

**Causal Exclusion Sensitivities (Prior-Day Filter Applied Before Ranking Selection):**

| Strategy | Exclusion Filter | Full LogG (`Δ`) | Full MDD (`Δ`) | ex-BSE LogG (`Δ`) | ex-ep LogG (`Δ`) | ex-ep MDD (`Δ`) | ex-ep Calmar |
|---|---|---:|---:|---:|---:|---:|---:|
| `L1_expanding_M` [StdB] | Exclude `st_proxy` | +12.74% (-1.86 pp) | -24.12% (-0.80 pp) | +12.26% (-0.33 pp) | +5.60% (-1.28 pp) | -24.12% (-0.80 pp) | +0.24 |
| `L1_expanding_M` [StdB] | Exclude `< 2 RMB` | +14.82% (+0.22 pp) | -23.19% (+0.13 pp) | +13.51% (+0.92 pp) | +7.62% (+0.75 pp) | -23.19% (+0.13 pp) | +0.34 |
| `L1_expanding_M` [StdB] | Exclude bottom `amount20` D1 | +14.13% (-0.47 pp) | -20.64% (+2.68 pp) | +14.02% (+1.43 pp) | +9.23% (+2.35 pp) | -20.64% (+2.68 pp) | +0.47 |
| `L1_expanding_M` [StdB] | Exclude ALL 3 (ST + <2RMB + D1) | +15.22% (+0.62 pp) | -21.24% (+2.08 pp) | +15.63% (+3.04 pp) | +10.53% (+3.66 pp) | -21.24% (+2.08 pp) | +0.52 |
| `L1_expanding_M` [DR11_LiqBal] | Exclude `st_proxy` | +11.86% (-0.66 pp) | -21.28% (+0.89 pp) | +9.67% (-0.52 pp) | +5.83% (-0.73 pp) | -21.28% (+0.89 pp) | +0.28 |
| `L1_expanding_M` [DR11_LiqBal] | Exclude `< 2 RMB` | +13.43% (+0.91 pp) | -21.45% (+0.72 pp) | +11.02% (+0.83 pp) | +7.03% (+0.46 pp) | -21.45% (+0.72 pp) | +0.34 |
| `L1_expanding_M` [DR11_LiqBal] | Exclude bottom `amount20` D1 | +11.79% (-0.73 pp) | -21.95% (+0.22 pp) | +10.76% (+0.57 pp) | +6.72% (+0.16 pp) | -21.95% (+0.22 pp) | +0.32 |
| `L1_expanding_M` [DR11_LiqBal] | Exclude ALL 3 (ST + <2RMB + D1) | +11.90% (-0.62 pp) | -22.28% (-0.10 pp) | +10.84% (+0.65 pp) | +6.47% (-0.10 pp) | -22.28% (-0.10 pp) | +0.30 |
| `B1_50_50_blend` [StdB] | Exclude `st_proxy` | +15.22% (-1.64 pp) | -27.58% (-0.02 pp) | +12.98% (-1.55 pp) | +8.34% (-0.42 pp) | -27.58% (-0.02 pp) | +0.32 |
| `B1_50_50_blend` [StdB] | Exclude `< 2 RMB` | +17.97% (+1.11 pp) | -27.58% (-0.02 pp) | +15.44% (+0.91 pp) | +10.12% (+1.36 pp) | -27.58% (-0.02 pp) | +0.39 |
| `B1_50_50_blend` [StdB] | Exclude bottom `amount20` D1 | +16.38% (-0.48 pp) | -21.66% (+5.89 pp) | +14.77% (+0.24 pp) | +10.41% (+1.64 pp) | -21.66% (+5.89 pp) | +0.51 |
| `B1_50_50_blend` [StdB] | Exclude ALL 3 (ST + <2RMB + D1) | +15.81% (-1.06 pp) | -22.52% (+5.04 pp) | +14.61% (+0.09 pp) | +10.36% (+1.60 pp) | -22.52% (+5.04 pp) | +0.48 |
| `B1_50_50_blend` [DR11_LiqBal] | Exclude `st_proxy` | +11.39% (-2.29 pp) | -20.62% (-0.81 pp) | +9.62% (-2.23 pp) | +6.57% (-2.64 pp) | -20.62% (-0.81 pp) | +0.33 |
| `B1_50_50_blend` [DR11_LiqBal] | Exclude `< 2 RMB` | +14.31% (+0.62 pp) | -19.24% (+0.57 pp) | +14.80% (+2.94 pp) | +9.47% (+0.26 pp) | -19.24% (+0.57 pp) | +0.52 |
| `B1_50_50_blend` [DR11_LiqBal] | Exclude bottom `amount20` D1 | +13.82% (+0.14 pp) | -20.17% (-0.36 pp) | +13.26% (+1.40 pp) | +8.56% (-0.65 pp) | -20.17% (-0.36 pp) | +0.44 |
| `B1_50_50_blend` [DR11_LiqBal] | Exclude ALL 3 (ST + <2RMB + D1) | +13.55% (-0.14 pp) | -20.78% (-0.97 pp) | +13.49% (+1.63 pp) | +8.73% (-0.48 pp) | -20.78% (-0.97 pp) | +0.44 |

---
*Generated by [`audit_a.py`](file:///D:/quant/research_reframe/l7/ind1/audit_a.py); machine-readable summary at [`audit_a_summary.json`](file:///D:/quant/research_reframe/l7/ind1/results/audit_a_summary.json).*

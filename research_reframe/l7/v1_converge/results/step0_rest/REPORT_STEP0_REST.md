# L7 V1-CONVERGE Step 0 Remaining Items Report (Actions 3, 4, 5)

Date: 2026-12-11  
Spec: `ASSUMPTION_AUDIT_20261210.md` §E (Actions 3, 4, 5) & `L7_V1_CONVERGE_SYNTHESIS_v0.2.md` §1 (S0a)  
Runner: `D:\quant\research_reframe\l7\v1_converge\study_step0_rest.py` | Raw JSON: `step0_rest_summary.json`  
Scope: Local CPU only, strictly `<= 2024-12-31`, no git commit.

---

## Executive Summary

| Action | Check | Result | Impact / Verdict |
|---|---|---|---|
| **Action 3** | NEEQ (`is_pre_bse_listing`) & BSE zero-auction opens | `0` rows in `panel_11_21`; `1,298` rows (`36` syms) in `panel_20_24`; `0` stock-days in L1 M=30 (Disc & Rep); `15` stock-days (`0.021%`) in Rep M=100. `26.14%` of BSE opens have zero auction volume. | **`ΔLogG = 0.000 pp`, `ΔMDD = 0.000 pp`** on both Disc & Rep after excluding pre-BSE and treating BSE zero-auction opens as unfilled. S0b percentile remains **`100.0%`**. |
| **Action 4** | S0a Survivorship (Tushare `stock_basic` D/P, `2011..2024` A-shares, `N=220`) + Haircut `{0.5, 0.9, 1.0}` | `215/220` (`97.73%`) present in panel, but only `122/220` (`55.45%`) within `5` trading days of `delist_date` (identical to raw 1d `55.45%`, driven by 15–42d exchange halts before official `delist_date`, especially 2023–24 par-value delistings). Haircut `0.5 → 1.0`: **Disc `-5.794 pp/yr`** (`+38.61% → +32.82%`), **Rep `-0.442 pp/yr`** (`+17.15% → +16.71%`). | **`S0A_CAVEAT_REQUIRED`:** Fails both `>= 95% within 5td` and `< 1 pp/yr` haircut bound on Discovery (passes `< 1 pp/yr` on Rep). Discovery caveat must be carried into `PREREG_V1`, though even at `haircut=1.0`, Disc L1 (`+32.82%`) stays at `100.0%` of S0b null. |
| **Action 5** | Noise floor: 5 rebalance phases × baseline L1 & 5 `L_V1` seeds + N5 staggered book | Baseline L1 (5 phases): Disc `sd = 3.29 pp/yr` (`range 7.55 pp`), Rep `sd = 3.55 pp/yr` (`range 9.47 pp`). `L_V1` (5×5 = 25 paths): Disc `sd = 4.83 pp/yr` (`phase sd 4.62` vs `seed sd 1.78`), Rep `sd = 5.27 pp/yr` (`phase sd 3.82` vs `seed sd 1.31`). **N5 staggered L1** boosts Disc LogG `+38.61% → +44.06%`, cuts MDD `-43.63% → -34.55%` (Calmar `1.08 → 1.60`). | **Phase noise is ~2.5× larger than seed noise** (`3.3–4.6 pp/yr`). N5 staggering removes phase luck. **Flag:** `L_V1` 2022–24 mean LogG is `-2.87%` (vs `L1_orig` `+18.45%`) — see §3 caveat. |

---

## 1. Action 3: NEEQ Contamination & BSE Zero-Auction Audit

### 1.1 `is_pre_bse_listing` (`date < pre_bse_cutoff_date` from `securities_master.parquet`)
- **`panel_2011_2021.parquet`:** `0` pre-BSE rows (`0` symbols out of `8,178,698` rows; `2,673` BSE rows all after launch).
- **`panel_2020_2024.parquet`:** `1,298` pre-BSE rows across `36` symbols (`2022-07-15..2023-06-29`, out of `5,742,686` rows / `137,908` BSE rows).
- **Occurrences & weight in E056/E059/E061 L1 books:**
  - Discovery `M=30`: `0 / 63,670` stock-days (`0.000%` weight).
  - Discovery `M=100`: `0 / 212,322` stock-days (`0.000%` weight).
  - Replication `M=30`: `0 / 21,735` stock-days (`0.000%` weight).
  - Replication `M=100`: `15 / 72,451` stock-days across `2` symbols (`0.0207%` weight).

### 1.2 BSE Zero-Auction-Volume Opens & L1 M=30 Re-Run
- Among eligible BSE stock-days in 2022–24 (`open_auction_2022_2024.parquet`), **`35,334 / 135,184` (`26.14%`)** had `auc_vol <= 0` or no 09:30 bar.
- Re-running `L1 M=30` (`q=30%, H=5, LOT, 300k CNY, EXEC_V2_USER_FEE`) with (a) `is_pre_bse_listing` excluded and (b) BSE zero-auction opens treated as unfilled (`buy_exclude_mask`):

| Span | Variant | LogG (%/yr) | `ΔLogG` (pp) | MDD (%) | `ΔMDD` (pp) | S0b Null Med (%) | Post-Fix Excess (pp) | Post-Fix S0b Pctile |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Discovery (`2013-04..21`) | Base | +38.612 | — | -43.625 | — | +9.314 | +29.298 | 100.0% |
| Discovery (`2013-04..21`) | (a) Pre-BSE excluded | +38.612 | **0.000** | -43.625 | **0.000** | +9.314 | +29.298 | **100.0%** |
| Replication (`2022..24`) | Base | +17.152 | — | -24.726 | — | +3.700 | +13.452 | 100.0% |
| Replication (`2022..24`) | (a) Pre-BSE excluded | +17.152 | **0.000** | -24.726 | **0.000** | +3.700 | +13.452 | **100.0%** |
| Replication (`2022..24`) | (a)+(b) Pre-BSE + BSE zero-auc unfilled | +17.152 | **0.000** | -24.726 | **0.000** | +3.700 | +13.452 | **100.0%** |

---

## 2. Action 4: S0a Survivorship (Tushare `stock_basic` D/P) & Stale Haircut Sensitivity

### 2.1 Delisting Coverage (`datahub/_raw/tushare/stock_basic.parquet`)
- Total Tushare `list_status == "D"` (all dates/boards): **`345`**.
- A-share delistings in `2011-01-04..2024-12-31`: **`220`**.
- Present in research panel (`panel_11_21` + `panel_20_24`): **`215 / 220` (`97.73%`)**.
- Present to **within 5 trading days of `delist_date`**: **`122 / 220` (`55.45%`)** — identical to raw 1d (`securities_master.last_bar_date`: `122 / 220` = `55.45%`). Within 20 trading days: **`153 / 220` (`69.55%`)**.
- **Why 93/215 present stocks have a >5 trading-day gap before `delist_date`:** The research panel matches raw 1d 100% (`panel_last_bar == raw_1d_last_bar` on every sampled gap). The 15–42 trading-day gaps reflect statutory exchange trading halts prior to official `delist_date` (e.g., 2023–24 par-value delistings like `000005.XSHE`, `000023.XSHE`, `000046.XSHE`, `000150.XSHE`, `000413.XSHE`, `000416.XSHE` halt immediately after 20 days `< 1 RMB` with no `退市整理期`, and mergers like `000024.XSHE`, `000527.XSHE`, `000418.XSHE` halt during share-swap settlement).

| Year | Delistings (`D`) | In Panel | `<= 5 td` of `delist_date` | `<= 20 td` of `delist_date` |
|---|---:|---:|---:|---:|
| 2011–2016 | 21 | 19 | 3 | 13 |
| 2017 | 5 | 5 | 2 | 4 |
| 2018 | 5 | 5 | 4 | 5 |
| 2019 | 10 | 10 | 8 | 8 |
| 2020 | 16 | 16 | 16 | 16 |
| 2021 | 20 | 20 | 13 | 18 |
| 2022 | 46 | 43 | 41 | 42 |
| 2023 | 45 | 45 | 23 | 28 |
| 2024 | 52 | 52 | 12 | 19 |
| **Total (`2011..2024`)** | **220** | **215 (97.73%)** | **122 (55.45%)** | **153 (69.55%)** |

### 2.2 Stale-Position Haircut Sensitivity (`{0.5, 0.9, 1.0}` on L1 M=30)

| Span | `stale_haircut` | LogG (%/yr) | `Δ` vs `0.5` (pp) | MDD (%) | Calmar | Ulcer (%) | CDaR95 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Discovery (`2013-04..21`)** | `0.5` (default) | +38.612 | — | -43.625 | 1.080 | 11.418 | 31.016 |
| | `0.9` | +34.084 | -4.528 | -46.085 | 0.881 | 12.791 | 33.659 |
| | `1.0` (total loss) | +32.818 | **-5.794** | -46.599 | 0.834 | 13.285 | 34.470 |
| **Replication (`2022..24`)** | `0.5` (default) | +17.152 | — | -24.726 | 0.757 | 6.288 | 17.292 |
| | `0.9` | +16.814 | -0.338 | -24.726 | 0.741 | 6.328 | 17.491 |
| | `1.0` (total loss) | +16.710 | **-0.442** | -24.726 | 0.736 | 6.339 | 17.554 |

- **Pass check (V1 §1):** **FAIL / CAVEAT REQUIRED** on Discovery (`55.45% < 95%` within 5td of `delist_date`, and haircut `0.5 → 1.0` moves Discovery LogG by `-5.794 pp/yr > 1 pp/yr`; Replication haircut impact is `-0.442 pp/yr < 1 pp/yr`). Note that `haircut=1.0` affects long suspensions (e.g., 2015–16 multi-month halts) as well as delistings, and even at `100%` write-off Discovery L1 M=30 stays at `+32.82%/yr` (`+23.5 pp/yr` above S0b null median).

---

## 3. Action 5: Noise Floor (5 Rebalance Phases × Seeds + N5 Staggered Book)

### 3.1 Baseline `L1 M=30` (5 Rebalance Phases `offset 0..4`)

| Span | Phase 0..4 LogG (%/yr) | Mean (%) | **Phase SD (pp)** | **Range (pp)** | **N5 Staggered LogG (%)** | **N5 MDD (%)** | **N5 Calmar** | **N5 Ulcer (%)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Discovery (`2013-04..21`)** | `[38.61, 46.16, 42.26, 45.95, 45.76]` | +43.75 | **3.29** | **7.55** | **+44.06** | **-34.55** | **1.602** | **9.11** |
| **Replication (`2022..24`)** | `[17.15, 19.93, 23.65, 17.36, 14.18]` | +18.45 | **3.55** | **9.47** | **+18.86** | **-22.34** | **0.929** | **5.12** |

### 3.2 `L_V1` (5 Seeds `20261128..20261132` × 5 Rebalance Phases = 25 Paths)

| Span | Overall Mean (%) | **Overall SD (pp)** | **Min..Max [Range]** | **Between-Phase SD** | **Between-Seed SD** | N5 Staggered Mean (%) | N5 Cross-Seed SD |
|---|---:|---:|---|---:|---:|---:|---:|
| **Discovery (`2013-04..21`)** | +37.21 | **4.83** | `[27.39, 46.12]` (**18.73 pp**) | **4.62 pp** | 1.78 pp | +37.59 | 1.79 pp |
| **Replication (`2022..24`)** | -2.87 | **5.27** | `[-12.47, +10.02]` (**22.49 pp**) | **3.82 pp** | 1.31 pp | -2.18 | 1.35 pp |

- **Noise-floor takeaway:** Rebalance phase luck (`3.3–4.6 pp/yr` SD; `7.5–9.5 pp/yr` single-seed range) is **2.5× larger than seed noise** (`1.3–1.8 pp/yr`). The **N5 staggered book** (5 sub-books, one rebalanced each trading day) eliminates phase variance and improves Calmar from `1.08 → 1.60` (Disc) and `0.76 → 0.93` (Rep) on baseline L1.
- **Important Pre-Prereg Flag on `L_V1` (2022–24):** `L_V1` (107-feature expanding 2011..2024, `L_V1_s20261128..32.parquet`) shows a sharp performance drop on 2022–24 (`mean -2.87%`, `MDD -45%` vs baseline `L1_orig` `+18.45%`, `MDD -22%`), despite healthy positive correlation with `L1_orig` (`0.59–0.65`) and strong Discovery performance (`+37.21%`). Spot-checking `2024-06-03` top-5 predictions of `L_V1_s20261128` shows distressed/delisting-bound ST ChiNext names (`300300`, `300368`, `300125`, `300208`, `300262`) at the very top of the ranking — architect review is recommended before freezing `PREREG_V1`.

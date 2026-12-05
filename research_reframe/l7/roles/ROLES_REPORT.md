# L7 Roles: Sector & Sub-Group Market Roles Relative to Cap-Weighted Indices (2019–2024)

- **Run timestamp (UTC):** `2026-12-03T08:21:29.996313+00:00`
- **Hard date boundary:** strictly `< 2025-01-01` (`max_date_read = 2024-12-31`, `test_access = false`, `holdout_access = false`, zero data `>= 2025-01-01` or `>= 2026-10-01` read).
- **Compute & memory:** CPU-only (`D:\quant\.venv\Scripts\python.exe`), peak RSS = `3.626 GiB` (limit `<= 5.00 GiB`), runtime = `81.9 s`.
- **Interpolation policy:** strictly **none** (missing, suspended, inactive, and warmup periods remain `NaN`).
- **Log:** recorded in `D:\quant\research_reframe\research_log\attempts.jsonl` (`trial_family = "l7_roles"`).

## 1. Scope & Methodology

This descriptive study addresses the empirical patterns behind two user observations (verbatim): *"整体市场可能会大跌，但是有些抱团股票和板块确实是不受影响的"* and *"在最近3年，银行变成了维护指数的工具，指数跌=银行涨"*. Rather than testing whether sector crowding predicts next-week cross-sectional returns averaged across all sectors against an equal-weight market, we measure — per group and over time — the **role** each sector and sub-group plays relative to two cap-weighted benchmark indices: **SSE Composite (`sh000001`)** and **CSI 300 (`sh000300`)**.

### 1.1 Data Sources, Cleaning & Unbiased Return Construction

- **Index daily closes (`2018-08-24`..`2024-12-31`):** loaded from `D:\quant\cb_quant_db\data\parquet\index_daily\source=pytdxdata\` with read-time predicate `< 2025-01-01`, deduplicated by `(symbol, date)` (`0` duplicates removed; `3082` rows across 2 indices; `1,540` daily return dates `2018-08-27`..`2024-12-31`, exact 1-to-1 match with the A-share trading calendar).
- **Stock panel (`2018-01-02`..`2024-12-31`):** `2018–2019` from `daily_ext_2011_2019.parquet` and `2020–2024` from `panel.parquet` (read year-by-year with predicate `< 2025-01-01`, cleaned via `clean_raw_daily_frame` to drop B-shares, pre-2021-11-15 BSE rows, recoded duplicates `300114/000043/000022`, and exact duplicates). Point-in-time Shenwan L1 industry (`sw_l1`, `start_date <= date`, recode-unified) attached from `sw_industry_pit.parquet` (`< 2025-01-01`). Adjustment factors attached from `D:\quant\复权因子\all.parquet` (`< 2025-01-01`); contiguous 1-day adjusted returns computed ONLY when a stock traded on both `t-1` and `t` (`3738` valid contiguous returns preserved across the `2019-12-31 -> 2020-01-02` boundary).
- **Validation vs `market_daily_2011_2024.parquet` & why `aw_ret` is avoided:** reconstructed `SW_ALL` equal-weight returns match `market_daily_2011_2024.parquet` `ew_ret` across `45,610` sector-days with `corr = 1.000000` and `MAE = 0.000000`. By contrast, `market_daily`'s `aw_ret` weights returns by **same-day** turnover (`amount_t`), creating a severe upward bias: mean daily `aw_ret = +0.347 pp/day` vs `ew_ret = +0.043 pp/day` (bias `+0.304 pp/day`). All group returns in this study are computed directly from stock data without same-day turnover weights.
- **Shenwan taxonomy transition (`2021-07-30`):** SW2014 `210000` (Mining 采掘) ends on `2021-07-29`, and four SW2021 L1 sectors (`740000` Coal 煤炭, `750000` Oil & Petro 石油石化, `760000` Environmental 环保, `770000` Beauty Care 美容护理) begin on `2021-07-30`. No sector series is backfilled or interpolated across this boundary.

### 1.2 Group Definitions (97 Primary Groups + 1 Sensitivity Series)

1. **`BIG6_BANKS` (Six Big State Banks):** equal-weighted mean daily return of `601398` (ICBC), `601939` (CCB), `601288` (ABC), `601988` (BOC), `601328` (BoCom), and `601658` (PSBC, enters after its `2019-12-10` IPO). A causal trailing-60d-amount-weighted variant (`BIG6_BANKS_TAW`) is also reported in the sanity check.
2. **`SW_ALL:<code_name>` (32 SW-L1 Sectors):** equal-weighted mean daily return of all tradable stocks with valid contiguous 1-day return in PIT `sw_l1`.
3. **`SW_CORE:<code_name>` vs `SW_REST:<code_name>` (32 × 2 Sub-Groups):** on each trading day `t`, every stock's **strictly causal** trailing 60-calendar-trading-day turnover is summed over `[t-60, t-1]` (day `t` excluded; suspended days = 0). Within each active `sw_l1`, the top 10 stocks by trailing 60-day turnover form `SW_CORE` ("crowded core", EW) and the remaining stocks (`rank > 10`) form `SW_REST` (EW).

### 1.3 Rolling Role Measures (`W in {20, 60, 120}` Trading Days, Strictly Causal)

For each group $g$, index $m \in \{\text{sh000001}, \text{sh000300}\}$, and trailing window $[t-W+1, t]$ (requiring group active on day $t$ and $\ge \lceil 0.8 W \rceil$ valid days):
- **`up_beta`:** OLS slope of $r_{g,\tau}$ on $r_{m,\tau}$ (with intercept) over index-up days ($r_{m,\tau} > 0$, requiring $\ge 5$ up-days).
- **`down_beta`:** OLS slope of $r_{g,\tau}$ on $r_{m,\tau}$ (with intercept) over index-down days ($r_{m,\tau} < 0$, requiring $\ge 5$ down-days).
- **`downside_capture`:** compounded ratio $\left[\prod_{\tau: r_m<0}(1+r_{g,\tau})-1\right] / \left[\prod_{\tau: r_m<0}(1+r_{m,\tau})-1\right]$ ($\ge 5$ down-days; $<1$ means smaller loss than index, $<0$ means net positive return on index-down days).
- **`down_day_up_share`:** fraction of severe index-down days ($r_{m,\tau} < -1\%$) on which $r_{g,\tau} > 0$ (requiring $\ge 1 / 3 / 5$ such days for $W = 20 / 60 / 120$, respectively).
- **`down_day_excess_ret`:** mean same-day excess return $(r_{g,\tau} - r_{m,\tau})$ over severe index-down days ($r_{m,\tau} < -1\%$, same minimum-count guard).

## 2. Sanity Check: Six Big State Banks vs SSE Composite & CSI 300

**Architect pre-check benchmark:** on SSE (`sh000001`) `< -1%` days in 2020–2024, the six big state banks fell `~1.1–1.7 pp` less than SSE, with the up-share rising from `~6%` in 2020 to `~44%` in 2024.

**Result (PASS):** Our pipeline reproduces the benchmark closely — on SSE `< -1%` days, Big-6 Banks (EW) outperformed SSE by **`+1.17 pp`** over 2020–2024 (`+1.07 pp` in 2020, `+1.07 pp` in 2021, `+1.38 pp` in 2022, `+0.47 pp` in 2023, `+1.69 pp` in 2024), while the down-day up-share rose monotonically every year from **`6.1%`** (2020) → **`26.7%`** (2021) → **`27.8%`** (2022) → **`31.8%`** (2023) → **`44.4%`** (2024). Full-year `down_beta` vs SSE dropped from `0.51` in 2020 to **`0.36`** in 2024.

### 2.1 Big-6 State Banks vs SSE Composite (sh000001)

| Period | Days | Idx<-1% Days | Idx Mean | Big-6 Mean | Excess Mean | Excess Med | Up-Share | Up-Beta | Down-Beta | Down Capture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2019 | 244 | 31 | -1.71% | -1.05% | +0.67 pp | +0.61 pp | 3.2% | 0.683 | 0.602 | 0.623 |
| 2020 | 243 | 33 | -2.04% | -0.97% | +1.07 pp | +0.96 pp | 6.1% | 0.812 | 0.508 | 0.640 |
| 2021 | 243 | 30 | -1.53% | -0.46% | +1.07 pp | +1.09 pp | 26.7% | 0.345 | 0.364 | 0.317 |
| 2022 | 242 | 36 | -1.91% | -0.53% | +1.38 pp | +1.31 pp | 27.8% | 0.260 | 0.411 | 0.370 |
| 2023 | 242 | 22 | -1.34% | -0.87% | +0.47 pp | +0.86 pp | 31.8% | 0.872 | 0.701 | 0.546 |
| 2024 | 242 | 27 | -1.84% | -0.15% | +1.69 pp | +1.67 pp | 44.4% | 0.295 | 0.364 | 0.094 |
| 2020-2024 | 1212 | 148 | -1.77% | -0.60% | +1.17 pp | +1.15 pp | 26.4% | 0.460 | 0.447 | 0.757 |
| 2019-2024 | 1456 | 179 | -1.76% | -0.68% | +1.08 pp | +1.06 pp | 22.3% | 0.506 | 0.473 | 0.844 |

### 2.2 Big-6 State Banks vs CSI 300 (sh000300)

| Period | Days | Idx<-1% Days | Idx Mean | Big-6 Mean | Excess Mean | Excess Med | Up-Share | Up-Beta | Down-Beta | Down Capture |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2019 | 244 | 31 | -1.81% | -1.20% | +0.61 pp | +0.60 pp | 3.2% | 0.604 | 0.610 | 0.618 |
| 2020 | 243 | 39 | -2.06% | -0.96% | +1.10 pp | +0.90 pp | 7.7% | 0.747 | 0.466 | 0.586 |
| 2021 | 243 | 45 | -1.77% | -0.32% | +1.45 pp | +1.33 pp | 28.9% | 0.220 | 0.182 | 0.218 |
| 2022 | 242 | 45 | -1.87% | -0.56% | +1.30 pp | +1.23 pp | 22.2% | 0.134 | 0.414 | 0.318 |
| 2023 | 242 | 28 | -1.39% | -0.43% | +0.96 pp | +1.01 pp | 32.1% | 0.336 | 0.578 | 0.301 |
| 2024 | 242 | 30 | -1.73% | -0.37% | +1.36 pp | +1.25 pp | 43.3% | 0.219 | 0.349 | -0.014 |
| 2020-2024 | 1212 | 187 | -1.79% | -0.53% | +1.25 pp | +1.19 pp | 25.7% | 0.331 | 0.395 | 0.672 |
| 2019-2024 | 1456 | 218 | -1.79% | -0.63% | +1.16 pp | +1.10 pp | 22.5% | 0.386 | 0.424 | 0.793 |

*Weighting sensitivity (2020–2024 vs SSE):* Trailing-60d-amount-weighted Big-6 Banks yields `excess = +1.18 pp`, `up_share = 25.7%`, `down_beta = 0.436`, `downside_capture = 0.748` — consistent with EW.

### 2.3 Individual Big-6 State Banks on SSE `< -1%` Days (2020–2024)

| Bank | Trading Days | SSE<-1% Days | Mean Excess | Up-Share | Down-Beta (2020–2024) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `601398.XSHG` (ICBC 工商银行) | 1212 | 148 | +1.30 pp | 26.4% | 0.353 |
| `601939.XSHG` (CCB 建设银行) | 1212 | 148 | +1.05 pp | 22.3% | 0.527 |
| `601288.XSHG` (ABC 农业银行) | 1212 | 148 | +1.37 pp | 27.0% | 0.331 |
| `601988.XSHG` (BOC 中国银行) | 1212 | 148 | +1.36 pp | 26.4% | 0.366 |
| `601328.XSHG` (BoCom 交通银行) | 1212 | 148 | +1.13 pp | 19.6% | 0.537 |
| `601658.XSHG` (PSBC 邮储银行) | 1212 | 148 | +0.80 pp | 22.3% | 0.566 |

## 3. Group × Time Heatmaps (2019–2024, Both Indices)

Rows are ordered with **Big-6 State Banks** pinned at top (solid black line), followed by all 32 SW-L1 sectors sorted by their 2022–2024 mean `down_beta` vs SSE (most defensive/counter-cyclical at top, highest down-beta at bottom). The vertical dashed line marks the `2021-07-30` SW2014 → SW2021 transition; gray cells indicate missing/inactive/warmup periods (no interpolation).

### 3.1 Primary Heatmaps (`W=120`, Big-6 + All 32 SW-L1 Sectors)

#### Up-Beta (Index > 0) (`W=120`)

![Up-Beta (Index > 0) — SSE Composite (sh000001) (W=120)](figures/heatmap_sh000001_up_beta_W120_sw_all.png)

![Up-Beta (Index > 0) — CSI 300 (sh000300) (W=120)](figures/heatmap_sh000300_up_beta_W120_sw_all.png)

#### Down-Beta (Index < 0) (`W=120`)

![Down-Beta (Index < 0) — SSE Composite (sh000001) (W=120)](figures/heatmap_sh000001_down_beta_W120_sw_all.png)

![Down-Beta (Index < 0) — CSI 300 (sh000300) (W=120)](figures/heatmap_sh000300_down_beta_W120_sw_all.png)

#### Downside Capture (Index < 0) (`W=120`)

![Downside Capture (Index < 0) — SSE Composite (sh000001) (W=120)](figures/heatmap_sh000001_downside_capture_W120_sw_all.png)

![Downside Capture (Index < 0) — CSI 300 (sh000300) (W=120)](figures/heatmap_sh000300_downside_capture_W120_sw_all.png)

#### Down-Day Up-Share (Index < -1%) (`W=120`)

![Down-Day Up-Share (Index < -1%) — SSE Composite (sh000001) (W=120)](figures/heatmap_sh000001_down_day_up_share_W120_sw_all.png)

![Down-Day Up-Share (Index < -1%) — CSI 300 (sh000300) (W=120)](figures/heatmap_sh000300_down_day_up_share_W120_sw_all.png)

#### Down-Day Excess Return (Index < -1%) (`W=120`)

![Down-Day Excess Return (Index < -1%) — SSE Composite (sh000001) (W=120)](figures/heatmap_sh000001_down_day_excess_ret_W120_sw_all.png)

![Down-Day Excess Return (Index < -1%) — CSI 300 (sh000300) (W=120)](figures/heatmap_sh000300_down_day_excess_ret_W120_sw_all.png)

### 3.2 Crowded Core (Top-10) Heatmaps & Core-minus-Rest Divergence (`W=120`)

![Core-10 Down-Beta (Index < 0) — SSE Composite (sh000001) (W=120)](figures/heatmap_sh000001_down_beta_W120_sw_core.png)

![Core-10 Down-Day Up-Share (Index < -1%) — SSE Composite (sh000001) (W=120)](figures/heatmap_sh000001_down_day_up_share_W120_sw_core.png)

![Core-10 minus Rest Down-Beta — SSE Composite (sh000001) (W=120)](figures/heatmap_sh000001_core_minus_rest_down_beta_W120.png)

![Core-10 Down-Beta (Index < 0) — CSI 300 (sh000300) (W=120)](figures/heatmap_sh000300_down_beta_W120_sw_core.png)

![Core-10 Down-Day Up-Share (Index < -1%) — CSI 300 (sh000300) (W=120)](figures/heatmap_sh000300_down_day_up_share_W120_sw_core.png)

![Core-10 minus Rest Down-Beta — CSI 300 (sh000300) (W=120)](figures/heatmap_sh000300_core_minus_rest_down_beta_W120.png)

### 3.3 Shorter Window (`W=60`) Heatmaps & Multi-Window (`W=20, 60, 120`) Trajectories

![Down-Beta (Index < 0) — SSE Composite (sh000001) (W=60)](figures/heatmap_sh000001_down_beta_W60_sw_all.png)

![Down-Day Up-Share (Index < -1%) — SSE Composite (sh000001) (W=60)](figures/heatmap_sh000001_down_day_up_share_W60_sw_all.png)

![Multi-window role trajectories — SSE Composite (sh000001)](figures/timeseries_big6_and_distinctive_sh000001.png)

![Down-Beta (Index < 0) — CSI 300 (sh000300) (W=60)](figures/heatmap_sh000300_down_beta_W60_sw_all.png)

![Down-Day Up-Share (Index < -1%) — CSI 300 (sh000300) (W=60)](figures/heatmap_sh000300_down_day_up_share_W60_sw_all.png)

![Multi-window role trajectories — CSI 300 (sh000300)](figures/timeseries_big6_and_distinctive_sh000300.png)

## 4. Distinctive Groups & Persistent Role Time Spans

A group is flagged as holding a **persistent distinctive role** when its strictly causal rolling metric satisfies the criterion continuously without interruption for at least the minimum contiguous trading-day spell length: at `W=120` (primary, `>=5` severe down-days per window): `>=40` trading days (~2 months) for `down_beta < 0.5` or `down_day_up_share > 50%`, and `>=20` trading days (~1 month) for `down_beta < 0.0`. At `W=60` (finer timing): `>=30` days (`>=15` days for `down_beta < 0.0`). Because `W=120` is a trailing window, the table reports the endpoint span `[spell_start..spell_end]`; the underlying regime onset occurs inside `[spell_start - W + 1, spell_start]`.

### 4.1 Distinctive Groups vs SSE Composite (sh000001) (`W=120`, Primary)

#### Down-Beta < 0.50 (Low Downside Sensitivity)

| Group | Type | Days Met (2019–2024) | Persistent Days | 2019–24 Mean | Spell Min | Persistent Spells (Endpoint Span) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Big-6 State Banks 六大行 | special | 59.4% (844/1421) | 836 | 0.425 | -0.614 | `2020-07-28..2021-06-16` (215d); `2021-06-18..2022-02-23` (166d); `2022-05-12..2023-04-24` (234d); `2024-01-31..2024-12-31` (221d) |
| Banks 银行 Core-10 | sw_core | 15.0% (213/1421) | 159 | 0.686 | -0.337 | `2024-02-02..2024-10-08` (159d) |
| Social Svc 社会服务 Rest | sw_rest | 12.2% (174/1421) | 148 | 1.157 | -0.196 | `2021-02-24..2021-09-28` (148d) |
| Construction 建筑装饰 Rest | sw_rest | 9.8% (139/1421) | 139 | 1.187 | -0.163 | `2021-02-22..2021-09-09` (139d) |
| Construction 建筑装饰 (620000) | sw_all | 9.6% (137/1421) | 137 | 1.186 | -0.119 | `2021-02-22..2021-09-07` (137d) |
| Steel 钢铁 Rest | sw_rest | 9.6% (136/1421) | 136 | 1.209 | -0.231 | `2021-02-04..2021-08-26` (136d) |
| Utilities 公用事业 Rest | sw_rest | 9.5% (135/1421) | 135 | 1.128 | -0.295 | `2021-02-24..2021-09-07` (135d) |
| Textiles 纺织服饰 (350000) | sw_all | 9.4% (134/1421) | 134 | 1.121 | 0.038 | `2021-01-28..2021-08-17` (134d) |
| Textiles 纺织服饰 Rest | sw_rest | 9.4% (133/1421) | 133 | 1.100 | 0.036 | `2021-02-02..2021-08-19` (133d) |
| Social Svc 社会服务 (460000) | sw_all | 9.8% (139/1421) | 131 | 1.192 | -0.145 | `2021-02-26..2021-09-03` (131d) |
| Conglom 综合 Rest | sw_rest | 9.2% (131/1421) | 130 | 1.078 | 0.019 | `2021-02-05..2021-08-19` (130d) |
| Utilities 公用事业 (410000) | sw_all | 9.4% (134/1421) | 128 | 1.118 | -0.282 | `2021-02-24..2021-08-27` (128d) |
| Transport 交通运输 Rest | sw_rest | 8.9% (127/1421) | 127 | 1.129 | 0.224 | `2021-03-04..2021-09-03` (127d) |
| Retail 商贸零售 Rest | sw_rest | 8.9% (127/1421) | 126 | 1.141 | 0.085 | `2021-02-24..2021-08-25` (126d) |
| Conglom 综合 (510000) | sw_all | 8.9% (126/1421) | 126 | 1.155 | 0.094 | `2021-02-05..2021-08-13` (126d) |
| Computers 计算机 Core-10 | sw_core | 8.9% (126/1421) | 126 | 1.270 | -0.052 | `2023-01-11..2023-04-20` (66d); `2024-10-09..2024-12-31` (60d) |
| Healthcare 医药生物 Core-10 | sw_core | 11.3% (160/1421) | 125 | 1.166 | -0.252 | `2022-05-12..2022-07-07` (40d); `2023-05-23..2023-09-20` (85d) |
| Utilities 公用事业 Core-10 | sw_core | 9.7% (138/1421) | 122 | 1.007 | -0.361 | `2021-03-04..2021-08-27` (122d) |
| Steel 钢铁 (230000) | sw_all | 8.4% (120/1421) | 120 | 1.216 | -0.089 | `2021-02-22..2021-08-13` (120d) |
| Retail 商贸零售 (450000) | sw_all | 8.4% (120/1421) | 120 | 1.168 | 0.164 | `2021-02-24..2021-08-17` (120d) |
| Telecom 通信 (730000) | sw_all | 8.4% (120/1421) | 120 | 1.333 | 0.032 | `2021-02-24..2021-08-17` (120d) |
| Media 传媒 Rest | sw_rest | 8.4% (120/1421) | 120 | 1.344 | -0.027 | `2021-02-24..2021-08-17` (120d) |
| Telecom 通信 Rest | sw_rest | 8.4% (120/1421) | 120 | 1.333 | -0.054 | `2021-02-24..2021-08-17` (120d) |
| Computers 计算机 (710000) | sw_all | 8.9% (126/1421) | 119 | 1.331 | 0.165 | `2021-02-24..2021-08-16` (119d) |
| Computers 计算机 Rest | sw_rest | 8.9% (126/1421) | 119 | 1.332 | 0.125 | `2021-02-24..2021-08-16` (119d) |
*Showing top 25 of 46 qualifying groups; full table in `results/distinctive_spells.csv`.*

#### Down-Beta < 0.00 (Negative / Counter-Cyclical Down-Beta)

| Group | Type | Days Met (2019–2024) | Persistent Days | 2019–24 Mean | Spell Min | Persistent Spells (Endpoint Span) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Utilities 公用事业 (410000) | sw_all | 6.6% (94/1421) | 94 | 1.118 | -0.282 | `2021-03-19..2021-08-04` (94d) |
| Utilities 公用事业 Rest | sw_rest | 6.6% (94/1421) | 94 | 1.128 | -0.295 | `2021-03-19..2021-08-04` (94d) |
| Steel 钢铁 Rest | sw_rest | 5.7% (81/1421) | 66 | 1.209 | -0.231 | `2021-03-09..2021-04-06` (20d); `2021-05-20..2021-06-17` (20d); `2021-06-21..2021-07-26` (26d) |
| Big-6 State Banks 六大行 | special | 4.4% (63/1421) | 63 | 0.425 | -0.614 | `2024-07-03..2024-10-08` (63d) |
| Construction 建筑装饰 Rest | sw_rest | 5.6% (80/1421) | 61 | 1.187 | -0.163 | `2021-04-27..2021-07-26` (61d) |
| Banks 银行 Core-10 | sw_core | 4.3% (61/1421) | 61 | 0.686 | -0.337 | `2024-07-05..2024-10-08` (61d) |
| Utilities 公用事业 Core-10 | sw_core | 5.8% (83/1421) | 60 | 1.007 | -0.361 | `2021-03-19..2021-06-17` (60d) |
| Social Svc 社会服务 Rest | sw_rest | 3.9% (56/1421) | 56 | 1.157 | -0.196 | `2021-05-06..2021-07-23` (56d) |
| Social Svc 社会服务 (460000) | sw_all | 3.6% (51/1421) | 51 | 1.192 | -0.145 | `2021-05-13..2021-07-23` (51d) |
| Construction 建筑装饰 (620000) | sw_all | 3.4% (48/1421) | 23 | 1.186 | -0.119 | `2021-06-23..2021-07-23` (23d) |
| Healthcare 医药生物 Core-10 | sw_core | 1.4% (20/1421) | 20 | 1.166 | -0.252 | `2023-06-19..2023-07-18` (20d) |

#### Down-Day Up-Share > 50% (Rises on Majority of Index < -1% Days)

| Group | Type | Days Met (2019–2024) | Persistent Days | 2019–24 Mean | Spell Max | Persistent Spells (Endpoint Span) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Big-6 State Banks 六大行 | special | 5.1% (72/1421) | 70 | 23.6% | 77.8% | `2024-06-24..2024-10-08` (70d) |
| Banks 银行 Core-10 | sw_core | 4.1% (58/1421) | 58 | 16.6% | 77.8% | `2024-07-10..2024-10-08` (58d) |
| Utilities 公用事业 (410000) | sw_all | 3.8% (54/1421) | 42 | 12.6% | 57.1% | `2021-05-26..2021-07-23` (42d) |
| Utilities 公用事业 Rest | sw_rest | 3.8% (54/1421) | 42 | 12.6% | 57.1% | `2021-05-26..2021-07-23` (42d) |

### 4.2 Distinctive Groups vs CSI 300 (sh000300) (`W=120`, Primary)

#### Down-Beta < 0.50 (Low Downside Sensitivity)

| Group | Type | Days Met (2019–2024) | Persistent Days | 2019–24 Mean | Spell Min | Persistent Spells (Endpoint Span) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Big-6 State Banks 六大行 | special | 59.1% (840/1421) | 773 | 0.386 | -0.757 | `2020-07-16..2022-03-14` (403d); `2022-08-08..2023-05-22` (190d); `2024-04-09..2024-12-31` (180d) |
| Banks 银行 Rest | sw_rest | 26.9% (382/1421) | 311 | 0.659 | 0.083 | `2020-09-08..2021-01-08` (82d); `2021-03-04..2021-12-03` (185d); `2024-07-30..2024-10-08` (44d) |
| Banks 银行 (480000) | sw_all | 19.6% (278/1421) | 238 | 0.663 | -0.015 | `2020-09-08..2020-12-02` (56d); `2021-04-13..2021-10-29` (133d); `2024-07-23..2024-10-08` (49d) |
| Defense 国防军工 Rest | sw_rest | 20.8% (295/1421) | 237 | 0.933 | -0.062 | `2021-03-19..2021-06-07` (53d); `2021-08-30..2021-11-29` (59d); `2022-11-17..2023-05-24` (125d) |
| Social Svc 社会服务 Rest | sw_rest | 16.6% (236/1421) | 220 | 0.985 | -0.110 | `2021-01-19..2021-09-07` (156d); `2023-10-23..2024-01-19` (64d) |
| Social Svc 社会服务 (460000) | sw_all | 15.6% (221/1421) | 218 | 1.021 | -0.079 | `2021-01-19..2021-09-03` (154d); `2023-10-23..2024-01-19` (64d) |
| Healthcare 医药生物 (370000) | sw_all | 18.1% (257/1421) | 217 | 0.979 | 0.262 | `2020-02-03..2020-07-15` (112d); `2021-02-22..2021-07-23` (105d) |
| Healthcare 医药生物 Rest | sw_rest | 18.1% (257/1421) | 217 | 0.975 | 0.231 | `2020-02-03..2020-07-15` (112d); `2021-02-22..2021-07-23` (105d) |
| Textiles 纺织服饰 Rest | sw_rest | 15.9% (226/1421) | 196 | 0.839 | -0.108 | `2021-01-19..2021-11-11` (196d) |
| Transport 交通运输 Rest | sw_rest | 15.4% (219/1421) | 184 | 0.889 | 0.006 | `2021-01-26..2021-11-02` (184d) |
| Transport 交通运输 (420000) | sw_all | 14.6% (207/1421) | 177 | 0.895 | 0.060 | `2021-02-03..2021-11-01` (177d) |
| Machinery 机械设备 Rest | sw_rest | 13.7% (194/1421) | 177 | 0.999 | -0.054 | `2021-02-03..2021-11-01` (177d) |
| Agriculture 农林牧渔 Core-10 | sw_core | 17.2% (245/1421) | 175 | 0.845 | -0.278 | `2019-03-08..2019-09-16` (131d); `2019-10-30..2019-12-30` (44d) |
| Electronics 电子 (270000) | sw_all | 13.1% (186/1421) | 168 | 1.145 | 0.230 | `2021-02-22..2021-08-17` (122d); `2021-08-31..2021-11-11` (46d) |
| Electronics 电子 Rest | sw_rest | 13.1% (186/1421) | 168 | 1.140 | 0.202 | `2021-02-22..2021-08-17` (122d); `2021-08-31..2021-11-11` (46d) |
| Retail 商贸零售 Rest | sw_rest | 12.0% (170/1421) | 166 | 0.936 | -0.087 | `2021-01-28..2021-10-11` (166d) |
| Textiles 纺织服饰 (350000) | sw_all | 13.9% (198/1421) | 161 | 0.857 | -0.076 | `2021-01-19..2021-09-14` (161d) |
| Construction 建筑装饰 Rest | sw_rest | 11.7% (166/1421) | 160 | 0.958 | -0.216 | `2021-01-19..2021-09-13` (160d) |
| Environ (SW21) 环保 Core-10 | sw_core | 22.0% (162/735) | 157 | 1.087 | -0.009 | `2023-03-30..2023-06-19` (54d); `2023-08-30..2024-01-30` (103d) |
| Conglom 综合 Rest | sw_rest | 20.8% (296/1421) | 155 | 0.866 | -0.008 | `2021-01-28..2021-09-15` (155d) |
| Real Estate 房地产 Rest | sw_rest | 11.0% (157/1421) | 154 | 1.028 | -0.060 | `2021-01-19..2021-09-03` (154d) |
| Construction 建筑装饰 (620000) | sw_all | 10.9% (155/1421) | 153 | 0.957 | -0.196 | `2021-01-26..2021-09-09` (153d) |
| Real Estate 房地产 (430000) | sw_all | 10.8% (154/1421) | 152 | 1.042 | -0.036 | `2021-01-19..2021-09-01` (152d) |
| Utilities 公用事业 (410000) | sw_all | 15.3% (217/1421) | 151 | 0.883 | -0.304 | `2021-01-28..2021-09-09` (151d) |
| Utilities 公用事业 Rest | sw_rest | 15.3% (217/1421) | 151 | 0.886 | -0.301 | `2021-01-28..2021-09-09` (151d) |
*Showing top 25 of 77 qualifying groups; full table in `results/distinctive_spells.csv`.*

#### Down-Beta < 0.00 (Negative / Counter-Cyclical Down-Beta)

| Group | Type | Days Met (2019–2024) | Persistent Days | 2019–24 Mean | Spell Min | Persistent Spells (Endpoint Span) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Utilities 公用事业 Rest | sw_rest | 7.7% (109/1421) | 109 | 0.886 | -0.301 | `2021-02-26..2021-08-04` (109d) |
| Steel 钢铁 Rest | sw_rest | 7.5% (107/1421) | 106 | 0.960 | -0.391 | `2021-02-22..2021-07-26` (106d) |
| Steel 钢铁 (230000) | sw_all | 7.5% (106/1421) | 106 | 0.974 | -0.285 | `2021-02-22..2021-07-26` (106d) |
| Utilities 公用事业 (410000) | sw_all | 7.5% (106/1421) | 106 | 0.883 | -0.304 | `2021-03-02..2021-08-03` (106d) |
| Construction 建筑装饰 (620000) | sw_all | 7.5% (106/1421) | 106 | 0.957 | -0.196 | `2021-02-22..2021-07-26` (106d) |
| Construction 建筑装饰 Rest | sw_rest | 7.5% (106/1421) | 106 | 0.958 | -0.216 | `2021-02-22..2021-07-26` (106d) |
| Social Svc 社会服务 Rest | sw_rest | 6.5% (93/1421) | 83 | 0.985 | -0.110 | `2021-03-12..2021-07-13` (83d) |
| Retail 商贸零售 Rest | sw_rest | 6.5% (92/1421) | 83 | 0.936 | -0.087 | `2021-03-12..2021-07-13` (83d) |
| Utilities 公用事业 Core-10 | sw_core | 4.8% (68/1421) | 68 | 0.872 | -0.389 | `2021-03-19..2021-06-29` (68d) |
| Media 传媒 Rest | sw_rest | 5.4% (77/1421) | 65 | 1.163 | -0.075 | `2021-03-19..2021-06-24` (65d) |
| Social Svc 社会服务 (460000) | sw_all | 5.1% (73/1421) | 58 | 1.021 | -0.064 | `2021-03-29..2021-05-07` (26d); `2021-05-11..2021-06-24` (32d) |
| Retail 商贸零售 (450000) | sw_all | 4.0% (57/1421) | 51 | 0.961 | -0.038 | `2021-04-09..2021-06-24` (51d) |
| Textiles 纺织服饰 Rest | sw_rest | 4.6% (65/1421) | 50 | 0.839 | -0.108 | `2021-04-12..2021-06-24` (50d) |
| Telecom 通信 Rest | sw_rest | 4.4% (63/1421) | 50 | 1.106 | -0.088 | `2021-03-19..2021-06-02` (50d) |
| Big-6 State Banks 六大行 | special | 3.4% (49/1421) | 49 | 0.386 | -0.757 | `2024-07-23..2024-10-08` (49d) |
| Textiles 纺织服饰 (350000) | sw_all | 3.8% (54/1421) | 44 | 0.857 | -0.076 | `2021-04-20..2021-06-24` (44d) |
| Banks 银行 Core-10 | sw_core | 3.1% (44/1421) | 44 | 0.675 | -0.327 | `2024-07-30..2024-10-08` (44d) |
| Real Estate 房地产 Rest | sw_rest | 3.4% (49/1421) | 34 | 1.028 | -0.045 | `2021-05-18..2021-07-05` (34d) |
| Healthcare 医药生物 Core-10 | sw_core | 1.9% (27/1421) | 20 | 1.084 | -0.304 | `2023-06-19..2023-07-18` (20d) |

#### Down-Day Up-Share > 50% (Rises on Majority of Index < -1% Days)

| Group | Type | Days Met (2019–2024) | Persistent Days | 2019–24 Mean | Spell Max | Persistent Spells (Endpoint Span) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Utilities 公用事业 (410000) | sw_all | 3.4% (49/1421) | 49 | 19.8% | 63.6% | `2021-05-06..2021-07-14` (49d) |
| Utilities 公用事业 Rest | sw_rest | 3.4% (49/1421) | 49 | 19.8% | 63.6% | `2021-05-06..2021-07-14` (49d) |

### 4.3 Finer-Timing Check (`W=60`) on Big-6 & SW-L1 Sectors (`SW_ALL`)

| Index | Criterion (W=60) | Group | Persistent Days | Spells (Endpoint Span) |
| --- | --- | --- | ---: | --- |
| sh000001 | Down-Beta < 0 | Big-6 State Banks 六大行 | 120 | `2024-04-09..2024-10-08` (120d) |
| sh000001 | Down-Beta < 0 | Utilities 公用事业 (410000) | 75 | `2021-02-26..2021-06-17` (75d) |
| sh000001 | Down-Beta < 0 | Construction 建筑装饰 (620000) | 60 | `2021-02-24..2021-05-24` (60d) |
| sh000001 | Down-Beta < 0 | Social Svc 社会服务 (460000) | 48 | `2021-05-06..2021-06-10` (26d); `2021-06-18..2021-07-19` (22d) |
| sh000001 | Down-Beta < 0 | Media 传媒 (720000) | 46 | `2021-02-22..2021-04-27` (46d) |
| sh000001 | Down-Beta < 0 | Steel 钢铁 (230000) | 45 | `2021-03-05..2021-05-12` (45d) |
| sh000001 | Down-Beta < 0 | Textiles 纺织服饰 (350000) | 33 | `2021-02-10..2021-04-02` (33d) |
| sh000001 | Down-Beta < 0 | Defense 国防军工 (650000) | 26 | `2023-01-30..2023-03-06` (26d) |
| sh000001 | Down-Beta < 0 | Food & Bev 食品饮料 (340000) | 15 | `2021-11-29..2021-12-17` (15d) |
| sh000001 | Up-Share > 50% | Utilities 公用事业 (410000) | 94 | `2021-03-24..2021-06-22` (60d); `2023-06-26..2023-08-10` (34d) |
| sh000001 | Up-Share > 50% | Big-6 State Banks 六大行 | 68 | `2024-03-27..2024-05-22` (36d); `2024-05-29..2024-07-12` (32d) |
| sh000001 | Up-Share > 50% | Real Estate 房地产 (430000) | 32 | `2022-01-13..2022-03-04` (32d) |
| sh000300 | Down-Beta < 0 | Big-6 State Banks 六大行 | 124 | `2021-06-18..2021-07-08` (15d); `2024-04-22..2024-07-18` (60d); `2024-07-23..2024-10-08` (49d) |
| sh000300 | Down-Beta < 0 | Utilities 公用事业 (410000) | 83 | `2021-02-22..2021-06-23` (83d) |
| sh000300 | Down-Beta < 0 | Construction 建筑装饰 (620000) | 79 | `2021-02-18..2021-06-15` (79d) |
| sh000300 | Down-Beta < 0 | Steel 钢铁 (230000) | 75 | `2021-02-22..2021-06-10` (75d) |
| sh000300 | Down-Beta < 0 | Real Estate 房地产 (430000) | 58 | `2021-02-10..2021-04-02` (33d); `2021-12-20..2022-01-24` (25d) |
| sh000300 | Down-Beta < 0 | Environ (SW21) 环保 (760000) | 43 | `2023-09-13..2023-11-20` (43d) |
| sh000300 | Down-Beta < 0 | Textiles 纺织服饰 (350000) | 38 | `2021-02-03..2021-04-02` (38d) |
| sh000300 | Down-Beta < 0 | Media 传媒 (720000) | 36 | `2021-01-28..2021-03-25` (36d) |
| sh000300 | Down-Beta < 0 | Nonferrous 有色金属 (240000) | 35 | `2021-02-22..2021-04-12` (35d) |
| sh000300 | Down-Beta < 0 | Banks 银行 (480000) | 33 | `2024-08-14..2024-10-08` (33d) |
| sh000300 | Down-Beta < 0 | Retail 商贸零售 (450000) | 31 | `2021-02-22..2021-04-06` (31d) |
| sh000300 | Down-Beta < 0 | Machinery 机械设备 (640000) | 31 | `2021-02-22..2021-04-06` (31d) |
| sh000300 | Down-Beta < 0 | Agriculture 农林牧渔 (110000) | 30 | `2021-02-22..2021-04-02` (30d) |
| sh000300 | Down-Beta < 0 | Defense 国防军工 (650000) | 26 | `2023-01-30..2023-03-06` (26d) |
| sh000300 | Down-Beta < 0 | Computers 计算机 (710000) | 18 | `2021-02-04..2021-03-08` (18d) |
| sh000300 | Down-Beta < 0 | Autos 汽车 (280000) | 18 | `2023-01-30..2023-02-22` (18d) |
| sh000300 | Down-Beta < 0 | Social Svc 社会服务 (460000) | 17 | `2021-02-04..2021-03-05` (17d) |
| sh000300 | Down-Beta < 0 | Telecom 通信 (730000) | 15 | `2021-02-22..2021-03-12` (15d) |
| sh000300 | Up-Share > 50% | Utilities 公用事业 (410000) | 101 | `2021-03-11..2021-06-17` (66d); `2023-06-21..2023-08-10` (35d) |
| sh000300 | Up-Share > 50% | Big-6 State Banks 六大行 | 72 | `2023-09-18..2023-11-22` (42d); `2024-08-19..2024-10-08` (30d) |
| sh000300 | Up-Share > 50% | Oil&Petro (SW21) 石油石化 (750000) | 37 | `2023-02-28..2023-04-20` (37d) |
| sh000300 | Up-Share > 50% | Autos 汽车 (280000) | 33 | `2022-07-29..2022-09-14` (33d) |
| sh000300 | Up-Share > 50% | Steel 钢铁 (230000) | 31 | `2021-04-30..2021-06-17` (31d) |

### 4.4 Crowded Core (Top-10 by Trailing 60d Turnover) vs Rest of Sector (2019–2024 vs 2022–2024)

To directly evaluate whether high-turnover "crowded core" stocks inside each sector behave differently from smaller/less-traded peers on index down-days, the table below compares `SW_CORE` minus `SW_REST` across SSE (`sh000001`) at `W=120` (sorted by 2022–2024 `down_beta` gap ascending — most defensive Core relative to Rest at top):

| SW-L1 Sector | Core Down-β (22–24) | Rest Down-β (22–24) | Core − Rest Δβ | Core Up-Share | Rest Up-Share | ΔUp-Share | ΔExcess (<-1%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Healthcare 医药生物 (370000) | 0.972 | 1.425 | -0.453 | 13.6% | 9.3% | +4.3 pp | +0.22 pp |
| Power Equip 电力设备 (630000) | 1.043 | 1.461 | -0.419 | 9.0% | 6.9% | +2.0 pp | +0.14 pp |
| Computers 计算机 (710000) | 1.219 | 1.574 | -0.355 | 10.5% | 8.6% | +1.9 pp | +0.05 pp |
| Utilities 公用事业 (410000) | 1.016 | 1.365 | -0.349 | 16.9% | 13.0% | +3.9 pp | +0.39 pp |
| Oil&Petro (SW21) 石油石化 (750000) | 1.233 | 1.526 | -0.293 | 8.2% | 12.4% | -4.3 pp | +0.20 pp |
| Coal (SW21) 煤炭 (740000) | 1.147 | 1.422 | -0.275 | 20.4% | 9.0% | +11.3 pp | +0.39 pp |
| Telecom 通信 (730000) | 1.351 | 1.600 | -0.249 | 8.7% | 5.8% | +2.8 pp | +0.34 pp |
| Electronics 电子 (270000) | 1.304 | 1.543 | -0.240 | 12.7% | 8.7% | +3.9 pp | +0.16 pp |
| Beauty (SW21) 美容护理 (770000) | 1.245 | 1.476 | -0.230 | 9.7% | 7.1% | +2.6 pp | +0.07 pp |
| Chemicals 基础化工 (220000) | 1.264 | 1.494 | -0.230 | 4.9% | 4.2% | +0.7 pp | -0.23 pp |
| Food & Bev 食品饮料 (340000) | 1.112 | 1.338 | -0.225 | 14.1% | 3.9% | +10.2 pp | +0.00 pp |
| Machinery 机械设备 (640000) | 1.302 | 1.517 | -0.215 | 9.1% | 8.7% | +0.5 pp | -0.14 pp |
| Appliances 家用电器 (330000) | 1.167 | 1.377 | -0.211 | 10.4% | 5.5% | +4.9 pp | +0.00 pp |
| Nonferrous 有色金属 (240000) | 1.427 | 1.608 | -0.181 | 4.1% | 2.0% | +2.1 pp | -0.17 pp |
| Autos 汽车 (280000) | 1.260 | 1.435 | -0.175 | 7.6% | 9.1% | -1.5 pp | -0.24 pp |
| Construction 建筑装饰 (620000) | 1.288 | 1.462 | -0.174 | 8.5% | 4.9% | +3.6 pp | -0.07 pp |
| Steel 钢铁 (230000) | 1.330 | 1.498 | -0.168 | 1.9% | 4.4% | -2.5 pp | -0.10 pp |
| Transport 交通运输 (420000) | 1.210 | 1.363 | -0.153 | 5.4% | 6.6% | -1.2 pp | +0.02 pp |
| Defense 国防军工 (650000) | 1.182 | 1.334 | -0.152 | 8.8% | 9.5% | -0.7 pp | +0.06 pp |
| Banks 银行 (480000) | 0.583 | 0.707 | -0.125 | 24.6% | 16.7% | +7.8 pp | +0.20 pp |
| Agriculture 农林牧渔 (110000) | 1.234 | 1.353 | -0.119 | 10.5% | 9.9% | +0.6 pp | -0.06 pp |
| Build Mat 建筑材料 (610000) | 1.338 | 1.454 | -0.116 | 6.5% | 1.1% | +5.4 pp | -0.14 pp |
| Real Estate 房地产 (430000) | 1.271 | 1.359 | -0.088 | 13.4% | 9.1% | +4.3 pp | -0.14 pp |
| Environ (SW21) 环保 (760000) | 1.334 | 1.420 | -0.087 | 10.5% | 10.1% | +0.5 pp | -0.36 pp |
| Non-Bank Fin 非银金融 (490000) | 1.118 | 1.130 | -0.012 | 3.5% | 4.2% | -0.7 pp | -0.13 pp |
| Social Svc 社会服务 (460000) | 1.457 | 1.430 | +0.027 | 11.9% | 9.4% | +2.5 pp | -0.33 pp |
| Light Mfg 轻工制造 (360000) | 1.516 | 1.446 | +0.070 | 8.6% | 2.0% | +6.6 pp | -0.43 pp |
| Retail 商贸零售 (450000) | 1.557 | 1.411 | +0.146 | 4.9% | 7.2% | -2.3 pp | -0.65 pp |
| Media 传媒 (720000) | 1.808 | 1.629 | +0.179 | 9.9% | 7.3% | +2.6 pp | -0.45 pp |
| Conglom 综合 (510000) | 1.527 | 1.325 | +0.202 | 9.4% | 13.5% | -4.1 pp | -0.47 pp |
| Textiles 纺织服饰 (350000) | 1.601 | 1.394 | +0.206 | 10.1% | 7.8% | +2.3 pp | -0.34 pp |
| Mining (SW14) 采掘 (210000) | N/A | N/A | N/A | N/A | N/A | N/A pp | N/A pp |

## 5. Persistence Test: Does Past Role `[t-W, t-1]` Predict Future Role `[t, t+20]`?

On every trading day `t` in `2019-01-01..2024-12-31` (with `t+20 <= 2024-12-31`), we compute the cross-sectional Spearman rank correlation $\rho_t$ between each group's strictly causal role over `[t-W, t-1]` and its non-overlapping future role over `[t, t+20]` (21 trading days). Because consecutive target windows overlap by 20 days (and predictor windows overlap by `W-1` days), we report **Newey-West HAC `t`-statistics** at both `L = 20` (target overlap) and `L = max(20, W)` (predictor+target overlap), plus a strictly **non-overlapping 21-trading-day block** check.

### 5.1 Persistence Table — SSE Composite (sh000001) (Primary Universe: `sw_all`, 28–31 Sectors)

| Metric | W | Valid Days | Mean ρ | Med ρ | % Pos | HAC t (L=20) | HAC t (L=max(20,W)) | Non-Overlap 21d | 19–21 Mean ρ | 22–24 Mean ρ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| up_beta | 20 | 1436 | +0.128 | +0.140 | 65.9% | +4.96 | +4.96 | +0.105 (t=+2.95, n=69) | +0.138 | +0.118 |
| up_beta | 60 | 1436 | +0.192 | +0.215 | 73.0% | +7.05 | +5.28 | +0.195 (t=+5.73, n=69) | +0.231 | +0.151 |
| up_beta | 120 | 1400 | +0.209 | +0.242 | 74.1% | +7.44 | +5.10 | +0.226 (t=+6.68, n=67) | +0.252 | +0.166 |
| down_beta | 20 | 1433 | +0.080 | +0.066 | 59.3% | +3.63 | +3.63 | +0.076 (t=+2.42, n=67) | +0.121 | +0.037 |
| down_beta | 60 | 1435 | +0.132 | +0.126 | 62.5% | +4.39 | +3.54 | +0.109 (t=+2.93, n=68) | +0.224 | +0.038 |
| down_beta | 120 | 1399 | +0.146 | +0.133 | 66.7% | +5.30 | +3.45 | +0.145 (t=+4.53, n=66) | +0.229 | +0.064 |
| downside_capture | 20 | 1433 | +0.148 | +0.175 | 71.0% | +5.77 | +5.77 | +0.114 (t=+2.96, n=67) | +0.151 | +0.144 |
| downside_capture | 60 | 1435 | +0.204 | +0.225 | 76.7% | +7.57 | +6.07 | +0.187 (t=+5.10, n=68) | +0.188 | +0.220 |
| downside_capture | 120 | 1399 | +0.246 | +0.261 | 81.2% | +9.19 | +5.87 | +0.225 (t=+6.39, n=66) | +0.241 | +0.251 |
| down_day_up_share | 20 | 769 | +0.065 | +0.057 | 53.4% | +2.69 | +2.69 | +0.041 (t=+1.34, n=35) | +0.038 | +0.103 |
| down_day_up_share | 60 | 1032 | +0.076 | +0.042 | 55.0% | +3.08 | +2.79 | +0.063 (t=+2.07, n=49) | +0.066 | +0.086 |
| down_day_up_share | 120 | 1050 | +0.110 | +0.102 | 64.5% | +4.09 | +3.11 | +0.105 (t=+3.21, n=49) | +0.072 | +0.149 |
| down_day_excess_ret | 20 | 1201 | +0.152 | +0.143 | 65.3% | +4.81 | +4.81 | +0.152 (t=+3.68, n=57) | +0.181 | +0.119 |
| down_day_excess_ret | 60 | 1283 | +0.222 | +0.253 | 73.5% | +7.29 | +5.77 | +0.215 (t=+5.38, n=61) | +0.267 | +0.172 |
| down_day_excess_ret | 120 | 1284 | +0.283 | +0.309 | 81.4% | +9.15 | +6.36 | +0.292 (t=+7.76, n=61) | +0.326 | +0.237 |

### 5.2 Persistence Table — CSI 300 (sh000300) (Primary Universe: `sw_all`, 28–31 Sectors)

| Metric | W | Valid Days | Mean ρ | Med ρ | % Pos | HAC t (L=20) | HAC t (L=max(20,W)) | Non-Overlap 21d | 19–21 Mean ρ | 22–24 Mean ρ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| up_beta | 20 | 1435 | +0.109 | +0.135 | 66.3% | +4.51 | +4.51 | +0.082 (t=+2.09, n=69) | +0.152 | +0.063 |
| up_beta | 60 | 1436 | +0.194 | +0.209 | 77.2% | +8.28 | +7.39 | +0.164 (t=+5.00, n=69) | +0.250 | +0.136 |
| up_beta | 120 | 1400 | +0.221 | +0.235 | 78.9% | +9.98 | +8.05 | +0.208 (t=+7.21, n=67) | +0.266 | +0.177 |
| down_beta | 20 | 1419 | +0.093 | +0.081 | 61.2% | +3.89 | +3.89 | +0.097 (t=+2.79, n=69) | +0.104 | +0.082 |
| down_beta | 60 | 1430 | +0.087 | +0.074 | 60.5% | +3.16 | +2.82 | +0.091 (t=+2.57, n=69) | +0.150 | +0.023 |
| down_beta | 120 | 1394 | +0.128 | +0.154 | 69.0% | +5.24 | +4.85 | +0.145 (t=+5.06, n=67) | +0.165 | +0.092 |
| downside_capture | 20 | 1419 | +0.159 | +0.170 | 70.4% | +5.93 | +5.93 | +0.108 (t=+2.96, n=69) | +0.171 | +0.146 |
| downside_capture | 60 | 1430 | +0.213 | +0.213 | 76.5% | +7.92 | +6.35 | +0.194 (t=+5.59, n=69) | +0.220 | +0.206 |
| downside_capture | 120 | 1394 | +0.259 | +0.270 | 84.1% | +10.16 | +8.54 | +0.243 (t=+7.27, n=67) | +0.261 | +0.256 |
| down_day_up_share | 20 | 1122 | +0.086 | +0.091 | 60.5% | +3.79 | +3.79 | +0.102 (t=+2.86, n=47) | +0.075 | +0.098 |
| down_day_up_share | 60 | 1282 | +0.080 | +0.055 | 62.0% | +3.37 | +2.79 | +0.088 (t=+3.00, n=58) | +0.093 | +0.065 |
| down_day_up_share | 120 | 1258 | +0.093 | +0.092 | 63.9% | +3.94 | +4.05 | +0.108 (t=+3.81, n=57) | +0.116 | +0.070 |
| down_day_excess_ret | 20 | 1312 | +0.119 | +0.106 | 66.5% | +4.43 | +4.43 | +0.114 (t=+3.01, n=60) | +0.127 | +0.110 |
| down_day_excess_ret | 60 | 1373 | +0.188 | +0.193 | 75.4% | +7.61 | +6.66 | +0.184 (t=+5.56, n=64) | +0.178 | +0.199 |
| down_day_excess_ret | 120 | 1343 | +0.266 | +0.273 | 83.5% | +10.74 | +9.15 | +0.280 (t=+8.59, n=63) | +0.233 | +0.301 |

### 5.3 Persistence Across Sub-Group Universes (`sw_core`, `sw_rest`, `core_and_rest` — `W=120`)

| Index | Metric (W=120) | SW-L1 Full (`sw_all`) | Core Top-10 (`sw_core`) | Rest (`sw_rest`) | Core + Rest (62 groups) |
| --- | --- | ---: | ---: | ---: | ---: |
| sh000001 | up_beta | +0.209 (t20=+7.44) | +0.190 (t20=+7.80) | +0.226 (t20=+7.89) | +0.236 (t20=+9.71) |
| sh000001 | down_beta | +0.146 (t20=+5.30) | +0.160 (t20=+7.23) | +0.148 (t20=+5.29) | +0.180 (t20=+7.06) |
| sh000001 | downside_capture | +0.246 (t20=+9.19) | +0.213 (t20=+8.12) | +0.263 (t20=+9.74) | +0.346 (t20=+17.13) |
| sh000001 | down_day_up_share | +0.110 (t20=+4.09) | +0.130 (t20=+5.60) | +0.095 (t20=+3.66) | +0.114 (t20=+5.82) |
| sh000001 | down_day_excess_ret | +0.283 (t20=+9.15) | +0.246 (t20=+9.22) | +0.304 (t20=+9.86) | +0.310 (t20=+11.38) |
| sh000300 | up_beta | +0.221 (t20=+9.98) | +0.230 (t20=+10.17) | +0.232 (t20=+10.10) | +0.272 (t20=+13.56) |
| sh000300 | down_beta | +0.128 (t20=+5.24) | +0.135 (t20=+5.70) | +0.134 (t20=+5.35) | +0.153 (t20=+6.13) |
| sh000300 | downside_capture | +0.259 (t20=+10.16) | +0.271 (t20=+11.71) | +0.270 (t20=+10.22) | +0.410 (t20=+22.28) |
| sh000300 | down_day_up_share | +0.093 (t20=+3.94) | +0.114 (t20=+6.20) | +0.098 (t20=+4.22) | +0.109 (t20=+6.04) |
| sh000300 | down_day_excess_ret | +0.266 (t20=+10.74) | +0.214 (t20=+8.88) | +0.280 (t20=+11.31) | +0.319 (t20=+14.75) |

## 6. Plain Descriptive Conclusions

- **Big-6 State Banks sanity check (PASS):** On SSE (`sh000001`) `< -1%` days across 2020–2024, the six big state banks averaged `+1.17 pp` excess return over SSE, with annual down-day up-share rising monotonically from `6.1%` (2020) to `44.4%` (2024), and annual `down_beta` falling from `0.51` (2020) to `0.36` (2024). A similar shift appears relative to CSI 300 (`sh000300`, 2024 up-share `43.3%`, 2024 `down_beta = 0.35`).
- **Low downside sensitivity (`W=120 down_beta < 0.5` vs SSE):** The longest persistent spells among Big-6 and SW-L1 sectors occurred in Big-6 State Banks 六大行 (836d), Construction 建筑装饰 (620000) (137d), Textiles 纺织服饰 (350000) (134d), Social Svc 社会服务 (460000) (131d), Utilities 公用事业 (410000) (128d), Conglom 综合 (510000) (126d).
- **Negative down-beta (`W=120 down_beta < 0` vs SSE, `>=20d` contiguous):** Observed persistently in Utilities 公用事业 (410000) (94d), Utilities 公用事业 Rest (94d), Steel 钢铁 Rest (66d), Big-6 State Banks 六大行 (63d), Banks 银行 Core-10 (61d), Construction 建筑装饰 Rest (61d).
- **Majority positive on severe down-days (`W=120 down_day_up_share > 50%` vs SSE, `>=40d` contiguous):** Observed persistently in Big-6 State Banks 六大行 (70d), Banks 银行 Core-10 (58d), Utilities 公用事业 (410000) (42d), Utilities 公用事业 Rest (42d).
- **Crowded Core (Top-10) vs Rest (2022–2024 vs SSE, `W=120`):** In `25/31` SW-L1 sectors, the top-10 trailing-turnover core had a lower mean `down_beta` than the rest of the sector (median Core − Rest gap `-0.174`). Largest defensive Core − Rest gaps: Healthcare 医药生物 (370000) (-0.45), Power Equip 电力设备 (630000) (-0.42), Computers 计算机 (710000) (-0.36).
- **Cross-sectional role persistence (`[t-120, t-1]` → `[t, t+20]`, `sw_all` vs SSE):** `up_beta`: ρ=+0.209 (t20=+7.44); `down_beta`: ρ=+0.146 (t20=+5.30); `downside_capture`: ρ=+0.246 (t20=+9.19); `down_day_up_share`: ρ=+0.110 (t20=+4.09); `down_day_excess_ret`: ρ=+0.283 (t20=+9.15). Across windows `W in {20, 60, 120}`, longer lookback windows (`W=60, 120`) generally yield higher out-of-sample rank correlation for downside role measures than `W=20`.

## 7. Artifacts Index

- Code: `D:\quant\research_reframe\l7\roles\` (`config.py`, `data_loader.py`, `metrics.py`, `plot_heatmaps.py`, `report.py`, `run_roles.py`, `test_roles.py`).
- Tabular results: `results/sanity_big6_annual.csv`, `results/sanity_big6_individual.csv`, `results/distinctive_spells.csv`, `results/distinctive_group_summary.csv`, `results/persistence_table.csv`, `results/core_vs_rest_summary.csv`, `results/roles_summary.json`.
- Figures: `figures/*.png` (22 PNG figures covering all 5 measures × 2 indices, W=60 comparisons, Core-10 heatmaps, Core−Rest divergence, and multi-window trajectories).

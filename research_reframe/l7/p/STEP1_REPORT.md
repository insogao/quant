# L7 Module P — Step 1 Descriptive Go/No-Go Report (2011–2021)

- **Run timestamp (UTC):** `2026-12-03 07:01:00`
- **Binding spec:** `L7_DESIGN_v0.1.md` (Module P) as amended by `L7_SYNTHESIS_v1.0.md` Rulings 5, 7, 8
- **Data window (hard-asserted):** `2011-01-04` .. `2021-12-31` (`2,675` trading days, `4,755` canonical A-share symbols; **zero data `>= 2022-01-01`, `>= 2025-01-01`, or `>= 2026-10-01` read**)
- **Compute / memory:** CPU only, `44.9s`, peak RSS `4.729 GiB` (cap `<= 5.00 GiB`), `code_sha256=60d825d8d534`
- **Pre-registered verdict (Ruling 5, primary `ex_open_limit`, overlap-covering HAC lag=25):** **`GO`** (Market level passing: `3/5` `['P1', 'P3', 'P6']`; SW-L1 Industry level passing: `1/5` `['P3']`; Union: `3/5` `['P1', 'P3', 'P6']`)

## 1. Pre-Registered Pattern, Payoff, and Lag Definitions (Frozen Before Running)

All pattern triggers are evaluated strictly causally at trading day `t` close on tradable, non-suspect A-share rows (`is_tradable == True`, `suspect_action == False`). **Suspended rows have strictly NULL OHLCV, returns, and labels — never zero return, no forward-fill, no interpolation — and never trigger any pattern.**

| Pattern | Status | Exact Causal Definition at Day `t` Close |
|---|---|---|
| **P1** | Active | **Run-up then shrink-volume pullback:** Contiguous tradable sessions `[t-5..t]` (zero halts in `t-5..t`, zero `suspect_action` in `t-4..t`); `ret_1d > 0` on `>= 2` of `{t-3, t-2, t-1}`; `ret_1d(t) < 0`; and `amount(t) < mean(amount(t-5..t-1))`. |
| **P2** | Active | **5-day loser (short-term reversal):** Valid contiguous 5-day adjusted return `ret_5d(i, t) = adj_close(t)/adj_close(t-5) - 1` (all 6 sessions `t-5..t` tradable, zero `suspect_action` in `t-4..t`) in the bottom decile cross-sectionally on day `t`: `rank_asc(ret_5d) / N_valid(t) <= 0.10` (`N_valid(t) >= 100`). |
| **P3** | Active | **Close at a 60-day high:** Tradable on day `t`, `suspect_action(t) == False`, at least 60 tradable observations up to and including `t` (suspensions excluded from count), and `adj_close(i, t) >= max(previous 59 tradable adj_close)`. |
| **P4** | **DROPPED** | Dropped per `L7_SYNTHESIS_v1.0.md` Ruling 5 (limit-up previous day; S4 saw test-year data). |
| **P5** | Active | **Gap-down open recovered by close:** Contiguous tradable sessions `t-1` and `t` (`suspect_action == False`), `overnight(i, t) = adj_open(t)/adj_close(t-1) - 1 <= -1.0%` AND `ret_1d(i, t) = adj_close(t)/adj_close(t-1) - 1 >= 0.0%`. |
| **P6** | Active | **Industry leader:** Non-NULL PIT `sw_l1`, valid contiguous `ret_5d(i, t)`, within a `(date=t, sw_l1)` peer group of `>= 20` valid stocks, in top 5%: `rank_desc(ret_5d) <= ceil(0.05 * N_ind_valid)`. |
| **IND_MOM_20D** | Baseline | **Plain SW-L1 industry momentum (Ruling 5):** Trailing 20-day compounded equal-weight SW-L1 industry return over `[t-19..t]` (strictly within the same SW taxonomy era, `>= 5` valid stocks/day) predicting day-`t` SW-L1 mean `hold_resid5` (`>= 5` valid stocks). |

### Payoff, Embargo, and Inference Specification

- **Payoff (`hold_resid5`):** Exact `dataset.py:114-120` label: `hold_exec5(i, s) = adj_open(i, s+6) / adj_open(i, s+1) - 1`, requiring all 6 forward sessions `s+1..s+6` contiguous, tradable (no suspensions), and free of `suspect_action`; `hold_resid5(i, s) = hold_exec5(i, s) - mean_j(hold_exec5(j, s))`. Computed strictly within `<= 2021-12-31` (final 6 days of 2021 have strictly NULL `hold_resid5`, zero 2022 price access).
- **Execution universe:** Primary = `ex_open_limit` (excludes triggers whose `s+1` open is locked at the board or possible-5%-ST upper limit, matching `execution_v2.py` and Ruling 7; known at `s+1` open, so strictly causal for `s <= t-6`). Secondary sensitivity = `all` (unfiltered valid `hold_resid5`).
- **Exact trailing lag (`t-25..t-6`):** For each day `t` (in market `day_id` units), `TP_k(t)` is the trigger-weighted mean `hold_resid5` of eligible pattern-`k` triggers on days `s ∈ [t-25, t-6]`. Every trigger in `[t-25, t-6]` has `label_end = s + 6 <= t`, so its payoff is 100% realised by day `t` open (verified by `test_step1_causality.py`). Minimum trailing trigger count: `10` at market level, `10` at SW-L1 industry × pattern cell level.
- **Persistence statistic & HAC lags:** Pooled Spearman rank correlation `rho` over days (OLS on standardized ranks), with calendar-indexed Newey-West (market level) / Driscoll-Kraay panel HAC (industry level, aggregating moment scores across industries within each day `t` before Bartlett-kernel autocovariances across calendar days). Primary lag `L = 25` covers the full 20-day trailing window + 5-day forward holding overlap; `L = 6` (forward-return-only overlap) and `L = 30` are reported alongside, plus daily cross-sectional mean industry Spearman IC (`CS-IC`) for industry tests.

## 2. Data Hygiene & SW-L1 Taxonomy Audit (2011–2021)

- **Total symbol × calendar rows:** `8,246,038` (`7,875,081` tradable + `370,957` explicit NULL suspended rows).
- **Valid `hold_resid5` rows:** `7,694,993` (`all`), `7,659,454` (`ex_open_limit`, `99.54%`).
- **`panel.parquet` (2020–2021) cleaning:** `0` B-shares (`200/201/900`, asserted across full 2011–2021), `14,193` pre-2021-11-15 BSE rows dropped, `301` re-coded duplicate rows dropped (`300114.XSHE`), `4,619` zero-volume placeholder bars converted to explicit NULL suspended rows.
- **PIT SW-L1 coverage:** `1,155` tradable rows (`0.0147%`) have NULL PIT `sw_l1` (short post-IPO lag; excluded from P6 and industry tests, never pooled).
- **SW-L1 taxonomy eras (Ruling 8):**
  - `SW2003`: `2011-01-04` .. `2014-02-20` (23 active codes; 6 retired/split codes flagged: `250000, 260000, 310000, 320000, 440000, 470000`).
  - `SW2014`: `2014-02-21` .. `2021-07-29` (28 active codes; 27 retain 1-to-1 code identity into SW2021; `210000` retired/split on `2021-07-30`, `410000` had partial spin-off `760000`).
  - `SW2021`: `2021-07-30` .. `2021-12-31` (31 active codes; ~5 months inside the 2011–2021 window).
  - **Boundary isolation:** All industry-level trailing windows (`TP_{k,g}(t)` and `IND_MOM_20D`) are computed strictly within the same SW taxonomy era as day `t` (zero cross-boundary aggregation across `2014-02-21` or `2021-07-30`).

## 3. Trigger Counts per Year (2011–2021)

Counts below show triggers with valid `hold_resid5` on `ex_open_limit` (primary), with `all` (unfiltered valid `hold_resid5`) in parentheses.

| Year | Days | Tradable Stock-Days | P1 (`ex` / `all`) | P2 (`ex` / `all`) | P3 (`ex` / `all`) | P5 (`ex` / `all`) | P6 (`ex` / `all`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | 244 | 511,455 | 65,455 (65,469) | 42,533 (42,546) | 8,060 (8,090) | 22,856 (22,874) | 23,442 (23,484) |
| 2012 | 243 | 565,675 | 80,100 (80,134) | 51,168 (51,197) | 17,558 (17,701) | 21,422 (21,450) | 27,421 (27,614) |
| 2013 | 238 | 564,168 | 87,964 (88,010) | 54,662 (54,690) | 38,630 (39,116) | 20,554 (20,580) | 29,212 (29,473) |
| 2014 | 245 | 569,948 | 85,996 (86,018) | 54,588 (54,603) | 55,271 (56,043) | 14,826 (14,844) | 29,179 (29,601) |
| 2015 | 244 | 569,698 | 85,965 (86,048) | 52,679 (52,803) | 59,592 (61,861) | 42,286 (42,488) | 26,675 (28,831) |
| 2016 | 244 | 641,546 | 105,405 (105,459) | 61,786 (61,821) | 28,064 (28,328) | 30,003 (30,042) | 31,533 (33,441) |
| 2017 | 244 | 743,239 | 111,545 (111,577) | 72,099 (72,133) | 27,280 (27,481) | 18,113 (18,144) | 36,865 (38,788) |
| 2018 | 243 | 816,988 | 122,507 (122,614) | 80,010 (80,114) | 18,208 (18,619) | 39,704 (39,849) | 42,122 (43,175) |
| 2019 | 244 | 884,867 | 127,863 (127,979) | 87,266 (87,424) | 54,706 (56,074) | 30,120 (30,283) | 45,510 (47,171) |
| 2020 | 243 | 945,962 | 138,230 (138,357) | 93,245 (93,393) | 58,688 (60,206) | 40,108 (40,317) | 47,857 (49,702) |
| 2021 | 243 | 1,061,535 | 152,430 (152,525) | 102,225 (102,357) | 56,073 (57,384) | 39,004 (39,155) | 52,780 (54,192) |
| **Total** | **2,675** | **7,875,081** | **1,163,460** (1,164,190) | **752,261** (753,081) | **422,130** (430,903) | **318,996** (320,026) | **392,596** (405,472) |

## 4. Mean Forward Payoff (`hold_resid5`, bps) per Pattern per Year (2011–2021)

Values are mean `hold_resid5` in basis points (`100 bps = 1.00%`) over `ex_open_limit` triggers (`all` shown in the pooled footer).

| Year | P1 (bps) | P2 (bps) | P3 (bps) | P5 (bps) | P6 (bps) |
|---:|---:|---:|---:|---:|---:|
| 2011 | +10.6 | +5.9 | -48.9 | -18.5 | -48.9 |
| 2012 | +6.3 | +22.2 | -59.0 | -35.0 | -80.0 |
| 2013 | +4.9 | +33.1 | -47.9 | -17.2 | -65.3 |
| 2014 | +9.2 | +11.2 | -14.3 | -41.3 | -70.6 |
| 2015 | -4.4 | -25.2 | -108.1 | -81.5 | -134.5 |
| 2016 | -14.5 | -13.4 | -74.7 | -45.1 | -126.7 |
| 2017 | -12.9 | -36.1 | -35.4 | -96.2 | -75.0 |
| 2018 | +10.3 | -6.5 | -73.0 | -35.8 | -113.8 |
| 2019 | +6.0 | -19.6 | -71.2 | -62.3 | -96.5 |
| 2020 | +7.7 | -23.6 | -24.8 | -41.1 | -54.7 |
| 2021 | -0.3 | -8.0 | -27.7 | -53.0 | -59.1 |
| **Pooled (`ex_open_limit`)** | **+1.8** | **-8.2** | **-51.7** | **-49.2** | **-83.0** |
| Pooled (`all`) | +1.9 | -7.9 | -37.3 | -48.9 | -30.2 |

## 5. Persistence Table: `TP_k(t)` (`[t-25, t-6]`) Predicting Day-`t` Payoff (2011–2021)

### 5.1 Primary Universe (`ex_open_limit`)

| Series | Level | Obs (Days) | Pooled Spearman `rho` | HAC `t` (`L=25`) | `p` (2-sided, `L=25`) | HAC `t` (`L=6`) | HAC `t` (`L=30`) | CS-IC (`L=25` `t`) | Gate (`rho>0 & t25>2`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **P1** | Market | 2,625 (2,625) | +0.0905 | +3.51 | 0.0005 | +3.96 | +3.42 | — | PASS |
| **P2** | Market | 2,644 (2,644) | +0.0425 | +1.23 | 0.2199 | +1.26 | +1.22 | — | FAIL |
| **P3** | Market | 2,593 (2,593) | +0.0975 | +3.01 | 0.0026 | +3.00 | +3.03 | — | PASS |
| **P5** | Market | 2,643 (2,643) | +0.0192 | +0.70 | 0.4809 | +0.73 | +0.70 | — | FAIL |
| **P6** | Market | 2,644 (2,644) | +0.0845 | +2.48 | 0.0131 | +2.59 | +2.50 | — | PASS |
| **P1** | SW-L1 Ind (`>=10` trig) | 62,845 (2,575) | +0.0021 | +0.19 | 0.8513 | +0.21 | +0.19 | -0.0023 (-0.22) | FAIL |
| **P2** | SW-L1 Ind (`>=10` trig) | 65,635 (2,594) | +0.0130 | +1.22 | 0.2226 | +1.29 | +1.22 | +0.0111 (+1.19) | FAIL |
| **P3** | SW-L1 Ind (`>=10` trig) | 48,535 (2,516) | +0.0188 | +2.12 | 0.0340 | +2.18 | +2.15 | +0.0122 (+1.43) | PASS |
| **P5** | SW-L1 Ind (`>=10` trig) | 49,864 (2,593) | -0.0031 | -0.42 | 0.6773 | -0.44 | -0.42 | -0.0036 (-0.49) | FAIL |
| **P6** | SW-L1 Ind (`>=10` trig) | 68,392 (2,594) | +0.0137 | +1.61 | 0.1082 | +1.69 | +1.60 | -0.0048 (-0.61) | FAIL |
| **IND_MOM_20D** | SW-L1 Baseline | 69,665 (2,611) | -0.0008 | -0.07 | 0.9475 | -0.08 | -0.07 | +0.0171 (+1.21) | Baseline |

### 5.2 Sensitivity Checks (`all` Universe & Market Equal-Day-Weighted `TP_k`)

| Series | Market `all` `rho` (`t25` / `t6`) | Industry `all` `rho` (`t25` / `t6`) | Market `ex` Day-Weighted `TP` `rho` (`t25`) |
|---|---:|---:|---:|
| **P1** | +0.0900 (+3.48 / +3.94) | +0.0018 (+0.16 / +0.18) | +0.0934 (+3.61) |
| **P2** | +0.0393 (+1.14 / +1.17) | +0.0126 (+1.19 / +1.25) | +0.0404 (+1.16) |
| **P3** | +0.0659 (+1.85 / +2.01) | +0.0224 (+2.57 / +2.63) | +0.1012 (+3.22) |
| **P5** | +0.0158 (+0.58 / +0.60) | -0.0038 (-0.51 / -0.54) | +0.0362 (+1.26) |
| **P6** | +0.2842 (+6.44 / +8.27) | +0.0451 (+3.83 / +4.87) | +0.0873 (+2.56) |
| **IND_MOM_20D** | — | +0.0190 (+1.98 / +2.24) | — |

## 6. By-Era Split (`SW2003`, `SW2014`, `SW2021`) & SW2021 Mapping Audit

All industry statistics are reported separately for each Shenwan taxonomy era per `L7_SYNTHESIS_v1.0.md` Ruling 8 (`ex_open_limit` primary, overlap-covering HAC `L=25`).

### 6.1 Market Level by Era

| Pattern | `SW2003` (2011-01..2014-02) `rho` (`t25`, days) | `SW2014` (2014-02..2021-07) `rho` (`t25`, days) | `SW2021` (2021-07..2021-12) `rho` (`t25`, days) |
|---|---:|---:|---:|
| **P1** | +0.0039 (+0.13, 725d) | +0.1249 (+3.90, 1,802d) | -0.2015 (-3.67, 98d) |
| **P2** | -0.0008 (-0.01, 731d) | -0.0173 (-0.42, 1,815d) | +0.0609 (+0.68, 98d) |
| **P3** | +0.1190 (+2.56, 689d) | +0.1010 (+2.49, 1,806d) | -0.1246 (-0.70, 98d) |
| **P5** | -0.0699 (-1.18, 730d) | -0.0117 (-0.41, 1,815d) | +0.0426 (+0.36, 98d) |
| **P6** | +0.0626 (+1.34, 731d) | +0.0844 (+1.95, 1,815d) | -0.0691 (-0.41, 98d) |

### 6.2 SW-L1 Industry Level by Era (Zero Cross-Era Straddling)

| Series | `SW2003` `rho` (`t25`, cells/days) | `SW2014` `rho` (`t25`, cells/days) | `SW2021` `rho` (`t25`, cells/days) |
|---|---:|---:|---:|
| **P1** | +0.0297 (+1.25, 15,031/725d) | -0.0022 (-0.18, 45,602/1,777d) | -0.0722 (-1.00, 2,212/73d) |
| **P2** | +0.0329 (+1.47, 16,051/731d) | -0.0016 (-0.13, 47,454/1,790d) | -0.0313 (-0.47, 2,130/73d) |
| **P3** | +0.0276 (+1.56, 10,299/687d) | +0.0179 (+1.76, 36,344/1,756d) | -0.0118 (-0.23, 1,892/73d) |
| **P5** | -0.0025 (-0.21, 11,930/730d) | -0.0134 (-1.49, 36,128/1,790d) | +0.0122 (+0.26, 1,806/73d) |
| **P6** | +0.0159 (+1.09, 16,791/731d) | +0.0132 (+1.37, 49,338/1,790d) | -0.0858 (-1.76, 2,263/73d) |
| **IND_MOM_20D** | +0.0346 (+1.41, 16,928/736d) | -0.0122 (-0.95, 50,288/1,796d) | +0.0787 (+1.11, 2,449/79d) |

### 6.3 SW2021 1-to-1 Mapped Codes vs Flagged Split/Retired Codes (Industry Level, `ex_open_limit`)

| Series | 1-to-1 SW2021 Codes `rho` (`t25`, cells) | Flagged Split/Retired/Spinoff Codes `rho` (`t25`, cells) |
|---|---:|---:|
| **P1** | +0.0019 (+0.17, 54,234) | +0.0031 (+0.12, 8,611) |
| **P2** | +0.0062 (+0.57, 56,495) | +0.0530 (+2.36, 9,140) |
| **P3** | +0.0193 (+2.09, 42,303) | +0.0143 (+0.69, 6,232) |
| **P5** | -0.0038 (-0.47, 42,979) | -0.0017 (-0.10, 6,885) |
| **P6** | +0.0157 (+1.74, 58,898) | -0.0033 (-0.16, 9,494) |
| **IND_MOM_20D** | +0.0020 (+0.17, 60,106) | -0.0165 (-0.62, 9,559) |

## 7. Pre-Registered Go/No-Go Verdict (Ruling 5)

- **Pre-registered stop rule (`L7_SYNTHESIS_v1.0.md` Ruling 5):** CONTINUE to Module P Step 2 **only if** at least **2** of the 5 patterns (`P1, P2, P3, P5, P6`) show pooled rank correlation `> 0` with HAC `t > 2` on 2011–2021 data.
- **Primary (`ex_open_limit`, overlap-covering HAC `L=25`):**
  - Market level: `3/5` passing (`['P1', 'P3', 'P6']`) -> **GO**
  - SW-L1 Industry level: `1/5` passing (`['P3']`) -> **STOP**
  - Combined (either level): `3/5` passing (`['P1', 'P3', 'P6']`) -> **GO**
- **Sensitivity (`ex_open_limit`, forward-only HAC `L=6`):** Market `3/5` (`['P1', 'P3', 'P6']`), Industry `1/5` (`['P3']`) -> **GO**.
- **Sensitivity (`all` universe, HAC `L=25`):** Market `2/5` (`['P1', 'P6']`), Industry `2/5` (`['P3', 'P6']`) -> **GO**.

### Key Diagnostic Takeaways for Step 2

1. **Market-level regime persistence drives the GO result (`3/5`: `P1`, `P3`, `P6`):** At the market level on `ex_open_limit`, `P1` (`+0.0905`, `t=+3.51`), `P3` (`+0.0975`, `t=+3.01`), and `P6` (`+0.0845`, `t=+2.48`) all clear `rho > 0` and `t > 2` across all three HAC lags (`L=6, 25, 30`) and under equal-day-weighted `TP_k` (`+0.0934/+0.1012/+0.0873`). Both `P3` and `P6` retain positive persistence across both major multi-year eras (`SW2003` and `SW2014`), whereas `P1` is concentrated in `SW2014` (`+0.1249`, `t=+3.90`). `P2` and `P5` fail the gate.
2. **Industry-level pattern persistence is much weaker (`1/5`: `P3` only):** On `ex_open_limit`, only `P3` clears `t > 2` (`+0.0188`, `t=+2.12`; `+0.0193`, `t=+2.09` on 1-to-1 SW2021 codes), while `P6` is marginal (`+0.0137`, `t=+1.61`) and `P1/P2/P5` are null. Step 2 should therefore prioritize compact market-level `TP_k` features (or heavily shrunk industry-toward-market `TP_{k,g}`) rather than raw sparse industry cells.
3. **Comparison against plain SW-L1 industry momentum (`IND_MOM_20D`):** On `ex_open_limit`, `IND_MOM_20D` is null pooled (`rho = -0.0008`, `t = -0.07`) and weak cross-sectionally (`CS-IC = +0.0171`, `t = +1.21`), whereas `all` inflates it (`rho = +0.0190`, `t = +1.98`; `CS-IC = +0.0294`, `t = +2.05`). Similarly, `P6` on `all` (`+0.2842`, `t=+6.44`, mean `-30.2 bps`) vs `ex_open_limit` (`+0.0845`, `t=+2.48`, mean `-83.0 bps`) confirms that unbuyable limit-up opens account for a large share of naive breakout/leader persistence — validating `ex_open_limit` as the binding primary universe.
4. **Ruling 6 Step-2 confound guard remains essential:** Because the passing persistence is concentrated at the **market** level, Step 2 MUST evaluate `(C1_POS + MKT6 + PATMOM) - (C1_POS + MKT6)` (per Ruling 6) to verify that trailing pattern payoffs add information beyond generic market-state variables.

### Final Decision: **GO**

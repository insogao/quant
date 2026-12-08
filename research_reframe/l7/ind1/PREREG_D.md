# L7 IND1 Part D (`I050` / `E051`) — Frozen Pre-Registration Spec: CB→Stock Lead (`2020–2024`)

- **Frozen timestamp:** 2026-12-07 (written BEFORE running `study_d.py`)
- **Authoritative parent spec:** [`L7_IND1_SYNTHESIS_v0.2.md`](file:///D:/quant/research_reframe/l7_design/L7_IND1_SYNTHESIS_v0.2.md) §0 & §D + Architect Gate Decision 2026-12-07 ([`AUDIT.md`](file:///D:/quant/research_reframe/l7/ind1/AUDIT.md) §0.4)
- **Protocol (verbatim):** 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

## 1. Hard Data & Execution Rules
- **Hard date cap:** `<= 2024-12-31` on ALL stock daily, minute (`09:31..09:35` VWAP), and CB loads (`cb_research.config.END = '2024-12-31'`, `all_last <= 2024-12-31`, `assert_le_2024` verified). Never touch `D:\quant\qmt`.
- **Execution baseline:** Canonical **`EXEC_v2`** from [`research_reframe/common/exec_v2.py`](file:///D:/quant/research_reframe/common/exec_v2.py) (`at_limit_exec_v2`, pre-`2021-11-15` BSE dropped, `stale_days=60` with `-50%` haircut, block all limit-down open sells & limit-up open buys).
- **Mandatory reporting lenses (in every economic returns table):** `EXEC_v2 + VWAP5` (`09:31–09:35` fill) and `EXEC_v2 + NearLimit50`, alongside `Full`, `ex-BSE`, `ex-2024-09..11`, and per-year (`2020–2024` or `2022–2024`).
- **Universe:** BSE and STAR stay in universe (`ex-BSE` is a lens only). ST and D1 stay in universe (per Gate Decision §b).
- **Standing benchmarks (`2022–2024` economic translation):** CSI300, CSI500, CSI1000, `EW_Universe_Net`, `EW_MicroCap_Q1_Net`.

## 2. Frozen Primary Spec (`D_Primary`, 1 of `m = 4` IND1 Holm Primaries)
- **Span:** `2020-01-02..2024-12-31` (5 years: `2020, 2021, 2022, 2023, 2024`).
- **CB→Stock residual signal (day `t` close, strictly causal):**
  $$r_{\text{res}}(t) = r_{\text{CB}}(t) - \Delta^{\text{ret}}_{t-1} \cdot r_{\text{stock}}(t)$$
  where $\Delta^{\text{ret}}_{t-1} = \frac{\text{Parity}_{t-1}}{\text{CB}_{t-1}} \Phi(d_1)$ is the **lagged PIT BS return-elasticity** from `cb_pricer.py` (using `sigma_imp(t-1)` when solved, fallback to causal `RV60(t-1)` when BS implied vol does not solve). When an issuer has multiple active CBs on day `t`, take the most-liquid CB by trailing 20d `cb_amount` (or equal-weight mean; reported in sensitivity). Signal winsorized cross-sectionally at `[1%, 99%]` per day.
- **Primary outcome (day `t+1`):** Stock's **T+1 open-to-close** return:
  $$y_{\text{oc}}(t+1) = \frac{\text{close}_{t+1}}{\text{open}_{t+1}} - 1$$
  (excluding stock-days where `open_{t+1}` is missing, `amount_{t+1} <= 0`, `suspect_action == True`, or `at_limit_exec_v2` blocks buying/selling at open).
- **Regression specification (within `(date × PIT sw_l1)` industry-day fixed effects):**
  $$\tilde{y}_{\text{oc}}(i, t+1) = \beta_D \tilde{r}_{\text{res}}(i, t) + \gamma_1 \tilde{r}_{\text{stock}}(i, t) + \gamma_2 \tilde{r}_{5}(i, t) + \gamma_3 \tilde{g}_{\text{overnight}}(i, t+1) + \varepsilon_{i, t+1}$$
  where $\tilde{x}$ denotes exact within-`(date, sw_l1)` demeaning (dropping singleton industry-day cells), `ret(t)` = stock close-to-close return on day `t`, `ret5(t)` = stock 5-day return ending `t`, `overnight_gap(t+1)` = `open(t+1) / reference_close(t+1) - 1`.
- **Standard errors:** Cameron–Gelbach–Miller (2011) **two-way clustered SEs** by **day (`date`)** and **stock (`symbol`)**:
  $$\widehat{V}_{\text{2way}} = \widehat{V}_{\text{day}} + \widehat{V}_{\text{stock}} - \widehat{V}_{\text{HC0}}$$
- **Pass criteria (all required for `PASS`):**
  1. Primary two-way clustered `t > 3.0` on `2020–2024`;
  2. Same sign in `>= 4/5` calendar years (`2020, 2021, 2022, 2023, 2024`);
  3. Survives excluding `2021–2022` (the double-low mania era: same sign, `t > 2.0`);
  4. Holds in `ex-BSE` and `ex-2024-09..11` lenses (same sign, `t > 2.0`).

## 3. Secondary Specs (Romano–Wolf Stepdown Family, Total Declared Specs = 7)
1. `D_Primary` (primary spec above)
2. `D_Alt_RollBeta60`: same outcome & controls, lagged 60-day rolling OLS hedge ratio `Delta_roll60(t-1)` (`min_obs=30`).
3. `D_Alt_BS_SolvedOnly`: primary spec restricted to bond-days where BS `sigma_imp(t-1)` solved cleanly (parity `[85, 125]`, `call_progress < 0.5`, `T >= 0.5`, `price <= 200`).
4. `D_Alt_RawUnwinsorized`: primary spec without `[1%, 99%]` cross-sectional winsorization.
5. `D_Alt_RankSignal`: primary spec using cross-sectional rank-normalized `r_res(t)` in `[-0.5, +0.5]`.
6. `D_Alt_Hold5`: outcome = `hold_resid5(t)` (`t+1` open to `t+6` open) with same controls & industry-day FE.
7. `D_Secondary_CloseToClose` (**contaminated baseline**): outcome = stock T+1 close-to-close return (`ret1(t+1)`), explicitly labelled as contaminated by microstructure close-noise lead.

- **Diagnostics & Controls (outside multiplicity family):**
  - Overnight gap outcome (`overnight_gap(t+1)`) decomposition.
  - Within-day shuffled `r_res(t)` null control (must be null, `|t| < 2`).
  - `2022–2024` orthogonality vs `L1_expanding_M` (daily orthogonal RankIC).
  - Economic translation under `EXEC_v2` (+ mandatory `VWAP5` and `NearLimit50` lenses) vs standing benchmarks (`2022–2024`).

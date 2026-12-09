# L7 IND1 Part B (I048): CB-Implied Volatility — Pre-Registration (`PREREG_B.md`)

- **Frozen date:** 2026-12-08 (before running any IND1-B data job or inspecting any IND1-B results).
- **Authoritative Spec:** [`L7_IND1_SYNTHESIS_v0.2.md`](file:///D:/quant/research_reframe/l7_design/L7_IND1_SYNTHESIS_v0.2.md) (§0 and §B: B1 → B2 → B3).
- **Execution Baseline:** Canonical **`EXEC_v2`** ([`research_reframe/common/exec_v2.py`](file:///D:/quant/research_reframe/common/exec_v2.py)), with mandatory **`VWAP5` (`09:31–09:35`)** and **`NearLimit50`** reporting lenses in every economic returns table.
- **Protocol Notice (verbatim):**
  > 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

---

## 0. Hard Boundaries, Portability, & Multiplicity

1. **Hard Date Cap:** Strictly `2020-01-01 <= date <= 2024-12-31` on ALL stock and CB loads, enforced via `assert_le_2024` and `enforce_cb_date_cap()` (overriding `cb_research/config.py`'s `END='2026-09-30'`). Never access `qmt`, `>= 2025-01-01`, or `>= 2026-10-01`.
2. **Portability:** All data paths resolve strictly via `research_reframe.common.paths.quant_root()` (`QUANT_DATA_ROOT` env var with local fallback). Zero hardcoded `D:\` paths. Thread caps read from env vars (`POLARS_MAX_THREADS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `IND1B_WORKERS`, default `6`). Every stage checkpoints to `--output-dir`.
3. **Universe & Lenses:** BSE and STAR stay in universe; `ex-BSE`, `ex-2024-09..11`, and per-year (`2020..2024`) are reporting lenses. All economic tables report `EXEC_v2`, `VWAP5` (`09:31–09:35`), and `NearLimit50`, plus standing benchmarks (`CSI300`, `CSI500`, `CSI1000` price indices, `EW_Universe_Net`, `MicroCap_Q1_Net`).
4. **Holm `m = 4` Family Across IND1 Primaries:** `B-a` (alpha), `B-c` (crash filter), `C` (already closed `E052`, `FAIL_CLOSED`), `D` (`E051`, `t = +4.03`, `PASS_CANDIDATE`). Once B finishes, compute the final 4-primary Holm adjustment across `{B-a, B-c, C, D}`.
5. **Declared B-a Romano–Wolf Family (7 specs total):**
   1. `B_a_Primary_sigma_imp_neut` (`r = 5%` bond floor, orthogonalized vs `-RV20`, `abn_prem`, `L1_expanding_M`)
   2. `B_a_Standalone_sigma_imp_neut` (`r = 5%` bond floor, un-orthogonalized RankIC vs `hold_resid5`)
   3. `B_a_Delta5d_sigma_imp_neut` (5-day change `sigma_imp_neut(t) - sigma_imp_neut(t-5)`, orthogonalized)
   4. `B_a_AbnPrem_ModelFree` (model-free abnormal premium `abn_prem`, orthogonalized vs `-RV20` & `L1_expanding_M`)
   5. `B_a_Floor4pct_sigma_imp_neut` (`r = 4%` bond-floor sensitivity, orthogonalized)
   6. `B_a_Floor6pct_sigma_imp_neut` (`r = 6%` bond-floor sensitivity, orthogonalized)
   7. `B_a_EastmoneyFloor_sigma_imp_neut` (Eastmoney `PUREBONDVALUE` floor sensitivity, orthogonalized)

---

## 1. B1: PIT Terms, Eligible CBs, & Censoring Audit

1. **Strictly Causal PIT Inputs (reusing `l7/ind1/cb_pricer.py`):**
   - Conversion price: `cb_research/prem/pit_conversion.py` (causal; validated vs JSL resets);
   - Call-progress: `cb_research/prem/call_counter.py` (mechanical counter from stock closes);
   - Bond floor: own causal calculation discounting prospectus issue-time coupons & maturity redemption at flat **`5%` primary**, with **`4%`** and **`6%`** pre-declared sensitivities, plus Eastmoney `PUREBONDVALUE` as sensitivity only;
   - Balance: PIT `issue_scale` only (remaining balance never used);
   - Rating: prospectus rating only.
2. **Eligible CB Filter (all 5 simultaneously on day `t`):**
   - `85 <= parity <= 125`;
   - `call_progress < 0.5`;
   - No causal call announcement detectable (enforced via `call_progress < 0.5`);
   - `cb_close <= 200`;
   - Remaining maturity `t_years >= 0.5`.
3. **Issuer Aggregation:** When an issuer has multiple eligible solved CBs on day `t`, take the equal-weight mean across its eligible solved CBs on day `t` (report multi-bond issuer-day share).
4. **Censoring / Non-Solve Audit (mandatory):** Report BS implied-vol non-solve rate among eligible CB-days **by year (`2020..2024`)** AND **by the underlying stock's subsequent 5-day residual return (`hold_resid5`) decile (`D1..D10`)**.

---

## 2. B2: Signals & Baselines (Strictly Causal as of Close `t`)

1. **Primary Signal (`sigma_imp_neut`):** On each trading day `t` with `>= 15` eligible solved CB-issuers, run cross-sectional OLS:
   `log(sigma_imp) ~ 1 + log(parity) + t_years + log(issue_scale) + RV20`
   where `RV20` is the underlying stock's 20-day realized volatility (`vol20`) as of close `t`. The residual is **`sigma_imp_neut(t)`**.
2. **Mandatory Baselines (evaluated on the identical eligible CB-issuer subset each day `t`):**
   - **`neg_RV20`**: `-RV20(t)`;
   - **`abn_prem`** (model-free abnormal conversion premium): cross-sectional OLS residual of `cb_close / parity - 1` on `1 + log(parity) + t_years` each day `t`.
3. **Secondary Signal:** `delta5d_sigma_imp_neut(t) = sigma_imp_neut(t) - sigma_imp_neut(t - 5)` (contiguous trading days per issuer).

---

## 3. B3: Primary Tests, Controls, & Pass Rules

### 3.1 `B-a` (Alpha — Primary #1 of IND1 `m = 4` Holm)
- **Primary Statistic:** Pooled daily orthogonal RankIC of `sigma_imp_neut(t)` vs `hold_resid5(t)`, net of `(-RV20, abn_prem, L1_expanding_M)`:
  - Within each day `t`, convert `sigma_imp_neut`, `-RV20`, `abn_prem`, `L1_expanding_M`, and `hold_resid5` to cross-sectional standardized ranks;
  - Regress `rank(sigma_imp_neut)` on `[1, rank(-RV20), rank(abn_prem), rank(L1_expanding_M)]` (on **`2022–2024`**, where `L1_expanding_M` exists);
  - Compute daily correlation of the standardized orthogonal residual with `rank(hold_resid5)`.
  - On **`2020–2021`** (no `L1_expanding_M` available) and **`2020–2024`** pooled, report no-L1 orthogonalization (`[1, rank(-RV20), rank(abn_prem)]`) separately per §B3.
- **Purged 5-Block CV:** Partition into 5 contiguous chronological blocks with **`embargo = h + 5 = 10` trading sessions** dropped between adjacent blocks for any fitted step, reporting per-block orthogonal RankIC and sign consistency.
- **Baseline Beat Check:** Report paired daily `ΔRankIC` (HAC `lag = 6`) of `sigma_imp_neut` vs `-RV20` and vs `abn_prem` on the identical CB-issuer subset.
- **Pass Rule (`B-a`):**
  1. Pooled HAC `|t| > 3.0` (`lag = 6`, direction fixed pre-hoc: check sign consistently across all blocks and lenses — note high IV relative to RV can carry either negative vol-risk-premium / crash-fear sign or positive informed-option-buying sign; require consistent sign across `>= 4 / 5` blocks and all lenses!);
  2. Same sign in `>= 4 / 5` chronological blocks;
  3. Same sign with HAC `|t| > 2.0` in **both** `ex-BSE` and `ex-2024-09..11` lenses;
  4. Survives IND1 `m = 4` Holm-Bonferroni FWER and `7`-spec Romano–Wolf step-down.

### 3.2 `B-c` (Crash Filter / Economics — Primary #2 of IND1 `m = 4` Holm)
- **Full-Book Diagnostic First:** Report the exact average count and weight share of CB issuers inside full-book `Module B` (`M = 100`) for `L1_expanding_M` (`StdB` & `DR11-LiqBal`) on `2022–2024`.
- **CB-Issuer Sleeve (`2022–2024`, `M = 20`, `h = 5`):**
  - Equal-weight top-`M = 20` sleeve of `L1_expanding_M`-ranked eligible CB-issuer stocks, executed under canonical **`EXEC_v2`** (`t+1` open entry, blocking limit-up open buys & limit-down open sells, `stale_days = 60` `-50%` haircut, `decision_v3.compute_fees(..., "tick")` at 1M RMB scale, plus mandatory **`VWAP5`** and **`NearLimit50`** lenses).
- **Filter Arm (`ExclTop20IV`):** On each day `t`, exclude the **top 20% by `sigma_imp_neut(t)`** among eligible CB issuers (removing `k_excl(t)` issuers), then select the top `M = 20` remaining CB issuers by `L1_expanding_M`. (Also report no-refill cash-slot variant descriptively.)
- **Random Same-Count Exclusion Null (`B = 1,000`):** On each day `t`, randomly exclude the exact same count `k_excl(t)` of eligible CB issuers before selecting top `M = 20` by `L1_expanding_M`, running all `B = 1,000` sleeves through the identical `EXEC_v2` engine.
- **Pass Rule (`B-c`):**
  1. `ΔCalmar` (Filtered − Base) ranks at **percentile `> 95%`** of the `B = 1,000` random same-count exclusion distribution (`p_perm < 0.05`);
  2. `Δlog-growth >= -0.50` percentage points/year;
  3. Holds in `Full`, `ex-BSE`, AND `ex-2024-09..11` lenses (with `VWAP5` and `NearLimit50` reported alongside `EXEC_v2`).

### 3.3 Mandatory Controls & Unit Tests
- **Shuffle Control:** Permute `sigma_imp_neut` across CB issuers within each day `t`; both `B-a` orthogonal RankIC and `B-c` `ΔCalmar` must collapse to null.
- **Causality Assertion & Unit Tests (`test_study_b.py` + `test_cb_pricer.py`):**
  - BS recovers known `sigma` on synthetic CBs;
  - Bond floor is strictly monotone decreasing in discount rate (`4% > 5% > 6%`);
  - Hard date-cap assertion fails on any date `> 2024-12-31`;
  - Perturbing any stock or CB price at `t+1` leaves day-`t` `sigma_imp`, `sigma_imp_neut`, `abn_prem`, and `RV20` bit-identical (`0.0` diff);
  - Portable `QUANT_DATA_ROOT` path resolution works with zero hardcoded `D:\` paths.

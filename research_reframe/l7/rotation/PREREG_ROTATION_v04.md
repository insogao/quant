# PREREG_ROTATION_v04 — E067 L7 ROTATION (I084) Pre-Registration

**Frozen Date:** 2026-12-11 (prior to computing ANY discovery or 2022–24 returns)  
**Spec:** `research_reframe/l7_design/L7_ROTATION_SYNTHESIS_v0.4.md` (including §5 Amendment A1)  
**Spec SHA-256:** `1dc18b73a69996ab64f1b739f3727d795cc35b6158f075f80dc2aebc48f4cfb3`

## 1. Frozen Code SHA-256 Manifest
- `research_reframe/common/stats.py`: `ab682dc57f136985a868c214c9a0c9ae7f12704a69bb9a5e4e171d41be38a9c`
- `research_reframe/l7/rotation/sectors.py`: `20f481ff6f29d2e7aebf3b3016061c10b8b4e164c9dcd9f7515428417ddf7323`
- `research_reframe/l7/rotation/events.py`: `f168c6e01dad5a9c068ca0ff4b9fe92ddfaf62b839492ffa54fb8a765919ee82`
- `research_reframe/l7/rotation/step0_v04_power.py`: `456eb24a3d53268cdaf59a87eefe22f60ea7aa759bdff1af233f9153727636b1`
- `research_reframe/l7/rotation/run_v04_exam.py`: `d3a1e38aa894b47fdeb57ffb868d901d78242343b2a452bf65882365666955ae`
- Unit tests verified prior to run: `research_reframe/l7/rotation/test_rotation.py` (**15/15 passed**).

## 2. Windows, Data & Look Ledger
- **Discovery:** `2014-03-03..2021-12-10` (SW2014 L2 sectors, `min_constituents >= 10`; `2011-01-04..2014-02-28` warm-up only, survivorship caveat recorded in v0.2 §12.1; warm-up variance-only $\hat{\sigma}_{5d} = 4.152\%$ on 167 events). **Run ONCE.**
- **2022–24 Gate:** `2022-01-04..2024-12-31` (SW2021 L2 sectors, `min_constituents >= 10`, zero cross-version splicing).
- **Hard Date Cap:** Strictly `<= 2024-12-31`. Zero access to `>= 2025-01-01`.
- **Look Ledger:** **2nd sector-level look on `2014–2021`** (1st was E052); logged to `research_reframe/research_log/attempts.jsonl`.

## 3. Exact Model & Definitions (§1, §2, §5 Amendment A1)
- **Unified Benchmark:** Equal-weight index of all eligible (`n_constituents >= 10`) SW L2 sectors (`ew_sec_ret`, `ew_sec_open_idx`).
- **Outcome (`y_{s,t}`):** Beta-adjusted 5-day open-to-open excess return:
  $$y_{s,t} = \left(\frac{O_{s,t+6}}{O_{s,t+1}} - 1\right) - \hat{\beta}_{s,t}\left(\frac{B_{t+6}}{B_{t+1}} - 1\right)$$
  where $\hat{\beta}_{s,t}$ is the strictly causal 120-day rolling OLS slope (`min_periods=60`) of `ret_s` on `ew_sec_ret` using **strictly `t-120..t-1`**.
- **Relative-Drawdown `A` (Center `a = 6%`, §5 A1):** Mainline `M` (top-3 by 40d cumulative `excess_ret` with `amount_share > 60d median`) draws down $\ge 6\%$ from its 20d high on cumulative `excess_idx`, AND `amount_share < 0.75 * 20d peak(amount_share)`. Active 10 trading days; overlapping/contiguous active days across sectors merge into market-level **super-episodes**.
- **Launch `L`:** `excess_ret >= 2.5%` (vs unified EW-sector benchmark), `amount >= 2.0 * 20d median(amount)`, `up_frac >= 70%`, `n_constituents >= 10`.
- **Exclusions (§1.3):**
  1. Self-rebound: exclude `(t, s)` where `s` is the ONLY active retreating mainline `M` on day `t`;
  2. 5-trading-day repeat launches: per sector `s`, keep only the first launch within any 5-trading-day window;
  3. Right boundary: require `t + 6 <= 2021-12-10` (Discovery) and `t + 6 <= 2024-12-31` (2022–24 Gate).
- **Flow Linkage `link_{s,m}`:** For each eligible launch `(t, s)` during an active super-episode, pick the active retreating mainline `m != s` with largest `amount_share[t, m]`, and compute `link_{s,m}(t) = -corr(Δshare_m, Δshare_s)` strictly over `t-250..t-1` (`min_periods=60`), standardized to 1-SD (`link_std`).
- **Sole Primary Regression — H1-relay:**
  $$y_{s,t} = \alpha_e + \beta_{\text{link}} \cdot \text{link\_std}_{s,m,t} + \gamma^\top \mathbf{X}_{s,t} + \varepsilon_{s,t}$$
  estimated on all eligible launch events inside super-episodes having $\ge 2$ events (`α_e` = super-episode fixed effects).
- **8 Strictly Causal Controls (`<= t`):**
  1. `mkt_ret5`: 5d cumulative market return (`mkt_idx[t]/mkt_idx[t-5] - 1`);
  2. `mkt_ret20`: 20d cumulative market return (`mkt_idx[t]/mkt_idx[t-20] - 1`);
  3. `mkt_vol20`: 20d realized std of `mkt_ret` (`t-19..t`);
  4. `mkt_dd20`: 20d market drawdown (`1 - mkt_idx[t]/max(mkt_idx[t-19..t])`);
  5. `mkt_amt_ratio60`: `log(mkt_amount[t] / median(mkt_amount[t-59..t]))`;
  6. `mom_wml20`: past-250d (`t-270..t-21`) top-20% minus bottom-20% eligible sector 20d return (`t-20..t`);
  7. `dispersion`: 20d mean (`t-19..t`) of daily cross-sectional std of eligible sector returns;
  8. `sec_exc_ret20`: sector `s`'s own pre-launch 20d excess return (`excess_idx[t-1]/excess_idx[t-21] - 1`, strictly `<= t-1`).

## 4. Inference, Three-State Verdict & 2022–24 Gate
- **Clustering & Bootstrap:** Clustered by merged super-episode (`A=0` in descriptive H1-state uses 10-trading-day non-overlapping blocks split at super-episode boundaries). **Restricted Wild Cluster Bootstrap (WCR)**, Rademacher `±1` weights, `n_boot = 9,999`, `seed = 20261211`, one-sided `H1: β_link > 0`.
- **SESOI:** `0.40%` (40 bp) 5-day excess per 1-SD of `link_{s,m}`.
- **Three-State Verdict (Sole Primary Criterion = H1-relay):**
  - **PASS:** `β_link > 0` AND WCR `p_boot < 0.05` AND pooled `link_std × Year` interactions `>= 5/8` positive (years with `< 2` super-episodes or `< 3` events count as non-positive);
  - **EQUIVALENCE_NEGATION:** 90% CI upper bound `< 0.40%`;
  - **INCONCLUSIVE:** all other cases (do NOT record as negative result; shadow forward observation).
  - *Terminology rule:* Only if H1-relay passes may the report claim "接力" (relay).
- **2022–24 Gate:** Sufficient power confirmed at Step 0 (`MDE80 <= 0.74%`). Gate passes iff Discovery passed AND 2022–24 `β_link` has the same positive sign AND `β_link(2022–24) >= (1/3) * β_link(Discovery)`.
- **Descriptive Only (NOT in verdict):** Temporal placebo (`[-20, -1]` pre-trigger), H1-state (`β_A`), frequency-matched Placebo-A joint difference (`β_A - β_placebo`), sensitivities (excl. Banks & Non-Bank Financials, `a ∈ {8%, 10%}`, `v ∈ {1.5, 2.5}`, `H ∈ {1, 10, 20}`d), and 60-day give-back.

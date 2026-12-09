# Independent Quant-Methods Review: `L7_SIZING_DESIGN_v0.1.md` (I070) & `L7_NOISE_DESIGN_v0.1.md` (I071)

- **Reviewed documents:**
  - `D:\quant\research_reframe\l7_design\L7_SIZING_DESIGN_v0.1.md` (I070)
  - `D:\quant\research_reframe\l7_design\L7_NOISE_DESIGN_v0.1.md` (I071)
- **Context audited:** `l7/histx/results/e056/REPORT_HISTX.md`, `data/hist_oos/README.md`, `data/hist_oos/build_hist.py`, `data/hist_oos/checks.py`, `data/hist_oos/CHECKS.json`, `l7_design/L7_HISTX_SYNTHESIS_v0.2.md`, `l7/stale/results/e057/REPORT_STALE.md`, `ideas/ideas.csv` (I013, I024, I038, I019, I028, I031, I034, I042, I046, I069, I070, I071), `common/exec_v2.py`, `common/data.py`, `data/ext_build/cleaning.py`, `dataset.py`, `decision_v2.py`, `decision_v3.py`, `p0/p0_1_tick_cost.py`, `l7/nnopt/data_prep.py`, `l7/nnopt/STEP0.md`.
- **Reviewer stance:** Independent, skeptical quant-methods reviewer for a small-capital, long-only A-share project with no futures. Zero compute run; no files modified other than this review.

---

## Executive Verdicts

| Document | Idea | Verdict | Core Reason |
|---|---|---|---|
| `L7_SIZING_DESIGN_v0.1.md` | I070 | **BLOCKING** | Within-day percentile isotonic calibration cannot time cash; diagonal Kelly ignores ~0.4–0.7 small-cap correlation (`E027 DR4`) and saturates caps/unit scaling; round-trip cost subtraction on 5d returns treats entry cost as non-sunk on exits; the deterministic "drawdown route" branch has no p-value (making Holm undefined) and creates a single-episode (2015) false-positive trap; Stage 0 tests predictors V1 never uses. |
| `L7_NOISE_DESIGN_v0.1.md` | I071 | **BLOCKING** | Unspecified 60d OLS lag/intercept causes 60d residual momentum to collapse toward zero; within-day stock shuffling fails to neutralize day-level market/industry scalars (which also risk repeating `E015`/`E025` LightGBM cross-day overfitting); 1-min synchronous OLS suffers Epps attenuation and `2018-08-20` SH auction / `09:30` bar regime breaks; 120d double warm-up, PIT SW-L1 taxonomy breaks, and 2022–2024 minute/BSE data needs are unaddressed. |

---

# Part I: Review of `L7_SIZING_DESIGN_v0.1.md` (I070)

## Verdict: **BLOCKING**

Do **not** run 2014–2021 discovery compute under v0.1. The design tries to obtain both cross-sectional Kelly sizing and dynamic cash timing out of a relative-rank model (`L1`) via 1D isotonic calibration and diagonal `μ / σ²` weights, but the math degenerates in practice, the cost/exit accounting fights the rank buffer, and the statistical gate contains an uncalibrated forking path.

---

### S1. [BLOCKING] Calibrating a *relative* within-day percentile and plugging it into diagonal Kelly (`w_i = c·μ_i/σ_i²`) is mathematically incoherent and degenerates

- **Evidence:**
  1. **Percentile calibration cannot time cash (V1 degeneracy):** `L1` is trained on cross-sectionally demeaned `y_rank5` (`hold_resid5`, zero mean every day). Mapping its *within-day percentile* $p_{i,t} \in [0, 1]$ to raw 5-day return via a yearly refit isotonic curve $\hat{g}_Y(p)$ produces a **time-invariant function within each calendar year $Y$**. Because the top-100 stocks always occupy $p \in [0.96, 1.00]$ on every day, their $\hat{\mu}_i$ is nearly constant across all ~244 days of year $Y$! Worse, because 2013–2017 were all strong positive years (`REPORT_HISTX.md`: +37%, +48%, +90%, +23%, +17%), the expanding historical average raw 5-day return of the top decile is strongly positive (~+50 to +100 bp/5d) every year, so $\hat{g}_Y(p) > 0$ for the top-100 on **virtually 100% of days** — including straight through the 2018 crash (−29.2% MDD)! The only time-variation in $\hat{g}_Y$ is a lagging annual regime drift (maximally bullish in 2016 right after 2015's +90% bubble peak).
  2. **Diagonal Kelly omits cross-stock correlation $\Sigma$ and saturates (`Σw ≫ 1`):** Multi-asset Kelly is $\mathbf{w}^* = \Sigma^{-1}\boldsymbol{\mu}$, not diagonal $w_i = \mu_i/\sigma_i^2$. In A-share small caps, **I031 / DR4 (E027)** already established that the common small-cap factor `sg0` explains **102.6% of Module B MDD** (`R² = 93.8%` on drawdown days; pairwise correlation $\bar{\rho} \approx 0.35\text{--}0.60$). Ignoring $\Sigma$ overstates optimal gross exposure by a factor of $[1 + (N - 1)\bar{\rho}] \approx 35\times\text{--}50\times$ at $N = 100$. Numerically: with $\mu_i \approx 0.007$ (70 bp/5d) and $\sigma_i^2 = 5 \times (0.026)^2 \approx 0.0034$, full Kelly is $\mu_i/\sigma_i^2 \approx 2.0$, quarter-Kelly is `50%` per stock ($\gg 3\%$ cap!), and $\sum_{i=1}^{100} \min(0.03, 0.25\mu_i/\sigma_i^2) = 3.0 \gg 1.0$. Scaling $\sum w$ back to `1.0` collapses V2 and V3 to **100%-invested equal-weight** (or pure `1/σ²` on the few unclipped names), destroying any difference between V2 (`¼`) and V3 (`½`) and preventing Kelly from ever holding cash.
  3. **Missing universe cap on V2/V3:** Table §3 limits V1 to *"top-100 at most"*, but V2 and V3 omit any top-N cap. Applying $w_i = c\max(0,\mu_i)/\sigma_i^2$ across all ~3,500 eligible stocks (where 1,000+ names have $\hat{\mu}_i > 0$ in a bull-calibrated expanding window) clips ~1,000 stocks at 3% and scales them into a **1,000-stock equal-weight market portfolio**, erasing L1's alpha.
- **Concrete fix:**
  1. **Separate the two mechanisms cleanly** instead of forcing one broken formula to do both:
     - **Cross-sectional sizing (always fully invested, `Σw = 1`, restricted to top-100 / buffered holdings):** Recognize that `L1` only produces *relative* alpha $\hat{\alpha}_i = \mathbb{E}[\text{hold\_resid5}_i \mid \text{score}_i]$ (zero cross-sectional mean). Use a **correlation-aware shrinkage covariance** (e.g., 1-factor Barra/Ledoit–Wolf $\hat{\Sigma} = \hat{\sigma}_m^2 \hat{\boldsymbol{\beta}}\hat{\boldsymbol{\beta}}^\top + \text{diag}(\hat{\sigma}_{\text{idio},i}^2)$ or constant-correlation $\hat{\Sigma}_{ij} = \bar{\rho}\hat{\sigma}_i\hat{\sigma}_j$ for $i\neq j$, estimated causally on rolling 60d/120d returns) with long-only quadratic/Kelly objective $\max_{w \ge 0, w_i \le 0.03, \sum w \le 1} \mathbf{w}^\top \hat{\boldsymbol{\mu}} - \frac{1}{2\kappa}\mathbf{w}^\top \hat{\Sigma}\mathbf{w}$ (where $\kappa \in \{0.25, 0.5\}$ is the Kelly fraction). Even with a simple 1-factor covariance, the common-factor penalty $\kappa^{-1}\sigma_m^2(\sum w_i \beta_i)^2$ automatically scales total equity exposure coherently (`~100%` or less) instead of blowing up by $40\times$!
     - **Cash pass-line (V1-cash, conditional on Stage 0):** To have any genuine day-to-day cash-timing content, $\hat{\mu}_i$ cannot be a static function of within-day percentile alone. Either (a) calibrate on **raw unranked L1 score** (only if Stage 0 shows raw L1 score level/spread predicts absolute book return!) or (b) explicitly pair relative edge $\hat{\alpha}_i$ with a pre-declared causal absolute-return forecast $\hat{r}_{m,t}$ (and if Stage 0 fails — as prior failures I013/I024/I038/I042 strongly suggest — drop cash-timing and test **fully-invested cross-sectional sizing + model-based exit** only).
  2. Explicitly lock the candidate universe for V2/V3 (e.g., top-100 eligible names, plus retained holdings under hysteresis) and pre-verify on 2013 calibration data alone that V2 and V3 actually produce distinct weight distributions (non-degenerate cap/sum saturation).

---

### S2. [BLOCKING] Isotonic calibration look-ahead, execution/survivorship bias, boundary spiking, and cost/horizon mismatch in `μ_i`

- **Evidence:**
  1. **Sunk-cost / holding-horizon mismatch (destroys buffer):** `REPORT_HISTX.md` shows `StdB` has annual turnover ~`6.3×` on 2013–2021 (`2.87×` on 2022–2024), i.e., an average holding period of **~40–85 trading days (8–17 weeks)**, not 5 days. Subtracting a full round-trip cost (`~25–45 bp` pre-2023-08-28) from a *single 5-day* expected return and exiting whenever $\mu_i^{\text{net}} \le 0$ treats the already-paid entry cost as avoidable and forces a sale (paying sell costs!) on held stocks whose 5-day gross expected return is still positive (`0 < μ_gross ≤ c_RT`). This reverses the proven cost-aware hysteresis principle (`I016`, `I033 DR1`).
  2. **Stock-specific cost erased if baked into calibration target:** Tick half-spread `max(5bp, 0.5 * 0.01 / price)` and square-root impact `σ * sqrt(V / amount)` (`decision_v3.py`, `p0_1_tick_cost.py`) vary by 5×–10× across stocks (15 bp for a liquid 30 RMB stock vs >100 bp for a 2 RMB microcap). Subtracting cost *before* fitting 1D isotonic regression on score percentile averages away stock-specific cost.
  3. **Calibration look-ahead, survivorship & limit-block bias:**
     - `meta_2011_2021.parquet` (`build_hist.py` line 106) dropped raw `hold_exec5` and only stores demeaned `hold_resid5`. Rebuilding raw 5-day return with `contig & ~bad` drops halted/delisted crashes (upward survivorship bias) while including limit-up opens that `EXEC_v2` blocks from buying.
     - Exact purge inequality is omitted: per `STEP0.md` §0c, `hold_resid5` exits at `t+6` open (`label_end_date = trading_dates[day_id + 6]`), so calibration applied to signals on date `t` (starting fold date `t_0`) must strictly satisfy `label_end_date(d) < t_0`.
     - **2013 calibration sample is too short and unrepresentative:** `REPORT_HISTX.md` starts 2013 on `2013-04-01` (only 182 trading days, all in a +36.6% bull year), so 2014's isotonic fit has extreme variance and bullish bias.
     - **PAVA right-boundary spiking:** Unregularized isotonic regression spikes severely at $p \in [0.995, 1.000]$ (the exact top-100 zone!) due to extreme +50% 5-day A-share limit-up outliers, causing Kelly to overload noisy extreme-score names.
     - **2022–2024 calibration history & cadence unspecified:** 2013–2021 `L1` predictions are **quarterly** (`E057`), whereas 2022–2024 NNOPT `L1` predictions are **monthly**. The draft does not state whether 2022–2024 calibration trains on 2013–2021 + 2022..Y-1 or only 2020–2021..Y-1.
  4. **Fee-schedule mismatch with `V0` / canonical `EXEC_v2`:** Switching from canonical `EXEC_v2` (`2.0‱` commission, 5 RMB min, no transfer fee) to the user's account (`0.85‱` no min + transfer fee + historical stamp duty) is fine **only if** (a) V0 is re-run under the exact same fee schedule, (b) exact historical transfer-fee dates are pinned (`0.2‱` SH / `0` SZ from 2015-08-01; `0.1‱` SH+SZ from 2022-04-29; pre-2015-08-01 SH par-value rule), and (c) canonical `EXEC_v2` (`2.0‱`, 5 RMB min) is reported as a mandatory parallel sensitivity lens (matching `I069 / E058`).
- **Concrete fix:**
  1. **Calibrate GROSS 5-day return first** (winsorized causally at `[p01, p99]` of the training fold to prevent 2015 outliers from dominating L2 loss; smooth/bin-regularized isotonic regression — e.g., 50 equal-count percentile bins or monotone P-spline/linear-in-rank with minimum bin size ≥ 5,000 rows — to eliminate right-endpoint PAVA spikes). Enforce strict `label_end_date(d) < fold_start_date`, and compute calibration returns on tradable/executable entries (`eligible & ~buy_blocked(t+1)` on historical training folds, using `common/exits.py` limit-down carry exits rather than dropping halted crashes!).
  2. **Apply stock-specific causal cost OUTSIDE calibration and respect sunk costs:** Compute causal one-way entry cost $\hat{c}_{\text{buy},i}(t)$ and exit cost $\hat{c}_{\text{sell},i}(t)$ from `close(t)`, `vol20(t)`, `size_proxy(t)`, statutory stamp duty/transfer fee on date $t$, and nominal slot value. Require **new buys** to clear round-trip cost (or amortized cost over expected holding horizon: $\hat{\mu}_i^{\text{gross}} > \hat{c}_{\text{buy},i} + \hat{c}_{\text{sell},i}$), while **existing holdings** exit only when $\hat{\mu}_i^{\text{gross}} < -\hat{c}_{\text{sell},i}$ (or when replaced by a candidate whose net advantage clears $\hat{c}_{\text{sell,out}} + \hat{c}_{\text{buy,in}}$).
  3. Explicitly re-run V0 on the exact same user-account fee schedule, add canonical `EXEC_v2` (`2.0‱`, 5 RMB min) as a sensitivity lens, and explicitly pin the 2022–2024 calibration training window (e.g., 2013–2021 + prior 2022+ years, or 2020–2021 + prior 2022+ years — pick one and verify score-scale consistency across quarterly vs monthly `L1`).

---

### S3. [BLOCKING] The "drawdown route" pass branch (§4) has no p-value (making Holm undefined) and creates a severe single-episode (2015) forking-path risk

- **Evidence:**
  1. **Holm is mathematically undefined on Branch 2:** §4 Rule 1 states: *"Holm p < 0.05 on Δlog-growth, **or** ΔMDD ≤ −5 pp with Δlog-growth ≥ −1 pp/yr... Holm applies across both branches."* A deterministic point-estimate cutoff (`ΔMDD ≤ −5 pp`) has **no p-value** and cannot enter a Holm step-down procedure!
  2. **Severe $N = 1$ (2015 crash) false-positive trap:** Per `REPORT_HISTX.md` §1.1, the base book's 2013–2021 MDD is **−41.68%**, determined by a **single 3-month episode (June–Sept 2015)** (`ex-2015` MDD is −31.05% in 2018; every other year is −8% to −26%). Thus `ΔMDD` on 2014–2021 is effectively an $N = 1$ realization. Proof from the repo's own history: in `E056` (`REPORT_HISTX.md` line 42), **`P1b` achieved `ΔMDD = −5.241 pp` with `ΔLogG = −0.002 pp/yr`** — even though it had zero alpha (`HAC t = −0.001`, `p_Holm = 1.0`), destroyed `−296.9 bp/trade` (`t = −4.14`), and reversed in 2022–2024! Under SIZING's Rule 1 Branch 2, a destructive noise rule like `P1b` would pass Rule 1!
  3. **Weak `ex-2015` check:** Rule 2 says only *"Ex-2015: same sign"* — no t-stat threshold and no requirement that `ΔMDD` also improves in `ex-2015` (i.e., the independent 2018 bear market).
- **Concrete fix:**
  1. **Replace the uncalibrated deterministic MDD branch with a formal 1D statistical test against the MDD-matched static benchmark `Const(e_mdd)`** (exactly as used in `I037 / DR9`): scale V0's daily returns by the constant scalar $e_{\text{mdd}} \in (0, 1]$ that matches the variant's realized MDD (or CDaR95), and compute the one-sided `p_joint = max(p_HAC, p_boot)` on `Δlog-growth(variant − Const(e_mdd))`! This converts drawdown improvement into a rigorous hypothesis test with a real p-value and directly tests whether dynamic sizing beats simply holding a fixed cash buffer!
  2. **Account for both endpoints in Holm:** If keeping both raw `ΔLogG vs V0` and the drawdown/risk-adjusted route (`ΔLogG vs Const(e_mdd)` or stationary-bootstrap `p_boot` on `ΔCalmar` / `ΔCDaR95`), run Holm over **`m = 6`** (3 variants × 2 branches), NOT `m = 3`. Even cleaner: make `ΔLogG vs Const(e_mdd)` (or `ΔLogG vs Const(e_bar)`) the **single** primary risk-adjusted endpoint alongside raw `ΔLogG` with `m = 6`, AND require **`ΔMDD_ex2015 ≤ −2 pp`** (and `t > 1.5` for growth-branch passes, matching `L7_HISTX_SYNTHESIS_v0.2` §2 Rule 3) whenever a variant qualifies via the drawdown route.

---

### S4. [BLOCKING] Stage 0 gate (§1) is misaligned with V1's actual inputs and is severely over-permissive due to `max(OOS R²) > 0` selection bias

- **Evidence:**
  1. **Predictor mismatch:** V1-cash (§3) depends *solely* on `L1`'s calibrated $\mu_i > 0$. Yet Stage 0 computes `OOS R²` over **9+ predictors** (top-N mean calibrated edge, score dispersion, D10−D1 spread, **6 `mkt_state` variables** — none of which enter V1/V2/V3!) across **2 models (L1, N2)** and **2 targets (base-book, EW market)** = up to **20–36 tests**, then gates V1-cash on *"If the best OOS R² is ≤ 0"*.
  2. **Guaranteed null pass:** Under the null hypothesis of zero predictability, each predictor has ~30–50% chance of a tiny positive OOS $R^2$ by noise; the maximum over 10–20 predictors will exceed `0` with `>95%` probability! Recall `I042 (E043)`: Stage 1 had `OOS R² = +0.0069` (`CW t = +1.64`, `pH = 0.10`) and still failed economic translation.
  3. **Constant-input contradiction:** Under §2's yearly within-day percentile calibration, *"the top-N mean calibrated residual edge"* is literally constant within each calendar year (zero within-year variation!), so its daily predictive IC is undefined or reduces to an 8-point step function.
  4. **Conditional `m` leakage:** If Stage 0 uses 2013–2021 returns to demote V1-cash and thereby shrinks Holm from `m = 3` to `m = 2`, it gives V2/V3 an unearned α relaxation based on peeking at the discovery span.
- **Concrete fix:**
  1. **Gate V1-cash ONLY on the exact causal scalar that drives V1's cash allocation** (e.g., if V1 uses raw-score calibration, test `top-100 mean calibrated raw-score μ_i` or `share of top-100 with μ_i > 0`; if within-day percentile is kept, acknowledge cash timing is structurally impossible and **drop V1-cash before running Stage 0**!).
  2. **Require real statistical and economic significance in Stage 0:** Use expanding-origin **Campbell–Thompson OOS $R^2$** against the expanding historical mean of 5-day base-book return, tested via **Clark–West (2007) MSPE-adjusted HAC `t` (`L = 10` lags, one-sided)**, requiring **all of**: `OOS R² ≥ 0.005`, `CW HAC t ≥ 1.96` (`p < 0.025` or `< 0.05` one-sided), same sign in `ex-2015`, and positive OOS $R^2$ in ≥ 5 of 8 years (2014–2021).
  3. Keep the other predictors (`score dispersion`, `D10−D1 spread`, `mkt_state`, `N2`) in a **separate, strictly non-gating descriptive diagnostic table** (with Holm/RW p-values).
  4. **Lock `m` up front:** If Stage 0 demotes V1-cash to secondary, keep V2/V3 evaluated at the pre-declared `m` (do not relax V2/V3's Holm threshold post-Stage-0). Also add a **calibration-mechanics sanity check** to Stage 0 (reliability curve across top-decile sub-bins + distribution of uncapped `w_i` and `Σw` on 2013–2014 only, or blind to return sign) so degenerate saturation is caught before running the ledger.

---

### S5. [MAJOR] Exposure-matched controls (§4) lack a metric/significance threshold, degenerate when `e_t ≡ 1`, and miss a `1/σ_i²`-only control for low-vol tilt

- **Evidence:**
  1. **Undefined pass criterion:** §4 Rule 4 says *"It beats the exposure-matched control (`Const(e_bar)` and exposure-shuffled control)"*, with **no metric** (ΔLogG? Calmar? MDD?), **no statistical threshold** (point beat > 0? `p < 0.05`? 95th percentile?), **no permutation draw count `B`**, **no block length**, and **no ledger-vs-return-scaling definition**.
  2. **Missing `1/σ_i²`-only (risk-parity) control:** V2/V3 simultaneously change (a) total exposure $e_t$, (b) rank-buffer exit vs `μ ≤ 0`, (c) score weighting via $\mu_i$, and (d) inverse-variance weighting `1/σ_i²`. In A-shares, `1/σ_i²` is a strong **low-vol / anti-microcap tilt** that cuts drawdown mechanically (`E038 DR11-LiqBal`, `E046`). When V2/V3 stay ~100% invested (`e_bar ≈ 1.0`), `Const(e_bar) ≡ V0` and exposure-shuffling is a degenerate no-op (`std = 0`), leaving **zero control** for whether calibrated $\mu_i$ beats dumb `1/σ_i²` weighting!
  3. **Cash return & simple-vs-log scaling:** Scaling daily log returns by $e_t$ is slightly biased relative to scaling daily *simple* returns $R_t^{\text{ctrl}} = e_t R_t^{V0}$ (assuming 0% cash yield, matching the ledger).
- **Concrete fix:**
  1. Pin exact control math: apply `e_bar` and **circular block shifts** (or stationary block permutations, mean block `b = 20`, `B = 1,000` draws) to V0's daily **simple** returns $R_t^{V0}$ (with 0% cash rate, and also verify ledger-level `decision_v3` exposure scaling for `Const(e_bar)`). Require one-sided `p_joint < 0.05` vs `Const(e_bar)` (and `Const(e_mdd)` for the drawdown branch) AND beating the **90th (or 95th) percentile** of the exposure-shuffled distribution whenever `std(e_t) > 0.02` (flagging exposure-shuffle as `N/A (always fully invested)` when `std(e_t) ≤ 0.02`).
  2. Add a mandatory **`InvVar (w_i ∝ 1/σ_i²)` control** on V0's holdings (setting $\mu_i \equiv 1$, same 3% cap and rebalance rules) plus the house **size- and vol-adjusted alpha regression** (`L7_HISTX_SYNTHESIS_v0.2` §5: regressing daily `d_t` on `EW_MicroCap_Q1 − EW_Universe` and `Vol20_Q5 − Vol20_Q1`) to verify Kelly's $\mu_i/\sigma_i^2$ beats pure low-vol weighting.

---

### S6. [MAJOR] Sluggish/corruptible `σ_i²` estimator (60d half-life EWMA × 5) and contradictory/high-churn V1–V3 ledger mechanics

- **Evidence:**
  1. **`σ_i²` defects:**
     - A 60-day half-life ($\lambda = 2^{-1/60} \approx 0.9885$, effective window ~120 trading days / 6 months) is far too slow for A-share regime shifts (June 2015, Jan 2016, Feb 2018), under-estimating risk during crash onset and over-estimating it months after recovery.
     - **Suspension corruption:** If zero-filled suspended rows (`amount == 0`, `ret1 = 0`) enter the EWMA, halted stocks accumulate tiny $\sigma_i^2$ and get **maximum Kelly weight on resumption**!
     - **IPO / NaN handling unspecified:** New IPOs have `< 60` days of history; if `NaN` falls through to the 10th-percentile variance floor, volatile new IPOs get maximum Kelly weight!
  2. **V1 rule contradiction:** §3 says V1 holds *"top-100 at most, equal weight"* AND exits *"when μ_i ≤ 0 at a rebalance"*. When 500 stocks have $\mu_i > 0$ and a held stock drops to rank #150 (still $\mu_i > 0$), V1 cannot hold >100 names nor exit the #150 stock.
  3. **Weekly Kelly micro-rebalancing churn on small capital:** Rebalancing all 100 positions every 5 days to exact `w_i = c·μ_i/σ_i²` without a **no-trade band** (`|w_actual − w_target| > δ`) will trigger tiny 500–2,000 RMB trims/adds every week. Recall `I034 / DR2 (E030)` (rebalancing even at a 50% band was neutral/negative after costs) and A-share **100-share lot rounding** (`200` shares on STAR): on a 300k–1M RMB account across 100 names (~3k–10k RMB/name), small weekly weight adjustments are either truncated to 0 lots or double turnover!
- **Concrete fix:**
  1. Use a faster, well-tested causal variance estimator — e.g., **15- or 20-day half-life EWMA** (or `max(vol20², EWMA_60d²)` hybrid, which reacts rapidly to crashes without collapsing in calm spells), computed strictly on **tradable, non-`suspect_action` split-adjusted `ret1`** (skipping halted days without decaying variance toward 0). Floor at the contemporaneous `eligible` cross-sectional 10th percentile ONLY for stocks with `≥ 20` valid return days; exclude or assign cross-sectional **median** variance to unseasoned stocks (`< 20` valid days).
  2. Resolve the V1 exit rule unambiguously: keep Module B's rank-buffer exit (`rank > 30%`, or `rank > 2N`) **OR** `μ_i ≤ 0` (whichever triggers first), and state how freed cash slots refill at the rebalance.
  3. Add an explicit **no-trade rebalancing band** for V2/V3 (e.g., trade an existing position only if `w_target == 0` OR `|w_actual − w_target| / max(w_target, 0.01) > 0.35`, with A-share 100-share / STAR 200-share lot rounding), and explicitly separate the **"add-on-dip vs drift"** rule (in `drift`, never issue positive top-up orders on already-held symbols, only exit or trim when `w_actual > w_target * (1 + band)`).

---

### S7. [MAJOR] Multiplicity leaks, missing house robustness gates (`MDE80`, `VWAP5`, `NearLimit50` CRN), and unspecified 2014 burn-in & 2022–2024 no-reversal rules

- **Evidence:**
  1. **House gates omitted:** Unlike `L7_HISTX_SYNTHESIS_v0.2` (§0, §2), v0.1 omits: (a) a pre-unblinding **blinded `MDE80` check** (in `pp/yr` and `IR`, marking daily book tests descriptive-only if `MDE80 > 2.5 pp/yr`), (b) **`VWAP5`** and **`NearLimit50` (with CRN)** execution robustness gates, and (c) the **60-day ledger warm-up** before `2014-01-02` (starting from 100% cash on `2014-01-02` creates an artificial day-1 startup shock vs steady-state holdings).
  2. **2022–2024 no-reversal rule underspecified:** §4 Rule 5 says *"No-reversal on 2022–2024 in the Full, ex-BSE and ex-ep lenses"* with no numeric threshold (e.g., `≥ 0` and `t > −1` as in `L7_HISTX_SYNTHESIS_v0.2`) and no specification of whether it checks `ΔLogG`, `ΔMDD`, or `ΔCalmar` under Branch 2.
  3. **Secondary surface count unenumerated:** §4 lists 6 secondary dimensions (`Kelly fraction {0.1, 0.33}`, `cap {2%, 5%}`, `add-on-dip vs drift`, `daily vs weekly exit`, `N2`, `L1+N2`) without stating whether they are one-at-a-time (~10 specs) or a factorial grid (48+ specs) and without locking `M_sec` for Romano–Wolf.
- **Concrete fix:**
  1. Adopt all house gates from `L7_HISTX_SYNTHESIS_v0.2`: blinded `MDE80` pre-check, `VWAP5` + `NearLimit50` (CRN) sign survival on both spans, and a **60-trading-day warm-up** (`2013-10-01..2013-12-31`, using preliminary 2013 calibration or V0 holdings) before scoring begins on `2014-01-02` (plus exact `ex-2015` seam reset for HAC/bootstrap blocks across `2014-12 / 2016-01`).
  2. Lock the exact 2022–2024 no-reversal threshold (`≥ 0` and `t > −1` in all 3 lenses: `Full`, `ex-BSE`, `ex-2024-09..11`, applied to the *same* primary metric that qualified the variant — `ΔLogG vs V0` or `ΔLogG vs Const(e_mdd)`).
  3. Enumerate every secondary spec in a fixed table with explicit IDs and locked `M_sec` (one-at-a-time around V2/V3, ~12–16 specs) before any compute.

---

### S8. [MINOR] Protocol & reporting hygiene (2022–2024 contamination notice, `add-on-dip` diagnostic, small-capital sensitivity)

- **Evidence:** v0.1 omits the mandatory house Protocol Notice for 2022–2024 (`44+` prior results visible), does not specify starting capital (`1M RMB` vs `300k RMB` matters for 100-share lots on 100 names!), and treats "adding to fallen names" — an explicit user question in §0 — only as a one-line secondary bullet without a trade-level diagnostic.
- **Concrete fix:** Include the verbatim 2022–2024 Protocol Notice, pin primary capital (`1M RMB`, matching `EXEC_v2`, with a descriptive `300k RMB` lot-constraint check since the user is small-capital), and report a clean direct paired comparison `Target-Rebalance (add-on-dip) − Drift` (with turnover, fee delta, and mean post-top-up 5d/20d return of topped-up losers) to directly answer the user's question.

---

# Part II: Review of `L7_NOISE_DESIGN_v0.1.md` (I071)

## Verdict: **BLOCKING**

Do **not** launch feature builds or Kaggle LightGBM training under v0.1. The core hypothesis (market/industry/idiosyncratic decomposition for L1, which currently lacks cross-sectional market/sector context) is well-motivated and well-powered on 2013–2021, **but** v0.1 has four blocking defects in OLS residual causality/algebra, shuffle-control validity (plus a high risk of repeating `E015`/`E025` LightGBM cross-day overfitting), intraday microstructure construction, and PIT SW-L1 / 2022–2024 warm-up alignment.

---

### N1. [BLOCKING] Unspecified OLS intercept/lag causes 60-day residual momentum to collapse toward zero; missing beta shrinkage, `min_obs`, and LOO edge-case rules

- **Evidence:**
  1. **Algebraic collapse of 60-day residual momentum:** §1 defines 60-day rolling betas on `(m_t, ind_t − m_t)`, daily residual `e_t = r_t − β_m·m_t − β_i·(ind_t − m_t)`, and *"Residual momentum = the sum of e over windows {5, 20, 60}, scaled by the residual vol."* It does **not** specify whether the 60-day OLS includes an intercept or whether $\hat{\beta}$ is lagged by 1 day:
     - If OLS is fit on `[t-59..t]` **with an intercept $\hat{\alpha}$**, then by the OLS normal equations $\sum_{s=t-59}^{t} \hat{e}_s \equiv 0$ **identically**! Even without an intercept, OLS minimizes $\sum_{s=t-59}^{t} e_s^2$, mechanically shrinking the 60-day residual sum toward 0 and biasing 60-day residual vol downward.
     - Conversely, if $\hat{\beta}_{s-1}$ is fit on `[s-60..s-1]` to produce an out-of-sample residual $e_s$ on day $s$, then aggregating $e_s$ over 60 days requires **60 + 60 = 120 trading days** of warm-up (see Item N4)!
  2. **Unregularized 60-day 2-factor OLS noise & suspension handling:** With only 60 daily observations (and fewer when a stock is suspended — frequent in 2015–2016), unconstrained 2-factor OLS has high variance (`SE(β) ≈ 0.3–0.6`), blowing up `e_t` and `idio_vol`. Never include zero-filled suspended days (`amount == 0`) or `suspect_action` rows in the regression or in `m_t` / `ind_t`.
  3. **Leave-one-out (LOO) industry edge cases & mid-window industry switches:**
     - `ind_{-j,t} = (Σ_{k ∈ I(j,t)} r_{k,t} − r_{j,t}) / (K_t − 1)` divides by zero when `K_t = 1` (e.g., small SW-L1 sectors during July 2015 `千股停牌` when >50% of stocks halted simultaneously) and collapses to a single peer when `K_t = 2`.
     - If stock $j$ switches SW-L1 industry mid-window (via M&A or the Dec 2021 SW2014→SW2021 revision), using its *current* industry code back across `[t-59..t]` can find `K_s = 0` prior to a taxonomy revision; using its *contemporaneous* PIT industry $I(j, s)$ on each day $s$ avoids empty-industry breaks.
     - Both `m_t` and `ind_{-j,t}` must be averaged strictly over contemporaneous `eligible & ~suspect_action & isfinite(ret1)` stocks (never conditioned on future `hold_resid5`).
- **Concrete fix:**
  1. **Pin the exact causal residual estimator (choose ONE):**
     - **Option A (recommended — Blitz, Huij & Martens 2011 standard, clean 60d warm-up):** On each day $t$, fit **lagged** 60-day rolling ridge-shrunk 2-factor regression on `[t-60..t-1]` (requiring `min_obs = 40` valid tradable days, **with intercept**, ridge penalty shrinking $(\beta_m, \beta_i)$ toward prior $(1, 1)$ with strength $\lambda = 5 \cdot \bar{\sigma}^2$, clipped to `[-1, 3]`) to get strictly out-of-sample day-$t$ residual $e_t = r_t - \hat{\beta}_{m,t-1} m_{-j,t} - \hat{\beta}_{i,t-1}(\text{ind}_{-j,t} - m_{-j,t})$ (note: do **not** subtract $\hat{\alpha}_{t-1}$, so $e_t$ retains stock $j$'s abnormal drift!). Then sum $e_s$ over `{5, 20, 60}` days (with 120d total warm-up seeded from `2011` and `2019` per Item N4).
     - **Option B (60d-only warm-up):** Fit OLS with intercept on `[t-59..t]` (with ridge shrinkage on $\beta$) and define 60-day residual momentum as $\hat{\alpha}_t / \hat{\sigma}_{e,t}$ (the information ratio of the 60d alpha), while summing `[t-w+1..t]` residuals $\hat{\alpha}_t + \hat{e}_s$ (including $\hat{\alpha}_t$!) for $w \in \{5, 20\}$.
  2. Pin LOO fallback: require `K_t - 1 >= 3` valid peers in `I(j, t)` on day $t$; otherwise set `ind_{-j,t} - m_t = 0` (or `NaN`, falling back to 1-factor market model) and use contemporaneous PIT `I(j, s)` on each historical day $s$ inside the 60-day window.

---

### N2. [BLOCKING] Within-day stock shuffle control is broken for market/industry-level features, and raw market/industry scalars risk repeating `E015`/`E025` LightGBM cross-day overfitting

- **Evidence:**
  1. **Shuffle control fails to neutralize day-level scalars:** §1 includes *"The market part, the industry part and the residual part, kept separate"* over 5 and 20 days. Any day-constant market feature (`m_5d`, `m_20d`) is **100% invariant** to shuffling across stocks within each day! Even exposure-scaled `β_m · m_5d` retains its daily cross-sectional mean `mean(β_m) · m_5d ≈ m_5d`, which survives within-day shuffling and lets LightGBM still split on market regimes!
  2. **Strong negative prior from `E015` (I019) & `E025` (I028) on feeding level market/sector returns into LightGBM:** In `ideas.csv`, `I019 (E015)` found market-state features **harmed** LightGBM (`ΔIC = −0.008`), and `I028 (E025)` found adding sector/leader level returns to `C1_POS` **significantly degraded** `L1` (`ΔIC = −0.00517, HAC t = −2.36, p_Holm = 0.0296`) because *"板块/龙头水平收益占22%+树增益导致跨日过拟合"*! Putting raw `m_5d`, `m_20d`, `ind_5d`, `ind_20d` directly into the `m = 1` primary `L1+D` arm risks poisoning the entire study with cross-day tree overfitting even if residual momentum and idio vol genuinely help!
  3. **Vague control criterion & `colsample_bytree` dilution:** *"ΔIC must be ≈ 0"* has no quantitative pass/fail bound. Adding 24 pure-noise columns to LightGBM with `colsample_bytree < 1` typically produces slightly **negative** `ΔIC_shuf` (feature-subsampling dilution) rather than exact `0`, while any positive `ΔIC_shuf` signals a pipeline/capacity bug (as caught in `E039` when `NegCtrl-shuffle t = +2.01` halted the arm).
- **Concrete fix:**
  1. **Cross-sectionally neutralize pure level regime scalars inside primary Block D** (or exclude day-constant `m_5d`/`m_20d` completely!):
     - Do **NOT** put day-constant `m_5d` / `m_20d` into LightGBM. Replace them with cross-sectionally informative quantities: stock's **market-beta component relative to market** (`(β_m − 1) · m_w`, or cross-sectionally z-scored `β_m · m_w`), **industry excess over market** (`ind_{-j,w} − m_w`, which varies across 28–31 industries on day $t$ — though still audit its tree gain share in §2 to catch E025-style overfitting!), **stock excess over industry** (`r_w − ind_{-j,w}`), and **residual component** (`e_w`).
     - If you want to test raw `m_5d`/`m_20d` interactions with stock moves, test them ONLY in an explicit secondary ablation — do not risk sinking the primary `m = 1` arm with the known `E015`/`E025` failure mode!
  2. **Fix the negative control:** Permute Block D rows **jointly across eligible stocks within each day** (preserving within-block correlations), **AND** circularly shift the **date index** of Block D by a random offset `≥ 60` trading days (destroying any residual day-level market-regime alignment!). Pin quantitative control gates: require `ΔIC_shuf < +0.001` (and `t_shuf < 1.5`, failing closed if breached) AND `ΔIC(L1+D − L1_shuf) > 0` with `p_joint < 0.05`. Also run `L1_base` through the **exact same training script** and assert `max|diff| < 1e-6` against archived `L1_expanding_M_hist.parquet` (matching `E057` §1) so library/seed drift cannot masquerade as `ΔIC`.

---

### N3. [BLOCKING] Intraday residual construction (§1) suffers Epps attenuation, `09:30` auction-bar / `2018-08-20` SH closing-auction regime breaks, and RAM/compute risks

- **Evidence:**
  1. **Epps effect / nonsynchronous trading on 1-minute microcaps:** `E056 P3` proved `L1`'s edge sits heavily in the **illiquid microcap tail**. Illiquid A-shares have zero volume on 30–60% of 1-minute bars. Regressing synchronous 1-minute stock returns on 1-minute EW-market returns within a single day suffers severe **Epps attenuation** ($\hat{\beta}_{\text{intra}} \to 0$ purely as a proxy for illiquidity) and high single-day estimation noise (~240 noisy bars, many zero or limit-locked).
  2. **Microstructure & regime breaks inside 2011–2024:**
     - `dataset.py` lines 24–25 filter `minute.is_between(570, 900)`, which includes the `09:30` auction bar (`570`) when present (`I069 / E058` explicitly dropped `09:30`), while `hist_oos/README.md` notes pre-2019 minute opens are first continuous trade rather than `09:25` auction.
     - **SH closing call auction break (`2018-08-20`):** Before `2018-08-20`, SH traded continuously through `15:00` while SZ had a `14:57–15:00` closing call auction (zero prints at `14:58–14:59`). Regressing 1-min returns during `14:30–15:00` mixes asynchronous auction prints across exchanges!
     - **Circuit-breaker days (`2016-01-04`, `2016-01-07`):** Market halted early (`~13:34` and `~09:59`); no `14:30–15:00` bars exist (`NaN` handling unspecified).
     - **Limit-locked & thin-bar days:** Limit-locked stocks have `mr = 0` for hours (artificially giving `idio_rv = 0` and `β_intra = 0`).
  3. **Memory / streaming risk:** 14 years (`2011–2024`) of 1-minute data is **~2.9 billion rows**. Loading full years in memory will blow past the 12 GB local RAM cap.
- **Concrete fix:**
  1. **Aggregate to 5-minute bars (`09:35..15:00`, strictly dropping `09:30` auction bar; 48 bars/day)** before computing intraday EW-market returns and residuals! Five-minute sampling cuts Epps attenuation dramatically, absorbs the `14:57–15:00` closing-auction print cleanly into the final `14:55–15:00` bar (mitigating the `2018-08-20` SH/SZ mismatch!), and shrinks memory/runtime by 5×.
  2. **Stabilize intraday beta:** Estimate `β_intra` by pooling the stock's **5-minute returns over the causal 5-day window `[t-4..t]`** (240 clean 5-min bars, ridge-shrunk toward `1.0` — or simply use the lagged daily `β_{m,t-1}` from the daily block!), then compute day-$t$ **intraday residual RV** (`sqrt(Σ (r_{5m} − β·m_{5m})²)`) and **residual 14:30–15:00 move** (`r_{14:30..15:00} − β · m_{14:30..15:00}`, `NaN` when `< 6` bars exist in `14:30..15:00` such as circuit-breaker days). Exclude stocks with `< 200` 1-min bars or `amount == 0` from the day's EW-market 5-min return `m_{5m}` (causal at `t` close).
  3. **Mandate month-by-month streaming** (matching `dataset.py:build_daily`), writing monthly intraday Block D parquets (`≤ 2 GB` peak RSS) and asserting schema/timestamp parity across `data_quark/minute/{2011..2020}`, `2021.parquet`, and `2022–2024` minute parquets before building.

---

### N4. [BLOCKING] Unaudited PIT SW-L1 coverage/taxonomy breaks (2014 & 2021) and 2022–2024 data/warm-up gaps (`120d` warm-up breaks `FC_START = 2020-04-10`)

- **Evidence:**
  1. **PIT SW-L1 coverage, taxonomy transitions, and `NULL` handling:** `attach_sw_pit_unified` (`cleaning.py` lines 570–619) correctly enforces backward `join_asof(start_date <= date)` without backfilling, leaving unmapped early/BSE rows as `NULL`. However, v0.1 does **not** audit:
     - `sw_l1` non-null coverage in `2011–2013` and for **BSE (`8*/4*/92*`)** in `2022–2024`;
     - **NEVER group `sw_l1 IS NULL` into a single fake industry** (common Polars `group_by("sw_l1")` bug! Polars groups all `NULL`s together into one giant bucket!);
     - **Shenwan taxonomy revisions (SW2014 in 2014: 23→28 industries; SW2021 in Dec 2021: 28→31 industries)** — right on the `2021→2022` discovery/replication seam! Also check whether `SW_PIT_PATH` uses contemporaneous historical taxonomy or backfilled SW2021 labels (document transparently if backfilled).
  2. **2022–2024 warm-up gap (`120d` > `2020-04-10`):** In `NNOPT` (`STEP0.md`), `FC_START = 2020-04-10` (~65 trading days into 2020), achieved by seeding `POS_15` from `2019` (`daily_ext_2011_2019.parquet`). Under Option A (lagged 60d beta + 60d residual momentum), Block D needs **120 trading days** of warm-up. Building D *"on the 2020–2024 panel"* without 2019 seeding leaves Block D **100% NaN until July 2020**, creating a 3-month missing-feature hole inside the 2020–2024 NNOPT training window!
  3. **2022–2024 minute files & cadence mismatch:** `hist_oos/README.md` only verifies minute files through `2021`. Replication needs verified `2022–2024` minute parquets (`D:\quant\{2022,2023,2024}.parquet` with `<= 2024-12-31` hard cap!) and `2019` daily warm-up. Also note discovery uses **quarterly** `L1` (2–10y expanding history) while replication uses **monthly** `L1` (2–4.5y expanding history, starting `2020-04-10`).
- **Concrete fix:**
  1. **Add a mandatory Step 0 Data Audit (zero labels/IC):** Print per-year (`2011..2024`) `sw_l1` non-null coverage on `eligible` stocks (overall and BSE separately), unique `sw_l1` counts per year (flagging any taxonomy jump), min/median daily industry size $K_t$, and minute-parquet bar-count/timestamp audit for `2011..2024`. Explicitly filter `sw_l1.is_not_null()` before computing industry LOO averages so `NULL`s are never pooled into a fake sector (assigning `NULL`-industry stocks market-only decomposition).
  2. **Seed 2020–2024 daily Block D from `daily_ext_2011_2019.parquet` starting `2019-06-01`** (mirroring `_compute_pos_15_stitched` in `nnopt/data_prep.py`, where `2019→2020` hfq continuity is already verified 100.00%!) and `2019` minute files (or 5-day intraday warm-up starting `2020-01-02`, live by `2020-01-09` well before `FC_START = 2020-04-10`). Enforce `date <= 2024-12-31` on every read.

---

### N5. [MAJOR] Power, `MDE80`, statistical test parameters, replication gate redundancy, and missing long-leg / portfolio promotion guard

- **Evidence:**
  1. **Power of `ΔRankIC` (feasibility check + missing `MDE80`):** Scaling from `E025` (`HAC6 SE ≈ 0.0022` on 3y 2022–2024) and `E057` (`Boot SE ≈ 0.0017` on 7y), 9-year (`2013–2021`, ~2,185 days) paired `ΔRankIC` has expected `SE ≈ 0.0011–0.0016`, giving **`MDE80 ≈ 0.0027–0.0040`** at one-sided $\alpha = 0.05$, $m = 1$ (well-powered for a ~2–3% relative IC lift on base IC `0.155`, and reasonably well-aligned with `≥ 6/9 years` which has ~80–89% power at `ΔIC = +0.003`). However, v0.1 omits the house **blinded `MDE80` report**, omits **bootstrap parameters** (block length `b`, draw count `B`), omits **which RankIC mask is primary** (`all eligible` vs `ex_open_limit` — `E025` used `ex_open_limit` as primary!), and sets no `t` floor on `ex-2015`.
  2. **Redundant replication gate & missing house lenses:** *"Required: ΔIC ≥ 0 and t > −1"* is algebraically redundant (`ΔIC ≥ 0 ⇒ t ≥ 0 > −1`), and completely omits the mandatory **`ex-BSE` and `ex-2024-09..11`** lenses on 2022–2024!
  3. **IC vs Long-Only Portfolio Disconnect (`E046 Track U` risk):** `E046 Track U` raised `IC_SR` by +31% while collapsing long-only Module B (`+6.88% → −4.61%`) by stripping low-vol protection; `E019` showed 2/3 of `L1` IC sits in the unshortable bottom decile `D1`. Passing full-cross-section `ΔRankIC` does not guarantee long-only Top-100 improvement.
- **Concrete fix:**
  1. Pin primary estimator: paired daily `ΔRankIC` on **`ex_open_limit` eligible stocks** (also reporting `all eligible`), `p_joint = max(p_HAC(L=10), p_boot(stationary, b=20, B=5000)) < 0.05` (one-sided), `ex-2015` same sign with `t > 1.5`, and `ΔIC > 0` in `≥ 6/9` years. Compute and report `MDE80(ΔIC)` (from paired null/shuffle dispersion, or stated as standard post-hoc precision alongside `SE`).
  2. Fix 2022–2024 replication gate to match house convention: require **`ΔIC ≥ 0` in `Full`, `ex-BSE`, and `ex-2024-09..11`** (or `ΔIC > −0.001` and `t > −1.0` in all 3 lenses if intending a true no-reversal tolerance rather than strict `≥ 0`!).
  3. Add a **top-decile / Top-100 long-leg lift** (`D10 − EW` and `Top-100` mean `hold_resid5`) and explicitly state in §2 that passing `ΔRankIC` promotes Block D only to a **portfolio-level Module B confirmation gate** (not directly into production unless Module B net `ΔLogG ≥ 0` and size/vol exposure audit is clean).

---

### N6. [MAJOR] Unfrozen feature list (`20–24 features`) and division-by-zero blowup in `|residual| / |total|`

- **Evidence:**
  1. §1 says *"20–24 features"* without locking exact names, formulas, or NaN/epsilon handling.
  2. **`|residual| / |total|` ("own-move share") explodes near zero:** When a stock's 5-day return is near zero (`r_5d ≈ 0.0001`) because its market move (`+3%`) and residual move (`−3%`) offset, `|e_5d| / |r_5d| = 300`, creating extreme unbounded spikes.
  3. *"Sign agreement of stock, industry and market over 5 days"* has multiple incompatible definitions (5-day cumulative sign indicator vs 5-day fraction of daily sign matches).
- **Concrete fix:**
  1. Freeze an **exact numbered table of Block D features** (e.g., exact count = 20 or 22) in `v0.2` before writing build code, specifying exact formulas, windows, `min_obs`, and `eps`.
  2. Replace `|residual| / |total|` with the **bounded own-move share** in `[0, 1]`:
     $$\text{own\_share}_w = \frac{|e_w|}{|e_w| + |\hat{\beta}_m m_w| + |\hat{\beta}_i (\text{ind}_{-j,w} - m_w)| + 10^{-6}}$$
     (or variance-based `idio_vol / (total_vol + 1e-6)`).
  3. Pin exact sign-agreement encoding (e.g., `sign(r_5d) * sign(ind_{-j,5d})` and `sign(r_5d) * sign(m_5d)`, or `mean_{s=t-4..t} 1[sign(r_s) == sign(ind_{-j,s})]`, bounded in `[0, 1]`).

---

### N7. [MINOR] Compute budget in §3 undercounts total LightGBM fits by ~5×

- **Evidence:** §3 budgets *"36 quarterly LightGBM fits × 2 arms"* (72 fits), omitting the **shuffle control** (`+36`), **5 sub-block ablations** (`+180`), and **2022–2024 monthly replication** (`36 × 2 = +72`), totaling **360 fits** (~3–4 hours on Kaggle CPU at ~30–50s/fit from `STEP0.md`, or ~1 hour if sharded across 4 jobs). Also, `L1` with `colsample_bytree < 1` has seed variance across feature additions; a single seed on 36 folds can add ~`±0.0004` noise to `ΔIC`.
- **Concrete fix:** Update §3 compute budget to explicitly account for all ~360 fits (sharded cleanly into: Shard 1 = `L1_base` + `L1+D` + `L1+D_shuf` on 2013–2021 [108 fits]; Shard 2 = 2022–2024 replication [72 fits]; Shard 3 = 5 sub-block ablations [180 fits, run only if primary passes or sharded separately]). Confirm `L1_base` bit-parity on Fold 0 before launching the full 36-fold run.

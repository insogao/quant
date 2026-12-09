# L7 IND1 Part C (`I049` / `E052`) — Frozen Pre-Registration Spec: Theme Contagion (`2011–2019` Discovery, `2020–2024` Replication)

- **Frozen timestamp:** 2026-12-07 (written BEFORE running `study_c.py`)
- **Authoritative parent spec:** [`L7_IND1_SYNTHESIS_v0.2.md`](file:///D:/quant/research_reframe/l7_design/L7_IND1_SYNTHESIS_v0.2.md) §0 & §C + Architect Gate Decision 2026-12-07 ([`AUDIT.md`](file:///D:/quant/research_reframe/l7/ind1/AUDIT.md) §0.4)
- **Protocol (verbatim):** 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

## 1. Reclassification & Data Boundaries
- **Primary Discovery Span:** **`2011–2019`** daily data (`D:\quant\research_reframe\data\daily_ext_2011_2019.parquet`) — NEVER previously used for this question (eliminates overlap with I028/I040/I043 on 2022–2024). Sub-periods checked: `2011–2015` and `2016–2019`.
- **Replication Span (Descriptive):** **`2020–2024`** daily data (`common.data.load_truncated_panel`, strictly `<= 2024-12-31`, zero pre-`2021-11-15` BSE rows).
- **Hard date cap:** `<= 2024-12-31` asserted on all loads (`assert_le_2024`); never touch `D:\quant\qmt`.
- **Execution baseline:** Canonical **`EXEC_v2`** ([`common/exec_v2.py`](file:///D:/quant/research_reframe/common/exec_v2.py)) + mandatory `VWAP5` (`09:31–09:35`) and `NearLimit50` lenses on replication economic sleeves; `0.2%` round-trip cost on event P&L.
- **Universe:** BSE and STAR stay in universe (`ex-BSE` is a lens only); ST and D1 stay in universe.

## 2. Theme Construction (Minimum `>= 8` Active Members per Theme-Day)
1. **Primary theme (`sw_l2`):** Strictly Point-in-Time Shenwan Level-2 industry from `sw_industry_pit.parquet` (`start_date <= date`, `start_date < 2025-01-01`, code-rename unified via `SW_RECODE_MAP`, NEVER backfilled).
2. **Secondary theme (`corr_cluster`, in Romano–Wolf family):** Monthly re-estimated correlation clusters built strictly causally from trailing **60-day daily market-residualized returns** (`<= month_start - 1`), hierarchical average-linkage clustering on correlation distance `1 - rho` targeting ~80 clusters and retaining clusters with `>= 8` active members.
- **Anti-contamination rule:** Residual returns used for infection and outcomes are residualized on the **equal-weight market return ONLY** — NEVER residualized on the industry/cluster that defines the theme.

## 3. Infection & Reproduction Number `R_t` (Strictly Causal `<= t`)
- **Daily market-residualized return:** $r_{\text{mkt\_res}}(i, t) = r_{1d}(i, t) - \bar{r}_{\text{EW}}(t)$.
- **Infection on day `t` (`infected(i, t)`):**
  - Statutory board limit-up close (`is_limit_up == True`, excluding uncapped IPO days), **OR**
  - $(r_{\text{mkt\_res}}(i, t) > 2 \cdot \sigma_{60}(i, t-1)) \;\land\; (\text{amount}(i, t) > 2 \cdot \text{median}_{20}(\text{amount}, i, t-1))$,
  where $\sigma_{60}(i, t-1)$ is the trailing 60-day std of $r_{\text{mkt\_res}}$ (`min_obs=20`) and $\text{median}_{20}$ is the trailing 20-day median amount (`min_obs=10`), both strictly ending at `t-1`.
- **Primary `R_t` — Cori et al. (2013) Bayesian renewal estimator:**
  - Theme daily incidence: $I_{g, t} = \sum_{i \in g} \text{infected}(i, t)$.
  - Geometric serial interval with mean `2.0` days ($p = 0.5$, $w_s \propto 2^{-s}$ for $s = 1, \dots, 14$, normalized to sum to 1).
  - Total infectiousness: $\Lambda_{g, t} = \sum_{s=1}^{14} w_s I_{g, t-s}$.
  - 7-day window posterior mean with Gamma prior $(a = 1.0, b = 1.0)$ (prior mean 1, SD 1):
    $$R^{\text{Cori}}_{g, t} = \frac{1.0 + \sum_{u=t-6}^{t} I_{g, u}}{1.0 + \sum_{u=t-6}^{t} \Lambda_{g, u}}$$
- **Secondary `R_t` — Hawkes self-exciting ratio (`R_hawkes`, in Romano–Wolf family):**
  - Exponentially decaying self-exciting intensity $h_{g, t} = \sum_{s=1}^{20} e^{-s/2} I_{g, t-s}$, normalized branching ratio $R^{\text{Hawkes}}_{g, t} = \frac{1.0 + \sum_{u=t-6}^{t} I_{g, u}}{1.0 + \sum_{u=t-6}^{t} h_{g, u}}$.

## 4. Frozen Primary Contrast (`C_Primary`, 1 of `m = 4` IND1 Holm Primaries)
- **Sample:** **Uninfected members** (`infected(i, t) == False`) of active `sw_l2` themes (`n_members >= 8`), tradable on `t` and `t+1`, contiguous non-suspect `t+1..t+4`, **excluding** names blocked at `t+1 open` under `EXEC_v2` `at_limit_exec_v2` (one-price or opening limit-up buy block).
- **Target (`y_3d_res(i, t+1)`):** Next-3-day open-to-open market-residualized return:
  $$y_{3d}(i, t+1) = \frac{\text{adj\_open}(i, t+4)}{\text{adj\_open}(i, t+1)} - 1, \qquad y_{3d,\text{res}}(i, t+1) = y_{3d}(i, t+1) - \overline{y}_{3d}(\cdot, t+1)$$
- **Incremental regression (within `date` FE — NEVER theme FE!):**
  $$y_{3d,\text{res}}(i, t+1) = \beta_C R^{\text{Cori}}_{g, t} + \gamma_1 \text{theme\_ret3}_{g, t} + \gamma_2 I_{g, t} + \gamma_3 \frac{I_{g, t}}{N_{g, t}} + \gamma_4 \text{ret5}_{i, t} + \text{size\_tercile}_{i, t} + \text{liq\_tercile}_{i, t} + \alpha_t + \varepsilon_{i, t+1}$$
  where `size_tercile` (proxied causally by trailing-20d median daily amount / `size_proxy` rank tercile) and `liq_tercile` (proxied causally by trailing-20d turnover/volume-stability or Amihud illiquidity `|ret1|/amount` tercile so size & liquidity capture distinct dimensions consistently on both `2011–2019` and `2020–2024`!) enter as indicator dummies.
- **Standard errors:** Cameron–Gelbach–Miller (2011) **two-way clustered SEs** by **day (`date`)** and **theme (`sw_l2`)**.
- **Pass criteria (ALL required; NO extension budget on failure):**
  1. `R_t` incremental two-way clustered **`t > 3.0` on `2011–2019` discovery**;
  2. **Same sign in BOTH `2011–2015` AND `2016–2019`**;
  3. **Same sign on `2020–2024` replication, with `t > 2.0`**;
  4. **Holds in `ex-BSE` and `ex-2024-09..11` lenses** on `2020–2024` (same sign, `t > 2.0`).

## 5. Secondary Specs (Romano–Wolf Stepdown Family, Total Declared Specs = 7)
1. `C_Primary`: `sw_l2` themes, Cori `R_t`, all uninfected members (`n_members >= 8`).
2. `C_ActiveEpidemic`: `sw_l2` themes, Cori `R_t`, restricted to active-epidemic theme-days (`sum_I_7d >= 2`).
3. `C_DeltaRt`: `sw_l2` themes, rising-epidemic change `ΔR_t = R_t - R_{t-3}` (with same controls).
4. `C_RtRisingFlag`: `sw_l2` themes, indicator `I(R_t > 1.0 & R_t > R_{t-1})` ("buy when `R_t` rising above 1").
5. `C_Hawkes`: `sw_l2` themes, Hawkes self-exciting ratio `R_hawkes`.
6. `C_CorrCluster_Cori`: monthly 60-day daily-residual correlation clusters (`>= 8` members), Cori `R_t`.
7. `C_CorrCluster_Hawkes`: monthly correlation clusters, Hawkes `R_hawkes`.

- **Controls & Economic Evaluation:**
  - Null control: within-day shuffled `R_t` across themes (must be null, `|t| < 2`).
  - Event P&L (`R_t > 1` & rising entry into uninfected members, exit when `R_t < 1` or after 3d) at `0.2%` round-trip cost on `2011–2019` and `2020–2024`.
  - Full `EXEC_v2` (+ mandatory `VWAP5` and `NearLimit50` lenses) Module B ledger & `L1` orthogonality on `2022–2024`.

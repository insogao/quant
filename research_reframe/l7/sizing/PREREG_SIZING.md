# Pre-Registration: L7 SIZING v0.2 (`I070` / `E060`) — Discrete `p/b` Kelly Tilt & Exposure Leg

- **Frozen at:** `2026-12-08` (strictly BEFORE any Leg A / Leg B evaluation portfolio returns are computed).
- **Design spec:** `research_reframe/l7_design/L7_SIZING_SYNTHESIS_v0.2.md` (superseding v0.1 after blocking Opus & Gemini reviews).
- **Gate 2 audit record:** `research_reframe/l7/sizing/GATE2_STAGE0_DEGENERACY.md` (zero evaluation portfolio returns; signed off `2026-12-08`).
- **Hard Data Policy:** `date <= 2024-12-31` asserted on every input, trade ledger, calibration refit, and evaluation slice. `2025+` is strictly untouched.
- **2022–2024 Protocol Notice (verbatim, mandatory in `REPORT_SIZING.md`):**
  > 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

---

## 0. Pre-Unblinding Gate 2 Decisions (Locked 2026-12-08, Before Any Evaluation Return)

1. **Stage 0 Predictive Gate (`O_t` -> next non-overlapping 5-day V0 return on `2014–2021`, `N = 369` OOS periods): `FAIL`.**
   - Primary `O_t` (`exact_net_payoff`): `CT OOS R² = -0.014985` (req `>= 0.005`), `Clark–West HAC t = +0.456` (`p_1s = 0.324`, req `>= 1.96`), `ex-2015 R² = -0.01421` (`t = +0.17`), positive years `3/8` (`R²`).
   - All variants (`exact_net_payoff`, `literal_minus_c`, equal-weighted `O_t_ew`), all 5 non-overlapping phase offsets (`phase 0..4`: `R² ∈ [-0.0239, -0.0124]`, `CW t ∈ [-0.08, +0.50]`), and all `12/12` non-gating diagnostics (`L1` level/dispersion, 6 `mkt_state` scalars, 3 `N2` predictors) have negative `CT OOS R²` and fail.
   - **Consequence (locked per §0 & §3):** **Leg B (`B1` Δlog-growth and `B2` ΔUlcer vs `Const(ē)`) counts as `FAILED_STAGE0`.** The primary multiplicity family stays fixed at **`m = 3`** with `B1` and `B2` slots spent (`p = 1.0`, no alpha relaxation for `A1`), and Leg B is reported descriptively only. **`A1` (Leg A fully-invested Kelly-shaped tilt) is the sole surviving primary.**
2. **Pre-Unblinding Degeneracy Audit (`2014–2021` calibration weights only): `NON-DEGENERATE`.**
   - Under `exact_net_payoff` (`cap = 3%`, `floor = 0.25%`): mean weight at 3% cap = `4.26%` (`P50 = 0.0%`, `P90 = 18.0%`), mean base-book names at `0` (`f*_net <= 0`) = `13.94%`, mean active names = `86.06 / 100` (`0` zero-active days), mean HHI = `0.0151` (`Eff. N = 66.2`).
   - Pre-declared `>50%` degeneracy trigger is **NOT** breached -> **Pure Kelly `A1`** stands as primary (no switch to `0.5·EW + 0.5·Kelly`; `0.5·EW + 0.5·Kelly` is retained as secondary `S13_half_kelly_ew`).
3. **Cost-Unit Formula Lock (`2026-12-08`, pre-unblinding):**
   - **Rationale:** `f*_cell = p - (1 - p) / b = (p·w - (1 - p)·l) / w = E[r_gross] / w` is dimensionless in units of average winning-trade magnitude `w` (~`8%–10%`). Literally subtracting fractional stock cost `c_i` (`f*_cell - c_i`) scales cost down by `w` (`~12–16x`), placing the zero-crossing at `E[r_gross] = w · c_i` instead of `E[r_gross] = c_i`.
   - **Locked Primary Formula (`exact_net_payoff`):**
     $$b_{\text{net},i} = \frac{\max(w_{\text{cell}} - c_i,\ 10^{-6})}{l_{\text{cell}} + c_i}, \qquad f^*_{\text{net},i} = \begin{cases} p_{\text{cell}} - \dfrac{1 - p_{\text{cell}}}{b_{\text{net},i}} & \text{if } c_i < w_{\text{cell}}, \\ -1 & \text{if } c_i \ge w_{\text{cell}}, \end{cases}$$
     which is unit-consistent and crosses zero at exact breakeven `E[r_gross] = c_i`.
   - **Descriptive Check Only:** `literal_minus_c` (`f*_cell - c_i`) is retained strictly as descriptive secondary `S12_literal_c`.

---

## 1. Execution, Fee Schedule, Spans & Base Book (`V0`)

- **Execution engine:** Canonical `EXEC_v2` fills (`open(t+1)`, board- & ST-specific statutory limit blocks, 60-day stale suspension write-off `-50%`, A-share 100-share lot rounding, 200-share STAR lots, T+1 enforcement, exact daily NAV/cash identity `< 1e-5`).
- **Primary Fee Schedule (`EXEC_V2_USER_FEE`):**
  - Commission: `0.85‱` (`0.000085`) per side, `0.0 RMB` minimum;
  - Transfer fee: `0.1‱` (`0.00001`) per side;
  - Historical stamp duty: `0.1%` on sell before `2023-08-28`, `0.05%` on sell from `2023-08-28` onward, `0` on buy;
  - `decision_v3` tick half-spread `max(5bp, 0.5 * 0.01 / price)` and square-root impact `min(10%, σ · sqrt(V / amt20))`.
- **Cash yield:** `0.0%`.
- **Primary starting capital:** `1,000,000 RMB` (`300,000 RMB` lot-constraint check in secondary `S14_cap300k`).
- **Mandatory parallel fee & execution lenses (reported for `A1` vs `V0` & `InvVar`):**
  - Canonical `EXEC_V2_DEFAULT` (`2.0‱`, `5 RMB` min);
  - `VWAP5` fill lens (`EXEC_V2_USER_FEE` with `use_vwap5_fill=True`);
  - `NearLimit50` CRN lens (`EXEC_V2_USER_FEE` with `near_limit_fill_prob=0.50`, `near_limit_seed=20261207`).
- **Spans & Warm-up:**
  - **Discovery (`2014-01-02 .. 2021-12-31`):** uses `panel_2011_2021.parquet` + `L1_expanding_M_hist.parquet`. `2013` is calibration-only (`5,859` V0 closed trades across `2013–2021`). Ledgers warm up for ~60 trading days (`2013-10-01 .. 2013-12-31` on preliminary V0/EW weights; scoring starts `2014-01-02`).
  - **Replication (`2022-01-04 .. 2024-12-31`, no-reversal check):** uses `panel_trunc_2024-12-31_*.parquet` + `L1_expanding_M.parquet`, with calibration history from `2013–2021` OOS V0 trades expanding quarterly through `2024`. Ledgers warm up `2021-11-01 .. 2021-12-31`; scoring starts `2022-01-04`.
- **Base Book (`V0`):** Module B wide-hold rank buffer (`m = 100`, `h = 5`, `exit_mode = "percentile"`, `exit_q = 0.30`, causal size-tercile caps `(33, 33, 34)`), equal-weight entry sizing, **NO price stops** (falsified in E056), run on identical `EXEC_V2_USER_FEE`.

---

## 2. Walk-Forward `p/b` Calibration & Leg A Primary (`A1`)

### 2.1 Trade Definition & 30 Calibration Cells
- **Trade:** one closed `V0` holding (entry at `open(t+1)`, exit by Module B rank buffer; includes `-50%` stale exits if any).
- **Cells (`10 × 3 = 30`):**
  - `10` deciles of **raw L1 score** (at signal close `t = entry_i - 1`), using empirical decile edges frozen on the purged calibration window's top-100 V0 trades (NOT within-day percentiles, so score magnitude varies day to day);
  - `× 3` causal daily cross-sectional `vol20` terciles `{0, 1, 2}` among scored eligible stocks on `signal_date`.
- **Quarterly walk-forward refit with strict exit-date purge:**
  - Refit on the first trading day of each calendar quarter (`32` quarters in `2014–2021`, `12` quarters in `2022–2024`).
  - **Strict purge:** include ONLY trades with `exit_date < refit_date`.
  - **Winsorisation:** clip `gross_ret = exit_value / entry_value - 1` at the `[1%, 99%]` quantiles computed strictly inside the purged fit window.
  - **Empirical Bayes shrinkage (`k = 50` trades) toward the all-cell pool `(p_pool, w_pool, l_pool)`:**
    - `p_c = (n_win + k · p_pool) / (n_c + k)`
    - `w_c = (Σ_{r>0} r + k · p_pool · w_pool) / (n_win + k · p_pool)`
    - `l_c = (Σ_{r<=0} |r| + k · (1 - p_pool) · l_pool) / (n_loss + k · (1 - p_pool))`
    - `b_c = w_c / l_c`, `f*_c = p_c - (1 - p_c) / b_c`.

### 2.2 Stock-Specific Causal Costs & Leg A (`A1`) Weight Projection
- At close of day `t`, compute causal one-way fractional costs `c_buy(i, t)` and `c_sell(i, t)` at nominal slot value `NAV_t / 100` under `EXEC_V2_USER_FEE` (using `close(t)`, `vol20(t)`, `size_proxy(t)`, date `t` stamp duty).
- **Asymmetric sunk-cost hurdle:**
  - Already-held position: `c_i = c_sell(i, t)` (entry cost is sunk);
  - New candidate entry: `c_i = c_buy(i, t) + c_sell(i, t)` (full round-trip hurdle).
- Compute `f*_net(i, t)` via locked `exact_net_payoff`.
- **Leg A (`A1`) target weights:**
  - Active names (`f*_net > 0`) receive `w_i ∝ f*_net(i)`, iteratively projected onto `Σ w_i = 1`, `w_i ∈ [0.25%, 3.0%]` (excess above `3%` redistributed pro rata).
  - Names with `f*_net <= 0` receive **`w_i = 0`** (pass line within the base book; freed weight reallocated pro rata).
- **Ledger rebalance rule (`A1` primary = `drift`):**
  - Same candidate selection (`m = 100`, tercile caps `(33, 33, 34)`) and Module B rank-buffer exits (`h = 5`, `exit_q = 0.30`) as `V0`, PLUS exit any held name whose `f*_net <= 0` at a review (`i+1 >= due`).
  - Retained active positions (`w_i > 0`) **drift** without adding on dips; trim only if realized weight exceeds `3.75%` (`1.25 × cap`).
  - Available cash is allocated to new entries proportional to target weights `w_i(t)` capped at `3.0%` per name (100-share lots, EXEC_v2 blocks).
- **Mandatory Controls (`A1` must beat BOTH):**
  1. `V0_EW`: identical base book, equal-weight entry tickets (`NAV / 100`).
  2. `InvVar`: identical base book & drift ledger, weights `w_i ∝ 1 / max(vol20_i^2, vol20_q10^2)` projected onto `[0.25%, 3.0%]`.

---

## 3. Primary Inference (`m = 3`, `B1`/`B2` Spent) & Pass Rules

- **Primary family (`m = 3` locked):**
  - `A1`: `Δlog-growth(A1 − V0)` annualized (surviving primary);
  - `B1`: `Δlog-growth(B_dyn − Const(ē))` — **FAILED at Stage 0** (`p_slot = 1.0`, reported descriptively);
  - `B2`: `ΔUlcer(Const(ē) − B_dyn)` (positive = lower Ulcer) — **FAILED at Stage 0** (`p_slot = 1.0`, reported descriptively).
- **Test statistic (`A1`):** one-sided `p_joint = max(p_HAC, p_boot)` on paired daily log-return difference `d_t = log(1 + r_{A1,t}) - log(1 + r_{V0,t})`:
  - Newey–West HAC with `L = 10` lags;
  - Stationary bootstrap (Politis & Romano 1994) with mean block length `b = 20` and `B = 5,000` draws;
  - Holm step-down across `m = 3` -> **`p_Holm(A1) = min(1.0, 3 · p_joint(A1))`**.
- **Conjunctive Pass Rules for `A1` (ALL must hold -> `PASS_CANDIDATE`, else `FAIL_CLOSED`):**
  1. `p_Holm(A1) < 0.05` on `Δlog-growth(A1 − V0)` **AND** beats `InvVar` control (`Δlog-growth(A1 − InvVar) > 0` with one-sided `p_joint < 0.05`).
  2. Same sign `ex-2015` (`Δlog-growth_ex2015(A1 − V0) > 0`, with seam-reset HAC/bootstrap across `2014-12 / 2016-01`).
  3. Calmar does not get worse (`Calmar(A1) >= Calmar(V0)` on `2014–2021`).
  4. *(Rule 4 applies to `B1`/`B2` vs `ExpShuffle(b=20, B=500)` — already `FAILED_STAGE0`, reported descriptively.)*
  5. No reversal on `2022–2024` across all 3 lenses (`Full`, `ex-BSE`, `ex-2024-09..11`): `Δlog-growth >= 0` AND `t_HAC > -1.0`.

---

## 4. Enumerated Secondary Surface (`M_sec = 14`, Descriptive Romano–Wolf)

One-at-a-time perturbations around `A1` (and descriptive Leg B floor checks), evaluated with Romano–Wolf step-down (`B = 2,000`, `b = 20`):

| ID | Description | Perturbation vs `A1` |
|---|---|---|
| `S01_k20` | Light shrinkage | `k = 20` (vs `50`) |
| `S02_k100` | Heavy shrinkage | `k = 100` (vs `50`) |
| `S03_cap2` | Tighter single-name cap | `cap = 2%` (vs `3%`) |
| `S04_cap5` | Looser single-name cap | `cap = 5%` (vs `3%`) |
| `S05_sunk_exit` | Sunk-cost-aware model exit | Exit held position when `E[r_gross] < -c_sell` instead of rank-buffer `exit_q = 0.30` |
| `S06_addon_dip` | Add-on-dip target rebalance (25% band) | Weekly rebalance to target `w_i` when `|w_act - w_tgt|/max(w_tgt,0.005) > 0.25` (tops up fallen names with `f*_net > 0`) |
| `S07_addon_dip_noband` | Add-on-dip strict target rebalance (0% band) | Weekly rebalance to exact target `w_i` (no band) |
| `S08_n2_only` | `N2` predictions (`2014–2021`) | Replace `L1` with `N2_expanding_M_hist.parquet` |
| `S09_l1_n2_avg` | `L1 + N2` rank-average (`2014–2021`) | `0.5 · z(L1) + 0.5 · z(N2)` score |
| `S10_floor0` | Descriptive Leg B floor `0.0` | `e_t = clip(O_t / O_ref, 0.0, 1.0)` vs `Const(ē)` |
| `S11_floor50` | Descriptive Leg B floor `0.5` | `e_t = clip(O_t / O_ref, 0.5, 1.0)` vs `Const(ē)` |
| `S12_literal_c` | Literal cost shorthand (Gate 2 check) | `f*_cell - c_i` instead of `exact_net_payoff` |
| `S13_half_kelly_ew` | Half-Kelly tilt | `w = 0.5 · EW + 0.5 · Kelly` |
| `S14_cap300k` | Small-capital lot check | Starting capital `300,000 RMB` (vs `1,000,000 RMB`) |

Additionally report a direct paired comparison `S06_addon_dip − A1` (turnover delta, fee delta, `ΔLogG`, and mean post-top-up 5d/20d return of topped-up losers) to answer the user's add-on-dip question explicitly.

---

## 5. Required Reporting (`REPORT_SIZING.md`)

- Opening base-book & primary returns table: `log-growth`, `MDD`, `Calmar`, `Sharpe`, `Ulcer`, `annual turnover`, `mean/min exposure` for `V0`, `InvVar`, `A1`, `B_dyn`, `Const(ē)`, `EW_Universe_Net`, `EW_MicroCap_Q1_Net`.
- Per-year breakdown (`2014..2021`, `2022..2024`) and explicit drawdown windows (`2015-06..09`, `2016-01`, `2018`).
- Execution/fee lenses (`canonical EXEC_V2`, `VWAP5`, `NearLimit50` CRN) and size/vol-adjusted alpha regression (`MicroCap − Univ`, `Vol_Low − Vol_High`).
- Blinded MDE80 (`pp/yr` from `V0` / `A1 - V0` daily diff volatility), full `M_sec = 14` Romano–Wolf table, and `add-on-dip` diagnostic.

# L7 SIZING v0.1: pass-line + fractional-Kelly sizing with model-based exit (I070). Pending dual review

**Author:** architect, 2026-12-08. Written before any result.

## 0. Motivation

**E056 base book, 2013–2021 (fresh span)**
- Log-growth +32%/yr, MDD −41.7%.
- Ex-2015: +24.7% vs EW_MicroCap_Q1 at +24.5%.
- So the ranker's return is roughly microcap beta. Its value is a smaller drawdown.

**What has already failed**
- Price-based exits (E056 P1: −3 to −4% per touched trade; A-share short-term reversal).
- Index-level timing (I013 / I024 / I038).

**What the user wants**
- A pass line: buy only names whose expected payoff clears cost, otherwise hold less or nothing.
- Kelly-style sizing.
- A model-based exit.
- An explicit answer on adding to fallen names.

**Sources:** Kelly 1956; Thorp 2006; MacLean, Thorp & Ziemba 2011 on fractional Kelly.

## 1. Stage 0: descriptive gate (no portfolio decisions)

**Question.** Does anything in our model outputs predict the *absolute* next-week return of the book or the market? Without that, a pass line can only reshuffle across stocks and cannot move to cash intelligently.

**Inputs.** On 2013–2021 hist predictions (L1 and N2), compute daily:
- the top-N mean calibrated residual edge;
- the cross-sectional score dispersion;
- the top-decile vs bottom-decile score spread;
- the 6 `mkt_state` variables.

**Outputs.** Report their predictive IC for the next 5-day (a) base-book return and (b) EW market return, using HAC and rolling-origin OOS R².

**What it decides.** Pre-declared: it decides only whether the cash-timing variants (V1-cash) are run as primary. The stock-weighting variants (V2/V3) run either way.
- If the best OOS R² is ≤ 0 → V1-cash is demoted to secondary.

## 2. Inputs per stock (all causal)

**μ_i: expected 5-day net return**
- A walk-forward **isotonic calibration** maps the L1 score's within-day percentile to the realised raw 5-day return: entry at the t+1 open, net of the round-trip cost.
- It is fit on all prior out-of-sample prediction days, purged by label end, and refit yearly.
- The first evaluation year is 2014; 2013 is calibration-only.

**σ_i²: risk.** EWMA (60-day half-life) daily variance × 5, floored at the cross-sectional 10th percentile.

**Cost.** User account: commission 0.85‱ per side with no minimum, stamp duty on sells, transfer fee, plus `decision_v3` tick spread and impact.

## 3. Variants

Weekly rebalance on the existing Module B cadence (h = 5). EXEC_v2 fills.

| Variant | Rule |
|---|---|
| V0 | Base: Module B StdB, EW top-100 with a q = 30% rank buffer (current). |
| V1 pass-line | Hold only names with μ_i > 0 after costs, top-100 at most, equal weight. The unused slots stay **cash**. |
| V2 Kelly-¼ | w_i = 0.25 · max(0, μ_i) / σ_i², capped at 3% per name. If Σw > 1, scale to 1. If Σw < 1, the rest is cash. Long-only, no leverage. |
| V3 Kelly-½ | Same as V2 with 0.5. |

**Exit (all variants except V0).** The model-based exit: sell when μ_i ≤ 0 at a rebalance, or when weight → 0. No price stops.

**Add-on-dip (secondary).**
- Target-rebalance, which tops up fallen names whose μ is still positive.
- Drift, which never tops up and only trims or exits.

## 4. Tests

**Primaries.** V1, V2 and V3 vs V0 on 2014–2021 discovery, with Holm m = 3.
- **Statistic.** One-sided p_joint = max(HAC with 10 lags, stationary bootstrap with block 20 and B = 5000) on the daily log-return difference.

**Pass: all must hold**
1. Holm p < 0.05 on Δlog-growth, **or** ΔMDD ≤ −5 pp with Δlog-growth ≥ −1 pp/yr. The second branch is a pre-declared drawdown-improvement route, because drawdown is the stated goal. Holm applies across both branches.
2. Ex-2015: same sign.
3. Calmar improves.
4. It beats the **exposure-matched control**:
   - `Const(e_bar)` (V0 scaled to the variant's mean exposure);
   - an **exposure-shuffled control** (the variant's daily exposure series, block-permuted, applied to V0). This isolates timing skill from simply holding less.
5. No-reversal on 2022–2024 in the Full, ex-BSE and ex-ep lenses.

**Secondary (Romano–Wolf).** Kelly fraction {0.1, 0.33}, cap {2%, 5%}, add-on-dip vs drift, daily vs weekly exit checks, N2 instead of L1, and the L1+N2 average.

## 5. Reporting

- Lead with the returns table (log-growth, MDD, Calmar, Sharpe, turnover, mean and min exposure) for every variant vs V0, EW_Universe and EW_MicroCap.
- Report per year, plus the 2015, 2016 and 2018 drawdown windows specifically.

## 6. Compute

- Ledger runs only, no model training except the isotonic fits.
- Kaggle CPU or the local PC (≤ 12 GB, single process plus threads).
- It can be sharded by variant.

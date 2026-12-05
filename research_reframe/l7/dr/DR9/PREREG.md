# DR9 Pre-Registration — Grossman–Zhou Drawdown Floor on Module B

- **Date:** 2026-12-04
- **Batch / Family:** `l7_dr` / `DR9`
- **Sources:** `IDEAS_V2_SYNTHESIS.md` (DR9), `IDEAS_V2_O3.md` (1.2 — Grossman–Zhou Drawdown Floor with Matched-MDD Null)
- **Status / Data Discipline:**
  - **`2022–2024` is already spent; all results are descriptive / candidate-only.**
  - Strictly `date <= 2024-12-31` asserted on every load (`common.config.assert_max_date_le_2024`).
  - Never touch `D:\quant\qmt`, `decision_v2.py`, `decision_v3.py`, or `dataset.py`.

## 1. Grossman–Zhou Exposure Rule & Grid (Frozen)

- **Underlying net return series:** Primary B (`M = 100, q = 30%, H = 5, 1M RMB`) daily net returns `r_B(t)` (`Full` and `ex-BSE`) from `common.ledger.run_loser_exit_ledger`.
- **Causal Grossman–Zhou exposure overlay:**
  - At the start of trading day `t`, using strictly prior close wealth `W_{t-1}` and running peak `M_{t-1}` (NO look-ahead):
    $$e^*_t = \mathrm{clip}\!\left(m \cdot \frac{W_{t-1} - \alpha M_{t-1}}{W_{t-1}},\ 0,\ 1\right)$$
  - Applied with a `±0.10` no-trade exposure hysteresis band (`e_t = e^*_t` only if `|e^*_t - e_{t-1}| > 0.10` or `e^*_t == 0`), incurring realistic one-way switching cost `c_sw = 25 bp × |e_t - e_{t-1}|` (consistent with B's ~47 bp round-trip cost). Cash earns `0%` (conservative).
- **Declared Grid (27 cells, all reported):**
  - Floor `α ∈ {0.75, 0.80, 0.85}` (target MDD floors `25%, 20%, 15%`)
  - Multiplier `m ∈ {1.0, 2.0, 3.0}`
  - Peak definition `M_t ∈ {all_time, rolling_120d, rolling_250d}`
- **Frozen Primary Cell:** `α = 0.80, m = 2.0, M_t = all_time` (plus `rolling_250d` lock-in comparison).

## 2. Matched-MDD & Shuffled-Returns Controls

1. **Matched-MDD Constant Exposure `Const(e_mdd)`:** Solve for the constant exposure `e_mdd ∈ (0, 1]` whose realized MDD on the same return series equals the GZ strategy's exact realized MDD (`MDD(Const(e_mdd)) == MDD(GZ)`).
2. **Matched-Mean Constant Exposure `Const(e_bar)`:** Constant exposure equal to GZ's time-averaged exposure `e_bar = mean(e_t)`.
3. **Shuffled-Returns Mechanism Control (`B = 500`):** Randomly permute B's daily returns i.i.d. (destroying return autocorrelation while keeping marginal return distribution identical), recompute GZ and its matched-MDD `Const(e_mdd)` on every permutation, and measure `Δg_shuf = g(GZ_shuf) - g(Const_mdd_shuf)`. Under O3 1.2 H2, if GZ wins because of genuine daily return autocorrelation, `Δg_obs` must exceed `Δg_shuf` (`p_shuf < 0.05`).

## 3. Frozen Primary Test

- **Frozen Primary:** `Δ log-growth = g(GZ_primary) - g(Const(e_mdd))` at matched MDD (mean daily log return diff × 242), with stationary bootstrap 95% CI / two-sided `p` (`mean_block = 20, B = 5,000`) AND shuffled-returns control `p_shuf`, reported across `Full`, `ex-BSE`, `ex-2024-09..11`, and per year (`2022, 2023, 2024`), plus lock-in days (`e_t < 0.10`) and floor breaches (`MDD > 1 - α`).
- **Verdict rule:**
  - `PASS_CANDIDATE`: `Δ log-growth` at matched MDD `> 0` with `p < 0.05` AND `>= 2/3` of the 27-cell grid beats `Const(e_mdd)` on log-growth AND beats shuffled-returns control (`p_shuf < 0.05`).
  - `FAIL_MATCHED_MDD`: Otherwise (constant exposure at the same MDD matches or beats GZ, or advantage survives i.i.d. return shuffling).

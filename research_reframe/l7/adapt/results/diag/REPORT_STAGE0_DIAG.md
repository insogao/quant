# L7 ADAPT (E062) — Stage 0 Diagnostic Round (`REPORT_STAGE0_DIAG.md`)

> **Post-hoc audit note (E063b, 2026-12-09):** All NN results in this report are confounded by the ListNet loss defect identified in [`REPORT_E063b_ENGINE.md`](../v03_unit/REPORT_E063b_ENGINE.md) (softmax-with-z-scored-targets concentrates gradient on extreme right-tail outliers and loses ~0.30–0.45 IC/oracle vs L2 MSE on the exact same architecture). See E064 (`results/v031_unit/REPORT_V031_UNIT.md`) for the L2-corrected rerun.

- **Scope:** descriptive diagnostics only, run after the v0.2 Stage 0 FAIL_KILL_GATE. No gate was run and no v0.3 code was written.
- **Panels:** TUNING block only (`base_seed = 20261208`, panels p0–p4). Every job asserts this.
  - The v0.2 gate block 20271208 is spent.
  - **New gate block for any v0.3: `20281208`**, declared in `l7/adapt/gate_v2.py` and `FROZEN_GENERATOR_V2_SHA256.json`.
- **Compute:** 366 fits (≈11.3 worker-hours).
  - Local RTX 4060: 3 concurrent workers, VRAM ≤ 4.2 GiB total, GPU utilisation 96%.
  - LGBM ran on local CPU.
  - 23 M-rung W3 fits ran on a Colab L4.
  - Both Colab L4 VMs vanished ~20 min after launch (04:17 and 06:50; no error in VM logs; watchdog never fired). Their checkpoints were recovered from Drive and the remaining jobs ran locally.
- **Engine:** `l7/adapt/diag/diag_train.py` is a diagnostic copy of the v0.2 fit loop with switches; `train.py` is untouched. It is not bit-identical to the v0.2 engine. On W1 p0 s101 (S, monthly), diag IC is +0.039 vs v0.2 +0.026, with daily rank corr 0.87 between the two prediction sets. The known source is the fine-tune day sampling RNG; batched m-refresh adds only float-level differences. All comparisons below are internal to the diag engine, and the v0.2 baseline is re-run in it as `*_monthly`.
- **Replication of the gate finding on fresh panels:** `S_monthly` / `M_monthly` again lean against the current regime (corr −0.25 / −0.30 at lag 0; positive only at lags 30–60, peak 55 / 35 d).

## 0. Answers for the architect

### D1 — W3 lag hypothesis: CONFIRMED. ADAPT's regime tracking comes only from supervised refreshes, and its lag follows the refresh cadence.

| Schedule (S / M) | corr(lean, regime) at L0 | peak lag | IC/oracle |
|---|---:|---:|---:|
| monthly fine-tune (v0.2) | −0.25 / −0.30 | 55 / 35 d (anti-phase) | 0.14 / 0.08 |
| quarterly cold refit, no fine-tune (D1a) | +0.02 / +0.09 | no coherent peak (all \|corr\| ≤ 0.29) | 0.06 / 0.06 |
| daily fine-tune on a 10-day window, no hold (D1b) | +0.44 / +0.39 | **15 d** (+0.78 / +0.77) | **0.25 / 0.25** |

Reference rows: LGBM_plus +0.64 at L0, peak 5 d, IC/oracle 0.45; Bayes filter +0.68, peak 5 d, 0.75.

- With the daily 10-day refresh the lean finally follows the regime, but ~15 days late. That is the 6-day purge plus about half the 10-day window: label-driven updates cannot get below the purge floor.
- The cost is visible in the first days after a switch. Lean-sign accuracy is 0.13 / 0.00 in days 1–5 and 0.07 / 0.13 in days 6–10, against 0.73–0.80 for LGBM_plus.
- After day 20, the daily refresh reaches LGBM_plus-level IC (+0.05–0.06).
- No schedule gets ADAPT near LGBM_plus overall (0.25 vs 0.45).

### D2 — In-context switching: the regime IS in c_t but is NOT used.

- With fine-tune off, the ensemble lean is uncorrelated with the regime at every lag (S +0.01, M +0.08 at L0; max |corr| ≤ 0.29). IC is ~0 (0.00 / 0.03 of oracle).
- Yet a linear ridge readout of the TRUE regime from the same model's c_t works well:
  - Fit on train-period c_t and scored on test days: accuracy **0.83 (S) / 0.84 (M)**. Test-block CV: 0.77 / 0.84.
  - By days since switch: 0.58 / 0.60 in days 1–5, rising to **0.85–0.96 from day 11 onwards**.
- Comparison with the same probe on other inputs:
  - the raw single-day G1 slot-0 clue: 0.73;
  - its 10-day mean: 0.88;
  - the Bayes filter: 0.83 (sign of 2p−1).
- So the memory does integrate the noisy clue about as well as the Bayes filter, but G4 (FiLM on [s_long, s_short]) never turns that into a regime-dependent sign of the mom20 / rev5 exposure.
- LGBM_plus, given hand-built products (slot-0 × ret5, × ret20), does turn it into one (lean corr +0.64).
- Probes on monthly / quarterly / daily c_t (0.47–0.66) are **not** evidence of absence. Their test-day c_t come from refreshed models, while the probe was fit on the cold model's train-day c_t, so it is distribution-shifted. The `off` row is the clean test.

### D3 — Underfit on W1/W2/W4: NO. More training does not close the gap; W2/W4 get worse.

- Best ADAPT_S IC/oracle over 4/12/24 fusion epochs × LR {0.5, 1, 2}, against LGBM_89D / LGBM_plus on the same tuning panels:
  - **W1:** 0.44 (12 epochs) vs 0.72 / 0.78;
  - **W2:** 0.58 (4 epochs) vs 0.86 / 0.84;
  - **W4:** 0.59 (4 epochs) vs 0.79 / 0.78.
- W1 improves with epochs (0.29 → 0.44). W2 and W4 decline monotonically (to 0.44–0.47 at 24 epochs): overfitting on 179 training days.
- The G2 aux head alone (encoder only) tops out at 0.50 / 0.64 / 0.68, also below LGBM. Fusion adds nothing over the bare encoder on W2/W4.
- No cell reaches LGBM's 0.67–0.82. The gap is representational or sample-efficiency, not optimisation length or LR.

### D4 — W8 compressor: no gradient bug, but the slots attend uniformly and lose the industry-specific signal.

- **Gradient flow** (fp32 probe, 40 train days × 30 runs): day-t gradients reach **all 17/17** compressor parameter tensors on every probed day (0% zero-gradient days). Median ‖∂L/∂m_t‖ is 5e-4 and the median compressor grad norm is 0.021 (S) / 0.013 (G1-only). Cached past m's never require grad. The stop-grad cache does **not** detach day t.
- **Slot attention entropy** (normalised, 1.0 = uniform) on test days:
  - over stocks: **0.978** (S) / **0.999** (G1-only);
  - over G1 tokens: 0.986 / 0.974.
  - Every slot is ≈ a plain average of the cross-section and of the token bank, so per-industry leader moves are averaged out.
- **m_t effective rank:** 21.7 / 15.3 (of 128).
- **Fixed-model probe** for the 12 industry-leader day-t returns (fit on the first 70% of train days, scored on the last 30% after a 6-day gap):
  - from raw `g1_ind`: R² **+0.24**;
  - from m_t: −0.14 / −0.04;
  - from c_t: +0.02 / +0.04.
  - The information is in the input and gone after the compressor. Caveat: m_t has 128 dims against ~125 fit days, so the m_t probe is over-parameterised. c_t has 16 dims and is not.
- **G1-only model** (G4 sees only a learned industry embedding plus c_t): IC/oracle **0.19**. That beats the full model (0.11) but stays below LGBM_89D / LGBM_plus (0.27 / 0.24). The compressor path can learn some lead-lag; the full model's G2/G3 path dilutes it.

### W7 generator v2: implemented, unit-tested, not run as a gate.

- `nullmarket/adapt_worlds_v2.py`, SHA `68e8fd8f392c04d0…`, frozen in `l7/adapt/FROZEN_GENERATOR_V2_SHA256.json`.
- **Only W7 changes:** constant σ (no GARCH), β = 1 and a uniform ±10% limit for every name. RNG draws are kept in the same order.
- W0, W3 and W8 panels are byte-identical to v1 (tested).
- **Criterion:** `gate_v2.evaluate_w7_v2`.
  - IC_arm ≤ IC_LGBM + 2·SE_HAC(diff).
  - Both |IC| < 2·max(SE_HAC, 0.006).
  - ≥ 4/5 panels pass.
- Results on the 5 tuning panels:

| Predictor | v1 | v2 |
|---|---|---|
| vol20 | IC +0.09–0.14, all FAIL | IC −0.019 to +0.021, all PASS |
| random | 4/5 PASS | 5/5 PASS |
| LEAK: industry survival share from `loss_mask` | FAIL (+0.14–0.20) | FAIL 5/5 |
| LEAK: 30% label | FAIL (+0.31–0.33) | FAIL 5/5 |
| LGBM_89D / LGBM_plus | — | IC −0.017 to +0.007, plus-vs-89D passes 5/5 |

- Tests are in `l7/adapt/tests/test_w7_v2.py` (11 pass, including the leaky-model-must-fail cases).

### Overall reading (descriptive)

- v0.2's W3 failure is a **usage** failure, not a sensing failure: c_t knows the regime, FiLM does not act on it.
- Supervised refreshes can only follow the regime with a lag of at least the label purge, about 15 days in practice.
- Separately, ADAPT under-performs trees on static single-factor worlds by 0.2–0.3 of oracle IC, and that is not fixed by training longer.
- The W8 compressor collapses to near-uniform attention.

Things a v0.3 would have to show (no design proposed here, per instruction):

1. A c_t → stock-exposure pathway that is multiplicative and sign-flipping (the "plus" features LGBM_plus uses).
2. Selective, non-uniform slot attention.
3. Sample efficiency at least on par with trees on W1/W2/W4.

## Caveats

- D3 uses a single seed (101). The panel-median IC/oracle gaps to LGBM (≥ 0.2) are large relative to seed sd (~0.06 of oracle).
- All "probe" results are linear (ridge λ fixed in advance: 1 for regime, 10 for leader returns). A non-linear readout could find more, but G4 is close to linear in c_t (FiLM), so linear presence is the relevant test.
- Peak-lag for the `off` / `quarterly` schedules is not meaningful: the curves have no coherent peak, and positive values at L70–80 are echoes of the regime's ~65-day anti-autocorrelation.
- The tuning panels include the 5 panels touched during HP tuning (W1/W2/W3/W8/W9 p0). They are diagnostic, not a test.

---

# Detailed tables

## D1/D2. W3 regime switch (tuning panels p0–p4, 3-seed rank ensembles; medians across panels)

Panels complete per config: `{'S_monthly': 5, 'S_off': 5, 'S_quarterly': 5, 'S_daily10': 5, 'M_monthly': 5, 'M_off': 5, 'M_quarterly': 5, 'M_daily10': 5}`

### Headline per config

| Series | IC | IC/oracle | PostSw20 sum | corr(lean, regime) L=0 | peak lag (d) |
|---|---:|---:|---:|---:|---:|
| `oracle` | +0.1275 | 1.00 | +3.00 | — | — |
| `bayes` | +0.0975 | 0.75 | +1.46 | +0.68 | 5 |
| `LGBM_89D` | +0.0341 | 0.28 | +0.62 | -0.01 | 25 |
| `LGBM_plus` | +0.0492 | 0.45 | +1.31 | +0.64 | 5 |
| `S_monthly` | +0.0147 | 0.14 | -0.03 | -0.25 | 55 |
| `S_off` | +0.0003 | 0.00 | +0.07 | +0.01 | 75 |
| `S_quarterly` | +0.0065 | 0.06 | +0.06 | +0.02 | 80 |
| `S_daily10` | +0.0325 | 0.25 | +0.14 | +0.44 | 15 |
| `M_monthly` | +0.0082 | 0.08 | +0.17 | -0.30 | 35 |
| `M_off` | +0.0029 | 0.03 | +0.21 | +0.08 | 80 |
| `M_quarterly` | +0.0061 | 0.06 | +0.16 | +0.09 | 75 |
| `M_daily10` | +0.0311 | 0.25 | +0.00 | +0.39 | 15 |

### IC by days since switch

| Series | 1-5 | 6-10 | 11-20 | 21-40 | 41+ |
|---|---:|---:|---:|---:|---:|
| `oracle` | +0.133 | +0.131 | +0.145 | +0.129 | +0.114 |
| `bayes` | -0.012 | +0.081 | +0.132 | +0.105 | +0.107 |
| `LGBM_89D` | +0.079 | +0.059 | +0.024 | +0.017 | +0.044 |
| `LGBM_plus` | +0.047 | +0.064 | +0.062 | +0.044 | +0.054 |
| `S_monthly` | +0.014 | -0.003 | -0.008 | +0.010 | +0.007 |
| `S_off` | +0.023 | -0.021 | +0.010 | +0.009 | -0.035 |
| `S_quarterly` | +0.016 | -0.015 | +0.028 | +0.012 | -0.012 |
| `S_daily10` | -0.048 | -0.003 | +0.052 | +0.059 | +0.039 |
| `M_monthly` | -0.004 | -0.009 | +0.009 | +0.019 | -0.002 |
| `M_off` | +0.019 | -0.017 | +0.044 | +0.024 | -0.016 |
| `M_quarterly` | +0.028 | -0.017 | +0.038 | +0.020 | -0.010 |
| `M_daily10` | -0.019 | -0.027 | +0.047 | +0.054 | +0.045 |

### Lag curve: corr(lean_t, regime_{t−L}), lean = rankcorr(pred, mom20) − rankcorr(pred, rev5); Bayes lean = 2p−1

| Series | L0 | L5 | L10 | L15 | L20 | L25 | L30 | L35 | L40 | L45 | L50 | L55 | L60 | L65 | L70 | L75 | L80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bayes` | +0.68 | +0.82 | +0.75 | +0.66 | +0.51 | +0.34 | +0.17 | +0.03 | -0.15 | -0.32 | -0.42 | -0.55 | -0.67 | -0.74 | -0.66 | -0.52 | -0.33 |
| `LGBM_89D` | -0.01 | +0.06 | +0.14 | +0.27 | +0.30 | +0.32 | +0.31 | +0.25 | +0.20 | +0.17 | +0.09 | -0.01 | -0.16 | -0.22 | -0.28 | -0.25 | -0.24 |
| `LGBM_plus` | +0.64 | +0.65 | +0.57 | +0.45 | +0.32 | +0.15 | +0.03 | -0.08 | -0.25 | -0.32 | -0.40 | -0.43 | -0.53 | -0.41 | -0.23 | -0.11 | -0.07 |
| `S_monthly` | -0.25 | -0.11 | -0.02 | -0.00 | -0.01 | +0.03 | +0.22 | +0.27 | +0.28 | +0.31 | +0.29 | +0.36 | +0.33 | +0.17 | +0.03 | +0.04 | -0.02 |
| `S_off` | +0.01 | +0.11 | +0.16 | -0.05 | -0.09 | -0.15 | -0.28 | -0.25 | -0.17 | -0.17 | -0.13 | +0.03 | +0.06 | +0.10 | +0.25 | +0.29 | +0.27 |
| `S_quarterly` | +0.02 | +0.09 | +0.10 | -0.03 | -0.05 | -0.07 | -0.22 | -0.16 | -0.06 | -0.09 | -0.12 | +0.03 | -0.01 | +0.16 | +0.25 | +0.28 | +0.29 |
| `S_daily10` | +0.44 | +0.58 | +0.71 | +0.78 | +0.58 | +0.46 | +0.28 | +0.04 | -0.12 | -0.27 | -0.38 | -0.48 | -0.57 | -0.64 | -0.62 | -0.70 | -0.55 |
| `M_monthly` | -0.30 | -0.17 | -0.01 | -0.02 | +0.08 | +0.11 | +0.25 | +0.40 | +0.38 | +0.33 | +0.27 | +0.24 | +0.19 | +0.04 | +0.00 | -0.13 | -0.16 |
| `M_off` | +0.08 | +0.14 | +0.13 | -0.06 | -0.09 | -0.12 | -0.26 | -0.23 | -0.15 | -0.14 | -0.10 | +0.03 | +0.07 | +0.07 | +0.14 | +0.21 | +0.26 |
| `M_quarterly` | +0.09 | +0.14 | +0.17 | +0.03 | +0.00 | -0.07 | -0.20 | -0.20 | -0.11 | -0.10 | -0.10 | -0.03 | -0.05 | +0.07 | +0.19 | +0.28 | +0.28 |
| `M_daily10` | +0.39 | +0.54 | +0.70 | +0.77 | +0.64 | +0.47 | +0.35 | +0.23 | +0.07 | -0.08 | -0.26 | -0.45 | -0.60 | -0.66 | -0.58 | -0.64 | -0.61 |

### Is the lean's sign right? sign(lean) == regime, by days since switch

| Series | 1-5 | 6-10 | 11-20 | 21-40 | 41+ |
|---|---:|---:|---:|---:|---:|
| `bayes` | 0.13 | 0.80 | 0.97 | 0.91 | 1.00 |
| `LGBM_89D` | 0.13 | 0.27 | 0.43 | 0.58 | 0.59 |
| `LGBM_plus` | 0.73 | 0.80 | 0.88 | 0.87 | 0.77 |
| `S_monthly` | 0.33 | 0.33 | 0.33 | 0.55 | 0.44 |
| `S_off` | 0.40 | 0.60 | 0.53 | 0.58 | 0.34 |
| `S_quarterly` | 0.47 | 0.47 | 0.50 | 0.60 | 0.25 |
| `S_daily10` | 0.13 | 0.07 | 0.63 | 0.97 | 0.87 |
| `M_monthly` | 0.33 | 0.33 | 0.20 | 0.45 | 0.46 |
| `M_off` | 0.40 | 0.53 | 0.57 | 0.54 | 0.28 |
| `M_quarterly` | 0.47 | 0.45 | 0.59 | 0.61 | 0.27 |
| `M_daily10` | 0.00 | 0.13 | 0.62 | 0.90 | 0.91 |

### D2 probe: linear (ridge λ=1, standardised) readout of the TRUE regime from c_t

Fit on train-period c_t (cold model, causal pass), scored on test days; `test-CV` = 5 contiguous blocks inside the test window (6-day purge), an upper bound on whether the regime is linearly present at all. Per seed, median across panels×seeds.

| c_t source | in-sample acc | train→test acc | test-CV acc | 1-5 | 6-10 | 11-20 | 21-40 | 41+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S_monthly` | 0.88 | 0.66 | 0.53 | 0.53 | 0.47 | 0.57 | 0.71 | 0.73 |
| `S_off` | 0.88 | 0.83 | 0.77 | 0.58 | 0.70 | 0.85 | 0.90 | 0.86 |
| `S_quarterly` | 0.88 | 0.58 | 0.44 | 0.53 | 0.50 | 0.43 | 0.60 | 0.49 |
| `S_daily10` | 0.88 | 0.53 | 0.44 | 0.40 | 0.53 | 0.50 | 0.60 | 0.51 |
| `M_monthly` | 0.96 | 0.59 | 0.68 | 0.40 | 0.40 | 0.63 | 0.67 | 0.69 |
| `M_off` | 0.96 | 0.84 | 0.84 | 0.60 | 0.87 | 0.90 | 0.96 | 0.95 |
| `M_quarterly` | 0.96 | 0.59 | 0.39 | 0.60 | 0.60 | 0.63 | 0.61 | 0.57 |
| `M_daily10` | 0.96 | 0.49 | 0.45 | 0.60 | 0.60 | 0.50 | 0.49 | 0.62 |
| baseline `g1slot0_today` | — | 0.73 | — | 0.68 | 0.80 | 0.80 | 0.72 | 0.66 |
| baseline `g1slot0_mean10` | — | 0.88 | — | 0.42 | 0.93 | 1.00 | 0.99 | 0.98 |
| baseline `bayes_sign` | — | 0.83 | — | 0.13 | 0.80 | 0.97 | 0.91 | 1.00 |

## D3. Underfit check (ADAPT_S, monthly schedule, seed 101, tuning p0–p4; median IC/oracle)

| World | ep4·lr×0.5 | ep4·lr×1.0 | ep4·lr×2.0 | ep12·lr×0.5 | ep12·lr×1.0 | ep12·lr×2.0 | ep24·lr×0.5 | ep24·lr×1.0 | ep24·lr×2.0 | LGBM_89D | LGBM_plus |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W1` | 0.18 | 0.29 | 0.34 | 0.34 | 0.44 | 0.36 | 0.43 | 0.43 | 0.41 | 0.72 | 0.78 |
| `W2` | 0.53 | 0.58 | 0.51 | 0.53 | 0.51 | 0.50 | 0.47 | 0.47 | 0.44 | 0.86 | 0.84 |
| `W4` | 0.56 | 0.59 | 0.52 | 0.46 | 0.44 | 0.47 | 0.38 | 0.43 | 0.44 | 0.79 | 0.78 |

G2 aux-head only (encoder quality, same runs):

| World | ep4·lr×0.5 | ep4·lr×1.0 | ep4·lr×2.0 | ep12·lr×0.5 | ep12·lr×1.0 | ep12·lr×2.0 | ep24·lr×0.5 | ep24·lr×1.0 | ep24·lr×2.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W1` | 0.25 | 0.29 | 0.34 | 0.46 | 0.50 | 0.43 | 0.47 | 0.46 | 0.39 |
| `W2` | 0.64 | 0.62 | 0.51 | 0.57 | 0.54 | 0.55 | 0.47 | 0.49 | 0.48 |
| `W4` | 0.68 | 0.61 | 0.57 | 0.66 | 0.61 | 0.53 | 0.59 | 0.52 | 0.46 |

Median wall-seconds per fit (3 concurrent workers on the 4060): ep4: 53s, ep12: 120s, ep24: 222s

## D4. W8 compressor (ADAPT_S, tuning p0–p4 × 3 seeds)

| Variant | IC/oracle | m_t eff. rank | slot entropy (stocks) | slot entropy (G1 tokens) | R² leader ret ← m_t | R² leader ret ← c_t |
|---|---:|---:|---:|---:|---:|---:|
| `S_monthly` | 0.11 | 21.7 | 0.978 | 0.986 | -0.138 | +0.018 |
| `S_g1only` | 0.19 | 15.3 | 0.999 | 0.974 | -0.037 | +0.044 |
| reference: raw `g1_ind` input | — | — | — | — | +0.241 | — |
| `LGBM_89D` / `LGBM_plus` | 0.27 / 0.24 | | | | | |

R² probes: ridge (λ=10, standardised) readout of the 12 industry-leader day-t returns, fit on the first 70% of train days and scored on the last 30% (6-day gap), all from the single cold model's causal pass (fixed model).


Gradient probe (after training, fp32, train mode with c_t-dropout disabled, rank loss only, 40 train days per run):

- `S_monthly`: {'any_m_past_requires_grad': False, 'median_m_today_grad_norm': 0.0005, 'max_frac_days_zero_m_today_grad': 0.0, 'median_comp_param_grad_norm': 0.0211, 'max_frac_days_zero_comp_grad': 0.0, 'comp_params_reached': '17/17'}
- `S_g1only`: {'any_m_past_requires_grad': False, 'median_m_today_grad_norm': 0.0005, 'max_frac_days_zero_m_today_grad': 0.0, 'median_comp_param_grad_norm': 0.0127, 'max_frac_days_zero_comp_grad': 0.0, 'comp_params_reached': '17/17'}

## W7 v2. Generator fix (tuning p0–p4; criterion from `gate_v2.evaluate_w7_v2`, reference = random score)

| gen | panel | vol20 IC (pass) | random IC (pass) | LEAK industry-survival IC (pass) | LEAK label IC (pass) | LGBM_89D IC | LGBM_plus IC | plus-vs-89D pass |
|---|---:|---|---|---|---|---:|---:|---|
| v1 | 0 | +0.1296 (F) | -0.0065 (P) | +0.1106 (F) | +0.3066 (F) | — | — | — |
| v2 | 0 | +0.0020 (P) | -0.0062 (P) | +0.1500 (F) | +0.3157 (F) | +0.0060 | +0.0052 | True |
| v1 | 1 | +0.0936 (F) | +0.0015 (P) | +0.1270 (F) | +0.3063 (F) | — | — | — |
| v2 | 1 | -0.0017 (P) | +0.0027 (P) | +0.1701 (F) | +0.3217 (F) | -0.0086 | +0.0015 | True |
| v1 | 2 | +0.0958 (F) | -0.0053 (P) | +0.1418 (F) | +0.3136 (F) | — | — | — |
| v2 | 2 | -0.0187 (P) | -0.0076 (P) | +0.1712 (F) | +0.3272 (F) | +0.0016 | -0.0138 | True |
| v1 | 3 | +0.1127 (F) | +0.0157 (F) | +0.1573 (F) | +0.3077 (F) | — | — | — |
| v2 | 3 | -0.0037 (P) | +0.0159 (P) | +0.1954 (F) | +0.3141 (F) | +0.0066 | -0.0007 | True |
| v1 | 4 | +0.1400 (F) | -0.0025 (P) | +0.1138 (F) | +0.3086 (F) | — | — | — |
| v2 | 4 | +0.0211 (P) | +0.0012 (P) | +0.1402 (F) | +0.3184 (F) | -0.0167 | -0.0029 | True |

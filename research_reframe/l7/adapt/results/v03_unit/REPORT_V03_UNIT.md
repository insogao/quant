# E063: L7 ADAPT v0.3 unit checks (`REPORT_V03_UNIT.md`) — §7 steps 1–4, then stop for architect review

> **Post-hoc audit note (E063b, 2026-12-09):** All NN results in this report are confounded by the ListNet loss defect identified in [`REPORT_E063b_ENGINE.md`](./REPORT_E063b_ENGINE.md) (softmax-with-z-scored-targets concentrates gradient on extreme right-tail outliers and loses ~0.30–0.45 IC/oracle vs L2 MSE on the exact same architecture). See E064 (`results/v031_unit/REPORT_V031_UNIT.md`) for the L2-corrected rerun.

**Inputs and conditions**
- Spec: `l7_design/L7_ADAPT_SYNTHESIS_v0.3.md` (frozen).
- Panels: TUNING block 20261208 only (p0–p4, seeds 101/202/303, S rung, schedule `off`, medians across panels of 3-seed rank ensembles). Gate block 20281208 untouched; no PREREG written.
- Compute: 1,090 fits (≈13.8 worker-hours) on the local RTX 4060. 3 single-process workers; peak VRAM 0.57 GiB per worker.
- §3 unit tests: 8/8 pass. They were written before any fit; one test was added for the cycle-2 flags.
- **Frozen config:** `c1_wd1e-4` (hash `fc1e436c21069e88`) = full v0.3 architecture with HP: fusion epochs 6, weight decay 1e-4, LR 1e-3, EMA 0.90, filter-bank MLP dropout 0.1. It was chosen by the pre-declared rule pooled over both cycles.

## 1. U1–U5 pass/fail (frozen config; same-panel LGBM references)

| Check | Rule | Frozen `c1_wd1e-4` | Reference | Result |
|---|---|---|---|---|
| **U1** W1 / W2 / W4, stock path | ≥ 0.9 × LGBM_89D each, and ≥ 0.70 on W1/W2 | IC/oracle **0.43 / 0.53 / 0.54** | LGBM_89D 0.72 / 0.86 / 0.79 | **FAIL** |
| **U2** W3, full model | lean L0 ≥ +0.5; IC/oracle ≥ 0.8 × LGBM_plus; sign accuracy days 6–10 ≥ 0.6; PostSw20 ≥ LGBM_plus | lean **+0.03**; IC/oracle **0.07**; sign accuracy **0.53**; PostSw20 **0.25** | LGBM_plus: +0.64 / 0.45 / 0.80 / 1.31 (Bayes/1.5 = 0.97) | **FAIL** (0 of 4 parts) |
| U2-oracle (interpretive) | ≥ 0.6 of oracle with Bayes as c̃ | true regime **0.45**, Bayes 2p−1 **0.27** | — | below 0.6: **the head cannot use even perfect context** |
| **U3** W8 | C ≥ LGBM_89D; B leader-R²(c_t) ≥ 0.12 | A (skip+gather) **0.15**; B (compressor only) **0.05**, R² **0.02**; C (full) **0.16** | LGBM_89D 0.27 | **FAIL** (C and B fail; A also below LGBM, so the pre-declared "drop the compressor" condition is not met) |
| **U4** W0 / W7 v2 | v0.2 W0 rule; `gate_v2` W7 rule; ≥ 4/5 panels | W0 4/5 (median IC +0.010); W7 v2 5/5 (+0.004) | — | **PASS** |
| U5 W9 sentinel | IC/oracle ≥ 0.50 | **0.64** | LGBM_89D 0.74 | PASS (descriptive: run after the freeze, see caveat 2) |

**All five configs on the U checks** (U5 was run only in cycle 2):

| Config (hash) | Cycle | U1 W1/W2/W4 | U2 lean / IC-oracle | U3 A / B / C (B R²) | U4 | U5 | Passed | Median IC/oracle U1–U3 |
|---|---|---|---|---|---|---|---|---|
| **`c1_wd1e-4`** (`fc1e436c…`) **FROZEN** | 1 | 0.43 / 0.53 / 0.54 | +0.03 / 0.07 | 0.15 / 0.05 / 0.16 (0.02) | P | (0.64) | 1 | **0.428** |
| `c1_wd1e-3` (`3e9ed8e4…`) | 1 | 0.43 / 0.53 / 0.54 | +0.03 / 0.07 | 0.16 / 0.05 / 0.16 (0.02) | P | — | 1 | 0.426 |
| `c2_hskip` (`d5ab1e2c…`) | 2 | 0.41 / 0.55 / 0.58 | **+0.31** / 0.14 | 0.28 / 0.03 / **0.31** (0.01) | P | 0.43 F | 1 | 0.406 |
| `c2_hskip_nopatch_ep3` (`27d0ef4a…`) | 2 | 0.40 / 0.58 / 0.54 | +0.18 / 0.04 | 0.20 / 0.17 / 0.17 (0.05) | F (W7 v2 3/5) | 0.21 F | 0 | 0.401 |
| `c2_hskip_nopatch` (`a873bf0d…`) | 2 | 0.37 / 0.54 / 0.54 | +0.24 / 0.07 | 0.22 / 0.13 / 0.18 (0.04) | F (W7 v2 3/5) | 0.42 F | 0 | 0.371 |

- Ridge on the cold model's own normalised filter-bank features (ROCKET-style reference) gets **0.81 / 0.85 / 0.80** on W1/W2/W4 in every config. That is at or above LGBM_89D. The filter bank extracts the signal; the network trained on top of it does not use it.
- `c2_hskip` is the runner-up:
  - It is the only config with a real (still sub-threshold) W3 lean, +0.31, with sign accuracy 0.67 on days 6–10.
  - Its full-model W8 (0.31) beats LGBM_89D (0.27).
  - It meets the pre-declared compressor-drop pattern: B fails, A ≈ LGBM, C passes.
  - It loses to the frozen config only on the U1–U3 median (0.406 vs 0.428), because both pass exactly one check.

## 2. Ablation table (frozen config, each change off in turn; IC/oracle, 3-seed ensembles, medians over p0–p4)

| Arm | W1 | W2 | W4 | W3 (lean L0) | W8 |
|---|---:|---:|---:|---:|---:|
| **frozen `c1_wd1e-4`** (W1/W2/W4 = stock path) | 0.43 | 0.53 | 0.54 | 0.07 (+0.03) | 0.16 |
| C1 off → FiLM head | | | | 0.11 (+0.03) | 0.22 |
| C1b off → no gather | | | | 0.08 (+0.06) | **0.07** |
| C2 off → no filter bank (stock path) | 0.42 | 0.51 | 0.56 | | |
| C2 hard rank-gauss (stock path) | 0.41 | 0.55 | 0.53 | | |
| C3 → v0.2 compressor | | | | 0.05 (+0.06) | 0.15 |
| context skip off | | | | 0.09 (+0.09) | 0.13 |
| **v0.2 baseline in this engine** (FiLM, no gather / FB / skip, v0.2 compressor; full model on all worlds) | 0.41 | 0.54 | 0.57 | 0.02 (+0.03) | 0.07 |
| LGBM_89D (same panels) | 0.72 | 0.86 | 0.79 | 0.28 (+0.04) | 0.27 |
| LGBM_plus (same panels) | 0.78 | 0.84 | 0.78 | 0.45 (+0.64) | 0.25 |

What the ablations show:
- **W1/W2/W4:** turning the filter bank off or making it hard-rank changes nothing (±0.03, within seed noise). The v0.2 baseline is the same. Together with the 0.80–0.85 ridge reference, this places the U1 gap in what the network learns from its inputs, not in the inputs.
- **W3:** every arm is ≤ 0.11 with lean ≤ +0.09. No single change, including the bilinear head, produces in-context switching in this configuration.
- **W8:** the only component with a clear positive effect is the **gather path**: 0.16 → 0.07 without it; the v0.2 baseline is 0.07. The FiLM head scores 0.22 here, above the bilinear 0.16.

## 3. Slot diagnostics (C3, W8, 3 seeds × 5 panels, test days)

| Config / row | Static-partition R² (industry, size) | Assignment turnover (L1 / day) | Active-slot perplexity (of 8) | Slot entropy over stocks | τ |
|---|---:|---:|---:|---:|---:|
| frozen, row C (full) | 0.55 | 0.051 | 7.53 | 0.998 | 0.43 |
| frozen, row B (compressor only) | 0.55 | 0.062 | 7.61 | 0.993 | 0.43 |
| `c2_hskip`, row C | 0.55 | 0.045 | 7.66 | 0.998 | 0.45 |
| `c2_hskip_nopatch`, row C | **0.98** | 0.091 | 7.60 | 0.856 | 0.44 |
| `c2_hskip_nopatch_ep3`, row C | 0.96 | 0.074 | 7.74 | 0.961 | 0.47 |

- With the patch-Transformer s_long, all 8 slots stay active but assignments are diffuse. Entropy is ≈ 1 and the static R² is 0.55: half explained by industry and size, the rest near-uniform noise.
- Without the Transformer, the slots collapse onto a **static industry/size partition** (R² 0.96–0.98). That is exactly the risk Opus flagged.
- In no config does c_t carry the leader returns: leader-R² from c_t is −0.09 to +0.05, against 0.24 for the raw input.

## 4. Implementation decisions and spec deviations

- **h and the head:**
  - h = trunk([s_long′, s_short, gather_proj]), d_model = 64 for the S rung. The v0.2 trunk (Linear→LN→GELU→Dropout 0.2) is kept.
  - The variance head sits on the trunk output with stop-gradient.
  - Group masking (p = 0.25) replaces s_long′ or s_short, never the gather path.
- **C2 filter bank:**
  - Inputs are `g2_daily` channels 0 (log_ret_cc ×40), 6 (log_amt_z20) and 3 (log_hl ×25).
  - The MLP also gets day-t channel 7 (cs_size_rank) and channel 5 (range_rank_250).
  - Fusion: s_long′ = LN(s_long + MLP).
  - Each exponential-mixture filter has learned channel weights.
  - Normalised convolution is applied per exponential component, with a learned fallback when coverage < 0.5. Two valid_frac channels: 250-day and 10-day.
- **C1b gather:**
  - Industry and board EW returns are recomputed from `g2_daily` over `g2_context_mask`, with PIT `sw_id` per day.
  - Board is 2-way {BSE, non-BSE} from `g2_is_bse`, the only board field in the real cache.
- **C3 slots:**
  - Keys = Linear([s_long, size_rank]); values = Linear(s_long) + industry embedding + board embedding. Industry and board are in the values, not the keys, per Opus §7.3.
  - The v0.2 G1 token bank is kept inside the compressor, with the same slot competition.
  - ε = 1e-6 in the per-slot weighted mean.
- **Context skip:**
  - Per-type shared token projections plus token-id embeddings, GELU, then a mean over active tokens per day. A 5-day summary goes to a 32-dim output.
  - `G1Memory.direct_g1_proj` is removed from the c_t path when the skip is on and kept when it is off (v0.2 behaviour).
- **U2-oracle:** LN without affine would zero a 1-dim context, so it is skipped for 1-dim oracle inputs.
- **Schedules:**
  - All four schedules are implemented. Refits are capped at T − purge; `monthly_ft` is head-only with 50% replay.
  - Only `off` was run in this step.
- **Cycle-2 component (deviation, disclosed):** `h_skip` (h = [trunk ⊕ fb_z ⊕ gather_raw]) and `g2_patch=off` are not in the synthesis.
  - They were added as the single cycle-2 component change, justified in `cycle1/NOTE_CYCLE1.md` before any cycle-2 fit.
  - The head-structure and leakage unit tests were extended to cover them.
- **Selection scope (interpretation, disclosed):**
  - The spec's rule is applied **pooled over both cycles**. Applied to cycle 2 alone, `c2_hskip` would be frozen instead.
  - Both readings rank on "checks passed, then median", and the pooled one is the literal rule. I did not switch the reading after seeing results; the runner-up is reported in full above.

## 5. Caveats

1. **The tuning panels are diagnostic, not evidence.** No gate was run.
2. **U5 for the frozen config was run after the freeze**, in the ablation phase. Cycle-1 configs could not run it because it is final-cycle only. The result (0.64) is descriptive.
3. **The ablation baseline row mixes paths.** v0.2-baseline W1/W2/W4 are full-model fits; the frozen row and the C2 arms use the U1 stock path. The differences are within ±0.04 either way.
4. **LGBM references** are from E062D (monthly refit, seed 101; LGBM_plus on W3 uses 3 seeds) plus new W0/W9 LGBM_89D fits. This is the same cadence as in E062D, not the quarterly P2 comparator.
5. **Engineering incidents:**
   - One worker hit a transient CUDA "illegal instruction" fault in cycle 1; it resumed from checkpoints.
   - Cycle-2 workers first crashed on `deepcopy` of a cached non-leaf tensor (`G2V03.last_fbz`). It is cleared before the EMA copy now, with no change to computation.
   - Cycle-1 hashes were kept stable when the two default-off fields were added.
6. **Batching test tolerance:** multi-day vs per-day filter outputs are asserted equal to atol 1e-6, which is float reordering. A pooled-normalisation control in the same test is shown to differ.
7. **Process rule kept:** one Python process per worker, many fits each. No subprocess per fit.

## 6. Status

**Stopped for architect review.**
- The frozen config passes U4 (and U5, run after the freeze) but **fails U1, U2 and U3**.
- In particular, U1 is far below the absolute floor of 0.70 on W1/W2.
- U2-oracle (0.45 with the true regime as c̃) shows the failure is in learning the stock-side loadings, not in sensing the context.

Files:
- `results/v03_unit/FROZEN_CONFIG.json`
- `cycle{1,2}/configs.json`, `cycle1/analysis.json`, `cycle2/analysis_final.json`, `ablation/analysis.json`
- `cycle1/NOTE_CYCLE1.md`
- code in `l7/adapt/v03/`; tests in `l7/adapt/tests/test_v03.py`

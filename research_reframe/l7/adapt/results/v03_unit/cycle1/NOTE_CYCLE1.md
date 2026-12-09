# E063 v0.3 unit cycle 1: note (written before any cycle-2 fit)

**Setup:** tuning block 20261208, p0–p4 × seeds 101/202/303, schedule `off`, S rung, full v0.3 architecture (C1 bilinear head, C1b gather, C2 filter bank, C3 slot compressor, context skip). Two configs, 300 fits. One worker crashed on a transient CUDA "illegal instruction" fault (the GPU also drives the display); it was resumed from checkpoints.

| Config (hash) | U1 W1/W2/W4 IC/oracle (LGBM_89D) | U2 lean L0 / IC/oracle (LGBM_plus) | U2-oracle truth / Bayes | U3 A/B/C IC/oracle (LGBM 0.27), B leader-R² c_t | U4 | Passed | Med U1–U3 |
|---|---|---|---|---|---|---|---|
| `c1_wd1e-4` | 0.43 / 0.53 / 0.54 (0.72 / 0.86 / 0.79) | +0.03 / 0.07 (+0.64 / 0.45) | 0.45 / 0.27 | 0.15 / 0.05 / 0.16; R² 0.02 | PASS | 1 | 0.428 |
| `c1_wd1e-3` | 0.43 / 0.53 / 0.54 | +0.03 / 0.07 | not run | 0.16 / 0.05 / 0.16; R² 0.02 | PASS | 1 | 0.426 |

**Selection (pre-declared rule):** `c1_wd1e-4` ranks first. It ties on 1 check passed and is ahead on the U1–U3 median. Weight decay is immaterial.

## Diagnosis that drives cycle 2

1. **The filter bank works; the layers above it lose the signal.**
   - A ROCKET-style ridge on the cold model's own normalised filter-bank features reaches **0.81 / 0.85 / 0.80** of oracle on W1/W2/W4. That is ≥ LGBM_89D (0.72 / 0.86 / 0.79).
   - The network built on the same features reaches only 0.43 / 0.53 / 0.54.
   - Opus's stated reading applies: "if ridge already reaches LGBM, the remaining gap is the MLP/Transformer".
2. **The head cannot use even perfect context.** With the true regime fed as c̃ (U2-oracle), it reaches 0.45 of oracle. With Bayes 2p−1 it reaches 0.27. Both are below 0.6. The W3 interaction needs regime × (mom20 vs rev5) loadings, and those directions are linear in the filter-bank features but are not well preserved in h.
3. **W8:** gather + skip without the compressor (row A) gives 0.15, against LGBM's 0.27. The lead-lag signal is linear in the gather inputs (own-industry day-t return), but it reaches the score only through the GELU trunk.
4. **C3 slots:** static-partition R² 0.55, perplexity 7.6 / 8, entropy 0.99, turnover 0.05. The leader-R² from c_t (row B) is 0.02, so row B fails.

## Cycle-2 change (one component, plus two capacity variants), declared before any cycle-2 fit

- **`h_skip=on`:** h = [trunk(z) ⊕ fb_z (36) ⊕ gather_raw (10)]. Both the linear term uᵀh and the bilinear loadings a_rᵀh get direct linear access to the normalised filter-bank and gather features. The c̃ formula is unchanged, and the head-structure unit test (no c̃-only term) passes with `h_skip=on`.
- **`g2_patch=off`:** removes the v0.2 patch-Transformer from s_long, leaving the filter bank plus an industry embedding. This tests whether the Transformer path is the over-capacity source.
- **Configs (final cycle, so U5/W9 is included):**
  - `c2_hskip` — c1_wd1e-4 + h_skip;
  - `c2_hskip_nopatch` — + g2_patch off;
  - `c2_hskip_nopatch_ep3` — + epochs_fusion 3.
- **Selection:** same pre-declared rule. After cycle 2 the config is frozen, pass or fail.

# L7 ADAPT v0.1: an adaptive layered multi-head network (I042 + I073 + I076). Pending dual review

**Author:** architect, 2026-12-08. Written before any result.

**Inputs:**
- `LIT_ADAPT_NN_v0.1.md` (literature scan);
- the user's four-head proposal of 2026-12-04 (I042; only LightGBM proxies were ever tested, E043);
- the user's market hypotheses (I073);
- the generality requirement (I076).

**Rules:**
- Use `common/` and the walk-forward/purge protocol.
- Data ≤ 2024-12-31 for every design decision.
- Never touch `D:\quant\qmt`.
- Read the README first.

## 0. Goal and success criteria

**Goal.** Build a network that discovers its own indicators from raw data and adapts quickly when market style changes. Humans supply only raw inputs; no hand-crafted features enter the net.

**What counts as success.** Any one of the following is enough:
- **(A) Average skill.** Daily RankIC on `hold_resid5` beats the best LightGBM (89 features plus NOISE Block D, 5-seed) on 2013–2021.
- **(B) Adaptivity.** Median post-switch IC recovery time and worst-month IC are better than LightGBM's, with average IC not worse by more than its seed-noise band.
- **(C) Planted-answer tests.** It passes the planted-answer gate (§4), and LightGBM fails at least one world.

Every primary also needs a 2022–2024 no-reversal check in three lenses: Full, ex-BSE and ex-2024-09..11.

## 1. Inputs: raw sequences only, isolated by head group

| Group | Head | Raw input (all values known at or before the t close) |
|---|---|---|
| G1 | Macro | Daily series over 60 days: EW market and cap-weighted indices, the 31 PIT SW-L1 industry EW returns, ETF prices and shares (where available), market amount and turnover, breadth, limit-up and limit-down counts, cross-sectional dispersion. As tokens: one token per day × series group. |
| G2 | Stock (long) | The stock's own daily OHLCV plus turnover over 250 days (patched by week), price relative to its 250-day range, liquidity. Fundamentals plug in later as extra tokens (I075). |
| G3 | Short-term anomaly | The last 5 days of 5-minute bars (09:35–14:55, 48 bars/day), with volume share and VWAP deviation per bar |
| G4 | Fusion / check | Reads only the outputs of G1–G3; no raw data |

**Normalisation.** Per-series causal z-scores or cross-sectional ranks. Prices go in as log returns. No level features.

**Extensibility (I076).** Each external series is a token stream with a learned series embedding. Adding a source means adding tokens; no code change in the heads.

## 2. Architecture

```
G2 stock encoder   (patch-Transformer over 250d)  -> s_long  (d)
G3 intraday encoder (Transformer over 5x48 bars)  -> s_short (d)
G1 market compressor: K learnable query slots cross-attend over all stocks' s_long
                      + macro series tokens        -> m_t (K x d)   ("market indicators")
G1 market memory:   Transformer over m_{t-59..t}  -> c_t (d)        (trajectory, cycles, persistence)
G4 fusion:          FiLM/gating of [s_long, s_short] by c_t (MASTER-style), plus a learned
                    router over R predictors (TRA-style, R in {1,4}) -> score mu, log-variance
```

**Losses**
- **Primary:** a per-day cross-sectional loss (ListNet or IC loss; pre-declared at the pilot).
- **Secondary head:** a heteroscedastic NLL for the variance (soft loss). The variance is a reported output, not used for selection unless §6 passes.

**Anti-imbalance**
- **Input-group dropout** (p = 0.15 per group). G4 must work with any one group missing.
- **Per-group auxiliary losses:** each group predicts `hold_resid5` alone, weight 0.1.
- **Contribution audit:** per group, the ΔIC when that group is masked.

**Anti-collapse (router)**
- A load-balance penalty, plus a report of the routing entropy over time.
- With R = 1 the router is off. This is the control.

**Scaling ladder:** heads per group × K slots × width, in four rungs.

| Rung | heads/group | K | d | layers per encoder |
|---|---|---|---|---|
| S | 2 | 8 | 64 | 2 |
| M | 4 | 16 | 128 | 2 |
| L | 8 | 32 | 256 | 3 |
| XL | 16 | 64 | 512 | 4 (run only if L > M) |

## 3. Training protocol

**Walk-forward**
- Quarterly refits on an expanding window from 2011, as in E059 (36 folds over 2013–2021), with strict purge.
- **Warm-start mode** (user "video mode"): each fold initialises from the previous fold, then fine-tunes for N epochs, with replay. This is compared against cold retrain on a subset of folds to verify that it is equivalent or better.

**Adaptation arm (DoubleAdapt-style)**
- A monthly incremental update between quarterly refits, using a meta-learned initialisation.
- Plus a fix for predictable drift: c_t is fed into the adapter.

**Seeds and selection**
- 5 seeds per rung, ensembled.
- Hyperparameters are chosen on the in-window validation only (the last 12 months of the train window).

**Compute**
- GPU via the Colab executor, renting extra GPUs if needed.
- Profile gate before long runs: GPU utilisation for both train and validation, measured on one fold.
- Raw inputs ≤ 2024 go to the Drive mirror. Data ≥ 2025 never leaves the local machine.

## 4. Planted-answer gate (synthetic, before any real-data run)

**Data.** `nullmarket` zero-alpha A-share panels. Each world is **independently generated**: 5 panels × 5 seeds, never reseeded copies of one panel.

| World | Planted structure | Pass condition |
|---|---|---|
| W1 Momentum | 20-day own-return continuation | IC ≥ 70% of the oracle |
| W2 Reversal | 5-day reversal (the A-share default). This is the Nagel check against an imposed momentum prior | IC ≥ 70% of the oracle; no momentum-signed predictions |
| W3 Regime switch | Momentum ↔ reversal flipping every 40–120 days (Markov) | Median recovery to 50% of the oracle IC within ≤ 20 days of a switch |
| W4 Noise series | An extra G1 series of pure noise | ΔIC vs without it within ±seed band; attention mass on it < its uniform share |
| W5 Switch-on series | A G1 series uninformative for the first half, predictive of the cross-section afterwards | Detection latency (days to reach 50% of the achievable gain) reported. Must be < 60 days. |
| W6 Varying strength | Coupling strength follows a slow sinusoid | Correlation of the model's reliance with the true strength > 0.5 |

**Arms in the gate:** LightGBM (89 + D features computed on synthetic data), our net (S and M rungs), and the MASTER, TRA and DoubleAdapt arms.

**Rule:** the net goes to real data only if it passes W1–W4 and reports W5–W6. Failing worlds are reported per arm.

## 5. Real-data primaries (2013–2021 discovery; Holm m = 2)

- **P1, average skill.** ΔRankIC (best ADAPT rung, 5-seed ensemble, minus LightGBM 89+D, 5-seed), using the fold-block bootstrap. Pass rules as in E059: beat the seed-null P95; ex-2015 same sign; ≥ 6/9 years positive.
- **P2, adaptivity.**
  - **Switch events** are defined causally and mechanically from realised factor returns, never by eye: the sign change of the 60-day SMB, UMD-reversal and industry-dispersion factors, with a hysteresis threshold pre-declared from 2011–2012.
  - **Statistic:** median days to recover 80% of the pre-switch trailing IC, ADAPT minus LGBM. A paired bootstrap over events.
  - **Plus:** the worst-month IC, compared the same way.
- **Arms reported (Romano–Wolf, descriptive):**
  - the MASTER-only, TRA-only, CMLF-fusion-only and DoubleAdapt-only variants built from the same encoders;
  - the scaling curve;
  - warm vs cold training;
  - the group-contribution audit.

## 6. Secondary

- **Portfolio translation:** the E061 book (M = 30, q = 30%, LOT 300k, EXEC_V2_USER_FEE) for ADAPT vs LGBM vs the LGBM+ADAPT average.
- **Variance head:** does the top-decile score split by predicted variance give higher log-growth than the score alone? Compare against the E043 C1 null; descriptive.
- **Interpretability:** correlate each K slot with known series (index return, SMB, amount z, industry dispersion), and list the uncorrelated slots that carry predictive weight.

## 7. Order

1. Build the raw-input caches and the synthetic generator for W1–W6, with tests: causality, no lookahead, an independent-panel check.
2. Implement the net plus the published arms on a shared encoder codebase. Run the profile gate.
3. Run the planted-answer gate and report it. **Architect review stop.**
4. Freeze PREREG_ADAPT (sha256), including the switch-event definitions and the MDE estimated from the seed dispersion.
5. Real-data ladder on GPU, then aggregate.
6. Report, opening with the returns table and the adaptivity table.

## Questions for reviewers

1. Is input isolation plus group dropout and auxiliary losses enough to prevent modality starvation? Is anything better and cheap?
2. Is the mechanical switch-event definition (P2) sound and free of hindsight? Is the recovery metric well-posed when the IC is noisy day to day?
3. Are the synthetic worlds W1–W6 sufficient, and are the pass thresholds sensible? What world is missing, e.g. a cross-stock lead-lag world?
4. Is quarterly refit plus a monthly incremental adapter the right cadence, given E057 (about 4%/yr IC decay when frozen)?
5. Compute realism: 36 folds × 4 rungs × 5 seeds, plus four arms. Where would you cut first?
6. Any leakage risk in the K-slot compressor attending over all stocks on day t, given suspended/limit names and the BSE?

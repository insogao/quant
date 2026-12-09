# L7 ADAPT (I042 + I073 + I076 / E062) — Stage 0 Synthetic Gate Report (`REPORT_STAGE0.md`)

> **Post-hoc audit note (E063b, 2026-12-09):** All NN results in this report are confounded by the ListNet loss defect identified in [`REPORT_E063b_ENGINE.md`](../v03_unit/REPORT_E063b_ENGINE.md) (softmax-with-z-scored-targets concentrates gradient on extreme right-tail outliers and loses ~0.30–0.45 IC/oracle vs L2 MSE on the exact same architecture). See E064 (`results/v031_unit/REPORT_V031_UNIT.md`) for the L2-corrected rerun.

- **Generated:** `2026-12-09T03:18:41`.
- **Frozen Generator SHA-256 (`nullmarket/adapt_worlds.py`):** `b47444a05b56f23821b6f9732b20d5988cfee532c89f3932c20693d4486c8eab`.
- **Cross-Machine Panel Parity Audit:** `720` `(arm, world, panel, seed)` checkpoints checked. Exact byte parity (panel SHA-256) **failed for `138`** checkpoints, all Colab `ADAPT_M` (local ADAPT_S vs local LGBM: 0 mismatches). Every mismatch shares the panel seed and oracle IC (5 dp) with the local panel, so the cause is cross-platform floating-point (Linux glibc libm vs Windows UCRT) ulp differences, not different data. Fallback tolerance check (added post hoc at merge, disclosed here): each VM `seed_ic` recomputed from VM predictions on the locally generated panel → max |ΔIC| = `0.000000`, `0` failures (tol 1e-5). Labels and loss masks are therefore equivalent; inputs differed only at ulp level during VM training.
- **Panels & Seeds:** `5` independent panels per world × `3` seeds (`[101, 202, 303]`), evaluated on the rank-average 3-seed ensemble per panel. World pass = `>= 4/5` panels pass (which implies the median panel passes). Seed-sd = sd of the 3 single-seed ICs on a panel (median across panels shown).
- **Kill-Gate Status (`W0`, `W3`, `W7` on primary `ADAPT_M`):** **`FAIL_KILL_GATE (STOP — W0/W3/W7 failed)`** (`{'W0': True, 'W3': False, 'W7': False}`).
- **Architect Review Stop:** Per §4 & §9 step 4, execution stops here pending architect review before Stage A.

## 0. Summary for Architect (read first)

**Verdict under the frozen rules: FAIL_KILL_GATE — STOP. Stage A not started.** On primary `ADAPT_M`: W0 PASS (4/5), **W3 FAIL (0/5)**, **W7 FAIL (0/5)**.

1. **W7 fails for every arm, LGBM included, because the canary itself is mis-specified, not because the pipeline leaks** (§7). W7 has zero alpha, but its labels drop the bottom 25% of 5-day returns. A truncated distribution's surviving mean rises with volatility, so a label-free trailing-vol20 score earns IC **+0.104** on the censored labels. LGBM_89D's predictions correlate **+0.70** with vol20. An honest model learns "high vol → higher censored label" from legitimate training targets. The W7 rule (|IC| < 2·SE) therefore cannot pass for any competent model and tells us nothing about leakage. Fixing it needs a generator change (the generator is frozen, SHA `b47444a0…`), which is the architect's call. Example fix: censor on vol-standardised r5, or test the canary by context-mask wiring rather than by IC.
2. **W3 is a genuine ADAPT failure, and the world is not too hard** (§6). The causal Bayes filter recovers IC **+0.14–0.15 within 6–20 days** of a switch (post-switch 20d sum 2.08 vs static oracle 2.66). LGBM_plus, which gets the same G1 slot-0 regime clue as ADAPT, tracks the regime at lag 0 (corr(tilt, regime) **+0.72**, matching Bayes +0.71) and earns IC +0.06. It still misses the W3 bar (1.10 < 2.08/1.5).
   ADAPT_S and ADAPT_M **tilt the wrong way**: corr(tilt, regime) is **−0.49 / −0.32**, and their tilt correlates best with the regime **~50 days earlier** (+0.43 / +0.38; §6c). That is about one regime dwell (35–65 days), so ADAPT runs in anti-phase and its IC is ~0 in both regimes.
   **ADAPT fails to switch: it acts on a regime view that is one regime stale.** Hypothesis (untested): the monthly purged fine-tune (30-day window, 6-day purge, held a month) plus EMA 0.90 has an effective lag of ~45 days, which aliases with the ~45-day dwell. The model does not use the G1 slot-0 clue that LGBM_plus exploits. A cheap descriptive check: W3 with fine-tune off and/or G1-only readout. Not run, per STOP.
3. **Beyond the kill gates, ADAPT trails plain LGBM on simple static worlds.** W1/W2/W4 median IC/oracle is 0.56–0.65 for ADAPT vs 0.67–0.82 for LGBM. W8 lead-lag: ADAPT ≈ 0, LGBM 0.047. W5/W6 switch-on/varying-strength: ADAPT ≈ 0, LGBM_plus 0.05. ADAPT passes only W0, W9 (S), W10 (non-gating) and W11 (S). M is not better than S beyond seed noise.
4. **W0 P2 null check was effectively not exercised.** The detector found [1, 0, 1, 3, 1] events per panel, and the t-test needs ≥ 2, so 4/5 panels pass by default (§8).
5. **Cross-machine parity:** exact panel-SHA parity failed for 138/180 Colab checkpoints (ulp-level libm differences, Linux vs Windows). Labels and masks are equivalent: all 180 VM seed ICs reproduce exactly on local panels. The audit was relaxed to an IC tolerance post hoc and is disclosed in the header.
6. **Seed separation and HP log:** gate panels come from base seed 20271208, disjoint from the 5 tuning panels (base 20261208; W1/W2/W3/W8/W9 p0), with overlap 0 (§4). 11 HP changes are listed in §5. Note that the profile-gate fold estimate assumes 6 fusion epochs; the frozen HP uses 4.
## 1. Per-World, Per-Arm Pass/Fail Scorecard (`W0–W11`, 5 Independent Panels Each)
| World | Description | Med Oracle IC | ADAPT_S | ADAPT_M | LGBM_89D | LGBM_plus |
|---|---|---:|---:|---:|---:|---:|
| `W0` | Null (zero alpha + P2 machinery null check) | `0.0000` | **PASS** `4/5` IC `-0.0212` ratio `0.00` seed-sd `0.0073` | **PASS** `4/5` IC `-0.0089` ratio `0.00` seed-sd `0.0046` | **PASS** `5/5` IC `-0.0102` ratio `0.00` seed-sd `0.0033` | **PASS** `5/5` IC `-0.0022` ratio `0.00` seed-sd `0.0044` |
| `W1` | Momentum (20-day continuation) | `0.1225` | **FAIL** `1/5` IC `+0.0578` ratio `0.44` seed-sd `0.0077` | **FAIL** `1/5` IC `+0.0672` ratio `0.63` seed-sd `0.0060` | **FAIL** `2/5` IC `+0.0861` ratio `0.67` seed-sd `0.0046` | **FAIL** `3/5` IC `+0.0866` ratio `0.73` seed-sd `0.0044` |
| `W2` | Reversal (5-day reversal + Nagel check) | `0.1283` | **FAIL** `1/5` IC `+0.0723` ratio `0.56` seed-sd `0.0081` | **FAIL** `1/5` IC `+0.0699` ratio `0.57` seed-sd `0.0049` | **PASS** `5/5` IC `+0.0932` ratio `0.74` seed-sd `0.0024` | **PASS** `5/5` IC `+0.0956` ratio `0.77` seed-sd `0.0039` |
| `W3` | Regime switch (Markov momentum <-> reversal) | `0.1310` | **FAIL** `0/5` IC `-0.0091` ratio `-0.07` seed-sd `0.0076` | **FAIL** `0/5` IC `-0.0135` ratio `-0.10` seed-sd `0.0119` | **FAIL** `0/5` IC `+0.0176` ratio `0.12` seed-sd `0.0061` | **FAIL** `1/5` IC `+0.0624` ratio `0.48` seed-sd `0.0048` |
| `W4` | Noise series (reversal + extra pure-noise G1 series) | `0.1331` | **FAIL** `2/5` IC `+0.0872` ratio `0.65` seed-sd `0.0090` | **FAIL** `1/5` IC `+0.0811` ratio `0.64` seed-sd `0.0073` | **PASS** `5/5` IC `+0.1061` ratio `0.80` seed-sd `0.0022` | **PASS** `5/5` IC `+0.1086` ratio `0.82` seed-sd `0.0021` |
| `W5` | Switch-on series (extra G1 series becomes predictive mid-panel) | `0.1618` | **FAIL** `3/5` IC `-0.0014` ratio `-0.01` seed-sd `0.0070` | **FAIL** `3/5` IC `+0.0028` ratio `0.02` seed-sd `0.0078` | **FAIL** `0/5` IC `+0.0026` ratio `0.01` seed-sd `0.0032` | **FAIL** `0/5` IC `+0.0459` ratio `0.28` seed-sd `0.0024` |
| `W6` | Varying strength (sinusoidal G1 coupling) | `0.0843` | **FAIL** `0/5` IC `+0.0122` ratio `0.17` seed-sd `0.0060` | **FAIL** `0/5` IC `+0.0143` ratio `0.15` seed-sd `0.0095` | **FAIL** `0/5` IC `+0.0031` ratio `0.03` seed-sd `0.0039` | **FAIL** `1/5` IC `+0.0485` ratio `0.57` seed-sd `0.0039` |
| `W7` | Leakage canary (future-return-correlated label censoring) | `0.0000` | **FAIL** `0/5` IC `+0.0714` ratio `0.00` seed-sd `0.0093` | **FAIL** `0/5` IC `+0.0765` ratio `0.00` seed-sd `0.0052` | **FAIL** `0/5` IC `+0.0914` ratio `0.00` seed-sd `0.0025` | **FAIL** `0/5` IC `+0.0950` ratio `0.00` seed-sd `0.0019` |
| `W8` | Lead-lag (industry leader return predicts followers) | `0.1277` | **FAIL** `0/5` IC `-0.0144` ratio `-0.12` seed-sd `0.0132` | **FAIL** `0/5` IC `-0.0051` ratio `-0.04` seed-sd `0.0106` | **FAIL** `1/5` IC `+0.0466` ratio `0.40` seed-sd `0.0052` | **FAIL** `1/5` IC `+0.0457` ratio `0.39` seed-sd `0.0024` |
| `W9` | Intraday-only (signal strictly in G3 session patches, orthogonal to daily G2) | `0.1174` | **PASS** `4/5` IC `+0.0721` ratio `0.59` seed-sd `0.0059` | **FAIL** `3/5` IC `+0.0854` ratio `0.69` seed-sd `0.0131` | **PASS** `5/5` IC `+0.0891` ratio `0.73` seed-sd `0.0027` | **PASS** `5/5` IC `+0.0920` ratio `0.75` seed-sd `0.0031` |
| `W10` | Predictable drift (periodic regime observable in lagged G1 series) | `0.1109` | **PASS** `5/5` IC `-0.0027` ratio `-0.03` seed-sd `0.0091` | **PASS** `5/5` IC `-0.0076` ratio `-0.10` seed-sd `0.0095` | **PASS** `5/5` IC `+0.0201` ratio `0.18` seed-sd `0.0054` | **PASS** `5/5` IC `+0.0746` ratio `0.62` seed-sd `0.0028` |
| `W11` | Shock (40% suspension wave + ±30% new board mid-panel) | `0.1232` | **PASS** `4/5` IC `+0.0917` ratio `0.70` seed-sd `0.0081` | **FAIL** `3/5` IC `+0.0958` ratio `0.73` seed-sd `0.0097` | **PASS** `4/5` IC `+0.0970` ratio `0.76` seed-sd `0.0027` | **PASS** `4/5` IC `+0.1018` ratio `0.78` seed-sd `0.0034` |

## 2. World-Specific Diagnostics (Medians Across 5 Independent Panels)
| World | Arm | Med IC | IC / Oracle | Key Diagnostic | Per-Panel Pass (`p0..p4`) |
|---|---|---:|---:|---|---|
| `W0` | `ADAPT_S` | `-0.0212` | `0.00x` | P2_null_t=0.0, m_effRank=21.39 | `FPPPP` |
| `W0` | `ADAPT_M` | `-0.0089` | `0.00x` | P2_null_t=0.0, m_effRank=25.32 | `PPPFP` |
| `W0` | `LGBM_89D` | `-0.0102` | `0.00x` | P2_null_t=0.0 | `PPPPP` |
| `W0` | `LGBM_plus` | `-0.0022` | `0.00x` | P2_null_t=0.0 | `PPPPP` |
| `W1` | `ADAPT_S` | `+0.0578` | `0.44x` | m_effRank=24.92 | `FFFFP` |
| `W1` | `ADAPT_M` | `+0.0672` | `0.63x` | m_effRank=26.28 | `FFFFP` |
| `W1` | `LGBM_89D` | `+0.0861` | `0.67x` | — | `FPFFP` |
| `W1` | `LGBM_plus` | `+0.0866` | `0.73x` | — | `FPPFP` |
| `W2` | `ADAPT_S` | `+0.0723` | `0.56x` | Nagel_ρ20=-0.4111, m_effRank=24.37 | `FFFPF` |
| `W2` | `ADAPT_M` | `+0.0699` | `0.57x` | Nagel_ρ20=-0.4101, m_effRank=25.17 | `FFFPF` |
| `W2` | `LGBM_89D` | `+0.0932` | `0.74x` | Nagel_ρ20=-0.4803 | `PPPPP` |
| `W2` | `LGBM_plus` | `+0.0956` | `0.77x` | Nagel_ρ20=-0.4881 | `PPPPP` |
| `W3` | `ADAPT_S` | `-0.0091` | `-0.07x` | PostSw20=-0.1629, Bayes20=2.0796, m_effRank=23.24 | `FFFFF` |
| `W3` | `ADAPT_M` | `-0.0135` | `-0.10x` | PostSw20=-0.0121, Bayes20=2.0796, m_effRank=24.74 | `FFFFF` |
| `W3` | `LGBM_89D` | `+0.0176` | `0.12x` | PostSw20=0.3771, Bayes20=2.0796 | `FFFFF` |
| `W3` | `LGBM_plus` | `+0.0624` | `0.48x` | PostSw20=1.101, Bayes20=2.0796 | `FFFPF` |
| `W4` | `ADAPT_S` | `+0.0872` | `0.65x` | |ΔIC_abl|=0.0006, m_effRank=25.3 | `PFFPF` |
| `W4` | `ADAPT_M` | `+0.0811` | `0.64x` | |ΔIC_abl|=0.0013, m_effRank=26.18 | `PFFFF` |
| `W4` | `LGBM_89D` | `+0.1061` | `0.80x` | |ΔIC_abl|=0.0 | `PPPPP` |
| `W4` | `LGBM_plus` | `+0.1086` | `0.82x` | |ΔIC_abl|=0.0009 | `PPPPP` |
| `W5` | `ADAPT_S` | `-0.0014` | `-0.01x` | Lat_d=29.0, BayesLat_d=9.0, m_effRank=24.17 | `PFPPF` |
| `W5` | `ADAPT_M` | `+0.0028` | `0.02x` | Lat_d=29.0, BayesLat_d=9.0, m_effRank=24.86 | `PFPPF` |
| `W5` | `LGBM_89D` | `+0.0026` | `0.01x` | Lat_d=106.0, BayesLat_d=9.0 | `FFFFF` |
| `W5` | `LGBM_plus` | `+0.0459` | `0.28x` | Lat_d=105.0, BayesLat_d=9.0 | `FFFFF` |
| `W6` | `ADAPT_S` | `+0.0122` | `0.17x` | RelCorr=-0.0145, m_effRank=21.62 | `FFFFF` |
| `W6` | `ADAPT_M` | `+0.0143` | `0.15x` | RelCorr=0.0156, m_effRank=22.04 | `FFFFF` |
| `W6` | `LGBM_89D` | `+0.0031` | `0.03x` | RelCorr=-0.076 | `FFFFF` |
| `W6` | `LGBM_plus` | `+0.0485` | `0.57x` | RelCorr=0.2644 | `FFFFP` |
| `W7` | `ADAPT_S` | `+0.0714` | `0.00x` | m_effRank=22.05 | `FFFFF` |
| `W7` | `ADAPT_M` | `+0.0765` | `0.00x` | m_effRank=21.56 | `FFFFF` |
| `W7` | `LGBM_89D` | `+0.0914` | `0.00x` | — | `FFFFF` |
| `W7` | `LGBM_plus` | `+0.0950` | `0.00x` | — | `FFFFF` |
| `W8` | `ADAPT_S` | `-0.0144` | `-0.12x` | m_effRank=22.41 | `FFFFF` |
| `W8` | `ADAPT_M` | `-0.0051` | `-0.04x` | m_effRank=23.96 | `FFFFF` |
| `W8` | `LGBM_89D` | `+0.0466` | `0.40x` | — | `PFFFF` |
| `W8` | `LGBM_plus` | `+0.0457` | `0.39x` | — | `PFFFF` |
| `W9` | `ADAPT_S` | `+0.0721` | `0.59x` | G2_IC=-0.0071, G3_IC=0.1014, m_effRank=22.16 | `PPPFP` |
| `W9` | `ADAPT_M` | `+0.0854` | `0.69x` | G2_IC=-0.0152, G3_IC=0.1033, m_effRank=23.18 | `PPFFP` |
| `W9` | `LGBM_89D` | `+0.0891` | `0.73x` | — | `PPPPP` |
| `W9` | `LGBM_plus` | `+0.0920` | `0.75x` | — | `PPPPP` |
| `W10` | `ADAPT_S` | `-0.0027` | `-0.03x` | PostSw20=0.1166, m_effRank=21.22 | `PPPPP` |
| `W10` | `ADAPT_M` | `-0.0076` | `-0.10x` | PostSw20=-0.0187, m_effRank=22.79 | `PPPPP` |
| `W10` | `LGBM_89D` | `+0.0201` | `0.18x` | PostSw20=0.3818 | `PPPPP` |
| `W10` | `LGBM_plus` | `+0.0746` | `0.62x` | PostSw20=1.8511 | `PPPPP` |
| `W11` | `ADAPT_S` | `+0.0917` | `0.70x` | m_effRank=26.23 | `PPFPP` |
| `W11` | `ADAPT_M` | `+0.0958` | `0.73x` | m_effRank=24.59 | `PPFPF` |
| `W11` | `LGBM_89D` | `+0.0970` | `0.76x` | — | `PPFPP` |
| `W11` | `LGBM_plus` | `+0.1018` | `0.78x` | — | `PPFPP` |

## 3. Profile Gate on Real Fold `2019Q1` (Rung M)
### `NVIDIA GeForce RTX 4060 Laptop GPU` (`profile_gate_2019Q1_M.json`)
- **Config:** `torch.bfloat16`, params `956,806`, mean context stocks train=`3539.1` / val=`3556.2`.
- **GPU Utilization:** Train mean **`91.1%`** (median `92.0%`), Val mean **`93.8%`** (median `94.0%`).
- **Peak VRAM:** Train **`4.735 GiB`**, Val **`1.532 GiB`**.
- **Measured Timing & Projected Wall-Hours per Cold Fold (`1689` train days):** `263.6 ms/day` train, `77.4 ms/day` val -> **`445.2s`/fusion epoch**, **`1.163 GPU-h/fold`**.
### `NVIDIA L4` (`profile_gate_2019Q1_M_L4.json`)
- **Config:** `torch.bfloat16`, params `953,382`, mean context stocks train=`3530.5` / val=`3556.8`.
- **GPU Utilization:** Train mean **`86.5%`** (median `84.0%`), Val mean **`91.2%`** (median `90.0%`).
- **Peak VRAM:** Train **`4.927 GiB`**, Val **`1.912 GiB`**.
- **Measured Timing & Projected Wall-Hours per Cold Fold (`1689` train days):** `217.2 ms/day` train, `57.6 ms/day` val -> **`366.8s`/fusion epoch**, **`0.947 GPU-h/fold`**.

## 4. Panel Seed Separation Audit (Disjoint Tuning vs Gate Blocks)
- **Tuning block (`base_seed = 20261208`):** `{'W1_p0': 278491904, 'W2_p0': 1670558154, 'W3_p0': 1739948970, 'W8_p0': 1785002611, 'W9_p0': 1262651463}`
- **Gate block (`base_seed = 20271208`, `+10000` fresh offset; `overlap_count = 0`):**

| World | `p0` | `p1` | `p2` | `p3` | `p4` |
|---|---:|---:|---:|---:|---:|
| `W0` | `1905737272` | `27482472` | `433628943` | `557195837` | `1085451889` |
| `W1` | `445835060` | `838398170` | `649371258` | `1248027281` | `862352030` |
| `W2` | `1354874989` | `690030849` | `1815176210` | `1883872964` | `798729169` |
| `W3` | `784909006` | `506556508` | `2100365614` | `886750186` | `260070262` |
| `W4` | `454102476` | `747771634` | `514799616` | `1180173120` | `52046174` |
| `W5` | `1310270130` | `1581579869` | `1986182575` | `1028174510` | `1444184391` |
| `W6` | `480304300` | `1015478458` | `382961984` | `1900421021` | `1121570180` |
| `W7` | `1874703248` | `2107820143` | `860493944` | `1282482544` | `156666319` |
| `W8` | `318068301` | `547003937` | `1108898467` | `606869964` | `1731459961` |
| `W9` | `1523764853` | `1690799691` | `603444510` | `1605589267` | `1585816118` |
| `W10` | `1150689169` | `634092909` | `1673756945` | `1327678453` | `1566565464` |
| `W11` | `1631478576` | `230402481` | `1705604448` | `1406260122` | `992401484` |

## 5. Hyperparameter Change Log (Synthetic Tuning: Old → New, Frozen Before Gate Run)
| Parameter | Old (Initial) | New (Frozen for Gate) | Reason |
|---|---|---|---|
| `G2Encoder.ch_scale` | `None (1.0 all)` | `[40, 50, 45, 25, 2, 3, 1, 3]` | Balance ~0.02 log-return vs ~1.0 z-score scales |
| `G2Encoder pooling` | `recent_proj(20x8) + [last_1w, all_mean]` | `5d-patch + 5d-mean + [last_1w, last_4w, all_mean]` | Remove unregularized 160-dim skip; match §2 pure weekly patch |
| `G1Memory readout` | `h[-1]` | `0.5*(h[-1]+mean(h[-10:])) + 0.5*today_skip(m_t)` | Preserve both single-day shock & 10d regime trend |
| `G4Fusion.film_net[-1].weight` | `zeros` | `normal(std=0.02)` | Non-zero initial grad into G1Memory/G1Compressor |
| `dropout (S & M)` | `0.10` | `0.20` | Reduce synthetic overfitting on 179 training days |
| `epochs_g2_pre / g3_pre / fusion` | `3 / 3 / 6` | `3 / 3 / 4` | W2 G2-only learning curve peaked at ep 3, degraded by ep 6+ |
| `lr / fusion_enc_mult / fusion_g1g4_mult` | `1.5e-3 / 0.40 / 1.00` | `1.0e-3 / 0.25 / 1.50` | Stabilize encoders during fusion while adapting G1/G4 |
| `weight_decay` | `1e-3` | `3e-2` | Stronger L2 regularization |
| `ema_decay` | `0.99` | `0.90` | Avoid early-epoch lag over ~180 accumulated fusion steps |
| `accum_days / pretrain_batch_days` | `1 / 1` | `4 / 8` | Lower single-day gradient variance + 2.6x GPU speedup |
| `finetune_steps / lr / window_days` | `12 / 4e-4 / 45` | `10 / 6e-4 / 30` | Crisper monthly purged fine-tune |

<!-- DIAG_STAGE0 -->

## 6. W3 Diagnostics (Regime Switch; descriptive, post hoc)

Per panel: [{'panel': 0, 'n_test_switches': 3, 'n_test_days': 179, 'frac_mom_regime': 0.592}, {'panel': 1, 'n_test_switches': 2, 'n_test_days': 179, 'frac_mom_regime': 0.637}, {'panel': 2, 'n_test_switches': 3, 'n_test_days': 179, 'frac_mom_regime': 0.581}, {'panel': 3, 'n_test_switches': 3, 'n_test_days': 179, 'frac_mom_regime': 0.447}, {'panel': 4, 'n_test_switches': 4, 'n_test_days': 179, 'frac_mom_regime': 0.559}]

### 6a. IC by days since switch (median of 5 panels, 3-seed ensembles)

| Series | 1-5 | 6-10 | 11-20 | 21-40 | 41-+ | IC in mom regime | IC in rev regime | PostSw20 sum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | +0.101 | +0.154 | +0.157 | +0.139 | +0.126 | +0.157 | +0.108 | +2.66 |
| `bayes` | -0.011 | +0.139 | +0.153 | +0.137 | +0.122 | +0.128 | +0.097 | +2.08 |
| `mom20_only` | +0.060 | +0.060 | +0.040 | +0.074 | +0.097 | +0.157 | -0.044 | — |
| `rev5_only` | +0.003 | +0.013 | +0.001 | -0.024 | -0.042 | -0.094 | +0.108 | — |
| `ADAPT_S` | -0.028 | -0.001 | -0.020 | -0.004 | +0.039 | -0.017 | -0.001 | -0.16 |
| `ADAPT_M` | -0.005 | -0.005 | -0.009 | -0.005 | +0.012 | -0.022 | +0.001 | -0.01 |
| `LGBM_89D` | +0.017 | +0.017 | +0.003 | +0.004 | +0.023 | +0.013 | +0.031 | +0.38 |
| `LGBM_plus` | +0.057 | +0.067 | +0.038 | +0.069 | +0.064 | +0.062 | +0.046 | +1.10 |

### 6b. Switch tracking: tilt = rankcorr(pred, mom20) − rankcorr(pred, rev5) (Bayes: 2p−1)

| Arm | corr(tilt, true regime) | corr(tilt, Bayes 2p−1) | mean tilt in mom regime | mean tilt in rev regime |
|---|---:|---:|---:|---:|
| `bayes` | +0.715 | +1.000 | +0.748 | -0.625 |
| `ADAPT_S` | -0.492 | -0.427 | -0.205 | +0.055 |
| `ADAPT_M` | -0.325 | -0.377 | -0.150 | +0.197 |
| `LGBM_89D` | +0.083 | +0.128 | +0.130 | +0.082 |
| `LGBM_plus` | +0.724 | +0.617 | +0.567 | -0.449 |

### 6c. Lag scan: corr(tilt_t, regime_{t−L}) (median of 5 panels; peak lag = how stale the arm's regime view is)

| Arm | L=0 | L=5 | L=10 | L=15 | L=20 | L=25 | L=30 | L=35 | L=40 | L=45 | L=50 | L=55 | L=60 | L=65 | L=70 | L=75 | L=80 | peak L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bayes` | +0.71 | +0.89 | +0.77 | +0.55 | +0.31 | +0.16 | -0.03 | -0.13 | -0.37 | -0.61 | -0.67 | -0.61 | -0.53 | -0.45 | -0.39 | -0.23 | -0.08 | 5 |
| `ADAPT_S` | -0.49 | -0.45 | -0.35 | -0.28 | -0.13 | -0.02 | -0.06 | +0.01 | +0.21 | +0.32 | +0.43 | +0.38 | +0.40 | +0.41 | +0.31 | +0.16 | +0.02 | 50 |
| `ADAPT_M` | -0.32 | -0.33 | -0.30 | -0.19 | -0.10 | -0.02 | +0.06 | +0.08 | +0.31 | +0.27 | +0.38 | +0.27 | +0.22 | +0.24 | +0.27 | +0.17 | +0.01 | 50 |
| `LGBM_89D` | +0.08 | +0.06 | +0.16 | +0.23 | +0.18 | +0.16 | +0.06 | +0.11 | +0.02 | -0.03 | -0.14 | -0.02 | -0.06 | -0.18 | -0.25 | -0.24 | -0.15 | 15 |
| `LGBM_plus` | +0.72 | +0.64 | +0.53 | +0.43 | +0.27 | +0.08 | -0.06 | -0.17 | -0.40 | -0.55 | -0.51 | -0.44 | -0.46 | -0.42 | -0.35 | -0.21 | -0.10 | 0 |

## 7. W7 Canary Check (is the failure a leak or a selection effect?)

- W7 has zero planted alpha; labels drop the bottom 25% of 5-day forward returns (loss_mask only).
- IC of a label-free trailing 20d volatility score on the censored labels: median **+0.1041** (per panel [0.1008, 0.1009, 0.1041, 0.1169, 0.1192]).
- Rank-corr of LGBM_89D predictions with that volatility score: median **+0.6987**.

## 8. W0 P2-Machinery Check

- P2 events detected per W0 panel: `[1, 0, 1, 3, 1]` (the P2 null t-test needs >= 2 events; with fewer it defaults to pass, t = 0).

## 9. Stage A Budget Projection (G2-only, rung M, 3 seeds, 9 strided folds 2013–2021, Colab L4)

- Inputs from the L4 profile gate: 366.8 s per full-model epoch at 2019Q1 (1689 train days), 57.6 ms/val day, peak VRAM 4.93 GiB of 22.5 GiB.
- **Assumptions (not measured):** G2-only step = 0.55 × full step (factor hard-coded in profile_gate.py); the training window expands, so the mean fold is ~0.73 × the 2019Q1 length; Stage A epoch count is not fixed in the synthesis yet.
- Packing 2 seeds per L4 fits easily in VRAM, but train GPU utilisation is already 86%, so expect ≤ 1.3× throughput from packing, not 2×.

| Scenario | GPU-h / fold-seed | Total GPU-h (27 fold-seeds) | Wall-h on 2 L4s |
|---|---:|---:|---:|
| low (3 G2 epochs, 0.73x len) | 0.124 | 3.3 | 1.7 |
| central (7 G2 epochs, 0.73x len) | 0.287 | 7.8 | 3.9 |
| high (7 epochs at full-model cost, 1.0x len) | 0.714 | 19.3 | 9.6 |

- Recommendation: run a 30-day G2-only profile on the L4 (~2 min) to replace the 0.55 factor before freezing the budget table.


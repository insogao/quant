# L7 ADAPT v0.3 synthesis: the frozen spec for implementation

**Author:** architect, 2026-12-09. Written before any v0.3 code or result.

**Inputs:**
- `L7_ADAPT_DESIGN_v0.3.md`;
- the reviews `reviews/L7_ADAPT_v03_REVIEW_opus.md` and `reviews/L7_ADAPT_v03_REVIEW_gemini.md` (both Approve with changes);
- `REPORT_STAGE0_DIAG.md`.

**Scope.** This document supersedes the design doc wherever they differ. v0.2 synthesis sections not named here still apply: the data contract, P1 and the Stage A–D structure.

**Rules:**
- Data ≤ 2024 only.
- The gate block `20281208` stays unseen until §6.
- Never touch `D:\quant\qmt`.
- One process per worker; never a subprocess per fit. The Windows kernel leaks spawned processes.
- Log to `attempts.jsonl` and `experiments.csv` as E063.

## 1. Architecture

### C1. Head: a bounded bilinear market-factor term plus a per-stock group-context path

  score_i,t = Σ_{r=1..R} ã_r,i,t · f_r,t  +  uᵀ h_i,t

- **Stock loadings.** ã_r,i,t = a_rᵀh_i,t − mean over the t-known context set. They are demeaned across stocks, so day-constant directions are removed.
- **Market factors.** f_r,t = tanh( b_rᵀ LN(c̃_t) ), where LN is a LayerNorm with no affine parameters.
  - No bias in b_r.
  - The tanh bound stops the head from using a trending c̃ direction as a calendar lookup (Opus #3).
- **Initialisation.** b_r starts orthogonal at unit scale and a_r at Xavier scale. Neither starts small, so training doesn't begin at the "ignore c̃" saddle (Saxe et al. 2014).
- **Weight decay** on a and b acts as an implicit nuclear-norm penalty on W = Σ a_r b_rᵀ (Srebro et al. 2005). λ is chosen knowing that it shrinks rank.
- **Rank.** R = 8 for the S rung. The bilinear term carries only market-wide factors; group lead-lag goes through C1b.
- **c_t dropout is removed.**
- **Variance head:** it stays on a stop-gradient copy of h. The implementer documents the dimensions of h and whether the old `G4Fusion.trunk` is kept. Group masking (p = 0.25) still applies to the G2 and G3 inputs.

**C1b. Gather path (Opus #2).** Each stock receives its **own group's** raw context:
- its PIT SW-L1 industry's EW returns over t−4..t;
- its board's EW returns over t−4..t;
- both built on the t-known context set (`g2_context_mask`), never on the loss set.

These are projected by a shared linear map and concatenated into h_i,t. This is the standard form of industry lead-lag (Moskowitz–Grinblatt 1999; Hou 2007; Cohen–Frazzini 2008), learned rather than hand-specified.

### C2. Filter bank, evaluated at day t only (both reviews)

- **Inputs.** Channel indices come from the `g2_daily` cache, specified by the implementer:
  - the log return;
  - `log_amt_z20` (there is no raw log turnover in the cache);
  - the range channel.
- **Where it runs.** Filters are evaluated **only at day t**, over the stock's past window. The output is (N_ctx, F) and goes to an MLP whose output is fused with s_long. Filters never run over every position of the 250-day window, which would need 499 days of history, leak survival backwards and run out of memory at N ≈ 5,350.
- **Parameterisation:** F = 32.
  - **24 learned-decay exponential-mixture filters.** Each is a mixture of 3 exponentials with learned rates; half-lives are initialised log-uniform over 1–120 days; support is up to 250 days.
  - **8 free 10-tap short filters.**
  - No hand-chosen window lengths. This removes the mild match with the planted W1/W2 windows that Opus flagged.
- **Missing data:**
  - Suspension-day returns and amounts are masked **before** filtering, never zero-filled.
  - Normalised convolution: divide by the sum of valid weights (Knutsson–Westin 1993) and add one `valid_frac` channel per filter group.
  - Where `valid_frac` < 0.5 the output is replaced by a learned value.
- **Normalisation: differentiable, per day.**
  - A robust cross-sectional z-score: (x − median) / (1.4826·MAD), clipped at ±4, then tanh.
  - Computed only over the t-known context set **of that day**. `G2Encoder.forward` takes explicit `day_sizes` so multi-day batches (`train.py bd=8`, `_refresh_m chunk_days=24`) never normalise across dates.
  - The hard rank-gauss is an ablation only.
- **Kept in the MLP path:** the day-t `cs_size_rank` and `range_rank_250` (W6/W5 need them).
- **Hyperparameters:** reconciled with `TrainHyperParams`. Tuning covers epochs, weight decay and dropout, within the §4 budget.

### C3. Compressor: slot competition with a second normalisation, plus a bounded context skip

**Slot attention** (Locatello et al. 2020):
- A = softmax **over slots** of q_kᵀk_i / (√d·τ), with τ = softplus(raw) + 0.05 and τ initialised at 0.5.
- Then a **weighted mean over stocks**: W_k,i = A_k,i / (Σ_j A_k,j + ε), slot_k = Σ_i W_k,i V_i. This makes it scale-invariant as N grows from 96 to 5.4k.
- Dead slots must be handled safely.
- **Keys:** s_long and size_rank. **Values:** the industry/board embedding (Opus §7.3). This avoids handing slots a static industry partition.
- K = 8.

**Context skip:**
- Raw G1 tokens over t−4..t, masked by the activity masks (`g1_ind_mask`, `g1_etf_mask`).
- Compressed through a shared per-token projection and a 5-day summary, giving at most 32 dimensions in c̃_t.
- The implementer states whether `G1Memory.direct_g1_proj` is removed or kept.
- The W4 ablation masks the extra series on all 5 days.

**Memory:** unchanged from v0.2 (stop-gradient cache).

### C4. Schedule and the primary configuration (declared now, Opus #6)

- **Primary for Stage 0 through Stage C:** rung **S**, a **quarterly cold refit**, **no intra-quarter fine-tune**. This replaces v0.2's M rung with a monthly fine-tune.
- **P2 comparator:** LGBM with a **quarterly refit**, the same cadence. LGBM monthly is descriptive.
- **Descriptive arms:** + monthly fine-tune (head-only, with replay); + daily-10 fine-tune.
- **W5 is pre-declared as expected to fail** under the primary schedule: a newly predictive series can only gain loading at a refit. It is not a kill world.
- **Bug fix:** the refit loop is capped at `T − purge_days`. This removes `diag_train.py:290`'s wasted refit on unlabelled tail days.

## 2. Engine

- New code goes in `l7/adapt/v03/`, starting from `diag/diag_train.py`.
- Flags: `head={film,bilinear}`, `gather={off,on}`, `filterbank={off,on,hardrank}`, `compressor={v02,slotcomp}`, `ctx_skip={off,on}`, `schedule={off,quarterly,monthly_ft,daily10}`.
- The v0.2 baseline is re-run inside this engine.

## 3. Unit tests (written before any fit, Opus #7)

1. **Leakage of the context inputs.** The skip, the gather path and the filter normalisation set use only `g2_context_mask` / t-known eligibility. Perturbing post-t suspension, limit and delisting flags, the labels or `loss_mask` leaves c̃, the gather tokens and the filter outputs bit-identical.
2. **Append-invariance.** Appending future days leaves every past c̃ and filter output bit-identical.
3. **Batching.** A multi-day batch gives filter outputs identical to per-day calls (`day_sizes`).
4. **Gradients.** The filter weights and decay rates receive non-zero gradients. a and b receive non-zero gradients at initialisation.
5. **Head structure.** (a) With R = 0 and the gather path off, changing c̃ shifts every score by the same constant. (b) No term depends on c̃ alone.
6. **Slots.** Normalisation sums to 1 over slots, and the weighted mean over stocks is invariant to duplicating the cross-section.
7. **Real-data timing assert.** The skip's latest timestamp must be strictly before the label's entry time. This guards a future move to entry at the 14:55 VWAP.

## 4. Unit checks on the TUNING panels (base 20261208)

- **Setup:** S rung, 3 seeds, panels p0–p4, median across panels.
- **Schedule:** `off` (a single cold fit), which isolates the in-context route and is 3× cheaper. The gate uses `quarterly`.

| Check | World | Pass |
|---|---|---|
| U1 | W1, W2, W4 (stock path only) | IC/oracle ≥ 0.9 × LGBM_89D on each world, **and** ≥ 0.70 on W1/W2 (the absolute gate floor) |
| U2 | W3, full model | Lean corr L0 ≥ +0.5; IC/oracle ≥ 0.8 × LGBM_plus; lean-sign accuracy on days 6–10 ≥ 0.6; PostSw20 ≥ LGBM_plus PostSw20 |
| U2-oracle | W3, true regime and then Bayes 2p−1 fed as c̃ | ≥ 0.6 of oracle with the Bayes input. This only makes a U2 failure interpretable; it is not a pass condition |
| U3 | W8: row A skip and gather on, compressor off; row B compressor only (skip and gather off); row C full | C: IC/oracle ≥ LGBM_89D. B: leader-R² from c_t ≥ 0.12 (half the raw 0.24) |
| U4 | W0, W7 v2 | The v0.2 / `gate_v2` rules |
| U5 (final cycle only) | W9 sentinel | IC/oracle ≥ 0.50 (G3 not starved) |

**Reported for every fit:**
- the static-partition R² of the slot assignment on (industry, size);
- assignment turnover from day to day;
- active-slot perplexity;
- slot entropy, as a description only;
- a ridge-on-filter-bank linear reference (ROCKET-style) in U1.

**Pre-declared:** if row B fails but A and C pass, the compressor is dropped for Stage B. The skip and gather path carry group context, and there is no re-gate.

**Budget (forking-path guard):**
- At most 2 cycles, with at most 4 configurations per cycle, each logged with its config hash in `results/v03_unit/`.
- Selection rule: number of checks passed, then the median IC/oracle over U1–U3.
- Full ablations (each change off in turn, plus the v0.2 baseline) run **only on the frozen config**.

**Optional, descriptive:** one W1 tuning run with a 13-day planted window, as an off-grid check of C2. This is a generator variant on tuning seeds only.

## 5. Change to the W3 gate rule — declared before any v0.3 result, with the reason disclosed

**What happened.** On the spent v0.2 gate block, **even LGBM_plus failed** the W3 rule "PostSw20 ≥ Bayes/1.5" (1/5 panels). The Bayes filter sees realised factor ICs up to t−6, which no label-trained predictor can match after a switch. As written, the rule demands more than the best hand-built comparator achieves.

**v0.3 W3 rule:**
- pass if, on ≥ 4/5 panels and on the median: PostSw20 ≥ LGBM_plus PostSw20 on the same panel, **and** lean corr at L0 ≥ +0.5;
- the Bayes/1.5 ratio is still reported.

The kill status is unchanged: failing W3 still ends the line. The rule is now "adapt at least as well as trees given hand-made regime interactions". That is the claim the network has to earn.

**W1/W2 rule:** median IC/oracle ≥ 0.70 **and**, on ≥ 4/5 panels, ≥ 0.9 × LGBM_89D on that panel. In v0.2, LGBM_89D itself missed an absolute rule of 4/5 panels at ≥ 0.70 on W1.

## 6. Gate: block 20281208, run once with the frozen config and fresh seeds

- Worlds W0–W11, with W7 from generator v2.
- Arms: v0.3 S (3 **fresh** seeds), LGBM_89D, LGBM_plus.
- Schedule: quarterly.
- **Kill:** W0, W3 or W7 fails, or W1/W2 fails → the ADAPT line closes and is logged as a negative result → pivot to §8.
- **W8 failing** with the compressor on → Stage B runs without the compressor (skip and gather only), no re-gate.
- **W9** must be reported. If it fails, G3 is dropped in Stage B.
- **Pass** → before Stage A, profile VRAM at N ≈ 5,350 (2024) with C2 and C3 on. Then run Stage A as in v0.2, using the C2 filter bank.

## 7. Order and compute

1. Implement, then the §3 unit tests, then a profile on one fit.
2. Unit cycle 1 (core checks, about 120 fits with the `off` schedule, about 2–4 hours on the 4060) → short note → cycle 2 if needed → freeze the config.
3. Full ablation table on the frozen config, about 180 fits.
4. **Stop for architect review.**
5. Freeze `PREREG_ADAPT_v03` (sha256).
6. Gate, about 195 fits, about 5–7 hours locally. Colab is optional.
7. **Stop for architect review.**

The GPU is shared with the display, so lag is accepted. Workers checkpoint, so they can be paused.

## 8. Pivot if the gate fails (pre-declared)

"LGBM + learned context interactions" on real data, 2013–2021, under the E059 protocol:
- products of the stock features with a small causal market-state basis;
- the basis is learned by a linear/PCA compressor over the raw G1 series.

This pivot needs its own design document.

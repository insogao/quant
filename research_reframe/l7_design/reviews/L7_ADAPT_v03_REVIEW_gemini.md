# L7 ADAPT v0.3 Design Review (Independent Reviewer)

## Verdict: **Approve with changes**

The diagnostic foundation (D1–D4) is solid, and C1–C4 target the right root causes (F1–F4). However, several concrete mathematical, schema, and harness flaws will silently break gradients, leak across days/stocks, fail to isolate C3, or blindside the one-shot `20281208` gate if coded as written. Lock the required changes below into the spec before writing v0.3 code.

---

## Diagnosis-to-Change Audit (C1–C4 vs F1–F4)

- **C1 → F1/F2 (Bilinear head):** Fixes FiLM-before-LayerNorm and `c_t` dropout, but small init on *both* `a` and `b` under weight decay creates a zero-gradient saddle point where `uᵀh` dominates, and `R = 8` rank-truncates W8's `V_sw = 12` industries (and real data's 23–31 SW-L1 industries).
- **C2 → F3 (Filter bank + CS rank-gauss):** Targets G2 sample inefficiency directly, but raw `argsort` rank-gauss gives the 32 filters zero gradient, "in front of G2" is ambiguous between a safe day-`t`-only path and an unsafe/OOM 250-step conv, and the named channels mismatch `g2_daily`.
- **C3 → F4 (Slot competition + raw-context skip):** Slot-wise softmax needs weighted-mean re-normalization across stocks for varying `N`. Bundling `ctx_skip` adds severe day-level over-parameterization (`240` dims on `179` synthetic days; `920` dims on real data with variable PIT SW-L1 codes) and lets `g1_ind` pass U3 without Slot Attention working.
- **C4 → F2 (No fine-tune primary):** Right primary for Stage 0 to isolate in-context switching, though quarterly cold refits triple compute, trigger a wasted tail-refit bug in `diag_train.py`, and cannot solve novel switch-ons (W5) alone.

---

## Required Changes (Must Resolve Before Coding)

1. **Fix C2 differentiability, evaluation point, batching, channels, and short-history masking.**
   - *Day-`t`-only residual path:* Evaluate the 32 filters **only at day `t`** over `x_g2[:, -L:, :]` (`L ∈ {5, 20, 60, 250}`) → `(N_ctx, 32)`, pass through the MLP, and fuse with `s_long` (do not run length-250 convs + rank-gauss over all 250 timesteps, which would need 499-day windows, leak day-`t` survival back to `s < t`, and OOM the 4060 8GB at real `N ≈ 5,350`).
   - *Differentiable normalization:* Use a Straight-Through Estimator (`z_cs + (rank_gauss(z) - z_cs).detach()`, with clipped cross-sectional z-score `z_cs`) or differentiable robust z-score so gradients reach the 32 filters.
   - *Per-day batching boundary:* `train.py` (`bd=8`) and `diag_train.py` (`_refresh_m`, `chunk_days=24`) concatenate multiple days into one `(sum N_d, 250, 8)` call to `model.g2(...)`. Pass explicit `day_sizes` into `G2Encoder.forward` so rank-gauss NEVER ranks across mixed dates (a cross-day leakage bug).
   - *Channels, masking & HPs:* `g2_daily` (`build_caches.py:53-62`) has no raw `log turnover` (ch 6 is `log_amt_z20`, ch 7 is `cs_size_rank`). Specify exact channel indices, keep current-day `cs_size_rank`/`range_rank_250` in the MLP path (needed for W5/W6), mask filters with `v_250` (renormalizing by valid weight mass with zeroing/shrinkage when `valid_frac_L < 0.5`, plus explicit `valid_frac_L` channels), and reconcile C2's "6 epochs, WD 1e-4→1e-3" with `TrainHyperParams` (`epochs_g2_pre=3`, `epochs_fusion=4`, `weight_decay=3e-2`).

2. **Fix C1 saddle-point collapse, rank-8 bottleneck, and `h`/`var_head` wiring.**
   - *Asymmetric init & centering:* Initialize `a` at Xavier scale and `b` small (never both small), drop bias in `b_r`, apply `LayerNorm(elementwise_affine=False)` to `c̃_t`, and demean `a_rᵀh` across `context_t` so `b_rᵀc̃_t` cannot mimic `uᵀh` and `a_rᵀh` cannot waste ranks on day-constant directions.
   - *Rank `R`:* Raise `R` from `8` to `>= 16` (S) / `32` (M) so W8 (`V_sw=12`) and real SW-L1 (`23–31`) are not rank-truncated. (Also revisit `k_slots=8 < 12` for W8.)
   - *Code wiring:* `model.py:149` already adds `0.35*sw_emb` inside `G2Encoder`, `_build_day_tensors` lacks any board tensor (real cache only has `g2_is_bse`, not 4-way board ID), and `var_head(h.detach())` expects `G4Fusion.trunk` output (`d_model`). Specify `h` dims, whether `G4Fusion.trunk` stays, and where `group_mask_p=0.25` applies.

3. **Add Slot Attention second normalization and bound/mask the raw-context skip.**
   - *Scale-invariant Slot Attention:* After slot-wise softmax `A = softmax_k(q_kᵀk_i / (sqrt(d)*τ))` (`τ = softplus(raw_τ) + 0.05`), aggregate via **weighted mean over stocks**: `W_{k,i} = A_{k,i} / (sum_j A_{k,j} + eps)`, `slot_k = sum_i W_{k,i} V_i`. Without this second normalization, slot norms explode across `N = 96 → 2.3k → 5.4k`. Handle dead slots safely, and pass `size_rank` (`x_g2[:, -1, 7]`) and `sw_id`/`is_bse` into `G1Compressor.forward`.
   - *Bounded, masked `ctx_skip`:* Flattening 5 days of raw G1 creates `240` dims (synthetic) / `920` dims (real, with 38 PIT SW-L1 codes across 2014/2021 taxonomy breaks and 32 PIT-masked ETFs). Zero-mask inactive tokens (`g1_ind_mask`, `g1_etf_mask`), compress via shared per-token projections or 5-day summary with an explicit `dim(c̃_t) <= 32` cap (v0.2 §2), state whether `G1Memory.direct_g1_proj` (`model.py:312`) is removed, and apply W4's `mask_extra_g1_slot0` across **all 5 days** `[t-4..t]`.

4. **Tighten U2/U3 and close W3/W9 gate blind spots.**
   - *Isolate Slot Attention in U3:* Require D4's leader-return R² **from `m_t` alone** (before `ctx_skip`) `> +0.10`, or require `W8 (ctx_skip=off)` to beat v0.2—otherwise `ctx_skip` (`g1_ind`) passes `0.27` even with a broken compressor. Pair `H_stock` with **entropy over slots `H(A_{:,i})`**, **active-slot perplexity**, and **static-partition R²** (normalized `H_stock` scales as `1 - log(K)/log(N)` and drifts toward 1 on real `N`).
   - *Align U2 with the W3 kill gate:* On v0.2 Stage 0 (`REPORT_STAGE0.md`), even `LGBM_plus` (`lean corr +0.72`, `IC/oracle 0.48`) failed the W3 gate (`PostSw20 >= bayes/1.5`, 1/5 panels) because Bayes sees `t-6` realized factor ICs. Add `PostSw20 >= bayes/1.5` to U2 so any gap surfaces before the gate.
   - *Add W9 (and W6/W11 smoke):* Replacing `G4Fusion` risks G3 starvation (W9), dropping `cs_size_rank` (W6), or masking failure under 40% suspensions (W11). Adding W9 (`IC/oracle >= 0.50`) costs ~15 fits and protects the one-shot gate.
   - *Clarify §4 W1/W2 kill rule:* Specify whether `W1/W2 < 0.70` applies to the 5-panel median or the `>= 4/5` panel rule (`LGBM_89D` missed `4/5` on v0.2 W1).

5. **Fix `diag_train.py` wasted refit bug and realistic 4060 compute estimate.**
   - `diag_train.py:290` (`range(t_split, T, 60)` → `[435, 495, 555, 615]`) runs a full 4th cold refit at `t=615` for 5 unlabeled tail days (`T-6=614`). Cap at `T - hp.purge_days`.
   - Three quarterly cold refits at 6 epochs take ~3.5–5 min/fit (not 1–2 min) at 3 workers on the 4060: ~3–4 h per unit cycle (+3–4 h for full ablations) and ~5–7 h for the 195-fit gate (including W4 masked). Locally feasible, just budget realistically.

---

## Optional Suggestions

1. **Use `schedule="off"` in U1–U3:** A single cold fit cuts cycle time 3× and tests in-context C1+C3 cleanly; keep `quarterly` for the gate.
2. **Profile 2024 VRAM before Stage A:** v0.2 M-rung used `4.74 GiB` on 2019Q1 (`N ≈ 3,550`); check 2024 (`N ≈ 5,350`) with C2+C3 on the 4060 8GB before freezing Stage A/B budgets.
3. **Log W0 P2 event counts:** v0.2 W0 triggered only `[1,0,1,3,1]` P2 events, leaving the P2-null t-test mostly un-exercised.

---

## Answers to §7 Questions

1. **C1 ignoring `c̃_t` / degenerate solutions:** No—small init on *both* `a` and `b` + weight decay creates a zero saddle point where `uᵀh` dominates, and non-zero mean in `c̃_t` lets `b_rᵀc̃_t ≈ const` replicate `uᵀh`. An `a_r` loading on a cross-sectionally constant `h` direction gives a day-constant shift with zero ListNet gradient (a wasted rank, not spurious alpha). Fix via asymmetric init (`a` Xavier, `b` small, no bias), affine-free `LayerNorm(c̃_t)`, cross-sectional centering of `a_rᵀh`, and `R >= 16`.
2. **C2 rank-gauss causality, short history, and masking:** Strictly causal **only if** computed strictly per day (never across concatenated pretrain batches) and **only at day `t`** (never inside the 250-day window over `context_t` survivors). Current masking is **insufficient**: zero-filling biases positive channels (range) downward and shrinks returns, while raw `argsort` blocks gradients. Use STE rank-gauss, masked weight renormalization with a `valid_frac_L` floor, and explicit `valid_frac_L` channels.
3. **C3 static industry partition risk & diagnostics:** Yes—industry/board + `size_rank` keys with slot-wise softmax strongly favor a static partition (and `K=8 < 12` industries). Separate static vs time-varying structure by reporting: (a) day-to-day assignment turnover `mean_i ||A_{:,i}(t) - A_{:,i}(t-1)||_1` (or lag-20 corr), (b) static-R² of `A_{k,i}(t)` predicted from `(sw_id, size_rank)` alone, and (c) slot-wise entropy `H(A_{:,i})` plus active-slot perplexity.
4. **Is "no fine-tune" the right primary?** **Yes for Stage 0** to verify in-context switching cleanly. **Do not lock it yet for Stage C real data:** quarterly cold refits already cap staleness at 60 days (far below E057's full frozen 4%/yr decay), but novel drift/switch-ons (W5) still need label updates. Test monthly fine-tune (ideally with replay or head-only updates so it doesn't overwrite C1) as a Stage 0/B arm, and align LGBM's refit cadence in P2 if quarterly-only becomes Stage C primary.
5. **U1–U4 thresholds, 2-cycle budget, and missing checks:** The 2-cycle cap + frozen `PREREG_ADAPT_v03` + unseen `20281208` gate guards well against tuning-panel overfitting. Add **W9** (plus W6/W11 smoke), add **`PostSw20 >= bayes/1.5`** to U2, and add an **`m_t`-only leader-R²** (or `ctx_skip=off`) check to U3. Do not add W5 to unit checks (it tests label-driven discovery, not C1–C3).
6. **Leakage from raw-context skip (same-day G1 tokens at `t` vs `t+1` open label):** Conceptually **no forward leakage**: day-`t` close OHLCV, `context_t` breadth, PIT SW-L1 returns, and ETF closes are known at `t` 15:00 before `t+1` 09:30 open, and ETF shares are `T-1` lagged (`build_caches.py:411`). Guard operational paths via unit tests: never filter G1 by `loss_mask[t]` (verify with eligibility-perturbation on `c̃_t`), use `exbse` caches in ex-BSE runs, mask all 5 days `[t-4..t]` in W4 ablation, and test append-invariance of the full 5-day skip.

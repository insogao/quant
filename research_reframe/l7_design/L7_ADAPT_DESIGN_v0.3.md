# L7 ADAPT v0.3: a targeted redesign after the Stage 0 diagnostics. Pending dual review

**Author:** architect, 2026-12-09. Written before any v0.3 code or result.

**Supersedes** only the parts of `L7_ADAPT_SYNTHESIS_v0.2.md` named below. Everything else in v0.2 stands: the data contract, P1/P2 definitions, Stages A–D, real-data controls and infrastructure.

**Evidence base:** `l7/adapt/results/diag/REPORT_STAGE0_DIAG.md` (E062D, tuning panels only).

**Rules:** data ≤ 2024 for all design decisions. Gate block `20281208` stays unseen until §5 step 3. Use `common/` and the walk-forward/purge protocol. One process per worker, never a subprocess per fit (kernel leak, 2026-12-09).

## 0. What the diagnostics established

| # | Failure | Evidence | Not the cause |
|---|---|---|---|
| F1 | **Usage failure.** c_t holds the regime but G4 never flips the stock exposure on it | Linear probe of the regime from c_t: 0.83–0.84. Lean corr with fine-tune off: about 0 | Sensing: the memory matches the Bayes filter |
| F2 | Adaptation only through label-driven weight refreshes, so the lag is at least the purge (about 15 days) | D1 schedule sweep | — |
| F3 | **Sample inefficiency** on static single-factor worlds | G2 encoder alone reaches 0.50 / 0.64 / 0.68 of oracle on W1 / W2 / W4, vs LGBM 0.72–0.86. W2/W4 get worse with more epochs | Training length or LR (D3 grid) |
| F4 | **The compressor averages everything.** Slot entropy is 0.98–1.0, and the leader-return R² falls from 0.24 (raw) to about 0.03 | D4 | Gradient flow (17/17 parameters reached) |

## 1. Changes (each one targets one failure, and each can be ablated)

### C1 → F1/F2. Bilinear "beta × factor" output head (replaces FiLM)

The prediction becomes an explicit product of a stock-side vector and a market-side vector:

  score_i,t = Σ_{r=1..R} ( a_rᵀ h_i,t ) · ( b_rᵀ c̃_t ) + uᵀ h_i,t

- h_i,t is the stock representation: G2 ⊕ G3 ⊕ a learned industry/board embedding.
- c̃_t is the market context: c_t from the memory ⊕ the raw-context skip from C3.
- R = 8 (S rung). There is no additive c_t term, because a day-constant term cannot move a cross-sectional ranking.

**Why it fixes F1.** The cross-sectional loss can only reach c_t through these products. Using the regime is therefore the only way c_t can lower the loss, and a sign flip is a single linear direction.

**Prior work**
- This is the conditional-autoencoder form (Gu, Kelly & Xiu 2021, *J. Econometrics*: β(characteristics)ᵀ f(market)).
- It is also IPCA (Kelly, Pruitt & Su 2019, *JFE*).
- LGBM_plus wins W3 with exactly these hand-made products. C1 lets the net learn them from any context series, which is the generality requirement I076.

**Regularisation:** weight decay on a and b, and a and b initialised small. The c_t dropout of 0.2 is **removed**: it taught the head to ignore c_t.

### C2 → F3. Learned causal filter bank with per-day cross-sectional normalisation (in front of G2)

- **Filter bank:** F = 32 learned causal 1-D filters over the raw daily series (log return, log turnover, range).
  - Kernel lengths: 5, 20, 60 and 250 (8 filters each).
  - Initialised as box and exponential sums plus noise, then fully trained.
- **Normalisation:** each filter output is rank-gauss normalised **across stocks on day t**, then fed both to a small MLP and to the existing patch-Transformer as a residual path.

**Why it fixes F3**
- A learned linear filter can express any "sum of the last k returns" exactly. The weekly-patch Transformer has to approximate it.
- Per-day cross-sectional ranking gives the net the same scale invariance that trees get for free (as in Gu–Kelly–Xiu's rank-mapped characteristics).
- Nothing is hand-specified: window shapes are learned. Only the receptive-field lengths are declared.

**Overfit control (from D3):**
- Fixed 6 epochs, EMA weights, weight decay 1e-4 → 1e-3, dropout 0.1 on the MLP.
- These values are selected in the §5 step 1 tuning loop, then frozen.

### C3 → F4. A competitive compressor plus a raw-context skip

- **Slot competition:** the softmax normalises **over slots** for each stock or token (Slot Attention, Locatello et al. 2020), not over the inputs. Slots then have to split the cross-section between them instead of each averaging all of it.
  - Keys carry the industry/board embedding and the size rank, so slots can specialise by group.
  - A learned temperature, initialised at 0.5.
- **Raw-context skip:** a linear projection of the last 5 days of the raw G1 tokens (per series, including per-industry EW returns) is concatenated into c̃_t. It bypasses both the compressor and the memory. Information can no longer be destroyed before C1 sees it.
- **Kept from v0.2:** the stop-gradient memory cache and the effective-rank report.
- **New diagnostic:** slot entropy and the leader-R² probe from D4, reported for every fit.

### C4 → F2. Adaptation schedule (primary changes)

**Primary:** a quarterly cold refit with **no intra-quarter fine-tune**. Adaptation inside the quarter must come from c̃_t through C1, the in-context route.

**Descriptive arms:** + monthly fine-tune (the v0.2 schedule); + daily 10-day fine-tune (D1b).

**Reason:** D1 shows that label-driven refreshes have a floor of about 15 days. Fine-tunes may also overwrite a working in-context mapping. The arms quantify that.

### Unchanged
- G3 hierarchical intraday encoder, staged pretraining and group masking at p = 0.25.
- ListNet loss and the variance head on a stop-gradient trunk.
- No router in the primary.
- Rung **S only** for Stage 0: M was not better than S in v0.2 or in D1–D3. The M rung returns only at Stage C, if S passes.

## 2. Engine

- Build v0.3 in a new `l7/adapt/v03/`, starting from the diag engine (`diag/diag_train.py`) because it has the schedule switches.
- Re-run the v0.2 baseline (FiLM, no C1–C3) **inside the v0.3 engine** on the tuning panels, so that every comparison is within one engine (the D-round caveat: diag ≠ v0.2 bit-for-bit).
- Each change is a config flag: `head={film,bilinear}`, `filterbank={off,on}`, `compressor={v02,slotcomp}`, `ctx_skip={off,on}`.

## 3. Unit checks on the TUNING panels (base 20261208) — the go/no-go before the gate

All checks use the S rung, 3 seeds, panels p0–p4, the median across panels, and the primary schedule (no fine-tune). "LGBM" is the same-panel LGBM_89D / LGBM_plus from E062D.

| Check | World | Target | Isolates |
|---|---|---|---|
| U1 | W1, W2, W4 (G2 path only, C2 on) | IC/oracle ≥ 0.9 × LGBM_89D on each world | C2 |
| U2 | W3 (full model) | Lean corr at L0 ≥ +0.5, **and** IC/oracle ≥ 0.8 × LGBM_plus (≥ 0.36), **and** lean-sign accuracy on days 6–10 ≥ 0.6 | C1 (+C3 skip) |
| U3 | W8 (full model) | IC/oracle ≥ LGBM_89D (0.27), **and** slot entropy over stocks < 0.9 | C3 |
| U4 | W0, W7 v2 | Pass under the v0.2 / `gate_v2` rules | No leakage introduced by C1–C3 |

**Ablation table (descriptive):** U1–U3 rerun with each change turned off one at a time, plus the v0.2 baseline in the same engine.

**Iteration budget:** at most **2 revision cycles** on the tuning panels. A cycle means changing hyperparameters or a component, rerunning U1–U4 and writing a short note to `results/v03_unit/`. After cycle 2 the config is frozen, pass or fail. This limits forking paths. Tuning panels are diagnostic, never evidence.

## 4. Gate on the fresh block 20281208 (run once, frozen config)

- The full v0.2 Stage 0 world list W0–W11 (W7 = generator v2), the v0.2 rules and the v0.2 pass rule (≥ 4/5 panels and the median).
- Arms: v0.3 S (3 seeds), LGBM_89D and LGBM_plus.
- **Kill rule (pre-declared):** if W0, W3 or W7 fails, **or** W1/W2 is below 0.70 of oracle, the ADAPT line closes. Its results are logged as a negative result, and the pivot is §6.
- Pass: go to Stage A (real data, G2-only, 9 strided folds) as in v0.2 §6. Stage A uses the C2 filter bank.

## 5. Order and compute

1. Implement C1–C4 and the flags with unit tests:
   - causality / append-invariance of the filter bank and the ctx skip;
   - the bilinear head having no day-constant path (shuffling c̃_t across days must leave the within-day ranking unchanged only when R = 0);
   - slot normalisation summing to 1 over slots.
2. Run the U1–U4 loop on the local 4060 (≤ 2 cycles), then stop for **architect review**.
3. Freeze `PREREG_ADAPT_v03` (sha256), then run the §4 gate on block 20281208, locally or on Colab, then stop for **architect review**.

**Compute estimate**
- A unit cycle is about 120 fits. A fit takes about 1–2 minutes, with 3 workers on the 4060, so a cycle takes about 1.5–3 hours.
- The gate is about 12 worlds × 5 panels × 3 seeds = 180 fits, about 3–5 hours.
- No cloud GPU is needed. Colab is optional for the gate if the 4060 is busy.

## 6. If the gate fails: the pre-declared pivot

**Option P: "LGBM + learned context interactions" on real data.**
- Feed LightGBM the products of the stock features with a small set of causal market-state summaries:
  - learned by a linear/PCA compressor over the raw G1 series, not hand-picked;
  - this is the LGBM_plus mechanism, which won W3 (lean corr +0.64, IC/oracle 0.45).
- Test on 2013–2021 under the E059 protocol.

This needs its own design doc. It is listed here so the fail branch is decided before the result.

## 7. Questions for reviewers

1. Does C1 really remove every route for c̃_t to be ignored? Is R = 8 with weight decay at risk of a degenerate solution, such as an a_r that loads on a near-constant h direction?
2. C2: is a per-day cross-sectional rank-gauss after learned filters causal and stable for names with short history or suspensions? Is the masking spec enough?
3. C3: does slot-wise softmax plus group keys risk the slots simply memorising industries (a static partition) rather than finding time-varying structure? What diagnostic would tell these apart?
4. Is "no fine-tune" the right primary given E057's ~4%/yr frozen decay on real data, or should the monthly fine-tune stay in the primary with the in-context route tested as an arm?
5. Are U1–U4 thresholds and the 2-cycle budget a sensible guard against tuning to the tuning panels? Anything missing (e.g. W5/W9 as unit checks)?
6. Any leakage path introduced by the raw-context skip (same-day G1 tokens at t, when the label starts at t+1 open)?

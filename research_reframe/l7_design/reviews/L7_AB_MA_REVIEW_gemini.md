# Independent Quant-Research Review: `L7_AB_DESIGN_v0.1` & `L7_MA_DESIGN_v0.1`

- **Reviewer:** Independent quant-research reviewer (Gemini)
- **Date:** 2026-12-04
- **Reviewed Documents:**
  - `D:\quant\research_reframe\l7_design\L7_AB_DESIGN_v0.1.md`
  - `D:\quant\research_reframe\l7_design\L7_MA_DESIGN_v0.1.md`
- **Context Consulted:** `l7/diag/REPORT.md`, `l7/e/REPORT.md`, `l7/t/REPORT.md`, `common/README.md`, `decision_v3.py`, `decision_v2.py`, `p0/p0_1_tick_cost.py`, `common/{config,data,ledger,stats,report}.py`, `l7/diag/shapley_nulls.py`, `l7/t/stats_eval.py`. (Zero reads of `>= 2025-01-01` data; zero reads of other review files.)

---

## Executive Summary & Ratings

| Document | Rating | Core Blockers Before Execution |
|---|---|---|
| **`L7_AB_DESIGN_v0.1.md`** (Modules A & B) | **Major Revision** | (1) `A1` `lambdarank` has a fatal grade/truncation collision (250 stocks tied at max grade 19 > `truncation_level=100`, giving zero gradient inside Top-250) and extreme $2^{19}-1$ gain chasing unbuyable/BSE outliers; (2) `B` cannot run in unmodified `decision_v3.py`, triggers 4× min-fee (20 bp RT) and a hard price-cap filter (`>50 RMB` Main / `>25 RMB` STAR) at `M=200, 1M RMB`, lacks `B vs V4` and entry-vs-exit controls, and risks stagnating in `sg0` due to `C1_POS`'s 34% liquidity tilt; (3) `I022` ID collision and under-specified promotion / HP-selection governance on spent `2022–2024`. |
| **`L7_MA_DESIGN_v0.1.md`** (Module MA) | **Major Revision** | (1) Close-to-close execution look-ahead (`close(t)` signal applied to `close(t)→close(t+1)` return) on a high-turnover `S=3/5` rule; (2) grid count error (**84** unique cells, not 72) and unstudentized Romano–Wolf (high-variance `e_low=0` cells will swamp the `e_low=0.5` primary cell); (3) missing SMA/EMA definition (SMA slope `< 0` is identically $P_t < P_{t-k}$), boundary bug in neighbor rule (`L=20` has no `L-1`), missing `ΔSharpe > 0` gate, unquantified `ex-2015` threshold, and synthetic V4 overlay instead of `decision_v3.run_ledger`. |

---

# Part 1: Review of `L7_AB_DESIGN_v0.1.md` (Modules A & B)

**Rating: Major Revision**

## 1.1 Direct Answers to Reviewer Questions

### Q1. Is the frozen `A1` cell (grades, gain, truncation level) a defensible a-priori choice, or does an established default exist that is better?
**No — the frozen `A1` cell has a mathematical pathology and should NOT be run as written.**
1. **Grade-19 tie trap (zero gradient inside Top-250):** On a ~5,000-stock day, 20-quantiles puts **~250 stocks into the highest grade (`19`)**. With `lambdarank_truncation_level = 100`, **every single slot in the ideal top-100 ranking has grade 19**. For any pair $(i, j)$ both in grade 19, $|G_i - G_j| = 0 \implies \Delta\text{NDCG} = 0$, so LightGBM receives **zero gradient to rank Top-50 above ranks 51–250** — the exact margin `V4` trades!
2. **Numerical explosion of `2^grade - 1` at 20 grades:** $G_{19} = 2^{19} - 1 = 524{,}287$, while grade 15 (75th–80th pct) is $32{,}767$ (6% of grade 19) and grades `0..9` combined contribute $<0.2\%$. In A-shares, extreme top-5% 5-day winners are heavily populated by **buy-blocked limit-up stocks** (`+148.2 bp/d` in `l7/diag/REPORT.md` §1.6) and **BSE/micro-cap lottery spikes** (`+116.8 bp/d` in `l7/diag/REPORT.md` §5.4). Exponential gain at $2^{19}$ forces trees to chase unbuyable/BSE outliers rather than tradable Top-50 alpha.
3. **Established literature default (Poh, Lim, Zohren & Roberts 2021 — cited in the doc — and standard financial LTR):**
   - Use **coarser or tail-refined relevance grades with bounded/linear gain**, e.g.:
     - **Recommended `A1` primary:** **5 non-uniform tail-focused grades** mapped from within-day `hold_resid5` percentiles — `0`: `[0%, 50%)`, `1`: `[50%, 80%)`, `2`: `[80%, 95%)`, `3`: `[95%, 99%)` (~200 stocks), `4`: `[99%, 100%]` (~50 stocks, matching `N=50`) — with **`label_gain = [0, 1, 2, 4, 8]`** (or standard 5-grade quintiles `0..4` with `2^g - 1 = [0, 1, 3, 7, 15]` as in Poh et al. 2021, though tail-refined grades avoid the 1,000-stock quintile tie!), **`lambdarank_truncation_level = 100`**, **`lambdarank_norm = True`**, and explicit **`eval_at = [50, 100]`**.
   - Under the tail-refined 5-grade scheme, grade 4 (~50 stocks) is **strictly smaller** than `truncation_level = 100`, giving clean, non-zero pairwise gradients between Top-50, ranks 51–250, and the rest of the book without $524{,}287\times$ outlier domination.

### Q2. Is Null B-wide the right control for B, or does B need an EW-minus-bottom-q index benchmark too?
**Null B-wide is necessary but NOT sufficient — Module B needs BOTH (plus two additional controls):**
1. **What Null B-wide does well:** By permuting symbol identities once per fold within `(board, size_group, price<5)` strata, Null B-wide isolates whether `C1_POS` ranking beats a random persistence- and liquidity-matched 200-name basket.
2. **Why Null B-wide alone is insufficient (two blind spots):**
   - **It does NOT separate top-M entry skill from bottom-q loser-exit skill.** Module B's thesis is that short-side skill (`EW - D1 = +21.9 bp/d`) can be harvested via loser-exit. Yet simple algebra on `l7/diag/REPORT.md` Table 1.4 (`ex-2024-09..11`) shows the ceiling of pure loser exclusion in a long-only book:
     - Bottom 10% (`D1`) = `-21.94 bp/d` $\implies$ `EW-minus-D1` earns only $+21.94 \times \frac{0.10}{0.90} = \mathbf{+2.44\text{ bp/d}}$ gross.
     - Bottom 30% (`D1..D3`, mean `-9.71 bp/d`) $\implies$ `EW-minus-bottom-30%` (`D4..D10`) earns only $+9.71 \times \frac{0.30}{0.70} = \mathbf{+4.16\text{ bp/d}}$ gross (exact mean of D4–D10 = `+4.38 bp/d`).
     - Thus, if `B` beats Null B-wide, you cannot tell if the gain came from the **top-200 entry** (`+11.14 bp/d` at H=5) or from the **bottom-30% exit** (`+4.4 bp/d` ceiling), unless you add:
       1. **`EW-minus-bottom-q` (and `sg0-minus-bottom-q`) theoretical benchmark** (5-day rebalanced, gross) to establish the exact short-avoidance ceiling; and
       2. **`Random-entry + C1_POS loser-exit` ledger ablation** (same `M, q`, random refills from non-bottom-q names) to isolate pure exit skill from entry skill.
   - **It does NOT test whether `B` beats the incumbent champion `V4`!** `V4` already beats Null B in 100/100 replicates (`l7/diag/REPORT.md` Table 3.1). Beating Null B-wide proves `B` has signal, not that `B` is competitive with `V4`. You must add a **paired stationary bootstrap test of `B − V4`** (net excess, net Sharpe, MDD, turnover, and Step 7b net $\alpha$).

### Q3. Any leakage or selection risk, given that the 2022–2024 window has already been spent?
**Yes — four concrete leakage/selection channels exist even with "frozen" primary cells:**
1. **Structural data-snooping from Module D & E:** Both A (top-tail target) and B (wide loser-exit) were motivated directly by 2022–2024 Module D diagnostics, and A inherits `C1_POS` features, `V4` (`H=10`, selected on 2022–2023 in Module E), and the post-hoc `ex-2024-09..11` lens.
2. **Unspecified 4-point hyperparameter grid selection scope (Module A, line 17):** The doc says "same as `C1_POS`: ... internal purged early stopping, and the 4-point hyperparameter grid." If grid selection evaluates 2022–2024 validation folds instead of strictly inside each fold's internal purged training split (`<= Y-2`), that is **direct selection leakage**.
3. **Multiplicity in promotion to the one-shot test (line 15):** Line 15 ("Only one design per module (A primary, B fallback) may go to the one-shot test") is ambiguous: does it send *two* strategies (`A1` + `B`) or *one* (`A1` if pass else `B`) alongside `V4`? Using spent 2022–2024 to pick among `{V4, A1, B}` induces post-selection bias that must be accounted for in the eventual one-shot test FWER family.
4. **No `ex-BSE` gate:** BSE was 46.3% of Top-50 in 2024Q4 and drove >60% of V4's net CAGR (`+27.7%` Full vs `+10.6%` ex-BSE). Without an `ex-BSE` condition, `A1` or `B` could pass on `ex-2024-09..11` by tilting harder into BSE in 2022–2024Q3 and 2024-12.

---

## 1.2 Numbered Findings & Concrete Fixes (`L7_AB_DESIGN_v0.1.md`)

### Finding A1 (Critical — Design Flaw): `A1` `lambdarank` Grade-19 Tie Trap & Exponential Gain Explosion
- **Issue:** 20 within-day quantiles (~250 names/grade) paired with `lambdarank_truncation_level = 100` creates 250 ties at maximum grade `19`, giving zero pairwise gradient inside the top 250 stocks. Simultaneously, `2^19 - 1 = 524,287` overwhelmingly weights extreme 5-day return outliers (unbuyable limit-up and BSE lottery names).
- **Fix:** Replace `A1` grades with **5 tail-refined grades** (`[0–50%, 50–80%, 80–95%, 95–99%, 99–100%]`) and bounded `label_gain = [0, 1, 2, 4, 8]`, `lambdarank_truncation_level = 100`, `lambdarank_norm = True`, and explicit `metric = "ndcg"`, `eval_at = [50, 100]`. Audit A1's Step 3a entry-block rate (`is_buy_blocked`) and BSE share vs A0.

### Finding A2 (Major — Implementation Pitfall): LightGBM `lambdarank` Subsampling, Early Stopping & `A0` Parity Mismatch
- **Issue:** Line 17 assumes `C1_POS`'s "training subsample, internal purged early stopping, and 4-point hyperparameter grid" transfer verbatim to `lambdarank`. They do not:
  1. In LightGBM, row-level `subsample` (`bagging_fraction < 1`) samples **whole queries (days)** in `lambdarank` vs **individual rows** in `regression`; and if `C1_POS`'s training subsample randomly drops rows within a day, it shrinks query sizes and shifts the effective percentile of `truncation_level = 100`!
  2. LightGBM's default `ndcg` early-stopping metric evaluates `ndcg@1..5` (dominated by 5 noisy stocks/day) unless `eval_at` is set.
  3. Retrained `A0` is not required to pass a reproduction check against frozen `fold{2023,2024,2025}_POS.parquet`.
  4. In `A3` (`hold_resid10`), reusing the 5-day purge (`6` trading days) leaks 5 days of overlapping 10-day labels across fold boundaries!
- **Fix:**
  - Verify `C1_POS`'s subsample is by whole day (or disable row-level subsampling inside queries for `A1`, matching query integrity).
  - Explicitly set `eval_at = [50, 100]` for `A1`/`A3` early stopping and select the 4-point HP grid strictly inside each fold's internal purged validation window (`label_end <= fold_train_cutoff`; purge `H+1 = 6` days for `hold_resid5`, `H+1 = 11` days for `A3` `hold_resid10`).
  - Add a mandatory **reproduction gate** verifying retrained `A0` matches frozen `C1_POS` (IC diff `< 1e-4`, V4 net CAGR diff `< 0.5 pp`).

### Finding A3 (Major — Statistical & Metric Design): Underpowered Primary Test, Horizon Mismatch, One-Sided Relaxation, and Flawed `ΔIC_top`
- **Issue:**
  1. **Power:** On `ex-2024-09..11` (662 days), V4 excess SE is `3.26 bp/d` (`MDE80 = 9.13 bp/d`, `l7/diag/REPORT.md` Table 8). Even paired `(A1 − A0)` at $\rho \approx 0.75$ has SE `~2.3 bp/d` (`MDE80 ≈ 5.7 bp/d` one-sided) — larger than V4's *entire* `+4.37 bp/d` net excess!
  2. **Horizon & turnover confound:** `A1` is trained on **5-day** `hold_resid5` but evaluated only on **10-day** `V4`. Tail-ranking objectives typically produce higher rank turnover than L2 regression, which could penalize net V4 even if gross top-tail alpha improved.
  3. **One-sided $p < 0.05$:** Relaxes the project's two-sided standard (`l7/t`, `l7/diag`, `L7_MA`) on an already-spent window.
  4. **Flawed `ΔIC_top`:** Computing IC within each model's own **top 10% (~500 names)** misaligns with `truncation_level = 100` (top 2%) and `N = 50` (top 1%), suffers from selection-induced heteroskedasticity across different top-10% sets, and has no statistical test or lens/purge spec.
  5. **Undefined return basis:** Does not specify `o2o` (`ledger_o2o_returns - ew_univ_o2o`, matching `l7/diag`) vs `c2c`, nor whether the 48 no-signal embargo/init days (`6-gap`) are included.
- **Fix:**
  - Use **two-sided** paired stationary bootstrap (`mean_block = 20`, `B = 10,000`) with explicit direction `A1 − A0 > 0` on `ledger_o2o_returns − ew_univ_o2o` (specifying active vs all 662 days consistently with `l7/diag`).
  - Report **gross** and **net** `(A1 − A0)` on both `V4 (H=10)` and `V0/V3 (H=5)` (plus turnover and Step 6 cost split) so signal gain vs turnover cost is transparent.
  - Replace uncalibrated `ΔIC_top10% > 0` with **`ΔNDCG@50 > 0` (or `ΔTop-50 gross excess > 0`, Newey–West `lag = 6`)** evaluated on `ex-2024-09..11` (with `purge_label_window_dates(horizon=5)`) **and** require **`A1 − A0 > 0` on `ex-BSE`** as a guard against BSE chasing.

### Finding B1 (Critical — Implementation Pitfall): `M = 200` at `1M RMB` Triggers 4× Min-Fee Drag, Hard Price-Cap Lot-Skips, and `decision_v3.py` Incompatibility
- **Issue:**
  1. **5 RMB minimum fee explosion (`decision_v2.py:60-62`):** Commission is `2 bp` (`0.0002`), so the 5 RMB minimum fee binds on every order `< 25,000 RMB`.
     - At **`M = 200, 1M RMB`** (`5,000 RMB/slot`): commission is 1 RMB + min premium 4 RMB = **10 bp/side = 20 bp RT** (4× higher than V4's 5 bp RT).
     - At descriptive **`M = 400, 1M RMB`** (`2,500 RMB/slot`): **20 bp/side = 40 bp RT** just for commission + min fee!
  2. **100/200-share lot-rounding creates a hidden price-cap filter (`decision_v3.py:181-188`):**
     - At `5,000 RMB/slot` (`M=200, 1M`), **every Main/ChiNext/BSE stock with `open > 49.90 RMB`** (~7.3% of the universe) and **every STAR (`688/689`) stock with `open > 24.95 RMB`** (200-share minimum lot!) is **100% unbuyable (`small_lot_buy_orders`)**.
     - Stocks priced `25–50 RMB` buy only 100 shares (`2,500–4,990 RMB`), causing up to **50% slot under-allocation**, cash drag, and even higher effective min-fee (`14–20 bp/side`). At `M=400, 1M`, the price cap drops to `25 RMB` (Main) / `12.5 RMB` (STAR), excluding ~25–35% of the market!
  3. **`decision_v3.py` cannot execute Module B as written:**
     - `PolicyV3` only supports `execution_mode ∈ {'buffer', 'gp', 'cost_threshold'}`. `'buffer'` uses a fixed rank count (`buffer_mult * n`), NOT a universe percentile `q`.
     - `decision_v3.py:871` restricts buy candidates to `ranking[:effective_n]` (top `M` only), so blocked/lot-skipped names on initial fill leave permanent cash drag instead of backfilling from rank `M+1+`.
     - Line 47 says *"Hold M names at equal target weight"*, but `decision_v3.py` never rebalances existing holdings and allocates `cash / slots` (`line 951`). In a long-hold `q=30%` book, position weights drift dramatically; selling 5 shrunk losers (`2,500 RMB` each) starves new entries of cash (`2,500 RMB` tickets → cascading lot-skips!), while selling 1 big winner gives the replacement a `3–5×` overweight ticket.
- **Fix:**
  - Implement a dedicated, unit-tested `execution_mode = "loser_exit"` (keeping `V0..V4` bit-for-bit untouched!) with explicit rules for: (a) daily percentile threshold `rank > (1 - q) * N_scored_today`; (b) **backfilling** past rank `M` through `ranking` skipping already-held, `is_buy_blocked`, and `raw_qty == 0` lot-skips; (c) **missing-score handling** (exit vs retain); (d) **daily `pending_exit` retry** on limit-down/halts; and (e) **ticket sizing** (`min(NAV / M, cash)` vs `cash / slots`, clearly documenting weight drift without daily rebalancing).
  - Add **`5M RMB`** (`25,000 RMB/slot`, zero min-fee distortion) to the capital sensitivity grid (`{1M, 3M, 5M}`) — or reconsider whether `M = 100` (`10k/slot`) or `capital = 3M` is a cleaner primary cell at real A-share lot rules — and report **mean invested exposure (cash drag)** and **weight HHI / max single-stock weight** alongside turnover, min-fee share, and lot-skip count.

### Finding B2 (Major — Economic / Structural Risk): `C1_POS` Liquidity Bias May Turn `q = 30%` into a Stagnant `sg0` Buy-and-Hold Basket
- **Issue:** Per `l7/diag/REPORT.md` Table 5.1 & 5.4, `34.2%` of `C1_POS`'s IC is between liquidity terciles: `sg0_low` is **85% of Top-200** yet only **8% of Bottom-50**, whereas `sg2_high` is **76% of Bottom-50**. Initial fill buys ~85% `sg0_low` stocks, which will rarely fall into the bottom 30% of the *entire* universe. Module B could degenerate into near-zero-turnover `sg0` buy-and-hold rather than active loser avoidance.
- **Fix:** Pre-register diagnostics for Module B: **mean holding duration (days)**, **annual exit rate**, **exit-trigger composition (`sg0/sg1/sg2`)**, and a descriptive variant where `q = 30%` is computed **within-liquidity-tercile** (or within `sg0`) so you can verify whether cross-sectional liquidity bias suppresses exits.

### Finding B3 (Major — Controls & Inference): Null B-wide Strata Mismatch, Missing `B vs V4` / Ablation Controls, and `p`-Value Continuity/Resolution
- **Issue:**
  1. `build_fold_strata` (`shapley_nulls.py:372`) stratifies on `(board, size_group, price < 5)` — it does **not** stratify on the `price > 50` (or STAR `> 25`) lot-skip boundary! At `M=200, 1M RMB`, Null B-wide can have a different lot-skip rate and cash drag than B.
  2. Module B omits the `l7/diag` `±15%` turnover/RT-cost match gate for Null B-wide.
  3. Formula `p = share of null replicates >= observed` omits the Phipson–Smyth `+1` correction (`(1 + count) / (B + 1)`, as in `common/stats.py:112`), and `B = 100` has high Monte Carlo SE (`0.022` at `p = 0.05`).
  4. Missing `B vs V4` paired bootstrap, `EW-minus-bottom-q` benchmark, and `random-entry + loser-exit` ablation (see Q2).
- **Fix:** Add `price >= 50` (or price tercile/tail) to Null B-wide strata (or run Null B-wide with `lots=False` diagnostic alongside `lots=True`), enforce the `±15%` turnover/RT-cost audit, use `(1 + count) / (B + 1)` with `B >= 200` (takes ~70s on 8 workers), and add `B vs V4` paired bootstrap + `EW-minus-bottom-q` + `random-entry + loser-exit` controls.

### Finding AB4 (Minor — Governance & Logging Hygiene): Idea ID Collision (`I022`), Typo (`C1_POS + POS`), and Ambiguous Promotion Protocol
- **Issue:**
  1. Line 63 assigns `I022` to Module A, but **`I022` is already used by Module D (`E019`)** (`l7/diag/REPORT.md:1`).
  2. Line 17 says `features (C1_POS + POS)` — `C1_POS` already includes `POS`.
  3. Line 15 (`"Only one design per module (A primary, B fallback) may go to the one-shot test"`) conflicts with line 63 (`"each module counts as one primary"`).
- **Fix:** Check `ideas/ideas.csv` before assigning new IDs (avoid `I022` collision); reference exact frozen `C1_POS` feature list by SHA-256/count; state unambiguously whether the one-shot test receives `{V4, A1}` OR `{V4, A1, B}` OR `{V4, winner(A1, B)}` and how Holm/FWER adjustment will treat that set.

---

# Part 2: Review of `L7_MA_DESIGN_v0.1.md` (Module MA)

**Rating: Major Revision** *(Note: overall structure and pre-registration discipline are cleaner than `L7_AB`, but a fatal execution-timing leak and statistical/grid bugs must be fixed before running.)*

## 2.1 Direct Answers to Reviewer Questions

### Q1. Is constant exposure at the rule's own mean exposure the right control, given the user's goal of protecting in declines? Should downside capture be a co-primary metric?
1. **`Const(ē)` IS the right control — with one critical mathematical caveat:**
   - For **MDD, Δ annual return, and downside capture**, `Const(ē)` is essential: without matching mean exposure $\bar{e}$, any rule that sits in cash 40% of the time trivially slashes MDD and downside capture by ~40% vs `Always-In (100%)` even with coin-flip signals.
   - **Mathematical identity to note:** With cash rate $r_f = 0$, $r_{\text{const}}(t) = \bar{e} \cdot r_{\text{sg0}}(t)$, so Sharpe ratio is strictly scale-invariant: **$\text{SR}(\text{Const}(\bar{e})) \equiv \text{SR}(\text{Always-In})$ identically for every cell!** (Confirmable in `l7/t/REPORT.md` Table 3.2 lines 114–115, where both are `0.683` and `p = 0.9863`). This is good for `ΔSharpe` (zero estimation-error contamination from $\bar{e}$), but it means `Const(ē)` adds distinct value primarily on `ΔAnn`, `MDD`, and `downside capture`.
2. **Do NOT make raw downside capture a standalone co-primary metric — use asymmetric capture or Sharpe-gated downside capture instead:**
   - **Volatility-clustering trap:** In A-shares, volatility spikes immediately after initial drops. Any trend/vol rule that cuts exposure after recent declines lowers exposure on *both* subsequent bottom-10% down days **and** subsequent top-10% bounce days (in `l7/t/REPORT.md` Table 3.1, `MA200` cut daily downside capture to `0.65 < ē = 0.70`, **while cutting upside capture even more to `0.64`**, destroying Sharpe from `0.68` to `0.50`!). Raw downside capture `< ē` would falsely reward a value-destroying rule.
   - **Horizon trap:** Daily bottom-10% returns mix 1-day bull-market pullbacks with crashes and miss slow multi-week declines.
   - **Recommended fix:** Keep **`ΔSharpe(rule − Const(ē)) > 0`** as primary. If you want a co-primary protection metric reflecting the user's drawdown goal, use **Capture Asymmetry (`UpCap − DownCap > 0`)** or **multi-day tail capture (`rolling-20d` or `monthly` bottom-10% `DownCap < ē`) gated on Sharpe non-inferiority (`ΔSharpe >= 0` or `ΔSharpe >= -0.05`)**, tested via the same paired stationary bootstrap.

### Q2. Is Romano–Wolf over 72 correlated cells adequate?
1. **First, the grid has 84 unique cells, NOT 72:** `R1` ($3 \times 3 \times 2 \times 2 = 36$) + `R2` ($3 \times 2 \times 2 = 12$, ignoring $S$) + `R3` ($3 \times 3 \times 2 \times 2 = 36$) = **84 unique cells**.
2. **Methodologically, YES — Romano–Wolf (2005) stepdown on the paired stationary bootstrap is the gold-standard FWER control for correlated rule grids** (far better than Bonferroni/Holm, which ignore cross-cell correlation).
3. **HOWEVER, it is ONLY adequate if properly studentized and implemented:**
   - Without **studentization** ($t_j = \Delta\text{SR}_j / \text{SE}_j$), the 42 high-variance `e_low = 0` cells (whose $\text{SE}(\Delta\text{SR})$ is ~1.8–2.2× larger than `e_low = 0.5` cells) will dominate the bootstrap null max-statistic distribution and severely suppress power for the `e_low = 0.5` primary cell.
   - Because `common/stats.py` only implements single-step `fwer_max_stat_pvalues` (not stepdown Romano–Wolf), the implementation must be written carefully with null-centering (`Δ*_b − Δ_obs`), Ledoit–Wolf HAC studentization (reusing `common/stats.py:ledoit_wolf_hac_sharpe_diff`), and stepdown monotonicity enforcement.

---

## 2.2 Numbered Findings & Concrete Fixes (`L7_MA_DESIGN_v0.1.md`)

### Finding MA1 (Critical — Execution Look-Ahead Bias): Trading at `close(t)` After Observing `close(t)` on High-Turnover Short-MA Rules
- **Issue:** Lines 16–17 state: *"The signal uses closes ≤ t. Exposure applies from t+1 (close-to-close return of t+1)."* Applying a signal computed from `close(t)` to the full `close(t) → close(t+1)` return assumes **instantaneous zero-slippage execution at `close(t)`**, capturing the `close(t) → open(t+1)` overnight gap on every switch! While negligible for `MA200` (~6 switches/yr in Module T), a short-MA rule (`S = 3` or `5`, `L = 20`) can switch **20–50 times/year**. In A-shares, overnight gap continuation after sharp down-closes (and inability to sell limit-down small-caps at `t+1 open`) makes `close(t)` execution unrealistically favorable.
- **Fix:** Model realistic **`t+1 open` execution** (matching `decision_v3.py`): on a switch day `t+1`, earn `e_t` on the overnight return `close(t) → open(t+1)`, pay `20 bp * |e_{t+1} - e_t|` at `open(t+1)`, and earn `e_{t+1}` on the intraday return `open(t+1) → close(t+1)` (using causal `sg0` open-to-open and close-to-open decomposition). Report close-to-close (`t+1`) only as a secondary comparison to Module T, plus a `t+2` (1-day execution delay) robustness check.

### Finding MA2 (Critical — Statistical & Arithmetic Bugs): 84 vs 72 Cells, Unstudentized Romano–Wolf, Missing Sign Condition, and Block Length
- **Issue:**
  1. Grid math error: `R1 (36) + R2 (12) + R3 (36) = 84` unique cells, not `72`.
  2. Unstudentized max-stat allows noisy `e_low = 0` cells to swamp `e_low = 0.5`.
  3. Pass criteria (lines 45–49) use a two-sided `p < 0.05` and `RW p < 0.10` but **never require `ΔSharpe > 0`** — a significantly *negative* primary cell would literally satisfy all listed conditions!
  4. `mean_block = 20` is shorter than the 40–60+ day regime persistence of `L = 60` cells.
- **Fix:**
  - Correct cell count to **84** (explicitly deduplicating `R2` across `S`, and excluding `sh000001`/`sh000852` from the RW family since they only start `2018-08`).
  - Use **studentized** Romano–Wolf stepdown ($t_j = \Delta\text{SR}_j / \text{SE}_{\text{LW}, j}$, centered at observed $\Delta\text{SR}_j$ per bootstrap draw), with `B = 10,000`.
  - Add explicit **`ΔSharpe > 0`** to the finding criteria.
  - Add a sensitivity check with `mean_block = 40` and Ledoit–Wolf HAC analytical `p`-value for the primary cell, and pre-compute MDE in `PREREG.md`.

### Finding MA3 (Major — Underspecified Signal Definition & Tautological Whipsaw Control): SMA vs EMA, `NAV` vs `log(NAV)`, and Endpoint-Drop Whipsaw
- **Issue:**
  1. Line 26 defines `slope = MA_t - MA_{t-1}` without specifying **SMA vs EMA** or **linear NAV vs log-NAV**.
  2. For a Simple Moving Average (SMA), $\text{MA}_k(t) - \text{MA}_k(t-1) = (P_t - P_{t-k}) / k < 0 \iff P_t < P_{t-k}$. Thus, the primary rule (`S=5, L=20`) is identically **`5-day return < 0 AND 20-day return < 0`** — sensitive to single-day "drop-off" artifacts 5 or 20 days ago, which can generate heavy whipsaw (`20–50` switches/yr, `4–10%`/yr cost drag).
  3. Line 32 (*"Whipsaw control: a rule changes exposure only on a change in its state"*) is tautological for a binary rule and provides **zero** whipsaw protection.
- **Fix:** Explicitly lock the primary definition (`SMA` on cumulative wealth `NAV_t`, noting the exact equivalence $P_t < P_{t-k}$ so the primary cell remains faithful to the user's literal rule). Remove the misleading "Whipsaw control" label (rename to "Turnover accounting"), and optionally report EMA slope or 2-day confirmation strictly as labeled descriptive sensitivity checks (outside the primary verdict).

### Finding MA4 (Major — Underspecified Pass Gates): Boundary Bug in Neighbor Rule & Missing `ex-2015` Threshold
- **Issue:**
  1. Line 48 requires *"consistent signs in the neighbouring cells (S ± 1 step, L ± 1 step)"*, but the primary cell has **`L = 20`**, which is on the **lower boundary** of $L \in \{20, 30, 60\}$ — there is no `L − 1` cell! Also ambiguous whether "neighbouring" means 1-step Manhattan (3 cells) or Chebyshev (5 cells), and whether `signal=EW` / `e_low=0` are included.
  2. Line 49 requires *"survival on the ex-2015 lens"* with **no definition of `ex-2015`** (calendar 2015 vs 2015-06..2016-01?) and **no numeric threshold** (`ΔSharpe > 0`? `p < 0.05`? `>= 50%` of full effect?).
- **Fix:**
  - Either extend `L` to `{15, 20, 30, 60}` (making `L = 20` an interior point; total unique cells = `112`) **or** freeze the exact neighbor set for `(S=5, L=20)` as the 3 Manhattan neighbors `{(3,20), (10,20), (5,30)}` (all `ΔSharpe > 0`) plus require same-sign `ΔSharpe > 0` on `signal = EW` and `e_low = 0`.
  - Explicitly define `ex-2015` as excluding calendar year `2015-01-01..2015-12-31` and set a concrete survival gate (e.g., `ΔSharpe(ex-2015) > 0` AND `raw two-sided p(ex-2015) < 0.10`, or `ΔSharpe(ex-2015) >= 0.5 * ΔSharpe(full)`). Also report the `2016–2024` slice and `MA200` reference for direct comparison to Module T.

### Finding MA5 (Major — Implementation & Realism): V4 Descriptive Overlay Should Use `decision_v3.run_ledger`, Not a Synthetic NAV Multiplier
- **Issue:** Line 50 proposes applying the primary cell *"to the V4 strategy NAV, 2022–2024."* A synthetic NAV multiplier (`e_t * r_V4 - 20bp * |Δe|`) ignores `V4`'s `H=10` review cycle, `decision_v3`'s `exposure_band = 0.20` forced-trim mechanics, actual `43.3 bp` RT `sg0` tick+impact costs, and limit-down sell blocks during crashes (exactly when `R1` tries to cut from `1.0` to `0.5`!). `l7/t/REPORT.md` §4 already established the standard of running exposure schedules through exact `decision_v3.run_ledger`.
- **Fix:** Run the 2022–2024 descriptive overlay through exact **`decision_v3.run_ledger(..., exposure=e_t)`** on `V4` (remembering `e_t ∈ {0.5, 1.0}` is already in `VALID_EXPOSURE_LEVELS`), and report forced trims, cash-withheld days, realized exposure, and turnover alongside the synthetic NAV overlay.

### Finding MA6 (Minor — Governance & Cost/Sample Hygiene): Prior Contamination of `2016–2024`, Calendar Alignment, and Cost/Cash-Rate Sensitivity
- **Issue:**
  1. `2016–2024` (9 of the 13 years) was already examined in Module T (`l7/t/REPORT.md`, which tested `sg0_trend_20d`, `MA200`, `TSMOM`, `VolMgd`), and `2022–2024` is spent. The design doc does not state the downstream promotion rule if `l7_ma` passes (e.g., whether the frozen primary cell enters the one-shot 2025+ test).
  2. Daily-rebalanced `sg0` carries a `+3.1 to +3.8 pp/yr` artificial daily-rebalancing bonus (`l7/diag/REPORT.md` Table 3.4) and `sg0` crash-day one-way costs exceed `20 bp` (mean `21.7 bp` one-way in `l7/diag`, higher during high-vol crashes).
  3. Initial state `e_0` on `2012-01-01` and exact calendar alignment across all 84 cells are not explicitly asserted.
- **Fix:** Assert identical `2012-01-01..2024-12-31` trading-day index across all cells (warm-up strictly inside `2011`), initialize `e_0` from `2011-12-31` signal with zero day-0 cost, add a `30 bp/|Δe|` high-stress cost sensitivity and `r_f = 2%` cash-rate sensitivity check, acknowledge `2016–2024` prior exposure, and explicitly freeze that **only** the pre-declared primary cell (never a grid-searched cell) may advance to the one-shot test.

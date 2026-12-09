# Independent Quant-Methods Review: L7 EXITLABEL Design v0.1 (`I056`)

- **Reviewed file:** [`L7_EXITLABEL_DESIGN_v0.1.md`](file:///D:/quant/research_reframe/l7_design/L7_EXITLABEL_DESIGN_v0.1.md)
- **Context audited:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/nnopt/PREREG.md), [`REPORT.md`](file:///D:/quant/research_reframe/l7/nnopt/REPORT.md), [`REPORT_v02b.md`](file:///D:/quant/research_reframe/l7/nnopt/REPORT_v02b.md), [`STEP0.md`](file:///D:/quant/research_reframe/l7/nnopt/STEP0.md), [`run_seedvar_job.py`](file:///D:/quant/research_reframe/l7/nnopt/run_seedvar_job.py), [`tabular_nn.py`](file:///D:/quant/research_reframe/common/tabular_nn.py), [`walkforward.py`](file:///D:/quant/research_reframe/common/walkforward.py), [`ledger.py`](file:///D:/quant/research_reframe/common/ledger.py), [`decision_v2.py`](file:///D:/quant/research_reframe/decision_v2.py), [`decision_v3.py`](file:///D:/quant/research_reframe/decision_v3.py), [`L7_REARVIEW_SYNTHESIS_v0.2.md`](file:///D:/quant/research_reframe/l7_design/L7_REARVIEW_SYNTHESIS_v0.2.md), [`L7_IND1_SYNTHESIS_v0.2.md`](file:///D:/quant/research_reframe/l7_design/L7_IND1_SYNTHESIS_v0.2.md), [`AUDIT.md`](file:///D:/quant/research_reframe/l7/ind1/AUDIT.md).
- **Reviewer:** Independent skeptical quant-methods reviewer (Gemini)
- **Date:** 2026-12-07

## Verdict: **Blocking**

The underlying research question — whether aligning a neural network's training target with the realised net payoff of a concrete A-share exit rule beats training on an exit-agnostic forward return target — is sharp and well-motivated by `E048`'s microcap-beta finding. However, v0.1 contains **7 blocking methodological and engineering defects** (plus 4 major/minor items) that will produce look-ahead leakage, mathematically invalid `A2` scoring, an unimplementable backtest contradiction, a non-computable and unattainable `MDE80` gate, and confounded `A0` vs `A1` inference. Do not launch Kaggle GPU compute until items 1–7 are resolved in v0.2.

---

## Blocking Items

### 1. Mutually Contradictory Primary Backtest Specification (`Module B` vs `E*`) (§4)
§4 line 80 specifies:
> *"Module B, with the existing standard construction (M=100, q=30%, 1M RMB). Every arm is traded with exit E\*: the same engine as the labels, entries at the t+1 open, an equal-weight slot per signal, and idle cash at 0."*

These are **two incompatible portfolio engines**:
- In [`common/ledger.py`](file:///D:/quant/research_reframe/common/ledger.py), Module B (`LoserExitPolicy(m=100, exit_q=0.30, h=5)`) is a **single-cohort rank-buffered loser-exit book**: positions are held indefinitely across 5-day reviews as long as their rank stays in the top 70%, giving `~2.8–3.5×/yr` one-way turnover (`REPORT.md` §1A).
- Exit `E*` imposes a **hard `t+5` time-stop** plus an intraday `2·ATR20%` stop-loss, forcing ~100% turnover every `<= 5` days (`~48×/yr` one-way — roughly 12–15× Module B's turnover!).
- Furthermore, §4 leaves critical portfolio mechanics undefined: single 5-day cohort (`M=100`) vs 5 overlapping daily cohorts (`N=20` each, `100` total)? Can a stock be held in multiple cohorts? When `2·ATR20%` stops a slot out on `t+2`, does cash stay idle until `t+5`/`t+6` (lowering average market exposure `e_bar` and mechanically distorting MDD) or re-enter on `t+3`? Does a blocked buy backfill from rank `M+1` (`backfill_past_m=True`) or leave cash idle? Are 100/200-share lot rounding and the 5 RMB minimum commission enforced? (With 5 overlapping cohorts of 100 slots at 1M RMB, `2,000 RMB`/slot cannot even buy 1 lot of any stock > 20 RMB!)

**Concrete Fix:**
- Drop the contradictory `q=30%` reference from the `E*` primary backtest and define **one exact `E*` portfolio specification**: e.g., **either** (a) single cohort reviewed every 5 trading days (`M=100`, `10,000 RMB`/slot, no backfill on blocked buys, early-SL proceeds idle until the next 5-day review), **or** (b) `5` equal-capital overlapping daily cohorts (`N=20` each, `M_total=100`, `10,000 RMB`/slot, early-SL cash idle until cohort maturity, max 1 entry per cohort).
- Enforce `common.ledger` accounting invariants (float64 cash, open-cash identity, terminal PnL closure, 100/200-share lots, 5 RMB min-fee, tick spread + impact).
- Report **mean exposure `e_bar`** for every arm and compare against **exposure-matched** `Const(e_bar)` benchmarks (`EW_Universe_Net`, `EW_MicroCap_Q1_Net`).
- Keep unmodified Module B (`M=100, q=30%`) strictly as a separate **production benchmark comparator** (see Item 3).

---

### 2. Ex-Post Look-Ahead in Entry Filter, Cross-Sectional Rank-Gauss Leakage, and Unbounded Suspension Purge (§2)
Three separate causality defects sit in §2:
1. **`one-price limit-up at the open` leaks `t+1` close (line 30):** Whether day `t+1` is a one-price bar (`O == H == L == C == limit_up`) is unknown at the 09:30 open auction. Dropping one-price limit-ups while keeping broken limit-up opens (`炸板`, which open at limit-up and fall intraday) uses future `t+1` close to drop winners and retain losers. Both [`L7_REARVIEW_SYNTHESIS_v0.2.md`](file:///D:/quant/research_reframe/l7_design/L7_REARVIEW_SYNTHESIS_v0.2.md) (§2) and [`ledger.py`](file:///D:/quant/research_reframe/common/ledger.py) (`block_opening_limit=True`) already outlawed this; [`AUDIT.md`](file:///D:/quant/research_reframe/l7/ind1/AUDIT.md) (§A3.2) shows `OnePriceBuyOnly` shifts log-growth by up to `1.25 pp/yr`.
2. **Variable `label_end` breaks per-day rank-gauss causality OR purges months of data (lines 48, 53):**
   - If `y_real` is cross-sectionally rank-gaussed per day `d` **globally** before fold splitting, then on any day `d` where even 1 stock is halted/limit-down-locked past `t_k`, its post-`t_k` exit return alters the ranks of all 4,500 other stocks on day `d` — failing `walkforward.verify_poisoned_future_invariance`.
   - If instead you filter rows per-stock (`label_end(s, d) < t_k`), recent days before `t_k` lose their limit-down-locked and halted losers while retaining non-locked winners, creating **right-censoring bias** in training.
   - Conversely, if *"max realised `label_end`"* (line 53) means the day-level maximum `max_s label_end(s, d) < t_k` **without a carry cap**, a single 6-month restructuring suspension purges the entire last 6 months of training data!
3. **Permanent halts / delistings have no exit (line 40):** *"Suspension. Hold through it, with the label end at the actual exit day."* [`AUDIT.md`](file:///D:/quant/research_reframe/l7/ind1/AUDIT.md) (§A1.2) documents `142` vanished/delisted symbols in `2022–2024` alone (`179` in `2020–2024`). A stock that halts and delists never resumes — either touching forbidden `> 2024-12-31` data or producing an infinite `label_end` (`NaN` label, silently dropping delisting crashes from training!).

**Concrete Fix:**
- Replace *"one-price limit-up at the open"* with the **causal open-auction filter**: `open(t+1) >= limit_up_px(t+1) - tol` (or suspended / `amount(t+1) <= 0` / `suspect_action(t+1) == 1`).
- Introduce a **hard causal carry cap `H_cap`** for training labels (e.g., `H_cap = 15` trading days after signal `t`, i.e., up to 9–10 carry days past the nominal exit): any position still halted or limit-down-locked at `t + H_cap` is marked at last known close with a pre-declared haircut (e.g., `0%` primary + `-50%` sensitivity, matching `IND1-A`'s `stale_days` protocol in the backtest at `stale_days = 60`).
- Set the **day-level purge** to `label_end_day(d) = calendar[idx(d) + H_cap]` (strict `< t_k`) so every stock on every included training day is 100% resolved before `t_k` with zero rank leakage and zero censoring bias. Add [`walkforward.verify_poisoned_future_invariance`](file:///D:/quant/research_reframe/common/walkforward.py#L303) to the `common/exits.py` test suite.

---

### 3. `A0` vs `A1` Comparison: Where Alignment Is Valid vs Four Uncontrolled Confounds (and the Rank-Gauss Paradox) (§0, §2, §3, §4)
**Is evaluating `A1` vs `A0` under `E*` fair, or mechanically biased?**
Evaluating `A1` vs `A0` when both are traded under `E*` is **not a flaw per se — it is the exact decision-theoretic test of H1** (given a committed execution/exit rule `E*`, does training on `E*`'s payoff outperform training on a naive return target?). However, the current v0.1 design introduces **four confounds** that invalidate attributing `A1 − A0` to exit/expectancy alignment, plus **one strategic trap**:

1. **Per-day rank-gauss mathematically annihilates the expectancy/log-return/cost premise (§2 line 48):**
   - `y_real` is defined as *"Net log return of the trade under E\*. The training target is a per-day rank-gauss of it."*
   - Because `log(1 + r)` is strictly increasing and subtracting flat transaction costs (`commission + stamp + flat 5 bp`) is a constant shift across stocks on day `d`, **per-day rank-gauss of `y_real` produces the exact same target as per-day rank-gauss of gross simple return under `E*`!**
   - Worse, rank-gauss forces the cross-sectional target distribution back to a symmetric `N(0, 1)` Gaussian every day — **completely destroying the right-tail skewness and asymmetric `W` vs `L` payoff magnitudes** (`E = p·W − (1−p)·L`) that motivate the entire study! Under `pearson_ic` loss on rank-gauss targets, `+30%` (+6R) and `+9%` (+2R) barely differ, while tiny differences near `0%` dominate.
2. **Factual error & horizon mismatch (`t+5 close` vs `t+6 open`):**
   - §0 line 11 incorrectly claims `hold_resid5` is *"the 5-day close-to-close residual rank."* Per [`STEP0.md`](file:///D:/quant/research_reframe/l7/nnopt/STEP0.md#L51) and [`walkforward.py`](file:///D:/quant/research_reframe/common/walkforward.py#L69), `hold_resid5` (`y_base`) is **`adj_open[t+6] / adj_open[t+1] - 1` minus daily mean** (5 full sessions, open-to-open).
   - `E*` exits at **`t+5` close** (4.5 sessions, omitting the 5th overnight return). Thus `A1 − A0` confounds **horizon alignment** (`t+5 close` vs `t+6 open`) with **stop-loss alignment**.
3. **Training-sample mismatch:** `A1` masks `open(t+1)` limit-up rows to `NaN`, while `A0` (`y_base`) keeps them finite (`adj_open[t+6]/adj_open[t+1] - 1` is finite even when `open(t+1)` is limit-up).
4. **The "Winning a Losing Game" trap:** `I020`/`E014` previously showed intraday exit rules degraded A-share returns by `-3.7` to `-56 pp/yr`, and `E*`'s 5-day time-stop incurs ~12–15× Module B's turnover. If `(A0, StdB) = +14.6%/yr`, `(A0, E*) = +2.0%/yr`, and `(A1, E*) = +6.0%/yr`, H1 "passes" (`+4%/yr`) even though `E*` destroys `-8.6%/yr` vs doing nothing!

**Concrete Fix:**
- **Align the time-stop horizon to `t+6` open** (matching `y_base`, `common.ledger`, and eliminating `t+5` close-auction limit-down locks!), OR add a CPU/fast diagnostic target `y_time_only` (`t+1 open -> t+5 close`, no stop) to isolate horizon vs stop-loss effects.
- **Apply the identical causal `open(t+1)` limit-up training mask to both `A0` and `A1`** (and log exact masked share overall and in the top-100 score tail).
- **Fix the rank-gauss paradox:** Explicitly decide between:
  - **(a) Recommended:** Train `A1` on **cross-sectionally winsorized & standardized (z-scored, e.g. clipped at ±4σ) net log-return `y_real`** (with `pearson_ic` or Huber/MSE loss — note `pearson_ic` on z-scored `y_real` preserves true payoff skewness `W` vs `L` and cost differences!), while keeping `A0` on `y_base` (and optionally checking `A0` on z-scored `hold_resid5` via fast LGBM on `2021-07..12`), OR
  - **(b)** If retaining rank-gauss for strict loss-distribution parity with `A0`, explicitly state that `A1` tests only *rank ordering under `E*`* (not payoff-magnitude expectancy) and use **stock-varying `common.ledger` tick+impact costs** so cost awareness is not mathematically cancelled by ranking.
- **Mandate the full `2×2` + production comparator table as a headline economic check:** `{A0, A1} × {E*, no-SL time-stop}` **plus** `(A0, StdB M=100 q=30%)` and `(A1, StdB)`. Even if H1 passes under `E*`, flag explicitly whether `(A1, E*)` beats `(A0, StdB)` and beats `EW_MicroCap_Q1_Net`!

---

### 4. `A2` Score (`ŷ_real − 0.5·ŷ_MAE`) Is Mathematically Broken Under Scale-Invariant `pearson_ic` Loss, Plus Runner Incompatibilities (§1, §3)
1. **Arbitrary head scales break `λ = 0.5`:** In [`run_seedvar_job.py`](file:///D:/quant/research_reframe/l7/nnopt/run_seedvar_job.py#L67) and [`tabular_nn.py`](file:///D:/quant/research_reframe/common/tabular_nn.py#L275-L286), `N2_expanding_M` trains with **`loss_type = "pearson_ic"`**. Pearson correlation is **invariant to positive affine rescaling** (`a·ŷ + b`, `a > 0`). Consequently, the output standard deviations `std_d(ŷ_real)` and `std_d(ŷ_MAE)` are completely unconstrained and drift arbitrarily across refits and seeds. Forming raw `ŷ_real − 0.5·ŷ_MAE` assigns an arbitrary, refit-dependent effective weight to `ŷ_MAE`, rendering H2 uninterpretable!
2. **`y_mfe` and `y_mae` trivially proxy `ATR20%` (`vol20`):** Raw `max(high)/entry - 1` and `1 - min(low)/entry` over 5 days are heavily collinear with `vol20`/`ATR20%` (which is already an input feature). Subtracting `ŷ_MAE` risks simply amplifying the baseline model's already extreme low-vol / illiquid-microcap tilt (`corr(score, vol20) = -0.53`, `corr(score, IVOL20) = -0.55` in [`REPORT_v02b.md`](file:///D:/quant/research_reframe/l7/nnopt/REPORT_v02b.md#L159)).
3. **Code incompatibilities with `run_seedvar_job.py` / `tabular_nn.py`:**
   - [`tabular_nn.py`](file:///D:/quant/research_reframe/common/tabular_nn.py#L244) hardcodes `head_weights = (0.25, 1.0, 0.25)` with the primary head at index `1`, whereas §3 specifies weights `(1.0, 0.5, 0.5)` with `y_real` as head `0`.
   - [`run_seedvar_job.py`](file:///D:/quant/research_reframe/l7/nnopt/run_seedvar_job.py#L564) (`_predict_model`) outputs only **one scalar head** (`prediction`), so it cannot compute or log `ŷ_real` and `ŷ_MAE` separately without modification.

**Concrete Fix:**
- **Per-day cross-sectionally standardize each head before combining:**
  $$\text{score}_{A2}(s, d) = z_d(\hat{y}_{\text{real}}) - 0.5 \cdot z_d(\hat{y}_{\text{MAE}})$$
  (where `z_d` is per-day cross-sectional z-score or rank-gauss over eligible stocks).
- **Normalize `y_mfe` and `y_mae` by `ATR20%_t`** (i.e., R-multiples `y_mfe / ATR20%_t` and `y_mae / ATR20%_t`) so the auxiliary heads predict **volatility-normalized excursion asymmetry** rather than re-predicting `ATR20%`.
- Parameterize `head_weights` in `TabularNNConfig` / `compute_day_cross_sectional_loss` and persist **all three predicted heads** `(pred_real, pred_mfe, pred_mae)` in A2's output parquet so `ŷ_real`-only (pure auxiliary-head effect) is also reported cleanly with zero retraining.

---

### 5. Uncomputable & Statistically Unattainable `MDE80` Gate and Underpowered H1 Test (§4)
§4 line 92 states:
> *"The MDE80 is computed from the selection span 2021-07..12 before the test is looked at. If the MDE80 > 3%/yr, the result is labelled descriptive-only."*

There are **three concrete defects** here:
1. **Selection-span predictions do not exist in §3:** §3 line 66 and [`run_seedvar_job.py`](file:///D:/quant/research_reframe/l7/nnopt/run_seedvar_job.py#L84) run **36 monthly refits covering `2022-01..2024-12` only** (`TEST_START = 2022-01-01`). You cannot compute `MDE80` on `2021-07..12` unless you also run the 6 selection-span refits (`2021-07..2021-12`)!
2. **`MDE80 <= 3%/yr` on 3-year portfolio log-growth is statistically unattainable:**
   - Over `726` trading days (`3.0` years), 80% power after Holm `m = 2` (`α = 0.025` first step -> `z_{0.0125} + z_{0.20} = 3.08`; or `2.80` unadjusted) requires `SE(A1 − A0) <= 3.0% / 3.08 = 0.97%/yr`, which demands annualized tracking error **`TE(A1 − A0) <= 0.97% × sqrt(3) = 1.68%/yr`** (even before HAC6 autocorrelation inflation!).
   - With portfolio vol `~20%/yr`, `TE <= 1.68%/yr` requires `corr(A1, A0) >= 0.9965`! Two models trained on different labels will realistically have `TE ≈ 5–10%/yr`, yielding `SE ≈ 3–6%/yr` and **`MDE80 ≈ 9–18%/yr`**. Just as in [`REPORT.md`](file:///D:/quant/research_reframe/l7/nnopt/REPORT.md#L10-L16) (where all 3 primary IC tests were forced to `DESCRIPTIVE_ONLY`), the `3%/yr` rule virtually guarantees `DESCRIPTIVE_ONLY` before a single GPU hour is spent.
3. **Seed-set aggregation is unspecified:** Pass rule #2 requires *"the same sign for both seed sets"*, but §4 does not specify whether Pass rule #1 (`HAC t > 2`) is computed on the **seed-set-averaged score** (1 backtest per arm) or per seed set separately (which would double-count or further slash power).

**Concrete Fix:**
- Extend the refit schedule to **42 monthly refits (`2021-07..2024-12`)** so the 6 selection-span refits (`2021-07..12`) exist for pre-test `MDE80` estimation (~10% extra runtime since 2021 windows are small).
- **Add cross-sectional `ΔRankIC` against `y_real`** as a co-primary or diagnostic power anchor alongside portfolio log-growth: `ΔRankIC` has `~5–10×` higher signal-to-noise (`SE ≈ 0.002–0.004` in `REPORT.md`), making H1 genuinely testable on `726` days. For portfolio log-growth, recalibrate the `MDE80` descriptive threshold honestly (or acknowledge upfront that 3-year portfolio log-growth differences have `MDE80 ≈ 8–12%/yr` and cannot reject small `2–4%/yr` edges).
- Pre-declare that Pass rule #1 runs on the **seed-set-averaged prediction** (one portfolio per arm, `2` seed sets × `3` seeds = `6` seeds averaged), while per-seed-set sign concordance is reported as a stability check (see Q4 below).

---

### 6. Unfixed A-Share Microstructure & Cost-Model Bugs Confirmed by `AUDIT.md` (§2)
§2 lines 34–42 miss or contradict concrete microstructure findings already documented in [`AUDIT.md`](file:///D:/quant/research_reframe/l7/ind1/AUDIT.md) and [`decision_v2.py`](file:///D:/quant/research_reframe/decision_v2.py):
1. **Adjusted vs raw prices unspecified:** `SL`, `low <= SL`, `y_real`, `y_mfe`, `y_mae`, and `ATR20%` must use **hfq-adjusted OHLC** (`price * factor`) so corporate actions/splits do not trigger fake stop-losses; **limit checks** must use **raw prices** against corporate-action-adjusted `reference_close = prev_close * factor[t-1] / factor[t]`. Also specify the exact `ATR20%` formula (SMA vs Wilder EMA, computed over last 20 *tradable* bars on hfq OHLC, divided by `adj_close(t)`).
2. **Four known `decision_v2.at_limit` bugs (`AUDIT.md` §A2.1):** Do NOT import `decision_v2.at_limit` as-is:
   - `rates=[.05, .10]` union falsely flags `1,052` non-ST main-board opens as limit-up and `1,967` as limit-down in 2022–2024;
   - `302*` ChiNext codes (`302132.XSHE`) are omitted from `('300', '301')`;
   - Uncapped IPO days (days 0–4 for STAR, ChiNext `>= 2020-08-24`, Main `>= 2023-04-10`; day 0 for BSE/pre-reg Main) are wrongly capped;
   - `load_truncated_panel` retains `14,193` pre-launch `.XBSE` (NEEQ) rows prior to `2021-11-15` in `2020–2021` training data!
3. **Close-auction & intraday limit-down execution bugs:**
   - At a `t+5` **close** time-stop, a stock closing at limit-down (`close <= limit_down + tol`) **cannot be sold at the closing auction**, even if the bar was NOT a one-price bar (`open > limit_down`)! Blocking only one-price bars allows impossible fills into sealed limit-down closes.
   - Similarly, on a stop-loss day where `open > SL >= low` and `close == limit_down` (intraday slam to limit-down), daily OHLC assumes clean fill at `SL` despite potentially zero bid liquidity.
   - When a limit-down lock or suspension defers an exit to the next fill-able day, §2 does not specify whether that deferred exit fills at the next day's **open** or **close** (it must be **open**).
4. **Cost-model mismatch with `common.ledger` (line 42):** §2 claims *"5 bp/side slippage, as in `common.ledger`"*. In fact, [`decision_v3.compute_fees`](file:///D:/quant/research_reframe/decision_v3.py#L75) (`spread_mode="tick"`) uses **commission `0.02%` with a 5 RMB minimum**, **stamp duty `0.10%/0.05%`**, **tick half-spread `max(5 bp, 0.5 × 0.01 / raw_price)`** (25 bp/side at 2 RMB!), AND **square-root market impact `min(0.10, sigma * sqrt(value / amount))`**. Using flat 5 bp in `y_real` hides massive penny-stock and bottom-decile-`amount20` friction (`AUDIT.md` §A4.1–A4.3).

**Concrete Fix:**
- Reuse `AUDIT.md`'s **`at_limit_fixed`** (with causal `IND1-A` `st_proxy`, `302*`, IPO uncapped days, and `< 2021-11-15` BSE purge) inside `common/exits.py`.
- Compute `y_real` using **hfq-adjusted OHLC** and **stock-specific `decision_v3.compute_fees(..., spread_mode="tick")` at a reference ticket size of `10,000 RMB`** (`1M / 100`), so label costs match the ledger's actual cost structure (including tick spread and impact, excluding only the portfolio-dependent 5 RMB floor if desired, or keeping it consistently).
- For any deferred exit (from suspension or limit-down lock), fill at the **open** of the first subsequent tradable non-limit-down-locked day. If keeping a `t+5` close time-stop (instead of `t+6` open), defer exits whenever `close <= limit_down + tol`.
- Audit daily-OHLC stop-loss fills on the final `2022–2024` trades against the **1-minute bars already on disk** (CPU-only diagnostic) to quantify optimistic intraday SL-fill / limit-down-slam bias.

---

### 7. Compute, Quota, and Engineering Footguns on Kaggle `2×T4` (`fp16`) (§3, §5)
1. **Guaranteed OOM if `--vram-fraction` default is reused:** [`run_seedvar_job.py`](file:///D:/quant/research_reframe/l7/nnopt/run_seedvar_job.py#L1512) defaults to `--vram-fraction 0.22` (sized for 4-way Colab L4 packing). On a 16 GB T4, `0.22 × 16 = 3.52 GiB`, which will **OOM** on late expanding refits (`N2_expanding_M` reserves up to `6.24 GiB`, [`REPORT.md`](file:///D:/quant/research_reframe/l7/nnopt/REPORT.md#L223)). Must explicitly pass `--vram-fraction 0.85`.
2. **Smoke-test parity check fails as written (§5 line 112):** Checking *"A0 rank corr ≥ 0.98 vs local N2 refit 1"* will **fail** if run with seed set `101` or `202`, because local `N2` refit 1 used `ORIG_SEED = 20261128` (`--use-orig-seed`)! Furthermore, `fp16` with `PLRPeriodicEmbedding` + `pearson_ic` needs explicit telemetry checks on `GradScaler` skipped steps and NaN/Inf loss counts.
3. **Unnecessary 2011–2019 staging (§5 line 110):** `N2_expanding_M` trains from `FC_START = 2020-04-10` (`needs_2011_2019 = False`). `2020-01-02..2020-04-09` already provides >60 trading days before `FC_START` for `ATR20` warm-up; loading 2011–2019 OHLCV is unnecessary (unless used for an out-of-sample pre-2020 label/stop-rate sanity check, which should be done locally on CPU).
4. **Budget tightness (`24–36 T4-h` vs `30h` weekly quota):** Six 42-refit `N2` jobs (`4–6h` each, plus `A2`'s 3-head overhead) plus smoke tests sit right at the `30 GPU-h` weekly quota with zero margin for a failed session or a 3rd seed set if `E049` shows high seed variance.

**Concrete Fix:**
- Lock `--vram-fraction 0.85` and `INPUT_MODE = "raw"` (`x_raw_2020_2024.npy`) across all 3 arms; verify `GradScaler` skip rate `< 5%` and zero NaN/Inf in the smoke test.
- Run the `A0` smoke test with **`--use-orig-seed`** for the `≥ 0.98` rank-correlation check against local `N2` refit 1.
- Run a **CPU-only `L1_expanding_M` (LightGBM) parallel pilot** (~15–20 min on CPU, zero GPU quota) on `y_base` vs `y_real` (and `2021-07..12` stop-rate audit) *before* spending Kaggle T4 quota — both to validate `common/exits.py` end-to-end and to serve as a zero-seed-variance tree baseline alongside `N2`.

---

## Major / Minor Items

### 8. Missing Controls & Microcap/Exposure Confounding (§4) — *Major*
- **Random-entry control (line 102) matches on `vol` only:** Given `E048` (`EW_MicroCap_Q1_Net` returned `+14.97%/yr` vs `EW_Universe_Net -0.39%/yr` in [`REPORT.md`](file:///D:/quant/research_reframe/l7/nnopt/REPORT.md#L267-L278)), a vol-only random control does **not** control for microcap (`amount20`), board, or price-bucket (lot-skip) beta. **Fix:** Match random draws on `(date, vol20_tercile, amount20_tercile)` (or reuse [`common.ledger.build_wide_fold_strata`](file:///D:/quant/research_reframe/common/ledger.py#L1185): `(board, size_group, px_bucket)` + `vol20_tercile`), and match average exposure `e_bar`.
- **No liquidity-balanced (`DR11-LiqBal`) check:** If `A1` beats `A0` purely by loading even harder on bottom-decile `amount20` / ST / `<2 RMB` stocks (`AUDIT.md` §A4.3), it has not solved `E048`'s microcap-beta problem. **Fix:** Report both `Std` and `DR11-LiqBal` (liquidity-tercile-capped) books, plus per-arm exposure to `st_proxy`, `<2 RMB`, bottom `amount20` decile, and `BSE`.
- **Missing `no-stop` ablation:** Add `{A0, A1} × {E*, time-stop-only}` to test Kaminski & Lo directly (does `E*` itself add value over pure time-stop?).

### 9. Multiplicity Ambiguity in H2 & Project-Level Snooping (§1, §4) — *Major*
- §1 line 24 states H2 improves **"log-growth and MDD"** over `A1`, while §4 line 86 only tests paired daily log-return under Holm `m = 2`. **Fix:** Restrict H2's formal Holm `m = 2` test strictly to **paired daily net log-return (`A2 − A1`)**; declare MDD, Calmar, cross-evaluation on plain `h5`, excess vs benchmarks, and stop-sensitivity strictly **descriptive** (or in a separate Romano–Wolf table stating the exact total cell count).
- §4 line 78 cites the `IND1 §0` protocol sentence without printing it verbatim, while still calling `2022–2024` a "Pass" gate. **Fix:** Print the mandatory sentence verbatim:
  > *"2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions."*
  State explicitly that Holm `m = 2` controls FWER *within I056 only* (not across the 44+ prior trials), and that a pass promotes the candidate to the sealed `2025-01..2026-09` test rather than constituting blind confirmation.

### 10. HAC Lag Selection with Carry Days (§4) — *Minor*
- §4 line 83 specifies *"Newey–West using ≥ 6 lags."* Under `E*`, holding periods can extend past 5–6 sessions during limit-down locks or suspensions (up to `H_cap`). **Fix:** Set the Newey–West bandwidth to `max(10, H_cap)` (or automatic Andrews/Newey–West plug-in with a floor of `10` lags) and stationary block bootstrap mean block length `>= 10` days.

### 11. `ex-2024-09..11` Lens Boundary Purge (§4) — *Minor*
- Ensure the `ex-2024-09..11` lens uses `common.report.purge_label_window_dates` (or purges open trades spanning `2024-09-01..2024-11-30`) consistently across `A0`, `A1`, `A2`, and benchmarks.

---

## Direct Answers to §6 Open Questions

1. **Is the `2·ATR20` stop a defensible single frozen choice versus a fixed `-8%`? Should stop sensitivity be descriptive only, evaluated on the A1 model without retraining?**
   - **`2·ATR20%` is strictly better than fixed `-8%`** across A-share boards (`±5%` ST, `±10%` Main, `±20%` ChiNext/STAR, `±30%` BSE), where `-8%` under-triggers on low-vol main-board stocks and whipsaws high-vol ChiNext/BSE names.
   - **Pre-check before freezing:** Measure the `2·ATR20%` stop-hit rate and post-stop mean reversion on **`2020–2021` (or `2011–2019` `daily_ext`)** before launching Kaggle jobs — over 4 post-T+1 sessions (`t+2..t+5`), `2·ATR20%` is only `~1σ` of a 4-day move and may stop out `20–35%` of positions in mean-reverting A-shares. If the pre-2022 stop-hit rate exceeds ~30% and hurts gross returns, widen to `2.5` or `3·ATR20%` *before* touching `2022–2024`.
   - **Yes**, keep stop sensitivity (`{1.5×, 2×, 3× ATR20, -8%, ∞/no-stop}`) **descriptive only** on the frozen `A1` model without retraining, while noting that mismatch between training stop and evaluation stop gives a lower bound for alternative stops.

2. **Is `λ = 0.5` in the A2 score acceptable as a frozen prior, or should A2's score be `ŷ_real` only, with the heads acting as auxiliary?**
   - **As written, `ŷ_real − 0.5·ŷ_MAE` is broken** because `pearson_ic` loss is scale-invariant (raw head scales are arbitrary; Item 4).
   - Once **cross-sectionally standardized** (`z_d(ŷ_real) − 0.5·z_d(ŷ_MAE)`) and with `y_mfe`/`y_mae` **normalized by `ATR20%_t`** (to avoid trivially re-predicting `vol20`), `λ = 0.5` is an acceptable frozen prior — **provided** A2 saves all 3 heads separately so you also report `ŷ_real`-only (isolating the pure auxiliary-head effect, recalling that `v0.2b`'s 5-head `N1b_5_aux5_std` lost `-0.00241` IC in [`REPORT_v02b.md`](file:///D:/quant/research_reframe/l7/nnopt/REPORT_v02b.md#L116)). If GPU budget is tight (see Q4), prioritize a 3rd seed set for `A0`/`A1` over `A2`.

3. **Does the T+1-open limit-up skip combined with the NaN label introduce selection bias into training?**
   - **Yes.** As written (`one-price limit-up`), it injects **ex-post look-ahead bias** by dropping sealed limit-up winners while retaining broken limit-up (`炸板`) losers. Even after fixing to causal `open(t+1) >= limit_up_px(t+1)`, masking those rows only in `A1` (while `A0`'s `y_base` keeps them) creates a **train-sample mismatch** concentrated in the top predicted decile.
   - **Fix:** Apply the identical causal `open(t+1) >= limit_up_px(t+1)` mask to **both `A0` and `A1`** during training, log the masked fraction overall and in the top-100 score tail, and compare `blocked_buy` rates between `A0` and `A1` in the backtest.

4. **Are 2 seed sets enough, given what E049 seed variance will show?**
   - **Gate the seed count on `E049` before launching.** Each seed set in `run_seedvar_job.py` already averages `3` independent training seeds × `8` TabM members (`24` members), so 2 seed sets = `6` seeds (`48` members) for a seed-averaged prediction. However, Pass rule #2 (*"same sign for both seed sets"*) has `df = 1` and high false-negative risk if `E049` reveals inter-seed-set log-growth SD `> 1.5%/yr`.
   - **Decision rule:** Wait for `E049`'s inter-seed-set log-growth SD (`σ_seed`). If `σ_seed <= 1.0%/yr`, 2 seed sets are sufficient (use the seed-averaged score for Pass rule #1). If `σ_seed > 1.5%/yr`, expand `A0`/`A1` to **3 seed sets** (deferring `A2` to a follow-up batch if needed to stay within the 30h quota) and include the CPU-only `L1_expanding_M` pair as a zero-seed-variance anchor.

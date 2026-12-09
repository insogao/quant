# Independent Quant-Methods Review: `L7_HISTX_DESIGN_v0.1.md`

- **Reviewed document:** `D:\quant\research_reframe\l7_design\L7_HISTX_DESIGN_v0.1.md`
- **Context audited:** `data/hist_oos/README.md`, `data/hist_oos/build_hist.py`, `data/hist_oos/CHECKS.json`, `zge/ZGE_INSIGHTS_v0.2_addendum.md` (§1.1, §3), `l7/ind1/AUDIT.md` (§0, §0.4, A1–A4), `l7/exitlabel/results/pilot/PILOT_REPORT.md`, `common/exec_v2.py`, `common/exits.py`, `l7/diag/data_loader.py`, `common/paths.py`.
- **Reviewer stance:** Independent, skeptical quant-methods reviewer. Zero compute run; no 2013–2021 performance viewed.

---

## Verdict: **BLOCKING**

Do **not** launch discovery compute on 2013–2021 under v0.1. Although the study's chronological discipline (2013–2021 blind discovery, 2022–2024 contaminated replication, 2025 held out) and reuse of `EXEC_v2` are sound in principle, v0.1 contains **six blocking defects** in mechanism definition, `exec_v2.py` ledger mechanics, placebo validity, power/MDE arithmetic, and pass-gate coherence that would either invalidate inference or produce spurious passes/fails. All are straightforward to fix in a frozen `v0.2` before touching 2013–2021 returns.

---

## Numbered Review Items

### Blocking Issues (must fix before discovery run)

#### 1. [BLOCKING] P1 Rule 1 (`S = max(low(t+1) × 0.98, entry × 0.97)`) algebraically collapses into a fixed −3% stop, breaks a secondary variant, and degenerates the time-shuffle control
- **Evidence:** Because `low(t+1) ≤ open(t+1) = entry` (and `low(t+1) ≤ vwap5(t+1)` under `VWAP5`), we have the strict inequality:
  $$\text{low}(t+1) \times 0.98 \le 0.98 \times \text{entry} \implies S \in [0.97 \times \text{entry},\; 0.98 \times \text{entry}] \quad \text{always.}$$
  Whenever the stock dips even **1.02%** below its entry-day open (`low(t+1) ≤ 0.9898 × entry`, true on most A-share stock-days), `S` is **identically `0.97 × entry`**, completely erasing `low(t+1)`. Worse:
  1. In §3, the secondary variant `0.97 × low(t+1)` under the `0.97 × entry` cap satisfies `max(0.97 × low(t+1), 0.97 × entry) ≡ 0.97 × entry` **100% of the time** (dead code).
  2. In §4, shuffling `S` within each stock is undefined in raw price units (prices drift 5×–10× over 9 years) and nearly constant in relative units (`S / entry ∈ [0.97, 0.98]`), rendering the time-shuffle control degenerate.
  3. This formula also abandons the actual E053 pilot lead (`PILOT_REPORT.md` line 31), where the `+4.6 bp/trade` vs `−16.0 bp` lead came from a **wide** structural stop `min(5d low, white line)` (typically 5–10% below entry), NOT a 2–3% noise-band stop on volatile A-share small caps (`vol20 ≈ 2.5–3.5%/day`, so 2–3% is ~1σ single-day noise).
  4. Note on look-ahead: using `low(t+1)` is **not** look-ahead under close-confirmed triggers (`d ≥ t+1`, sell at `open(d+1)`) or intraday triggers from `t+2`, because `low(t+1)` is observed at `close(t+1)`. The problem is algebraic collapse, not leakage.
- **Concrete fix:**
  1. Choose one clean structural stop that actually uses price structure without clamping it away: either **(a)** uncapped `S = low(t+1) × 0.98` (or `low(t) × 0.98`, referencing the signal bar `t` as in Z哥's B1 setup), **or (b)** the E053 structural stop `min(low(t-4..t), white_line(t))` (or `max(...)` per `ZGE_INSIGHTS_v0.2_addendum.md` §3 row (c)), **with a separate, explicit fixed-`−3%` stop benchmark** so you can verify whether structure beats a dumb percentage stop. If retaining a 3% risk cap per Z哥 ("单笔控制在 3% 以内"), note that Z哥 uses it as a *pre-trade skip/sizing rule* (`(entry - S)/entry > 3%`), not by raising `S` above structure.
  2. Explicitly specify that **all P1 price comparisons (`entry`, `low`, `close`, `S`, `MFE`) use split/dividend-adjusted prices (`raw × factor`)** — raw prices will trigger spurious stops on every ex-dividend/bonus-share date (frequent in 2013–2017 A-shares). Also specify `entry = fill_px(t+1) × factor(t+1)` so `VWAP5` fills are internally consistent.
  3. Fix the time-shuffle control to shuffle relative stop distances `(entry − S) / entry` within stock on **Rule 1 isolated** (Rule 2 off), using an unclamped `S` that actually varies.

#### 2. [BLOCKING] The P2/P3 daily random placebo (§4) is broken under `exec_v2.py` — it injects ~4.8× artificial annual turnover and guarantees a spurious placebo beat
- **Evidence:** Look at `common/exec_v2.py` lines 558–573 and 884–888:
  - Universe exclusions (`exclude_sub2`, `exclude_bottom_amt_decile`) strip excluded stocks from `ranking` *before* constructing `ranks`.
  - At every `h = 5` rebalance, `exec_v2.py` line 886 runs `if rv is None or rv > rank_cut: selected_exits.append(...)`. Thus, excluding a stock from `ranking` **force-sells any currently held position in that stock**.
  - For real P2 (`close < 2 RMB`) and P3 (`bottom decile of amt20`), exclusion status is **>95% persistent day-to-day**, so excluded names are rarely held in the first place.
  - By contrast, §4 specifies excluding *"a random set of stocks of matched count each day"*. Drawing a fresh random 10% exclusion each day (for P3) makes `rv is None` on ~10% of the **currently held 100-stock portfolio** at *every single 5-day rebalance*, creating `~0.10 × 48 = 4.8×` **extra annual forced-liquidation turnover** on top of StdB's `2.86×` baseline (`AUDIT.md` §0.1)! Fee drag alone will crush the P3 placebo by several hundred bp/yr, making P3 beat it trivially even if P3 has negative true alpha.
- **Concrete fix:**
  1. Explicitly decide and state whether P2/P3 are **entry-only exclusions** (exclude from new buys, let existing holdings exit normally via the rank buffer — requires passing a buy-exclusion mask separate from `ranks`) or **entry + forced-exit** (current `exec_v2.py` behavior).
  2. For the P2/P3 placebo, **match exclusion persistence** (not i.i.d. daily draws): either (a) exclude random stocks via a persistent Markov chain / monthly-to-quarterly stock-level block matched to the empirical daily turnover/persistence of the real exclusion mask (within `vol20` tercile — and for P3, also check size-matched/factor-adjusted alpha, see Item 7), or (b) if using entry-only exclusions, apply entry-only exclusions identically to treatment and placebo so `rv is None` never force-sells existing holdings.

#### 3. [BLOCKING] `exec_v2.py` integration defects for P1: `pos["due"]` blocks early exits, missing re-entry cooldown causes whipsaw churn, and cold-start day-1 triggers a 50% cash shock
- **Evidence:**
  1. **`pos["due"]` silent blocker:** In `common/exec_v2.py` line 809, every new buy sets `due = i + policy.h` (`t+6`), and line 872 skips pending sells whenever `i < pos["due"]`. A naive overlay setting `pending_exit = True` on `t+2..t+5` will be **silently ignored until `t+6`**!
  2. **Missing re-entry cooldown:** Suppose stock `XYZ` is ranked #3 on `t`, bought on `t+1`, drops −1% by `t+3`, and is force-sold by Rule 2 at `open(t+4)`. Because `L1_expanding_M` relies heavily on short-term reversal features, the dip makes `XYZ` rank **even higher** on `t+5`. At the `t+6` rebalance, Module B refills the empty slot from the top of `ranking` and **immediately re-buys `XYZ`**, creating a weekly sell-Friday / buy-Tuesday fee-burning whipsaw!
  3. **Unbounded Rule 1 lifetime & Rule 1/2 behavior on suspended days:** Rule 1 specifies `close(d) < S for some d ≥ t+1` with no upper bound on `d`. On StdB (mean holding period ~85 trading days), a position retained for 4 months still carries its day-1 stop `S` and can be stopped out mid-cycle. Also, if `t+3` is a **suspended day** (`amount == 0`, either `NaN` close or carried-forward close), IEEE `NaN <= entry` evaluates `False` (silently skipping Rule 2), whereas carried close triggers on stale data. Neither is specified.
  4. **Cold-start day-1 cohort shock (§6 Q4):** `run_exec_v2_ledger` starts from 100% cash (`exec_v2.py` line 482). There *are* no pre-existing positions on day 1 of 2013 or 2022. Thus all 100 initial holdings enter on day 1 → on day 4, Rule 2 simultaneously liquidates ~45–55% of the entire portfolio into cash (an extreme artificial startup shock vs steady state where StdB enters only ~6 names/week per `AUDIT.md` A4.1: `1,810 orders / 2 / 145 rebalances ≈ 6.2 buys/rebalance`).
- **Concrete fix:**
  1. Implement the overlay via a clean dedicated `overlay` hook (or subclass/wrapper) that **bypasses `i < pos["due"]`** for `overlay_pending_exit` positions (while preserving `exec_v2.py`'s exact sell blocks, limit-down carry, and stale haircut), plus a unit test verifying `t+2` and `t+4` fills actually execute.
  2. Pre-register the **re-entry rule**: either (a) a fixed cooldown (e.g., cannot re-buy a stock force-sold by the overlay for `h = 5` trading days / 1 rebalance cycle), or (b) explicit "no cooldown" if intended, with whipsaw re-entry rate logged in §5.
  3. Specify Rule 1 horizon (either full holding lifetime or first `h = 5` days / initial phase only — note `ZGE_INSIGHTS_v0.2_addendum.md` §1.1 explicitly warns of the two-phase problem: *"进入主升浪后放松，否则会把赢家砍掉"*) and suspended-day handling (e.g., evaluate Rule 1/2 only on tradable days `amount > 0`, and if `t+3` is halted, defer Rule 2 check to the first tradable close `≥ t+3` or skip).
  4. Replace "overlay-only-on-new-entries" with a **60-trading-day warm-up** for both Baseline and Overlay before the evaluation window starts (or, if 2013-01 is the earliest prediction date, run both from `2013-01-04` and pre-register excluding the first 20 trading days as burn-in from test statistics, while still reporting full-period numbers descriptively).

#### 4. [BLOCKING] The §2 MDE80 rule (`IR > 1.0` → descriptive-only, calibrated on 2013–2014) is mathematically self-defeating under Holm `m = 3` and invalid for P2
- **Evidence:**
  1. **Asymptotic impossibility under Holm `m = 3`:** Over the 9-year discovery window (`T = 9`), a two-sided test at the Holm `m = 3` worst-case level `α/3 = 0.0167` (`z_{1-α/6} = 2.394`) with 80% power (`z_{0.80} = 0.842`) has a theoretical **zero-autocorrelation lower-bound** minimum detectable annualized IR of:
     $$\text{MDE80}_{\text{IR}} = \frac{2.394 + 0.842}{\sqrt{9}} = 1.079 > 1.0.$$
     Even one-sided (`z = 2.128`), `MDE80_IR = 2.970 / 3 = 0.990`, which exceeds `1.0` under minimal HAC variance inflation (`LRV/Var ≥ 1.02`). And if computed **unscaled on 2013–2014 (`T = 2`)**, `MDE80_IR ≈ 1.98–2.29`. Thus the `IR > 1.0` gate will mechanically downgrade **all three primaries** to descriptive-only!
  2. **Scale-invariance confusion:** `MDE80` in **IR units** does not depend on the cross-sectional tracking error `σ_d` of the placebo — it depends only on `T`, `α`, and serial correlation. What the placebo *does* give you is `σ_d` and hence **MDE80 in return units (`ΔLog-Growth` in bp/yr)** = `MDE_IR × σ_d`.
  3. **2013–2014 non-stationarity for P2 (`< 2 RMB`):** China's first face-value delisting (面值退市) was **October 2018** (中弘股份). In 2013–2014, `< 2 RMB` stocks were a tiny handful of large-cap SOE banks/steel/coal names, NOT the distressed micro-cap shell tail of 2018–2024 (`AUDIT.md` A1.2 shows `0` sub-1-RMB delistings in 2016–2017 vs `42–52/yr` in 2022–2024). Calibrating P2's count and tracking error on 2013–2014 alone is unrepresentative of 2013–2021.
- **Concrete fix:**
  1. Define the MDE80 formula explicitly, **projected to `T = 9` years (2013–2021)** via `σ_HAC(placebo)` and `sqrt(N_disc / N_cal)` (or better: compute the placebo variance `σ_d` on the full 2013–2021 baseline using strictly treatment-blind random masks, since matched daily counts depend only on feature inputs `close`, `amt20`, not future returns — for P1 where sell counts depend on returns, calibrate on 2013–2014 and explicitly scale by `sqrt(2 / 9)`).
  2. State MDE80 in **both** IR units and **return units (`pp/yr`)**. Replace the impossible `IR > 1.0` cutoff with a calibrated gate matching `T = 9` and Holm `m = 3`: e.g., **MDE80 in ΔLog-Growth > 2.5 pp/yr** (or `MDE80_IR > 1.35`, catching genuine HAC/heavy-tail power collapse while allowing a well-behaved 9-year Holm test to remain confirmatory).

#### 5. [BLOCKING] §2 Pass Rules are internally contradictory, omit the §4 placebo controls, suffer single-seed `NearLimit50` RNG noise, and omit Full 2022–2024
- **Evidence:**
  1. **One-sided vs two-sided contradiction:** Rule 1 requires `HAC t > 2` (one-sided positive) and `stationary-bootstrap p < 0.05` (tail unspecified); Rule 2 says *"same sign, with t > 1.5"* (redundant if `t > 0`); Rule 3 requires `Δ log-growth > 0` (which is **algebraically identical** to `mean(d_t) > 0`, already implied by `t > 2` on paired daily log returns!).
  2. **Holm vs `t > 2` mismatch:** Rule 1 puts Holm `m = 3` on `p < 0.05` while leaving `HAC t > 2` unadjusted; also "≥ 6 lags" is an inequality rather than a pinned estimator, and stationary-bootstrap block length `b` and draw count `B` are unspecified.
  3. **Missing control gate:** §4 says *"The overlay must beat it [the P1 placebo]"*, yet **none of the §4 controls appear in §2 Pass Rules**.
  4. **`NearLimit50` single-seed RNG desynchronization (Rule 5):** In `common/exec_v2.py` lines 479, 641, 719, `NearLimit50` consumes a single sequential `rng = default_rng(20261207)` stream. Because treatment and baseline have different order sequences, the RNG stream immediately desynchronizes, injecting pure Monte Carlo noise into `treatment − baseline` that can randomly flip the sign of small effects (like P2's `+0.22 to +0.92 pp/yr` in `AUDIT.md` A4.3).
  5. **Post-hoc optics in Rule 4 (omitting Full 2022–2024):** `AUDIT.md` line 352 already showed that on 2022–2024 `L1 [StdB]`, **P3 (`Exclude bottom amount20 D1`) is NEGATIVE on Full (`−0.47 pp/yr`)** while positive on `ex-BSE (+1.43 pp)` and `ex-ep (+2.35 pp)`. Omitting Full 2022–2024 from Rule 4 after viewing `AUDIT.md` looks like gate-tailoring.
  6. **MDD sign ambiguity:** `AUDIT.md` writes MDD as negative (`−23.32%`) and `+Δ` as improvement, whereas §2 writes `ΔMDD ≤ +1 pp (not worse by more than 1 pp)`.
- **Concrete fix:**
  1. Declare **one-sided directional tests** (`H1: E[d_t] > 0`, treatment improves net log-growth over baseline) throughout §2. Pin: Newey–West HAC with fixed `L = 10` lags (2 rebalance cycles, or Andrews automatic bandwidth — pick one); Politis–Romano stationary bootstrap with fixed average block length `b = 10` and `B = 10,000` draws; Holm over `m = 3` applied to `p_joint = max(p_HAC_1sided, p_boot_1sided) < 0.05` (with `t_HAC > 2.0` automatically satisfied when `p_HAC_1sided < 0.025`).
  2. Pin `ΔMDD` algebraically: `|MDD_treat| − |MDD_base| ≤ 0.01` (1 pp).
  3. **Promote §4 placebo checks into §2 Pass Rules:** require `ΔLogG_treat > 95th percentile` of the matched placebo distribution (or paired one-sided `p < 0.05` vs placebo mean) in Discovery 2013–2021.
  4. Fix `NearLimit50` to use **Common Random Numbers (CRN)** — deterministically hash `(date, symbol, side, seed)` to `[0, 1)` instead of a sequential RNG — and average over `K = 5` seeds in Rule 5.
  5. For Rule 4, either include `Full 2022–2024` (at minimum requiring `ΔLogG ≥ 0` or explicitly documenting the ex-ante economic reason why `ex-BSE` and `ex-ep` supersede `Full`, while flagging P3's already-known `−0.47 pp` Full figure transparently in the pre-registration). Also specify that `ex-2015` (Rule 2) drops 2015 daily differences `d_t` from the paired series and **resets HAC/bootstrap blocks across the 2014-12 / 2016-01 seam**.

#### 6. [BLOCKING] `exec_v2.py` stale-exit bug on 2013–2021 suspensions (`千股停牌`) and `load_truncated_panel` warm-up requirement
- **Evidence:**
  1. Look at `common/exec_v2.py` lines 947–950:
     ```python
     mark = a["close"][i].astype(np.float64) * a["factor"][i].astype(np.float64)
     good = np.isfinite(mark)
     last[good] = mark[good]
     seen[good] = i
     ```
     And look at `data/hist_oos/build_hist.py` lines 68–88: QDC-suspended rows that had minute bars keep a **finite `close`** with `volume = amount = 0`, whereas suspended stocks with *no* minute bar are absent (`NaN` close).
     - Consequence: `seen[sym]` **keeps advancing every day** on zero-volume rows (never triggering `stale_days = 60`), while omitted-row suspensions **do** trigger a permanent **−50% write-off** at day 60!
     - In 2022–2024 this barely mattered (2 delistings). In **2015–2016**, hundreds of healthy A-shares suspended for >60 trading days during the `千股停牌` wave and M&A restructurings and later resumed! Arbitrarily hitting omitted-row suspensions with −50% while sparing zero-volume rows (or hitting non-delisted 2015 halts with −50% at all) can distort 2015 P&L and MDD asymmetrically across variants.
  2. In `l7/diag/data_loader.py` lines 166–184, `st_proxy` uses a 60-day lookback and `ipo_pre_2020` uses `first_day_id == 0`. If the discovery script calls `load_truncated_panel(start_date=2013-01-01)` directly instead of loading from `2011-01-04` and trimming, 2013-Q1 loses `st_proxy` warm-up and any stock halted on `2013-01-04` gets falsely tagged `ipo_age_days = 0` upon resumption!
- **Concrete fix:**
  1. Update `seen` tracking (or audit `panel_2011_2021` suspension representation first — no return peeking!) so `seen` updates only on **tradable** rows (`amount > 0 & isfinite(mark)`), **AND** distinguish true delistings/permanent vanishings from temporary >60d suspensions in 2013–2021 (or run a mandatory `stale_haircut = 0%` vs `−50%` sensitivity on 2013–2021, noting that `ex-2015` already checks sensitivity to 2015 halts).
  2. Mandate loading `panel_2011_2021.parquet` from `2011-01-04` through `load_truncated_panel` before trimming the ledger window to `2013-01-01..2021-12-31`.

---

### Major Issues (should fix for credible inference)

#### 7. [MAJOR] Spurious-pass confounds: P1 low-vol/cash-drag tilts and P3 micro-cap size-beta timing are not isolated by the current controls
- **Evidence:**
  1. **P1 low-vol / IVOL culling:** A 2–3% stop triggers 2×–4× more often on high-volatility stocks than low-volatility stocks, selectively purging high-IVOL names from Module B while letting low-vol names persist for months. Because low-IVOL strongly outperformed in 2013–2021 A-shares, P1 can beat a *uniform-random* placebo purely via an unintended low-vol tilt.
  2. **P1 crisis cash drag:** Holding overlay-freed proceeds in 0%-return cash until the next `h = 5` rebalance dynamically cuts equity beta during 2015/2018/2022 selloffs.
  3. **P3 micro-cap factor timing:** `AUDIT.md` A4.3 shows `StdB` holds **26.56%** weight in bottom `amt20` decile `D1`. Excluding `D1` is a massive short-micro-cap bet (`Large/Mid − MicroCap`). Matching the P3 placebo on `vol20` tercile does **not** control for size! Over 2013–2021, `MicroCap` boomed in 2013–2016 and crashed in 2017–2020 — so P3's raw paired return is heavily confounded by size-factor regime timing.
- **Concrete fix:**
  1. For P1 placebo, match force-sells on **(a) entry-age cohort** (Rule 2 sells matched to `age = 3` holdings) and **(b) `vol20` tercile** (Rule 1 sells matched within `vol20` tercile), using **pre-limit-block attempted counts** so both overlay and placebo face identical `EXEC_v2` sell-block mechanics.
  2. Add a **factor-adjusted alpha table** in §5 regressing daily paired `d_t` on `(Mkt_RF, EW_MicroCap_Q1 - EW_Universe, CSI1000 - CSI300, Vol20_Q5 - Vol20_Q1)` and reporting HAC-t of the intercept `α` alongside raw `d_t`, plus mean/p95 `cash_frac` and portfolio beta for every variant.
  3. Add a **fully-invested / next-open-refill sensitivity** for P1 in §3 (redeploying overlay proceeds at `open(d+1)` into the next eligible top-ranked stock) to separate exit-timing alpha from `h = 5` cash-holding drag.

#### 8. [MAJOR] `hist_oos` data-regime boundaries (`2018-08-20` SH close, `2020-01-01` official-to-minute open) and missing 2013–2021 `VWAP5` lens
- **Evidence:**
  1. `hist_oos/README.md` documents **two** microstructure transitions inside 2013–2021: (a) `2018-08-20`, when SH switched from 1-min VWAP close to closing call auction; and (b) `2020-01-01`, when `panel_2011_2021` switches from official QDC daily OHLC (09:25 auction open) to minute-derived OHLC (first continuous trade open).
  2. §0 runs `VWAP5` only on 2022–2024. If P1 doubles or triples turnover (paying `+8 to +18 bp/side` open-to-VWAP5 slippage on low-amount names per `AUDIT.md` A4.1), omitting `VWAP5` on 2013–2021 leaves open-auction slippage untested on the discovery span.
- **Concrete fix:**
  1. Add mandatory diagnostic splits in §5 for **SH vs SZ** and **pre-2018-08-20 vs post-2018-08-20** (and **2013–2019 QDC vs 2020–2021 minute**) to confirm no primary's edge is an artefact of the hybrid data boundary.
  2. Pre-build a lightweight `m5_vwap_2013_2021.parquet` cache once locally (from existing `data_quark/minute/{2013..2020}` + `2021.parquet`, without computing any returns) and mirror it to `QUANT_DATA_ROOT` so `VWAP5` runs on **both** spans — OR explicitly document the omission on 2013–2021 as a known limitation and check sensitivity to a conservative `+10 bp/side` extra slippage stress on P1 in 2013–2021.

#### 9. [MAJOR] Definition mismatches & ambiguities across P3, §3 Secondary Surface, and `DR11-LiqBal`
- **Evidence:**
  1. **`amt20` definition mismatch:** `exec_v2.py` lines 376–403 computes `amt_decile` using `size_proxy` (falling back to 20d mean `amount`) ranked across all rows with `amount > 0`, whereas §1 P3 specifies *"causal 20-day mean amount at t, computed within the day's eligible universe"* (`bars >= 200 & amount > 0`).
  2. **Secondary surface ambiguity:** §3 does not state whether the 6 break-even variants (`3 arming levels × 2 exit sizes`) run on top of Rule 1+2, Rule 1 only, or standalone; nor whether "MFE > 0 at the close" uses `high(d)` checked at `close(d)` (arming from `d+1` onward — causal) vs same-day arming+stopping (look-ahead!). Also, for **half-exit (50%)**, A-share 100-share lot rounding prevents halving 100-share positions (`~10k RMB` in stocks `>50 RMB`).
  3. **`DR11-LiqBal` parameters unspecified:** §3 references `DR11-LiqBal` without locking `tercile_caps` (and whether `DR11-LiqBal` is inside or outside the Romano–Wolf secondary family count `M_sec`).
- **Concrete fix:**
  1. Pin P3 to a single exact formula (preferably matching `exec_v2.py`'s `amt_decile` or explicitly overriding it to rank `rolling_mean(amount, 20)` over `eligible` rows only) and assert consistency across both spans.
  2. Enumerate the **exact** secondary spec table with fixed IDs and total `M_sec` in `v0.2` before running. For break-even, specify causal end-of-day arming (`max_{k=t+1..d} high_adj(k) - entry_adj >= a * R` evaluated at `close(d)` → break-even stop active from `d+1` onward), specify base rule (Rule 1 + break-even, no Rule 2, or both), and define half-exit lot rounding (`sell_lots = floor(held_lots / 2)`; if `held_lots == 1`, either sell 100% or hold — pick one!).
  3. Explicitly write out `DR11-LiqBal`'s `tercile_caps` (e.g., `(34, 33, 33)` on `size_group`).

---

### Minor Issues

#### 10. [MINOR] Power asymmetry on 2022–2024 replication (`t > 1.5` on ~2.75y `ex-ep`) and `L1_expanding_M` backward-OOS caveat
- **Evidence:** On `ex-2024-09..11` (~2.75 years), `t > 1.5` requires realized `IR > 0.90`. Even a genuine `IR = 0.80` improvement has only ~43% probability of clearing `t > 1.5` on 2.75 years. Meanwhile, note that while 2013–2021 `L1_expanding_M` predictions are strictly walk-forward, the 89-feature set and model hyperparameters were selected on 2020–2024 — this does not leak into the *paired* overlay/filter increments, but should be stated accurately in §0 (as "out-of-time backwards discovery for incremental rules" rather than fully blind baseline OOS).
- **Concrete fix:** Acknowledge the backward-OOS feature-selection caveat in one sentence in §0; verify whether `t > 1.5` on `ex-ep` is intentionally strict (acceptable as a high-bar replication gate, just be aware of the ~40–50% power on moderate IRs).

#### 11. [MINOR] Intraday stop secondary variant (§3) lacks intraday limit-down block & stop slippage
- **Evidence:** §3 specifies *"filled at min(S, open) on gap-through, from t+2"*, omitting both stop slippage (1 tick below fill, as in `common/exits.py` line 61/307) and intraday limit-down lock realism (if `S ≤ lim_dn(d)` or `close(d) == lim_dn(d)` with `high(d) == low(d)`, a real stop cannot fill at `S`).
- **Concrete fix:** Match `common/exits.py`'s 1-tick stop slippage and block intraday fills when `S ≤ lim_dn(d)` and `close(d) == lim_dn(d)` (carrying to `open(d+1)`).

---

## Direct Answers to §6 Open Questions

1. **Q1 — Close-confirmed vs intraday trigger as primary?**
   - **Keep close-confirmed (`close(d) < S` → sell `open(d+1)`) as primary.** On daily OHLC bars, intraday triggers suffer from unobservable OHLC path order, unmodelable intraday limit-down locks, and optimistic fill-price fiction; close-confirmed guarantees T+1 compliance and zero look-ahead with `low(t+1)`. Keep intraday trigger in §3 (with Item 11's limit-down/slippage fixes), and explicitly note that next-open execution introduces an overnight gap relative to Z哥's 14:55 close exit.

2. **Q2 — Transferring B1 exits to unconditional ranker picks vs restricting to B1-like pullbacks?**
   - **Keep P1 unconditional on all Module B picks in this study**, but frame the hypothesis precisely as *"testing whether Z哥's exit discipline transfers to the production L1 Module B ranker"*, **not** as a falsification test of Z哥's B1 exit rule on true B1 setups. Restricting inside Module B (~6 new entries/week) would shrink treated N to ~1/week (zero power) and import an unvalidated/flawed I060 definition (`ZGE_INSIGHTS_v0.2_addendum.md` §4). Add a **descriptive trade-level subgroup diagnostic** in §5 splitting P1's effect on B1-like entries vs non-B1 entries so you can diagnose setup mismatch without adding multiplicity.

3. **Q3 — `m = 3` Holm grouping vs separate families for I057 and I061?**
   - **Keep `m = 3` as a single study-level family.** All three primaries share the same discovery dataset, baseline book, pre-registration, and 2025 promotion decision; splitting families would arbitrarily relax FWER. Instead, fix the incompatible `MDE80 IR > 1.0` cutoff (Item 4) rather than gaming `m`.

4. **Q4 — Overlay-only-on-new-entries choice?**
   - **Not OK as written.** `run_exec_v2_ledger` starts from 100% cash, so there are no pre-existing holdings on day 1 — making all 100 initial picks "new entries" and causing a ~50% cash liquidation shock on day 4. Conversely, applying it only to post-start entries after a warm-up dilutes Year-1 coverage (StdB turns over only ~2.86×/yr). **Fix:** run a 60-trading-day warm-up for both Baseline and Overlay before scoring (or exclude the initial 20–60d burn-in window from test statistics; see Item 3.4).

---

## Colab / Kaggle CPU Feasibility Assessment

- **Overall verdict:** **Feasible (~25–60 min on Colab 2-vCPU; ~15–30 min on Kaggle 4-vCPU)** *if and only if* the engineering constraints below are pinned in `v0.2`:
  1. **Pin placebo draw count `K` in §4:** Currently unspecified. One 9-year (2,185-day) pure-Python `run_exec_v2_ledger` pass takes ~3–5 s on a Colab vCPU (longer under high-churn P1). With `K = 200` draws × 4 controls on 2013–2021 (~800 runs ≈ 25–35 min on 2 vCPUs) + 600 short MDE runs (~5 min) + ~120 primary/secondary/lens runs (~6–8 min), total wall time is ~40–50 min. If `K = 1,000` were chosen, Colab would hit 3–4 hours and risk session timeouts.
  2. **RAM & worker cap (OOM risk on Colab 12.7 GB):** Dense `(2675, ~4500)` arrays total ~1.5 GB (~3–4 GB peak RSS during Polars load). Spawning `>2` `ProcessPoolExecutor` workers without copy-on-write (`fork`) sharing will OOM Colab. Cap workers to `≤2` on Colab (`≤4` on Kaggle), drop `x_raw_2011_2021.npy` from loads (never needed here), and force `record_trades=False, record_attribution=False` inside all MDE/placebo runs.
  3. **Input mirror completeness & `disk_check()`:** Explicitly list the exact pre-built parquets required under `QUANT_DATA_ROOT` (`panel_2011_2021.parquet`, `L1_expanding_M` 2013–2021 & 2022–2024 predictions, 2022–2024 `m5_vwap` cache, benchmarks) so Colab never touches multi-GB raw 1-min parquets. Verify `research_reframe.dataset.disk_check()` (called every 50 days in `exec_v2.py` line 1040) runs cleanly on Linux `/content` without false-tripping.
  4. **Checkpointing:** Write per-spec and per-placebo-chunk parquet/JSON checkpoints to the CLI out dir so a Colab disconnect loses at most a few minutes of work.

# Independent Quant-Research Review: L7 Module D Design (`L7_DIAG_DESIGN_v0.1.md`)

- **Reviewed document:** `D:\quant\research_reframe\l7_design\L7_DIAG_DESIGN_v0.1.md`
- **Rating:** **Major Revision**
- **Summary verdict:** Module D asks the single most important question in the L7 program ("where does `~0.11` rank IC go on the way to `~0` ex-BSE net P&L?"), and pausing neural Stage 2 to run descriptive accounting first is the right discipline. However, the v0.1 specification has **three blocking flaws** that must be fixed before execution: (1) an active **2025 test-set contamination bug** in D3 and Dec-2024 precomputed `hold_resid5` labels (plus wildcard file loading and non-PIT metadata risk), (2) a **non-telescoping D1 waterfall** that mixes VWAP fills back into an open-fill ledger and omits several major loss channels (halt-survivorship/sell-blocks, volatility drag, single-cohort phase luck, ~4–5% idle cash drag from `decision_v3`'s no-backfill loop, and 672 vs 720 day alignment), and (3) a **biased shuffled-score null** whose independent daily shuffling destroys score persistence (inflating null turnover/costs ~50%) and mismatches segment/cost composition. D4's Lorenz/"% of P&L" metrics and D3's break-even formula also need mathematical correction.

---

## Direct Answers to the Design Doc's Reviewer Questions

1. **Q1 — Is the waterfall ordering right, and is any loss channel missing?**
   **No — the ordering breaks at Step 4→5, and multiple material loss channels are missing or conflated.** Specifically:
   - **Ordering break:** Step 4 switches fills to VWAP / 30m-VWAP, but Step 5/6 (`decision_v3`) executes at `t+1 open` (`decision_v3.py:350,474`). Step 4 therefore cannot sit inline ahead of Step 5; it must be a parallel execution-price audit (see **F2**).
   - **Missing/conflated channels:** (i) rank-to-return non-linearity between `cross_rank(hold_resid5)` and raw `hold_resid5` (**F4a**); (ii) **halt-conditioning / `suspect_action` survivorship** in `dataset.py:115` and one-price limit-down **sell-blocks** (**F4b**); (iii) decomposition of Step 5's black box into staggered sleeves vs **single-cohort phase luck**, **`2N` rank buffer**, **lot rounding / `>200 RMB` skipping / ~4–5% idle cash drag from no rank-51+ backfill** (`decision_v3.py:871,947-955`), and **48 missing-signal days** (`672` vs `720`) (**F4c**); (iv) explicit **EW-universe benchmark drift** separating excess return from raw return (**F2**); and (v) **volatility / compounding drag** (`0.5 σ² ≈ 3.6–5.4 pp/yr`), which is why `V4 ex-2024-09..11` has positive Sharpe (`+0.080`) yet negative CAGR (`-1.45%`) (**F2**).

2. **Q2 — Is the shuffled-score null sufficient to separate mechanical P&L from signal?**
   **No.** Uniform within-day shuffling fails on two independent grounds (**F3**):
   - **Persistence/turnover distortion:** Independent daily shuffles collapse `2N=100` buffer retention from ~30% (`2,007` retentions, mean hold `7.53d`, `31.88x` TO in V0) down to `~100/5000 = 2%` (mean hold `~5d`, `~48x` TO), artificially penalizing the null's net P&L by ~50% extra costs (the exact artifact already observed in `l7/alloc/REPORT.md:83`, where shuffled-μ turnover jumped `7.2×`).
   - **Segment/cost composition mismatch:** Uniform shuffling draws an average A-share stock (`~30 bp` RT), whereas `C1_POS` Top-50 tilts heavily into low-liquidity/low-price/BSE names (`Corr(sg0)=0.89–0.94`, `43.73 bp` RT). Replace with a **segment-stratified, persistence-preserving null** plus a **ledger-matched `sg0`** (not daily-EW `sg0` minus membership-turnover fees).

3. **Q3 — Does anything here risk tuning on the validation years in a way that contaminates the later one-shot test?**
   **Yes — both directly (data leakage) and indirectly (validation exhaustion).**
   - **Direct 2025 leakage (blocking):** In D3 (`k=0..20, H=20`), signals from Nov–Dec 2024 require prices up to **40 trading days into 2025**; even precomputed `hold_resid5` on the last 6 trading days of Dec 2024 (`label_end > max_day_id(2024)`) already contains Jan 2025 opens if read from a panel built past 2024! Additionally, `fold*_POS.parquet` is an unsafe wildcard, and non-PIT `ST`/IPO metadata would leak post-2024 states (**F1**).
   - **Indirect contamination (validation exhaustion):** Inspecting full `2022–2024` (destroying `2024`'s prior pseudo-OOS status) across D1–D4 to choose the next architecture/cutoffs means any resulting change will be optimistically biased if later re-validated on `2022–2024`, risking a false promotion to the single 2025+ one-shot test (**F8**).

---

## Numbered Findings and Concrete Fixes

### Blocking Findings (Must Fix Before Running)

#### F1. Active 2025 Test-Set Contamination Risks (D3 Horizons, Precomputed `hold_resid5`, Wildcard Glob, Non-PIT Metadata)
- **Issue:**
  1. `L7_DIAG_DESIGN_v0.1.md:12,48` evaluates `2022–2024` predictions over `hold_resid5` and D3 windows up to `k = 20, H = 20` (requiring `adj_open[t + k + H + 1]`, up to **41 trading days** after the signal date). For predictions in Nov–Dec 2024, this reaches well into **Q1 2025**. Even for `H = 5`, if `panel.parquet` was generated across `2020–2026` (`dataset.py:126`), its precomputed `hold_resid5` column on the final 6 trading days of Dec 2024 (`label_end > max_day_id(2024)`) already embeds Jan 2025 open prices!
  2. Line 12 specifies `l5/img/results/predictions/fold*_POS.parquet`. A wildcard risks matching a future `fold2026_POS.parquet`.
  3. D2 requests `ST status` and `days since IPO` (`L7_DIAG_DESIGN_v0.1.md:38-39`), neither of which is in `dataset.py`. Reading a current (2025/2026) static ST or delisting table would leak future distress into 2022–2024.
- **Concrete Fix:**
  1. Load ONLY explicitly named prediction files `fold{2023,2024,2025}_POS.parquet` (matching `l7/e/REPORT.md:4`) and immediately `assert max(date) <= dt.date(2024, 12, 31)` on predictions, daily panel, minute bars, corporate-action factors, and every metadata table **before** any join or forward-shift.
  2. Recompute all forward returns (`hold_exec5`, D3 `k/H` returns) strictly from the `<= 2024-12-31` truncated panel, so any forward window crossing `2024-12-31` is naturally `NULL` (equivalently assert `signal_day_id + k + H + 1 <= max_day_id(2024-12-31)`).
  3. Require strict PIT (`date <= 2024-12-31`) sources for `ST` and `IPO` date. If PIT ST history is unavailable, use a strictly causal price-limit proxy (e.g., trailing observed ±5% limit-band behavior on main-board names) or mark `ST` as unavailable rather than using a static post-2024 list.

#### F2. Non-Telescoping D1 Waterfall (Step 4 Breaks Open-Fill Continuity; Missing Benchmark Drift, Calendar Alignment, and Volatility Drag)
- **Issue:**
  1. **Step 4→5 reversal:** Step 4 shifts fills from `t+1 open` to `t+1 VWAP` / `first-30m VWAP`, while Step 5/6 runs `decision_v3`, which fills at **`t+1 open`** (`decision_v3.py:350,474`). Placing Step 4 inline breaks additivity: whatever slippage Step 4 subtracts gets silently added back at Step 5. Also, changing entry to VWAP without specifying whether exit (`t+6`) is also VWAP mixes an asymmetric entry-gap shift with a return window.
  2. **Excess-to-Raw discontinuity:** Steps 1–3 measure **excess return over the EW all-A-share universe**, whereas `decision_v3` (Steps 5–6) outputs **raw NAV returns**. There is no explicit waterfall step adding back the EW universe return (`+ EW universe mean`).
  3. **672 vs 720 day mismatch:** `C1_POS` has `672` signal days while the ledger runs `720` trading days (`l7/e/REPORT.md:4`). Steps 0–3 average over 672 signal days; Steps 5–7 average over 720 ledger days (including 48 days with empty `ranking` where `decision_v3` skips reviews and carries prior holdings).
  4. **Arithmetic bp/day vs Headline CAGR (Volatility Drag):** D1 reports daily-mean bp (arithmetic), but the problem statement ("Why") cites geometric CAGRs (`+25.0%`, `-7.6%`, `-1.5%`). With annualized vol of `26.7%–32.9%` (`l7/alloc/REPORT.md:148-151`), volatility drag `≈ 0.5 σ²` is **`3.6–5.4 pp/yr` (`14–21 bp/day` equivalent)** — e.g., `V4 ex-2024-09..11` has **positive** arithmetic mean (`Sharpe = +0.080` → `+2.14%/yr`) yet **negative** CAGR (`-1.45%/yr`). Without a compounding/vol-drag line, the waterfall will never reconcile to the headline numbers.
- **Concrete Fix:**
  1. **Move Step 4 out of the inline ledger waterfall** into a parallel **D1b Execution-Price Audit** (comparing `t+1 open → t+6 open`, `t+1 30m-VWAP → t+6 30m-VWAP`, `t+1 VWAP → t+6 VWAP`, plus entry-only `open → 30m-VWAP` adverse selection, explicitly audited against `decision_v3`'s tick-spread+impact model to avoid double-counting).
  2. Keep the main D1 waterfall strictly on `open-to-open` through Step 6, using **exact telescoping identities** on the same calendar (explicitly showing the 48 missing-signal days' contribution), adding an explicit **Benchmark Drift step (`Excess → Raw`)**, and closing with an explicit **Compounding / Volatility-Drag bridge (`Arithmetic Ann → Geometric CAGR`)** that reproduces V0 (`+25.00%`, `-7.58%`) and V4 (`+27.70%`, `-1.45%`) to `< 0.1 pp` (see Revised Waterfall Schema at end).

#### F3. Flawed Shuffled-Score Null and Underspecified "Cost-Matched `sg0`"
- **Issue:**
  1. **Turnover/buffer bias under independent daily shuffling:** Real `C1_POS` scores persist across review dates (`2,007` buffer retentions in V0 → mean hold `7.53d`, `31.88x` TO; `l7/e/REPORT.md:45`). Permuting scores independently each day reduces the chance a held stock lands in Top-100 on the next review to `~100/5000 = 2%`, collapsing buffer retentions, shrinking mean hold to `~5.0d`, and inflating null turnover/costs by ~50% (mirroring the `783.7%` vs `108.6%` turnover explosion in `l7/alloc/REPORT.md:83`).
  2. **Segment/cost mismatch:** Uniform shuffling samples an average A-share stock, missing `C1_POS`'s heavy tilt to low-liquidity/low-price/BSE stocks (`Corr(sg0) ≈ 0.90`, weighted RT cost `43.73 bp`, `750` BSE orders in V0). Comparing real `C1_POS` to a uniform shuffle therefore conflates signal alpha with segment drift, segment feasibility, and segment cost.
  3. **Daily-EW `sg0` rebalancing bias:** Charging daily-EW `sg0` only its "membership turnover × cost" leaves intact the **daily weight-rebalancing bonus** (free harvesting of A-share 1-day reversal inside `sg0`), which likely inflates `sg0`'s reported `+33.30%` in 2023 (`l7/alloc/REPORT.md:39`). Conversely, charging full daily weight-rebalancing fees would make daily-EW `sg0` artificially expensive.
- **Concrete Fix:**
  1. Replace the single shuffled null with **two targeted nulls**:
     - **Null A (Uniform within-day shuffle, `B ≥ 200`):** Used ONLY for Steps 2–3 and buffer-free gross Step 5a to bound pure sampling noise and universe-average feasibility effects.
     - **Null B (Segment-stratified, persistence-preserving null, `B ≥ 100` for full ledger):** Permute stock IDs **once per fold/year within `(board × size_group)` strata** (or apply a stationary circular time-shift / block permutation of symbol identities within strata) so the null preserves `C1_POS`'s exact **score autocorrelation, buffer-retention rate, turnover, segment mix, and RT cost**, while breaking cross-sectional alignment with future returns. Assert that Null B's mean turnover and mean RT bps match `C1_POS` within `±15%`.
  2. Define **ledger-matched `sg0`**: run `sg0` through the **exact same `decision_v3` V0/V4 ledger** (e.g., averaging ≥50 random 50-stock draws from `sg0` with H5/H10 review, 2N retention or fixed H-day hold, 100/200-share lots, and P0-1 tick costs), alongside a buy-and-hold-within-H-days all-`sg0` index charged H-day rebalancing costs.

---

### Major Findings

#### F4. Missing and Conflated Loss Channels Between Step 0 and Step 5
- **Issue:**
  - **(a) Rank-to-return non-linearity (Step 0→1):** `C1_POS` is trained via L2 on `cross_rank(hold_resid5) ∈ [-0.5, 0.5]` (`l7/e/REPORT.md:73`), which strips return magnitude. Rank IC (`~0.11`) can be high while Top-50 return is weak if return magnitudes are skewed toward extreme losers or high-vol tails.
  - **(b) Label halt-conditioning survivorship & sell-blocks (Step 3→5):** `dataset.py:115` requires `h+1` contiguous trading days and zero `suspect_action` over `[t+1, t+6]`. Any stock bought at `t+1` open that subsequently halts, delists, or gaps past `suspect_action` is **dropped as `NULL`** from Steps 0–3, whereas `decision_v3` carries it through the halt and absorbs the resumption gap (plus `78` one-price limit-down blocked sells in V0 and `40` in V4; `l7/e/REPORT.md:45,49`).
  - **(c) Step 5 is a 4-way black box:** Jumping from daily overlapping Top-50 to cost-free `decision_v3` V0/V4 conflates four distinct mechanisms:
    1. **Staggered sleeves (`structure='sleeves'`) vs single-cohort phase luck (`structure='single'`):** Look at `l7/e/REPORT.md:15-16,35-36` — `V4` (`H=10`, single cohort) jumped `+18.5 pp` **gross** over `V0` in 2022 (`+28.33%` vs `+9.83%`) yet lost `-7.1 pp` **gross** in 2023 (`+5.38%` vs `+12.50%`). Single-cohort H5/H10 rebalancing carries massive calendar phase variance.
    2. **`2N` rank buffer (`buffer=True`):** Retaining ranks 51–100 stretches mean hold from `5d → 7.53d` (V0) and `10d → 13.00d` (V4), altering gross alpha independently of costs.
    3. **Lot rounding, `>200 RMB` exclusion, weight drift, and NO rank-51+ backfill in `decision_v3.py`:** Look at `decision_v3.py:871,947-955` — `candidates = ranking[:effective_n]` ONLY tries ranks 1–50, and splits `cash / empty_slots`. Whenever any Top-50 name is buy-blocked (`34` in V0) or fails 100/200-share lot rounding (`40` skips in V0, e.g., any stock `>200 RMB` or STAR `>100 RMB` on a `20k RMB` ticket), **no rank-51+ substitute is bought and the ticket sits in idle cash!** Indeed, `l7/e/REPORT.md:94,99` shows steady-state exposure at `e_t = 1.00` is only **`0.947–0.962`** (~4–5% chronic uninvested cash drag). Furthermore, `floor(ticket/open/100)*100` systematically underweights higher-priced stocks while giving sub-5 RMB stocks full weight (and maximum tick-spread cost).
    4. **Missing-signal calendar gaps (`48/720` days):** When `signals.get(prior, [])` is empty (`decision_v3.py:290,681`), `review` is suppressed, delaying scheduled rebalances by `H` days.
- **Concrete Fix:**
  - Add **Step 0b**: Pearson IC (`score` vs raw `hold_resid5`) and cross-sectional `std(hold_resid5)` to separate rank accuracy from return dispersion/non-linearity.
  - Add **Step 3b (Unconditional Realizable Exit Return)**: hold buyable `t+1` entries to their first tradable non-limit-down open `≥ t+6` (matching `decision_v3` sell-blocks/halt-carry), isolating label survivorship + sell-block loss.
  - Split Step 5 into **5a** (staggered `H`-sleeves, no buffer, continuous weights, cost-free), **5b** (`single`-cohort mean & min–max across all `H` start phases `p = 0..H-1`, reporting the realized V0/V4 phase z-score/percentile!), **5c** (+ `2N` rank buffer, cost-free), and **5d** (+ discrete lots, `1M RMB` capital, no-backfill cash drag, and missing-signal gaps = exact cost-free `decision_v3`).

#### F5. Mathematically Ill-Defined D4 Concentration Metrics and Circular Null
- **Issue:**
  1. **Signed returns break Lorenz curves & "% of total P&L":** Standard Lorenz curves require non-negative inputs. Net P&L is signed, and on `ex-2024-09..11` total net P&L is **negative** (`-7.58%` V0, `-1.45%` V4). Dividing top-1% daily P&L by a near-zero or negative denominator produces meaningless ratios (`±500%` or sign flips). Even for a healthy Sharpe `0.8` equity book over 720 days, the top 7 days naturally exceed `50–100%` of cumulative net return because up and down days cancel.
  2. **Circular block-bootstrap null:** Block-bootstrapping the *observed* return series embeds the very Sept–Nov 2024 BSE spike into the null distribution, destroying power to detect whether it is unusual; conversely, a constant-vol Gaussian bootstrap lacks market-wide volatility clustering (such as China's Sept 24, 2024 stimulus rally) and flags every equity strategy as "unusually concentrated."
  3. **Raw vs Excess conflation:** Measuring concentration only on raw net P&L mixes market-wide tail days (Sept 2024 policy rally) with idiosyncratic alpha episodes (Oct–Nov 2024 BSE surge).
- **Concrete Fix:**
  1. Run D4 on **both raw net returns and excess returns** (vs EW universe and vs ledger-matched `sg0`).
  2. Replace Lorenz / "% of total P&L" with **sign-safe concentration metrics**:
     - **Leave-top-`k`-out Net Ann & Sharpe** for `k ∈ {1, 5, 10, 20}` best days, best months, and best stocks (plus top contiguous 20-day episode).
     - **Separate positive/negative tail Gini** and **L1-normalized top-1% share** (`∑_{top 1%} r_i / ∑ |r_i|`).
     - Explicit attribution table of the top-10 days and top-10 stocks (date/symbol, board, RMB & bp contribution).
  3. Compare against **two non-circular nulls**: (a) the exact same concentration metrics on **ledger-matched `sg0`** and the **EW universe** over the same 2022–2024 dates (controls for China-market fat tails), and (b) a **stationary bootstrap of a de-spiked / trimmed-tail or GARCH(1,1)-t constant-Sharpe series** calibrated to full-sample volatility and Sharpe.

#### F6. Flawed Break-Even Horizon Formula, Under-Lagged HAC, and Redundant Surface in D3
- **Issue:**
  1. **Incorrect break-even formula (`L7_DIAG_DESIGN_v0.1.md:50`):** `cost per round trip ÷ excess per day` assumes constant daily excess return. When alpha decays with age `k`, extending `H` dilutes average daily return; a trade breaks even iff `max_H ∑_{k=1}^H α(k) > c_RT`, and the optimal horizon maximizes net daily return `(∑_{k=1}^H α(k) - c_RT) / H`.
  2. **HAC lag mismatch:** Previous reports used `HAC6` (appropriate for `H=5`). Applying fixed `HAC6` to overlapping `H=10` or `H=20` returns will severely understate SEs and inflate t-stats.
  3. **Differential survivorship across `H`:** Requiring contiguous non-halted days over `H=20` drops far more stocks than `H=1` or `H=5`, biasing longer horizons upward if halted names perform poorly.
  4. **315-cell redundancy:** `(k = 0..20) × (H ∈ {1,3,5,10,20}) × (N ∈ {20,50,100})` is 315 overlapping cells whose information is already captured more cleanly by the 1-day marginal decay curve.
- **Concrete Fix:**
  1. Anchor D3 on the **non-overlapping 1-day marginal forward excess return `α_N(k)`** (`open[t+k+1]/open[t+k] - 1` minus universe mean, for `k = 1..20`, using unconditional halt-carried returns alongside valid-only returns) and **marginal daily IC `IC(k)`**, plus **score autocorrelation & Top-N retention overlap at lag `k = 1..20`**.
  2. Compute exact cumulative gross and net daily return `(∑_{k=1}^H α_N(k) - c_RT(N)) / H` as a function of `H = 1..20` using Top-N's actual segment-accurate `c_RT(N)`, and define half-life from `α_N(k)` directly.
  3. Whenever overlapping `H`-day returns are tested, set Newey–West bandwidth `L ≥ max(H + 1, ceil(1.5 * H))`.

#### F7. Step 7 Factor Attribution Is Collinear and Prematurely Assumes Negative Small-Cap Beta Drag
- **Issue:**
  1. `L7_DIAG_DESIGN_v0.1.md:31` regresses raw return on `β·sg0 + β·market + residual` to test *"why 'positive excess' can still mean 'negative P&L': the book's beta to small caps."*
  2. First, `sg0` and `market` are strongly collinear (`market` is not even defined — cap-weighted CSI 300/All-A vs EW universe?), so individual `β·sg0` and `β·market` contributions are non-unique and sensitive to specification.
  3. Second, `dataset.py:82,86` defines `size_group` (`sg0`) by **20-day mean RMB trading amount (liquidity)**, NOT market capitalization. Calling `sg0` "small caps" without noting it is a **low-liquidity** tercile risks misdiagnosing a liquidity bet as a pure market-cap bet.
  4. Third, **existing reports already contradict the hypothesis that small-cap beta caused negative P&L in 2022–2023!** Compare `l7/alloc/REPORT.md:38-39` with `l7/e/REPORT.md:15-16,35-36`:
     - **2022:** `sg0 = +6.76%`, `1/N (SW-L1) = -24.96%`, `V0` Gross `+9.83%` / Net `-4.16%`, `V4` Gross `+28.33%` / Net `+18.48%`.
     - **2023:** `sg0 = +33.30%`, `1/N (SW-L1) = -13.39%`, **`V0` Gross `+12.50%` / Net `+0.06%`**, **`V4` Gross `+5.38%` / Net `-0.85%`**.
     In 2023, `sg0` surged `+33.30%` while `V0`/`V4` **gross** trailed `sg0` by `21–28 pp`! Hedging `sg0` (Module H) would have made 2023 dramatically *worse*, unless most of `sg0`'s `+33.30%` is an artifact of uncosted daily-EW rebalancing!
- **Concrete Fix:**
  1. Orthogonalize the Step 7 factor model explicitly: `r_book = α + β_mkt · r_mkt + β_liq · (r_sg0_ledger - r_mkt) + β_bse · r_bse_perp + ε`, using clearly defined executable benchmarks (e.g., cap-weighted A-share / CSI 500 or CSI 1000 proxy for `r_mkt`, and **ledger-matched `sg0`** from F3 for `r_sg0_ledger`).
  2. Report annualized `α` (both gross and net) **separately by year (2022, 2023, 2024, ex-2024-09..11)** so you immediately see whether hedging actually yields positive net alpha, or whether `C1_POS` has *negative* alpha vs `sg0` in 2023 even before fees.

#### F8. Validation-Set Exhaustion and Multi-Channel Decision Governance
- **Issue:**
  1. In Module E (`l7/e/REPORT.md:9`), `2022–2023` was the selection window and `2024` was held as pseudo-OOS. Module D examines all three years (`2022–2024`), plus `ex-BSE`, `ex-2024-09..11`, 5-way segment cuts (D2), and a decay surface (D3), and feeds directly into choosing the next design (`L7_DIAG_DESIGN_v0.1.md:63-70`). While touching zero `≥ 2025-01-01` data preserves strict test-set isolation, **2022–2024 becomes completely exhausted for exploratory selection** once Module D runs. If a subsequent fix is tuned to Module D's findings and then judged on 2022–2024, post-selection bias will inflate 2022–2024 metrics and risk burning the single 2025+ one-shot test on an overfit fix.
  2. The decision table (`lines 64–70`) assumes a single dominant loss channel ("If the biggest loss is…"). In practice, A-share IC-to-P&L decay is usually **multi-channel** (e.g., short-side asymmetry + cost drag + micro-cap/BSE tilt + lot/cash drag). Fixing only the #1 bar can still leave net P&L negative.
- **Concrete Fix:**
  1. **Governance guardrails:** Explicitly declare in the Module D report that:
     - Module D selects only a **coarse structural hypothesis** (from the 5 branches), NEVER fine-grained numeric thresholds (`N*`, `H*`, price cutoff `<5` vs `<3`) calibrated to 2022–2024.
     - Diagnostic patterns should be checked for consistency across `2022–2023` vs `2024 (ex-BSE)` rather than pooled-only.
     - Record in `attempts.jsonl` that `2022–2024` is now **spent for design discovery**; the downstream redesign must be pre-registered cleanly (ideally validated on pre-2022 historical folds `2015–2021` where daily data exists, or using strictly frozen theory-driven specifications with a single consolidated promotion to the 2025+ one-shot test).
  2. **Add a Gross-Ceiling Viability Gate to the Decision Table:** Compute the **recoverable net ceiling** = `(feasible, halt-unconditional, within-liquid-segment gross Top-N excess) − (irreducible regulatory + tick-spread cost)`. If this ceiling is `≤ 0` outside `2024-09..11`, rule out execution-only fixes (Steps 3/4/6) and route directly to target/universe/signal redesign.

---

### Minor Findings

#### F9. D2 Segment Diagnostics Need Marginal Rank Buckets, Within-Segment Portfolios, Upper Price Tail, and Short-Tail Symmetry
- **Issue:**
  1. Checking only cumulative Top-N (`10, 20, 50, 100, 200, 500`) blurs whether rank `1–50` outperforms rank `51–100`.
  2. Slicing *global* Top-50 by segment leaves tiny daily counts in large/liquid segments (noisy return estimates).
  3. Price `< 5 RMB` captures the tick-spread spike (`>10 bp` half-spread), but omits the upper price tail (`>100 / >200 RMB`) where `decision_v3`'s 100/200-share lot rounding skips or severely underweights orders (`20k RMB` ticket).
  4. D2 examines only the long tail (`Top-50`/`Top-200`), missing whether the short tail (`D1` / `Bottom-50`) lives in completely different segments (e.g., overbought small-caps vs illiquid sub-5-RMB longs).
- **Concrete Fix:**
  - In D1 Step 2, add **non-overlapping marginal buckets**: full deciles `D1..D10` plus top-decile slices `ranks 1–20, 21–50, 51–100, 101–200, 201–500`.
  - In D2, report: (a) formal **within- vs between-segment IC** (raw IC vs IC after demeaning both score and `hold_resid5` within `board × size_group × SW-L1`), (b) **within-segment Top-50 excess return** (taking Top-50 *inside* Main+ChiNext liquid names), (c) price buckets `<3, 3–5, 5–10, 10–50, 50–100, 100–200, >200 RMB`, (d) **BSE holding share by quarter** (isolating `2024-09..11` vs all other quarters), and (e) side-by-side segment profiles of **Top-50 vs Bottom-50**.

#### F10. Align Step 3 (`ex_open_limit`) with `decision_v3.is_buy_blocked` and Fix `ex-BSE` / `ex-2024-09..11` Lens Definitions
- **Issue:**
  1. `decision_v3.py:326-337` blocks buys on opening limit-up, missing/zero-amount, AND `suspect_action == 1`, and does **not** backfill blocked Top-50 slots from rank 51+. Step 3 does not specify whether unbuyable names are removed *before* picking Top-N (backfill) or *after* (empty slot).
  2. In the `ex-BSE` lens, if BSE is removed from Top-N but left in `hold_resid5`'s cross-sectional mean, `ex-BSE` Top-50 is unfairly penalized by BSE's surge in `2024-09..11`.
  3. In the `ex-2024-09..11` lens, late-August 2024 signals (`2024-08-26..30`) have 5-day `hold_resid5` windows overlapping Sept 2024.
- **Concrete Fix:**
  - Match Step 3's buyability filter identically to `decision_v3.is_buy_blocked` (including `suspect_action`), and report both **Step 3a (drop without backfill, matching `decision_v3`)** and **Step 3a-alt (backfill from rank 51+)** so the cost of `decision_v3`'s no-backfill loop is directly quantified.
  - In `ex-BSE`, remove `.XBSE` from **both** candidate selection AND the equal-weighted universe mean benchmark before computing `hold_resid5`.
  - In `ex-2024-09..11`, explicitly exclude daily returns in `2024-09-01..2024-11-30` (ledger) and signal dates whose `[t+1, t+6]` window overlaps `2024-09-01..2024-11-30` (label steps), noting the exact excluded day count.

#### F11. Decompose Step 6 Cost Drag by Fee Component and Include `V3`
- **Issue:** `L7_DIAG_DESIGN_v0.1.md:30` reports Step 6 only as total cost drag for V0 and V4. Yet `l7/e/REPORT.md:45` shows that **tick half-spread (38%) + market impact (32%) = 70% of V0's total fee**, while stamp duty is 17% and commission + 5-RMB min premium is 13%. Also, `V3` (cost-threshold swap) preserved 100% of V0's gross return while beating V0 in every single year (`l7/e/REPORT.md:125`).
- **Concrete Fix:** Break Step 6 into the 5 `decision_v3` cost components (`commission`, `min_fee_premium`, `stamp`, `tick_spread`, `impact`) in bp/day and pp/yr, and include `V3` alongside `V0` and `V4` in Steps 5–7.

#### F12. Implementation Details: `hold_exec5` Reconstruction, `open30` Shortcut, and Permutation Speed
- **Issue:**
  1. `dataset.py:133` drops `hold_exec5` and `adj_open` from `panel.parquet` (only `hold_resid5`, `open`, and `factor` remain).
  2. Scanning 3 years of raw minute bars (or tick data, if present) across all ~5,000 stocks for Step 4 could be slow and memory-heavy on CPU.
  3. Running `decision_v3` for `≥ 200` permutations with `record=True` builds millions of trade-event dicts unnecessarily.
- **Concrete Fix:**
  1. Reconstruct `adj_open = open * factor` and `hold_exec5` strictly after filtering `panel.parquet` to `date <= 2024-12-31`, and assert `max |reconstructed_hold_resid5 - panel.hold_resid5| < 1e-6` on valid rows with `label_end <= max_day_id(2024-12-31)`. Also state explicitly whether Step 0 IC is Spearman rank IC or Pearson IC on `cross_rank(hold_resid5)`.
  2. Use the already-precomputed `open30` column in `panel.parquet` (`dataset.py:28`) for an immediate universe-wide open-to-10:00 adverse-selection diagnostic, and restrict any minute-bar VWAP scan strictly to Top-200 / held `(symbol, date)` keys `<= 2024-12-31` (explicitly verifying `amount / volume` share vs lot units!).
  3. Pass `record=False` inside permutation calls to `decision_v3.run_ledger` to cut CPU runtime and peak RSS.

---

## Recommended Revised D1 Waterfall Schema (Exact Reconciliation)

All steps reported per year (`2022`, `2023`, `2024`) and pooled (`ALL`, `ex-BSE`, `ex-2024-09..11`), in **daily-mean bp ± HAC SE** (with horizon-matched lags) plus **annualized %**:

| Step | Quantity | Isolates |
|---|---|---|
| **0a / 0b** | Spearman Rank IC (`cross_rank`) & Pearson IC (`hold_resid5`); `D10 − D1` (5d ÷ 5, bp/day) | Signal strength & rank-to-return non-linearity / dispersion |
| **1** | `D10 − EW_univ` (long half) vs `EW_univ − D1` (short half), plus full `D1..D10` curve | Long-only constraint (short-side alpha loss) |
| **2** | Top-N excess over `EW_univ` (`N ∈ {10,20,50,100,200,500}`) + marginal slices (`1–20, 21–50, 51–100, 101–200, 201–500`) | Top-tail precision / concavity or inversion |
| **3a** | Step 2 (`N=50`) after `is_buy_blocked` (report both drop/empty-slot and rank-51+ backfill) | Entry feasibility (limit-up / halt / `suspect_action`) |
| **3b** | Step 3a replacing valid-only `hold_exec5` with unconditional first-tradable-exit open return (`≥ t+6`, honoring limit-down sell blocks) | **Label halt-survivorship & sell-block loss** |
| **5a** | `decision_v3` cost-free, `structure='sleeves'`, `buffer=False`, `lots=False` (excess over `EW_univ`, `H=5, 10`) | Pure multi-day holding drift / close-to-close alignment |
| **5b** | `structure='single'` across all `H` start phases (`mean`, `[min, max]`, realized V0/V4 phase) | **Single-cohort calendar phase luck** |
| **5c** | Step 5b + `2N` rank buffer (or V3 swap rule), cost-free | Gross alpha effect of buffer / holding-period extension |
| **5d** | Step 5c + `lots=True`, `1M RMB`, no-backfill cash drag, and `672/720` signal calendar gaps (= exact cost-free V0/V3/V4 excess) | **Lot rounding, `>200 RMB` skips, idle cash drag (~4–5%), calendar gaps** |
| **6** | Step 5d + full `decision_v3` cost model, split into `comm + min_prem + stamp + tick_spread + impact` (excess over `EW_univ`) | **Total & component cost drag** |
| **7a** | `+ EW_univ` mean return = **Raw Net Arithmetic Return** (and `− 0.5 σ²` compounding bridge = **Headline Net CAGR**, exact match to V0/V3/V4 `< 0.1 pp`) | **Benchmark drift & volatility drag** |
| **7b** | Orthogonalized factor decomposition: `α + β_mkt·r_mkt + β_liq·(r_sg0_ledger − r_mkt) + β_bse·r_bse_perp` (gross & net, per year) | True net alpha vs market, liquidity (`sg0`), and BSE factors |
| **D1b (Parallel)** | `t+1 open` vs `t+1 open30` / `30m-VWAP` / `full-day VWAP` (symmetric & entry-only; compared against modeled spread+impact) | Execution-price reality check (no waterfall reversal) |

# L7 HISTX Pre-Registration (`PREREG_HISTX.md`) — `E056` (`I061` + `I057`)

- **Frozen Date:** `2026-12-08` (frozen strictly BEFORE any `2013–2021` performance, treatment, or placebo return has been computed or viewed).
- **Experiment ID:** **`E056`** (next free E-number after `E055` IND1-B).
- **Linked Ideas:** **`I061`** (Z哥 exit overlay: `P1a`, `P1b`) and **`I057`** (Universe filters: `P2`, `P3`).
- **Authoritative Spec:** [`L7_HISTX_SYNTHESIS_v0.2.md`](file:///D:/quant/research_reframe/l7_design/L7_HISTX_SYNTHESIS_v0.2.md) (incorporating Opus & Gemini dual reviews).
- **Runner:** [`study_histx.py`](file:///D:/quant/research_reframe/l7/histx/study_histx.py) (portable via `common/paths.py` / `QUANT_DATA_ROOT`, zero hardcoded `D:\` paths, executes on Colab/Kaggle CPU).
- **Protocol Notice (verbatim):**
  > 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

---

## 0. Protocol, Data Boundaries, & Prerequisite Engineering Record

- **Discovery Span (`2013–2021`):** Uses strictly `research_reframe/data/hist_oos/panel_2011_2021.parquet` (loaded from `2011-01-04` for 2-year causal warm-up of `st_proxy`, `ipo_age_days`, `S_p1a_adj`, `amt20`, `vol20`) and `L1_expanding_M_hist.parquet` (`2013-01-04..2021-12-31`). Hard date cap **`<= 2021-12-31`** asserted on every discovery frame. `x_raw_2011_2021.npy` is **never loaded**.
- **Warm-Up & Burn-In Note:** Because `L1_expanding_M_hist.parquet` begins on `2013-01-04` (`fi = 0`, trained on `2011-03..2012-12`; no `2012-10..2012-12` predictions exist in `hist_oos`), both Base and Overlay books start on `2013-01-04` with a pre-registered **60-trading-day burn-in** (`2013-01-04..2013-03-31`, overlay inactive on burn-in entries), and scoring starts **`2013-04-01`** (`2013-04-01..2021-12-31`, `8.75` years) so there is zero cold-start cash shock. (If `2012-10-01` predictions are supplied, `study_histx.py` automatically starts books at `2012-10-01` and scores from `2013-01-04`.)
- **Replication Span (`2022–2024`, Contaminated No-Reversal Gate):** Uses `panel_trunc_2024-12-31_2f47f427f8ef.parquet` and `L1_expanding_M.parquet` (`2022-01-04..2024-12-31`). Hard date cap **`<= 2024-12-31`** asserted on every frame. `2025` one-shot test and `2026-10+` holdout are untouched.
- **Execution Baseline:** Canonical `EXEC_v2` ([`common/exec_v2.py`](file:///D:/quant/research_reframe/common/exec_v2.py)), `StdB` (`M = 100`, `h = 5`, `exit_q = 0.30`, `1M RMB`, `decision_v3` fees), with mandatory `VWAP5` (`09:31–09:35`, both spans via `m5_vwap_2013_2019` + `m5_vwap_2020_2021` + `open_auction_2022_2024`) and **Common Random Numbers (CRN)** `NearLimit50` (`u = blake2b_64(seed | date | symbol | side) / 2^64`).
- **Prerequisite Engineering (§0 Items 1–5) & `2022–2024` Baseline Parity Verification:**
  - All 5 prerequisite items implemented in `common/exec_v2.py` with **14 / 14 passing unit tests** (`common/test_exec_v2.py` 8/8 + `l7/histx/test_histx.py` 6/6).
  - Exact pre-vs-post deltas on `2022–2024` `L1_expanding_M`:
    - `StdB LEGACY / EXEC_V2_DEFAULT / EXEC_V2_VWAP5`: **`0.000000 pp`** (`0` trade/stale change, bit-identical).
    - `LiqBal LEGACY / EXEC_V2_DEFAULT / EXEC_V2_VWAP5`: **`0.000000 pp`** (`0` trade/stale change, bit-identical).
    - `StdB NearLimit50` (sequential RNG → blake2b CRN): `14.4732% -> 14.3772%` (`Δ = -0.0960 pp`, `MDD -22.39% -> -22.81%`).
    - `LiqBal NearLimit50` (sequential RNG → blake2b CRN): `12.8519% -> 12.8982%` (`Δ = +0.0463 pp`, `MDD -21.87% -> -21.87%`).
- **Step 2 Base-Book Profile (`profile_base_only.json`, ZERO returns viewed):**
  - `2013–2021` (`2,269` panel dates, `4,749` symbols, `2,188` ledger days): `load = 21.91 s`, **`ledger = 2.35 s`**, **`peak RSS = 2.759 GiB`**, `max_identity = 3.77e-9`, `stale_positions = 96`, `trades = 11,722`.
  - Structural `< 2.00 RMB` stock-days by year: `2013: 1,991`, `2014: 2,445`, `2015: 27`, `2016: 144`, `2017: 757`, `2018: 5,241`, `2019: 11,054`, `2020: 18,453`, `2021: 13,870`.

---

## 1. Frozen Primaries (`m = 4` Holm–Bonferroni, One-Sided Improvement)

All four primaries test one-sided positive improvement (`treatment − base > 0`) on `StdB` (`EXEC_v2`):

1. **`P1a` (`I061`, Structural Stop Overlay):**
   - Stop: `S_adj = min(5-day low up to t, white_line EMA(EMA(C,10),10) at t)` on split/dividend-adjusted prices (`raw × factor`), no clamp, computed once at entry using strictly data `<= t`.
   - Trigger: close-confirmed on tradable days (`amount > 0`): if `close_adj(d) < S_adj` for `d >= t+1`, sell at `open(d+1)` via `EXEC_v2` sell blocks (bypassing `pos["due"]`). Active for life of position (persists across rank-buffer retentions).
   - Shared P1 mechanics: applies to entries made after `overlay_start_date`; **5-trading-day re-entry cooldown** after overlay exit; freed slots refilled at next Module B rebalance (`h = 5`), no intraday redeployment, no partial sells.
2. **`P1b` (`I061`, No-Rise Exit, `B1` with `m = 3`):**
   - Entry day `t+1` counts as day 1. On day 3 (`t+3 = entry_i + 2`), or first tradable day strictly after `t+3` if suspended, if `close_adj <= entry_fill_adj`, sell at next open (`t+4`) via `EXEC_v2` sell blocks (bypassing `pos["due"]`). Same 5-day cooldown and refill.
3. **`P2` (`I057-F1`, Entry-Only Price Floor `< 2.00 RMB`):**
   - Exclude a stock from **new entries** at `t` if raw unadjusted `close(t) < 2.00 RMB`. Existing holdings are NOT force-sold (`ranks` stay intact; `entry_only_exclusions = True`). Active-span `2018–2021` reported descriptively alongside full span.
4. **`P3` (`I057-F2`, Entry-Only Liquidity Floor — Bottom Decile `amt20`):**
   - Exclude a stock from **new entries** at `t` if it lies in the bottom decile (`decile == 0`) of causal 20-day mean `amount` within the day's scored eligible universe. Existing holdings are NOT force-sold (`ranks` stay intact).

---

## 2. Statistical Tests, MDE, Placebos, & 6-Part Pass Rules

- **Daily Book Test:** Paired daily net log-return difference `d_t = log(1 + r_treat,t) - log(1 + r_base,t)` on scored discovery span. One-sided `p_joint = max(p_HAC_1s, p_boot_1s)` where `HAC` uses Newey–West `lag = 10` and `boot` uses Politis–Romano stationary bootstrap (`mean_block = 20`, `B = 5,000`).
- **P1 Trade-Level Co-Primary (`P1a`, `P1b`):** For every position entered in the scoring window that the overlay touches, `d_trade = net_log_ret(overlay) - net_log_ret(counterfactual Module B hold)`, clustered by entry ISO week, one-sided `t`-test. A P1 component satisfies Rule 1 if **either** the daily book test **or** the trade-level co-primary passes after `m = 4` Holm.
- **Blinded MDE80:** Estimated strictly from zero-mean dispersion over the full discovery span (`pp/yr` and IR at `α_1s = 0.05/4`). If daily book `MDE80 > 2.5 pp/yr`, the daily test is labelled descriptive-only (and for `P1a`/`P1b`, the trade-level co-primary decides).
- **Placebos (`B = 500` draws each, required for Rule 2):**
  - `P1a` / `P1b` matched placebo: per day, force-exit identical cell counts matched on `(days-since-entry bucket × vol20 tercile)` with identical 5-day cooldown & refill; second variant restricted strictly to live losing positions (`close_adj < entry_fill_adj`).
  - `P1a` time-shuffle control: permute relative stop distance `(entry_adj - S_adj) / entry_adj` within each stock across its entries.
  - `P2` / `P3` persistent Markov placebo: 2-state Markov chain fitted per `(mcap_proxy_decile × vol20_tercile)` cell over top-30% ranked candidates to match both prevalence and day-to-day persistence (entry-only exclusion).
- **Pass Rules (ALL 6 must hold for a primary to pass):**
  1. **Statistics:** Holm-adjusted (`m = 4`) one-sided `p_joint < 0.05` (for P1, either daily book or trade-level co-primary).
  2. **Placebo beat:** Treatment beats its matched placebo distribution at one-sided `p < 0.10`.
  3. **`ex-2015` lens:** Same positive sign, seam-respecting `HAC t > 1.5`.
  4. **Geometric:** `Δlog-growth > 0` and `|MDD_treat| - |MDD_base| <= +1.0 pp`.
  5. **Replication `2022–2024` (no-reversal gate):** In **each** of `Full`, `ex-BSE`, and `ex-2024-09..11`, point estimate `>= 0` and `HAC t > -1.0`.
  6. **Robustness:** Positive sign survives `VWAP5` (both spans) and CRN `NearLimit50` (both spans).

---

## 3. Frozen Secondary Surface (Romano–Wolf Descriptive)

Total secondary specs entering Romano–Wolf step-down on `2013–2021`: **`M_sec = 28`** (or **`29`** if optional `vwap_1455` cache is mounted):
- `StdB_Net` (`18` or `19` specs): `S01_P1ab`, `S02_P1a_Intraday`, `S03_FixedStop3pct_Ctrl` (control, not candidate), `S04_WikiEntryLow98`, `S05_P1b_m2`, `S06_P1b_m4`, `S07_P1a_BE0`, `S08_P1a_BE05R`, `S09_P1a_BE10R`, *(optional `S10_P1a_1455VWAP`)*, `S11a_P1a_B1Only`, `S11b_P1a_NonB1`, `S11c_P1b_B1Only`, `S11d_P1b_NonB1` (using frozen REARVIEW `C_b_QuietPullbackJ13`), `S12_F1_1p5RMB`, `S13_F1_3p0RMB`, `S14_F2_Quintile`, `S15_F1_Plus_F2`, `S16_F1_Plus_P1a`.
- `StdB_PreCost` (`5` specs): `P1a`, `P1b`, `P2`, `P3`, `S15_F1_Plus_F2` (`costfree = True`).
- `DR11_LiqBal` (`5` specs, `tercile_caps = (33, 33, 34)`): `P1a`, `P1b`, `P2`, `P3`, `S15_F1_Plus_F2`.
- Additional descriptive accounting lens: `stale_days = None` (hold through 2015 suspensions to resumption open) for Base and all 4 primaries.

---

## 4. Reporting Requirements

`REPORT_HISTX.md` + `stage3_histx_summary.json` report:
- `m = 4` Holm 6-part pass scorecard, blinded MDE80 (`pp/yr` & IR), P1 trade-level co-primary, placebo distributions (matched + loser-matched + time-shuffle + persistent Markov), Full / `ex-2015` / `ex-BSE` / `ex-2024-09..11` / per-year returns, benchmarks (`EW_Universe_Net`, `EW_MicroCap_Q1_Net`, `CSI300/500/1000`), **size- and vol-adjusted alpha regression** (`diff_t` on `EW_MicroCap_Q1 - EW_Universe` and `Vol_T0 - Vol_T2`), turnover and total fee paid for every variant, and the full secondary Romano–Wolf table.

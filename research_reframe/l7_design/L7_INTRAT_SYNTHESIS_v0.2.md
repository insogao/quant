# L7 INTRAT v0.2 synthesis (I069): intraday T on held positions. Supersedes v0.1

**Author:** architect, 2026-12-08. Written before any result.

**Reviews:** both reviewers rated v0.1 Blocking, and every item is adopted unless stated otherwise.
- `reviews/L7_INTRAT_STALE_REVIEW_opus.md`
- `reviews/L7_INTRAT_STALE_REVIEW_gemini.md`

**Cost basis given by the user (2026-12-08):** the account has no 5-RMB minimum (免五), and the commission is **0.85‱ per side** (0.0085%).

## 0. Protocol

- **Spans**
  - Discovery: 2013–2021. 2011–2012 is training-only for M.
  - Replication: 2022–2024. The IND1 §0 contamination sentence applies.
  - The 2025 one-shot test is not part of this study.
- **Execution:** EXEC_v2 limit rules via `common/exec_v2.py` (`statutory_limit_price`, `is_buy_blocked_exec_v2` / `is_sell_blocked_exec_v2`).
- **Portability:** code runs through `common/paths.py`.

### Minute cache
- Build it **locally**. The raw data is ~21–32 GB and the build is I/O-bound. Only the compact cache is uploaded.
- Use an **explicit file list** covering 2011–2024:
  - `data_quark/minute/{2011..2020}.parquet`;
  - the project-root `2021.parquet`;
  - the 2022–2024 source.
- **No glob.** Sealed 2025+ files share the directory, so assert the date cap at ≤ 2024-12-31.

### Bar convention
- Timestamps are UTC ms and **end-labelled**: bar "10:00" covers [09:59, 10:00).
- Assert the UTC→CST conversion and the end-label convention in a unit test, with one stock-day per era (pre-2018-08-20 SH, SZ, post-2019).
- The 09:30 bar is the opening auction and the 15:00 bar is the closing auction. **Drop the 09:30 auction bar from the features in every year.** Use the official open (QDC/panel) for the gap and as the 30-minute anchor.

### Windows
| Purpose | Bars |
|---|---|
| Features | through bar 10:00, i.e. information up to 10:00:00 |
| Sell fill | VWAP of bars 10:02–10:06 (one-minute gap after the decision) |
| Restore fill | VWAP of bars 14:51–14:55 (continuous trading only, avoiding the 14:57–15:00 call auction and the SH 2018 break) |

## 1. Trade unit and accounting

**Held set at 10:00 on day d**
- Positions held at the close of d−1, minus those Module B exits at the open of d, minus QDC-suspended rows.
- Positions entered on d are excluded (T+1).
- No condition may use information after 10:00 on d. Never filter on Module B's d+1 actions; the forced restore always happens.

**Size**
- Sell f × the position, **rounded down to a legal lot**: 100 shares (200 for STAR, with STAR's own increment rule).
- If that rounds to 0 lots, no T is done.
- Primary f = 1.0 (the full position), which avoids fractional-lot problems on 10k slots. f = 0.5 is secondary.

**Restore (buyback)**
- At the 14:51–14:55 VWAP, same lots.
- **Blocked** if any bar in that window closes at or above `statutory_limit_price` up, and in the NearLimit50 lens.
- If blocked, carry to the next open d+1 with repeated blocking across consecutive limit-ups (连板).
- d+1 prices are factor-adjusted (`factor(d+1)/factor(d)`), and the overnight move is charged in full.

**Sell side**
- Blocked if bars 10:02–10:06 sit at the limit-down price.
- Names at limit-up at 10:00 are **excluded** (pre-declared). The restore of such names would likely fail.

**Costs**
- Commission: **0.85‱ × notional per side, no minimum**.
- Stamp duty on the sell: 0.1% before 2023-08-28, 0.05% from then on.
- Transfer fee: 0.001% per side.
- Spread and impact: `decision_v3` (`spread_mode="tick"`) at the actual ticket notional.
- **Secondary lenses:**
  - the 5-RMB minimum commission at 2.5‱;
  - a constant 0.05% stamp duty across all years.

**Ledger.** A coupled NAV ledger: cash from the sell funds the restore, and shortfalls on losing T trades are booked.

## 2. Signals

Two primaries; Holm over m = 2.

**R: a pre-registered heuristic baseline**
- This is not a literature result.
- At 10:00, compute the cross-sectional percentile, among all eligible stocks that day, of the own return from the official open to 10:00, scaled by vol20(d−1).
- **Rule R-fade:** do a 正T (sell first, buy back later) if the stock is in the top decile (an overshoot) **and** its price is above its own 09:31–10:00 VWAP.
- **Control R-mom (the opposite direction, after Gao et al. 2018's intraday momentum):** do the 正T on the bottom decile instead. It is reported as a control, not a primary.

**M: the ML model**
- The target is y = log(VWAP 14:51–14:55 / VWAP 10:02–10:06), using all eligible stock-days.
- **Features, all with information ≤ 10:00 or from d−1:**
  - 1-minute returns and volume shares for 09:31–10:00, with the denominator being the 09:31–10:00 volume;
  - the 30-minute return, range, and deviation from VWAP;
  - the official opening gap;
  - the 18 prior-day intraday filters;
  - market EW 30-minute return and breadth;
  - the L1 score rank from d−1;
  - board and ST flags.
- **Training:** LightGBM with the frozen L1 config.
  - Refit yearly on an expanding window from 2011.
  - Rows enter training only if label_end < t_k (the refit date).
  - Run a poisoned-future invariance test.
- **Rule:** do a 正T if ŷ < −(that stock-day's exact round-trip cost + 5 bp).

## 3. Tests

**Unit: one scalar per day**
- Δg_d is the day's log-return increment of the full Module B book from T-trading, versus the same book without T.
- That gives N ≈ 2,188 discovery days. No stacking of stock-days.

**Statistic**
- One-sided p_joint = max(HAC p with 10 lags, stationary bootstrap p with mean block 20 and B = 5000), with Holm over m = 2.

**Pass rules: all must hold**
1. Holm-adjusted p_joint < 0.05.
2. Same sign with t > 1.5 in the ex-2015 lens, and in 2019–2021.
3. Δlog-growth > 0 and ΔMDD ≤ +1 pp.
4. Beat the placebo at a one-sided p < 0.10.
   - **Placebo:** each day, run 正T on randomly chosen held names, matched per day on the attempted count × vol20(d−1) tercile × board. 500 draws.
   - An **always-T baseline** (T on every held name) is also reported.
   - For M, an additional secondary diagnostic matches on the 30-minute-return tercile.
5. **No-reversal on 2022–2024:** in each of the Full, ex-BSE and ex-2024-09..11 lenses, the estimate is ≥ 0 and t > −1.

**MDE**
- Compute MDE80 in pp/yr before unblinding, from the placebo spread.
- If MDE80 > 2 pp/yr, the result is descriptive-only.

**Era reporting:** SZ-only, plus SH before and after 2018-08-20, shown separately.

## 4. Secondary (Romano–Wolf, descriptive; state the count)

- 反T: buy first, then sell the old shares. It uses a 20% cash sleeve, and its cash drag is charged.
- Decision time 09:45 or 10:30. The cache includes bars through 10:36 and the full post-10:05 path.
- f = 0.5.
- Limit-price buyback at θ ∈ {0.5%, 1%} below the sell price. It counts as filled **only if the price trades through the limit**, not on a touch. Otherwise the 14:51–14:55 restore applies.
- Diagnostics:
  - the AUC of "high before low after 10:00";
  - the IC of ŷ against y, on all stocks and on held stocks.

## 5. Reporting

**Lead with** the yearly increment to the Module B book's log-growth, with these columns:
- Full;
- ex-2015;
- 2019–2021;
- ex-BSE;
- ex-ep;
- per year.

**Then report:**
- trades per day, hit rate, and mean gross and net bp per trade;
- the cost share;
- the restore-failure count and its cost;
- the lot-rounding skip rate.

## 6. Order

1. Build the minute cache locally (CPU), with the unit tests on bar convention and lots.
2. Freeze `PREREG_INTRAT.md` (sha256).
3. Run a local smoke test on one month.
4. Hand off to the cloud CPU per the routing rule.

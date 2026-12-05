# CB-PREM Pre-registration v1.0 (architect synthesis of dual review, 2026-12-03; supersedes design v0.1; written before any results)

Reviews: `reviews/CB_PREM_REVIEW_opus.md`, `reviews/CB_PREM_REVIEW_gemini.md`. Both rate v0.1 "Major revision".

## 1. Facts established by the reviews (measured)
- `bond_conversion_price_history` = initial conversion price only; it captures 0/526 down-revisions. **Unusable.** The point-in-time conversion price will be backed out of Eastmoney conversion value in `valuation_audit.parquet` (coverage ≥98%; down-revision step dates match the Jisilu events 448/448 and 67/68).
- `bond_terms.rating` is a collection snapshot (look-ahead) → dropped. `bond_events` lacks announcement timestamps → the legal state of calls, puts and down-revisions **cannot be built point-in-time**. Only the **mechanical counter** is used: days within the last 30 with close ≥ 130% × conversion price, computed from prices. The missing announcement history is logged as a data request.
- QMT 1m survivorship is **smaller than v0.1 claimed**: 459 bonds / 69,117 bond-days ≤ 2026-09-30, including all 146/146 bonds that exited in the window. The real limit is that the 204-day sample is one-sidedly warm (≈1.5% of days below par).
- STEP0: stock→bond transmission completes 84% within 10 seconds and 98% within 30 seconds. "Stock up, bond quiet → buy the bond" already has a **negative** net expectation (t ≈ −3.3 to −4.7).
- Stage 3 Factor A already models the premium residual; it has a significant IC but 0/16+ investable configurations beat dl50 across segments.

## 2. What remains (scope v1.0)
| Part | Status |
|---|---|
| E-H1 (pure premium residual) | **Cut** (equals Factor A) |
| **E-H2: residual × trend_up interaction** | **Kept.** The only new daily hypothesis |
| I-H1 long side (buy the lagging bond) | **Cut** (already negative) |
| I: positive basis as a **sell/avoid filter** for held bonds | Kept, descriptive plus a single test |
| **T: trend-cycle premium path** | Kept, redesigned (§4) |
| **T-H3: tail-session buy, next-morning sell** | Kept, redesigned (§5) |
| Descriptive: the "stock +1% → bond +x%" ratio by premium tier; negative-premium conversion arbitrage | Kept |

## 3. E-H2 (daily; development 2020-01..2026-09, results split at 2022-08 and 2024-01)
- Residual ε from Factor A's existing model (reuse the code; no refit search). Rating dropped.
- trend_up components reported **separately and jointly**: `MA5_slope > 0`; `amount_5/amount_20 > 1.2`.
- Entry at the **T+1 open / 09:35 VWAP** (no close-to-close). Horizon 5 days only (the 1-day edge ≈ cost).
- Controls: moneyness/delta bucket, the bond's own 5-day reversal, the mechanical call counter.
- Exclude bonds priced < 100 up front. Any new strategy is counted in the existing N=83 DSR tally.
- Test: the interaction coefficient on the 5-day relative return; day-clustered / HAC; one Holm family (m = 2: joint trend_up; MA-only).

## 4. Part T (trend-cycle premium; minute + daily, development ≤ 2026-09)
- **Abnormal premium:** the premium measured against the cross-sectional premium curve **frozen at the episode start day** (the moneyness → premium curve of day t0), so that mechanical convexity and market-wide premium shifts are not mixed in. The market-wide curve shift is reported separately.
- Episodes: causal start = MA5 slope > 0 and amount ratio > 1.2, with a **10-trading-day cooldown** after the previous episode's end; causal end = MA5 slope ≤ 0 for 2 days.
- Descriptive: the median path of the abnormal premium by days since start, by starting premium tier (0–20 / 20–40 / 40%+), plus the raw premium.
- **T-H1 (entry):** top-tercile abnormal-premium expansion over days 1–2 → higher 5-day bond return than other starts (entry on day 3 at the 09:35 VWAP).
- **T-H2 (exit):** abnormal premium off its episode-to-date peak by ≥ 1σ → exit beats holding until the causal end. Controls: the mechanical call counter (premium collapse near a forced call is the likely "climax" mechanism).
- Holm family m = 2 (T-H1, T-H2).

## 5. T-H3 overnight (minute; development 2025-12..2026-09)
- Signal uses data ≤ 14:54 or the previous day's state only (today's MA5, volume ratio and residual need the close, so they are approximated by ≤14:54 values).
- Entry = 14:50–14:55 VWAP (**not** the closing auction). Exit = next day's 09:35 VWAP or 10:00 VWAP (pre-declared as two variants inside the family).
- Own baseline: **unconditional tail-overnight** for all bonds, plus a random-entry control matched on time and premium tier. Costs: measured half-spread, plus a 2× spread stress case.
- No expected magnitude is assumed. The "1–2 points per trade" figure is reported as a measured distribution.
- Holm family m = 2.

## 6. Forward test
- Pre-registered **falsification checks**, frozen (code and parameter SHA-256) in `research_reframe/ledger`:
  - T-H3 / Part I: ≥ 120 trading days of the 2026-12+ daily capture;
  - E-H2: ≥ 250 days.
- 60 days only checks for gross failure and friction. Note: 2026-10..11 was already viewed by STEP0/STEP1 for intraday CB work, so it is not clean for Part I/T. It stays sealed anyway.

## 7. Implementation order
1. Point-in-time conversion price from `valuation_audit` plus the adjustment-factor split (dividend vs down-revision) plus the mechanical call counter, with unit tests.
2. Descriptive pack (elasticity by premium tier; trend-cycle premium paths). **This directly answers the user's question.**
3. E-H2 → T-H1/T-H2 → T-H3, each logged to attempts.jsonl.

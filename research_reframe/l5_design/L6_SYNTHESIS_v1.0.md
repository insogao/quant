# L6 v1.0 Synthesis (architect, 2026-12-03; supersedes L6_DESIGN_claude.md v0.1; written before any L6 results)

Sources: `reviews/L6_REVIEW_opus.md` and `reviews/L6_REVIEW_gemini.md`. Both reviews independently agree on items 1–6.

## 1. Rulings
| # | Issue | Ruling |
|---|---|---|
| 1 | The last-step channels of §3 equal the POS features, so "the network learned it itself" is unprovable; chasing C1 with daily bars alone is unfair, because C0 holds minute-derived features | **Adopt.** H-L6 is narrowed to "R1 adds information beyond C1_POS". Add a fair baseline **D1** = LightGBM(daily-computable L3 features + POS) for the descriptive "does the net grow operators" comparison |
| 2 | Naming conflict | **Adopt.** The new baseline is called `C1_POS` |
| 3 | Short history: fold 2023 training rows lack 250 days of history 40–48% of the time, so left-padding marks the calendar year 2020 | **Adopt.** First try to backfill 2018–2019 daily bars from QMT, used **as input only** (labels and training period unchanged). If that's unavailable: minimum history 20 days, a separate channel flagging genuinely new listings, and random left-crop augmentation in training |
| 4 | `suspect_action` is dead code: factors are never missing, so it is always False | **Adopt.** New rule: a gap between consecutive adjusted closes beyond the board limit with no factor change → the window is NaN. Audit the factor-date semantics. Raw `volume` is not used. No absolute adjusted price level is fed in |
| 5 | Liquidity level (log_amount, about 28% of L3 gain) was erased by the in-window z-score | **Adopt** (Gemini). Add `log1p(amount)` scaled by training-period global statistics, plus a volatility-scale channel. Also a comparison input `log(p/close_t)` (Opus) |
| 6 | Sample size wrongly estimated (actually 205–490K rows per fold) | **Adopt.** R1 has 100–300K parameters: a dilated causal TCN (d=64) or a patch-5 Transformer; LayerNorm instead of BatchNorm (prevents same-day leakage) |
| 7 | Loss | **Main:** per-day rank-normalised label with MSE (matches C0). **Variant** (descriptive): same-day IC loss + 0.1·MSE. No BCE |
| 8 | Gates | R1 gate: positive control t > 3 and beats random-frozen; marginal-information condition `mean(IC(R1)_t − ρ_t·IC(C1_POS)_t) > 0`, t > 1.5, **computed inside the training period** (cross-fitted), not on validation. Drop the corr < 0.6 rule |
| 9 | Statistical protocol | The 672 validation days are used for **one** pre-registered R2 family: cross-fitted stacking vs C1_POS, `ex_open_limit` primary plus `all`, Holm m=2, TOST 0.004. The rank blend at w=0.15 is descriptive. Δ vs C0 is reported descriptively |
| 10 | Cuts | **Cut R4 (JEPA) and R5 (minute branch)** from L6. R3 (cross-sectional attention) only after R2 passes, under its own prereg |
| 11 | Long-window premise untested | **Adopt** (Opus). Before any GPU work, run the CPU ablation **A0**: C0 + POS split by window — {5,20}, {60}, {120,250} — plus literature long-window features. If {120,250} adds nothing over {5,20,60}, the 250-day input is unjustified and R1 shrinks to 60 days |
| 12 | One-shot check on the 2025-01..2026-09 test years | **Requires the user's decision** (it touches the "never read test years" rule). Sealed ≥ 2026-10-01 stays untouched regardless |

## 2. Execution order
1. **R0:** net-return backtest of C0 vs C1_POS (running).
2. **A0:** POS window ablation and D1 baseline (CPU). Pre-registered as descriptive plus one Holm family of 2: ({120,250} added on top of C0 + POS{5,20,60}).
3. **Data:** check local or QMT availability of 2018–2019 daily bars; fix `suspect_action`; audit the factors.
4. **R1 → R2:** only if A0 supports the long-window premise or R1 is restricted to 60 days. Profile first.

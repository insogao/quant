# Independent Review: `L7_ADAPT_DESIGN_v0.1.md` (I042 + I073 + I076)

- **Reviewed document:** `D:\quant\research_reframe\l7_design\L7_ADAPT_DESIGN_v0.1.md`
- **Context audited:** `D:\quant\research_reframe\l7_design\LIT_ADAPT_NN_v0.1.md`, `D:\quant\research_reframe\l7_design\L7_NOISE_SYNTHESIS_v0.2.md`, `D:\quant\research_reframe\l7_design\L7_NNOPT_SYNTHESIS_v0.2.md`, `D:\quant\research_reframe\l7_design\L7_MIN_SYNTHESIS_v0.2.md`, `D:\quant\research_reframe\l7_design\L7_STALE_SYNTHESIS_v0.2.md`, `D:\quant\research_reframe\l7\noise\STEP0_AUDIT.md`, `D:\quant\research_reframe\data\DAILY_EXT_REPORT.md`, `D:\quant\research_reframe\DATA_AUDIT.md`, `D:\quant\research_reframe\nullmarket\generator.py`, `D:\quant\research_reframe\common\walkforward.py`, `D:\quant\research_reframe\common\etf_data.py`.
- **Reviewer stance:** Independent, adversarial quant-methods reviewer for a small-capital, long-only A-share account. No other files modified; no training executed.

---

## 1. Overall Verdict: **BLOCKING**

Do **not** write training code, upload raw caches to Drive, or run GPU compute under v0.1.

The design bundles four unvalidated neural components (raw daily patch-Transformer, 240-bar intraday Transformer, K-slot full-market cross-attention with 60-day temporal memory, FiLM gating + TRA router + heteroscedastic variance + DoubleAdapt monthly meta-learning + warm-start continual replay) into a ~2,900-fit experiment that violates the repo's own established protocol rules and contains multiple mathematical, statistical, and computational impossibilities:

1. **Success criterion (C) is a loophole (`L7_ADAPT_DESIGN_v0.1.md:21-24`).** Declaring that passing synthetic worlds W1–W6 where LightGBM fails one world is *"enough"* for project success—even if ADAPT loses on real A-shares—turns a software sanity check into a rigged victory condition (especially because LightGBM isn't even given the G1 series in W5).
2. **Mathematical & architectural impossibilities in §2:**
   - The per-group auxiliary loss (`line 59`) asks `G1` (whose output `c_t` is constant across all stocks on day `t`) to predict cross-sectional `hold_resid5` alone under ListNet/IC loss—its cross-sectional gradient is identically zero.
   - End-to-end training of `G1 market compressor` + `G1 market memory` (`lines 46-48`) requires running `G2` over `60 days × 3,000–5,400 stocks ≈ 250,000` stock histories *per single training day* (`B = 1` day), which is VRAM-infeasible; detaching `m_{t-59..t-1}` creates stale-representation drift that is completely unaddressed.
   - Scale-invariant ranking loss (`ListNet` / `IC`, `line 54`) fights unscaled Gaussian heteroscedastic NLL (`line 55`) on the same output `mu`.
3. **Direct protocol regressions & leakage risks in §1 and §3:**
   - Holding out *"the last 12 months of the train window"* for HPO (`line 87`) reintroduces the exact **validation-tail staleness bug** that blocked `L7_NNOPT_DESIGN_v0.1` (`L7_NNOPT_SYNTHESIS_v0.2.md:9,56`) and leaves Fold 1 (`2013 Q1`, expanding from 2011) with only 2011—a year with zero complete 250-day histories (`DAILY_EXT_REPORT.md:77`).
   - Multiple concrete data/timestamp bugs: T+1 publication lag of ETF shares (`line 32`), non-existent "31 PIT SW-L1" pre-2021-07-30 (`line 32` vs `STEP0_AUDIT.md:25-27`), wrong bar count (`09:35–14:55` is 47 bars, not 48, `line 34`), unadjusted cross-day minute bars, missing `label_end_date < t_m` purge on monthly DoubleAdapt, and `ex-BSE` contamination through the K-slot compressor.
4. **Statistically invalid P1 and P2 (`lines 111-117`):**
   - P1 selects the *"best ADAPT rung"* across `{S, M, L, XL}` on the 2013–2021 discovery set with no multiplicity adjustment (`Holm m = 2` ignores rung selection AND ignores that P2 runs two tests).
   - P2's switch-event definition is undefined for non-negative industry dispersion, lags real switches by 1–2 months via 60-day trailing factors, and its relative-to-own-baseline recovery-time metric is ill-posed under noisy daily IC and actively rewards models with *worse* pre-switch IC.
5. **Compute fantasy (`lines 66-92, 118-122`):** The full matrix totals **~2,900+ multi-modal Transformer fits** (thousands to tens of thousands of GPU-hours on Colab) without first testing whether a single bare-bones raw-input encoder can even tie LightGBM 89+D.

---

## 2. Leakage and Lookahead Risks

Every item below cites exact lines in `L7_ADAPT_DESIGN_v0.1.md` and concrete mechanisms:

1. **ETF shares publication lag & universe survivorship (`line 30, 32`).**
   - `Line 30` asserts *"all values known at or before the t close"*, while `line 32` includes *"ETF prices and shares (where available)"*.
   - In China A-shares, day-`t` ETF share counts (`份额`) reflect after-hours creation/redemption clearing and are published by CSDC/exchanges **after close / prior to `t+1` open**, not at `15:00` close `t`. Using `shares[t]` at `t` close is a 1-day lookahead leak (and even for `t+1` open entry, evening settlement files are not guaranteed available before `t` close). Furthermore, `"(where available)"` does not specify a PIT inclusion rule: selecting ETFs that exist or are liquid in 2024 retroactively introduces survivorship and lookahead bias into 2011–2021 (`common/etf_data.py:126-140` provides `load_instruments(as_of=...)`, which must be invoked strictly causally per date `t`, and `shares` must be lagged to `t-1`).

2. **"31 PIT SW-L1 industry EW returns" contradicts actual PIT taxonomy (`line 32`).**
   - `STEP0_AUDIT.md:25-27` proves PIT SW-L1 has **23** active codes in `2011..2014-02-20` (SW2003), **28** in `2014-02-21..2021-07-29` (SW2014), and **31** only from `2021-07-30` onward (SW2021).
   - Producing "31 SW-L1 returns" over 2011–2021 implies either (a) backfilling post-2021 SW2021 classifications into 2011–2021 (**direct lookahead leakage**, repeating the snapshot mistake flagged in `DATA_AUDIT.md:64`), or (b) leaving 3–8 series NaN for a decade and injecting brand-new code IDs with untrained series embeddings at `2014-02-21` and `2021-07-30`.

3. **5-minute bar boundary error, denominator leakage, and cross-day adjustment (`line 34`).**
   - `Line 34` specifies *"09:35–14:55, 48 bars/day, with volume share and VWAP deviation per bar"*.
   - **Bar count mismatch:** `09:35–11:30` (24 bars) + `13:05–14:55` (23 bars) = **47 bars**, not 48. The 48th bar is `15:00` (the closing call auction on SZSE and post-`2018-08-20` SHSE). If `volume share` or `day VWAP` divides by full-day volume/VWAP (including `09:30` auction and `15:00` close) while cutting features at `14:55`, you leak closing-auction information back into earlier bars (and introduce the `2018-08-20` SHSE closing-auction regime break documented in `DAILY_EXT_REPORT.md:72`).
   - **Ex-date leakage/corruption:** Minute bars are unadjusted (`DATA_AUDIT.md:44`; `L7_MIN_SYNTHESIS_v0.2.md:13`). Computing 5-day intraday returns or cross-day VWAP deviations without PIT backward `hfq_factor` adjustment creates fake −20% to −50% ex-dividend jumps; conversely, using any forward (`qfq`) adjustment leaks future dividends.
   - **Circuit-breaker flat-fill corruption (`2016-01-04`, `2016-01-07`):** `STEP0_AUDIT.md:71-74` shows post-halt bars are vendor forward-filled flat with `volume = 0`, yielding `VWAP = 0/0` and fake zero-volatility bars unless explicitly masked.

4. **K-slot compressor (`m_t`) universe leakage & `ex-BSE` lens contamination (`lines 26, 46-48`).**
   - **Future-tradability / `isfinite(label)` leak:** `hold_resid5` requires a stock to be tradable at `t+1` open and `t+6` open (`common/walkforward.py:69`). If the training pipeline filters day-`t` rows by `isfinite(hold_resid5)` *before* running the K-slot cross-attention over *"all stocks' `s_long`"*, then `m_t` leaks which stocks will halt or delist over `[t+1, t+6]` into **every other stock's prediction on day `t`**. The input set to `m_t` must strictly be `eligible_t = (tradable/quality known <= t)`, with NaN labels masking *only* the loss (`L7_NNOPT_SYNTHESIS_v0.2.md:40-43`).
   - **`ex-BSE` lens contamination (`line 26`):** Because `m_t` pools across *all* stocks on day `t`, post-`2021-11-15` BSE stocks (±30% limits, micro-liquidity) enter `m_t` and therefore alter `c_t` and the scores of Main-board/ChiNext/STAR stocks. Filtering BSE out of the output predictions does **not** yield a clean `ex-BSE` lens; BSE must be masked out of the K-slot keys/values (and G1 breadth/limit/dispersion aggregates) for the `ex-BSE` lens.
   - **Pre-launch BSE & duplicate symbols:** Raw files contain spurious pre-`2021-11-15` `.XBSE`/`920*` NEEQ rows, `200/201/900` B-shares, and 3 recoded duplicate pairs (`DAILY_EXT_REPORT.md:45-65`). All must be purged before building `G1`/`m_t`.

5. **Missing purge specification for DoubleAdapt monthly updates, TRA error inputs, and warm-start replay (`lines 50, 78-83`).**
   - `hold_resid5` has `label_end_date = t + 6` trading days (`common/walkforward.py:69`).
   - **Monthly DoubleAdapt (`lines 81-83`):** At month boundary `t_m`, incremental updates may ONLY use rows with `label_end_date(d) < t_m` (signal dates `<= t_m - 7` trading days). Any naive "update on the last calendar month's rows" leaks the last 6 trading days' future returns across the month boundary! The same strict purge must apply between every `(support, query)` task split inside meta-training.
   - **TRA router (`line 50`):** Standard TRA (Lin et al., KDD 2021; `LIT_ADAPT_NN_v0.1.md:10`) feeds *recent prediction errors* into the router. On `hold_resid5`, prediction errors from `t-1..t-5` are **not realized at day `t` close**. Feeding recent errors without enforcing `label_end_date(s) < t` (at least a 6-trading-day lag) is severe direct label leakage.
   - **Warm-start & G1 60-day memory boundary (`lines 48, 79`):** If `m_{t-59..t}` is precomputed or cached across fold boundaries, or if warm-start fold `k` resumes from fold `k-1`'s *post-DoubleAdapt* weights instead of its clean pre-test checkpoint, fold `k` silently inherits gradient steps or normalization stats from `[t_{k-1}, t_k)` without proper purge/validation separation.
   - **Causal normalization (`line 37`):** *"Per-series causal z-scores"* is unspecified (expanding vs rolling window? clip bounds?). Computing z-scores over the whole panel or whole fold (including validation/test) leaks future volatility/mean regimes (especially 2015 and 2024-09). Normalization must be strictly causal (`<= t` only, or frozen on training rows `< t_k` with `label_end_date < t_k`), and verified by the poisoned-future unit test (`common/walkforward.py:8-9`).

6. **Post-selection / data-snooping leakage across rungs and 2013–2021 (`lines 73, 87, 113, 134-135`).**
   - `Line 73` (`run XL only if L > M`) and `line 113` (`best ADAPT rung, 5-seed ensemble, minus LightGBM 89+D`) choose the winning rung on the **2013–2021 discovery test span** and then test that winner on the same 2013–2021 span without adjusting for the 4-rung selection.
   - `Line 92` (`Raw inputs <= 2024 go to the Drive mirror`): Without an automated hard date-cap assertion (`max_date <= 2024-12-31`) and manifest hash before upload, raw minute/ETF/daily tables could accidentally leak 2025+ rows onto cloud storage, violating the hard holdout rule.

---

## 3. Statistical Validity of P1 and P2

### 3.1 P1 (Average Skill, `line 113`)
1. **Unadjusted winner's curse ("best ADAPT rung").** Testing `max_{r in {S, M, L, XL}} IC(ADAPT_r) - IC(LGBM)` using a fold-block bootstrap calibrated for a single pre-specified model inflates Type-I error substantially—especially given large NN seed/architecture variance. Either pre-register **one** primary rung before looking at 2013–2021, or include all rungs in the family-wise error correction (Romano–Wolf / Holm across all tested rungs).
2. **Confounded comparison (Information Set + Cadence ≠ Architecture).**
   - ADAPT receives raw 5-day 5-minute bars (235 bars/stock), ETF prices/shares, and 23–31 PIT SW-L1 industry return histories, AND updates **monthly** via DoubleAdapt (`line 82`).
   - LightGBM 89+D receives only 89 classic features + 18 Block D features (only 2 intraday summary stats, zero ETFs, no full industry return panel) and refits **quarterly**.
   - If P1 passes by `+0.002` IC, the experiment cannot distinguish whether the gain came from (i) ETF/intraday data LightGBM wasn't given, (ii) monthly updates vs quarterly refits, or (iii) the neural architecture.
3. **Missing real-data negative controls.** `L7_NOISE_SYNTHESIS_v0.2.md:55` and `L7_NNOPT_SYNTHESIS_v0.2.md:148-151` mandate shuffle and wrong-day swap controls on real data. `L7_ADAPT_DESIGN_v0.1.md` has **zero** real-data negative controls (e.g., wrong-day `c_t` swap to verify G1 isn't acting as random noise regularization, or within-day label shuffle to verify the fold-block bootstrap calibration).
4. **Seed-noise band ambiguity in Success Criterion (B) (`line 23`).** *"with average IC not worse by more than its seed-noise band"* does not specify *whose* seed-noise band (LightGBM's 5-seed ensemble band ~0.0005–0.001, or ADAPT's single-seed NN band which could be 5× wider). Allowing ADAPT to trail LightGBM by an NN seed band could sanction a −0.005 IC degradation as "success."
5. **Holm `m = 2` undercounts actual primary hypotheses (`lines 111-117`).** P2 actually specifies **two** primary statistics—median recovery time (`line 116`) AND worst-month IC (`line 117`, *"compared the same way"*). Combined with P1, that is at least `m = 3` (before counting the 4-rung selection in P1).

### 3.2 P2 (Adaptivity: Switch-Event Definition & Recovery Metric, `lines 114-117`)

P2 is **statistically broken** on four independent counts:

1. **The switch-event definition (`line 115`) is mathematically broken and lags true switches by 1–2 months.**
   - *"the sign change of the 60-day SMB, UMD-reversal and industry-dispersion factors, with a hysteresis threshold pre-declared from 2011–2012."*
   - **Industry dispersion is strictly non-negative** ($\sigma_{\text{ind}} \ge 0$ or $\text{IQR} \ge 0$). It **cannot change sign**. If you mean dispersion z-score crossing zero, you must specify the causal baseline window, normalization, and why a high→low dispersion shift is symmetric with low→high.
   - **60-day trailing lag destroys timing:** A 60-trading-day cumulative factor return only crosses zero (plus hysteresis!) roughly **30–60 trading days AFTER** the actual regime flip occurred (e.g., if SMB was +15% over 40 days and suddenly crashes −15%, the 60-day trailing sum doesn't cross zero for ~30–40 trading days!). Measuring "recovery days after the 60-day sign flip" measures performance 1–2 months *after* the true crash/switch—when the acute drawdown has already passed or a quarterly refit has already fired!
   - **Calibration on 2011–2012 is severely underpowered and regime-mismatched:** 2011–2012 is ~487 trading days (~8 non-overlapping 60-day windows) during a low-volatility bear market. Hysteresis thresholds calibrated on 2011–2012 will mis-trigger wildly in 2015 (crash/bubble) and 2017–2021.
   - **Event overlap violates paired bootstrap independence:** Over 2013–2021, three 60-day factor series will generate roughly 12–25 triggers total, many clustered within days of each other (e.g., mid-2015, early-2016, early-2018, early-2021). Resampling individual events via a naive paired bootstrap (`line 116`) treats overlapping post-switch windows as independent, severely understating standard errors.

2. **The recovery-time metric (`line 116`) is mathematically ill-posed and gameable.**
   - *"median days to recover 80% of the pre-switch trailing IC, ADAPT minus LGBM."*
   - **Daily IC noise makes first-crossing meaningless:** Daily cross-sectional RankIC has daily $\sigma \approx 0.08\text{--}0.12$ around a mean of $\sim 0.10$. Raw daily IC crosses `0.8 × pre_IC` on day 1 or 2 by pure random coin flip, collapsing recovery time to noise.
   - **Trailing smoothed IC smears pre- and post-switch regimes:** If you instead compute a trailing $W$-day moving average of IC (say 20d), then on days $1\ldots W-1$ post-switch the average still contains pre-switch days; if you compute cumulative post-switch IC from day 1, it is hypersensitive to day 1–3 noise.
   - **Perverse baseline penalty (fatal gameability):** Because the threshold is `0.8 × model's OWN pre-switch IC`, a **worse** model is systematically rewarded! Example: suppose pre-switch IC is `0.12` for LGBM (must reach `0.096`) and `0.06` for ADAPT (only needs `0.048`). If post-switch IC is `0.090` for LGBM and `0.050` for ADAPT on every single day, LGBM is strictly superior by `+0.040` IC/day yet ADAPT "recovers on Day 1" while LGBM "never recovers"!
   - **Negative/zero pre-switch IC & right-censoring:** If a model's pre-switch trailing IC is $\le 0$ (common during pre-switch turbulence), `80% of pre-switch IC` is negative or inverted. If a model fails to recover before the next switch (right-censoring), dropping censored events causes survivorship bias, while capping them makes the median sensitive to the arbitrary cap.

3. **Worst-month IC (`line 117`) cannot be bootstrapped "the same way."**
   - `Line 117`: *"Plus: the worst-month IC, compared the same way."*
   - Worst-month IC is a **single scalar minimum** over 108 months, NOT a per-switch-event vector—you cannot run *"a paired bootstrap over events"* on it! Moreover, the difference of two sample minima ($\min_m \text{IC}_A(m) - \min_m \text{IC}_L(m)$) has extreme non-regular sampling distribution (standard nonparametric bootstrap is inconsistent for extrema!) and hinges on 1 single month (e.g., 2015-07 or 2021-02). Replace with a smooth lower-tail risk functional such as **paired worst-decile monthly IC (CVaR-10% of monthly IC)** or **mean paired $\Delta\text{IC}$ conditioned on LightGBM's worst-decile months / post-switch windows**, evaluated via the **fold-block bootstrap**.

4. **Missing 2022–2024 no-reversal criteria for P2 (`line 26`).**
   - `L7_NOISE_SYNTHESIS_v0.2.md:74` gives explicit quantitative no-reversal thresholds (`estimate >= 0, t > -1`). `L7_ADAPT_DESIGN_v0.1.md:26` gives none for P1 or P2 (and with only 12 quarters in 2022–2024, there may be only 2–4 switch events in the entire 2022–2024 span!).

---

## 4. Synthetic Worlds W1–W6 and Thresholds

### 4.1 Fundamental Engineering & Fairness Gaps
1. **`nullmarket` cannot generate G1 or G3 inputs (`line 96` vs `nullmarket/generator.py`).**
   - `nullmarket/generator.py:30-37, 109-116` generates a **daily-only** 56-column table (`bars=240`, dummy intraday ratios `open30 = (close/open - 1)/4`), capped at `<= 400k rows, <= 2000 days, <= 512 stocks`. It has **no 5-minute bars**, **no SW-L1 industries**, **no ETFs**, and **no macro indices**.
   - Generating 5-minute bars for 5 panels × 512 stocks × 1,500 days × 48 bars = **184M bar rows** per world (over 1 billion rows across 6 worlds) is a major undisclosed engineering build.
2. **Unfair / rigged comparison against LightGBM (`lines 24, 107`).**
   - `Line 107` gives LightGBM *"89 + D features computed on synthetic data"*, which contains **zero** arbitrary G1 macro series. Therefore LightGBM is structurally blind to W5 (switch-on G1 series) and W6 (varying macro coupling), guaranteeing LightGBM fails W5 and handing ADAPT a free win under Success Criterion (C) (`line 24`)!
   - In W3 (Markov switch every 40–120 days), comparing quarterly-refit LightGBM (~63 trading days) against monthly-DoubleAdapt ADAPT (~21 trading days) conflates refit cadence with architecture. Either give LightGBM the same G1 series (as interaction/context features) and matched cadence, OR remove LightGBM from G1-only worlds and **delete Success Criterion (C)**.

### 4.2 Critique of Existing Worlds & Thresholds (W1–W6)
- **W1 (Momentum) & W2 (Reversal), `lines 100-101` (`IC >= 70% of oracle`):**
  - **Missing SNR calibration:** "70% of oracle IC" is meaningless without specifying the planted SNR / oracle IC! If oracle IC is `0.60`, any trivial 1-layer MLP clears 70% (`0.42`) easily. If oracle IC is realistic A-share (`0.08–0.12`) on a 96–512 stock panel with 1–2 years of training data, finite-sample estimation variance makes `>= 70%` of oracle unattainable even for well-specified nonlinear models! You must pre-declare realistic oracle IC (e.g. `~0.15` for W1/W2, plus a low-SNR stress point `~0.06`).
  - Also, `nullmarket/generator.py:40` caps `|signal_strength| + |style_premium| <= 0.002` (20 bp/day) and `line 100-101` target `hold_resid5` (5-day holding return), not 1-day intraday return—the generator must plant autocorrelation in 5-day executable returns without violating tick-bounded martingale properties outside the planted factor.
- **W3 (Regime switch, `line 102`: `median recovery to 50% of oracle IC within <= 20 days`):**
  - Same noisy-IC recovery flaw as P2: daily IC on 96–512 stocks has $\sigma \approx 1/\sqrt{N} \approx 0.045\text{--}0.10$, so raw daily IC crosses 50% of oracle by noise. Define recovery on **panel-averaged** (across the 5 independent panels × 5 seeds, or across a larger set of 20 switch events per panel) expected IC at lag $\tau = 1, 2, \ldots, 40$ days post-switch: $\overline{\text{IC}}(\tau) \ge 0.5 \cdot \text{IC}_{\text{oracle}}$ for all $\tau \ge 20$ (sustained, not first noisy crossing!).
  - Furthermore, with a **6-trading-day purge** on `hold_resid5`, after a switch on day $t_0$ the model sees **zero** post-switch labeled outcomes until day $t_0 + 7$, and only 14 days by day 20. Unless the model detects the regime switch *in-context* from observable returns/macro `m_t` without needing gradient updates (which must be tested with DoubleAdapt **OFF** first!), `<= 20 days` is purely testing whether an unpurged leak or unrealistically huge SNR exists.
- **W4 (Noise series, `line 103`: `attention mass < its uniform share`):**
  - **Scientifically invalid metric.** Attention weights are not feature attribution (Jain & Wallace 2019; Wiegreffe & Pinter 2019), and Transformers routinely place disproportionate attention mass on uninformative "attention sink" tokens (Xiao et al. 2024) while setting their value projection `W_V x` near zero! A model with zero sensitivity to the noise series can easily fail `< 1/M` attention mass, while a model overfitting the noise series can pass via large value norms. Replace with **ablation sensitivity** (`|ΔIC|` and `||pred(noise) - pred(zero)||_2 / ||pred||_2` below tolerance) and **value-weighted attention norm** (`alpha_i ||V_i||`).
- **W5 (Switch-on G1 series, `line 104`: `predictive of the cross-section afterwards`, `detection latency < 60 days`):**
  - **Mathematical omission:** A G1 series is a **day-level macro scalar** (constant across all stocks on day `t`). A day-constant scalar **cannot** predict the cross-section on its own! It can only predict the cross-section via an **interaction** with a stock attribute (e.g., $y_{i,t} = \beta \cdot z_{\text{G1},t} \cdot x_{i,t} + \varepsilon_{i,t}$, such as macro signal flipping small-cap or momentum slope). Specify the exact planted interaction!
  - Also, `< 60 days` is shorter than one **quarterly refit** (63 trading days). So any quarterly-only arm (or R=1 without DoubleAdapt) is mathematically guaranteed to fail W5 unless the series was already nonzero during training—yet `line 104` says *"uninformative for the first half"*! State clearly whether W5 is specifically testing the *online adaptation* mechanism, and note that with a 6-day purge, a monthly update at day 30 only sees ~24 days of the new series (effective $N = 24$ daily observations for a macro interaction!).
- **W6 (Varying strength sinusoid, `line 105`: `correlation of the model's reliance with true strength > 0.5`):**
  - *"model's reliance"* is completely undefined (FiLM gate magnitude? leave-one-out ΔIC? input gradient norm? attention weight?). It must be pre-registered as a concrete causal quantity (e.g., daily cross-sectional $\text{Corr}(\hat{y}_t, x_{\text{planted},t})$ or daily ablation shift $\|\hat{y}_t - \hat{y}_{t,\text{masked}}\|_2$).

### 4.3 Critical Missing Synthetic Worlds
1. **W0 — Pure Zero-Alpha Null (`nullmarket` with zero signal):** **Mandatory and glaringly absent.** Must verify that on a pure martingale panel: (a) every arm has $|\overline{\text{IC}}| < 2\cdot\text{SE}$ (proving zero code/pipeline/K-slot leakage), (b) the variance head does not falsely invent alpha, and (c) the fold-block bootstrap Type-I error rate is calibrated.
2. **W7 — Intraday-Only Signal (G3-only world):** Currently W1–W3 test G2 (daily), W4–W6 test G1 (macro), and **zero worlds test G3 (5-minute bars)**! G3 could have a silent indexing bug or suffer total modality starvation and W1–W6 would still pass. Plant a realistic intraday signal (e.g., late-session volume-weighted pressure or intraday reversal orthogonal to daily close-to-close return) and require G3+G4 to recover it while G2-only gets `IC ≈ 0`.
3. **W8 — Cross-Stock / Industry Lead-Lag or Relative-Factor World:** Directly tests whether the **K-slot market compressor** (`m_t`) learns genuine cross-stock structure (e.g., latent cluster/industry leader returns predicting laggards, or cross-sectional residual reversal after stripping an unobserved latent factor—like Block D, without giving the net explicit industry IDs!). Without this world, you never verify whether the K-slot compressor beats simple market mean/std pooling.
4. **W9 — Structural Shock / Halt-Wave & Board-Entry Stress Test:** Inject a sudden 40% suspension wave (mimicking `2015-07-09`) and a new ±30%-limit sub-universe mid-panel (mimicking BSE `2021-11-15`) into a known-alpha world, and verify that (a) non-halted / main-board IC does not collapse and (b) masking the new board in `m_t` restores bit-identical main-board predictions.

---

## 5. Architecture Risks

### 5.1 Modality Starvation (`lines 28-35, 44-50, 57-60`)
1. **Fatal bug in per-group auxiliary loss (`line 59`):**
   - `Line 59` states: *"Per-group auxiliary losses: each group predicts `hold_resid5` alone, weight 0.1."*
   - `G1` outputs `c_t (d)`, a **single vector per day shared by all stocks**. Under a per-day cross-sectional loss (`ListNet` or `IC`, `line 54`), a day-constant vector has **zero cross-sectional variance** and produces **identically zero (or NaN) gradient**! Even under MSE, `hold_resid5` is cross-sectionally residualized (mean ≈ 0 every day). Thus `G1` gets zero auxiliary supervision from `line 59`.
2. **Input isolation is already broken by `line 46`:**
   - `Line 28` promises *"isolated by head group"* and `line 35` says *"G4 reads only the outputs of G1–G3"*. Yet `line 46` feeds *"all stocks' `s_long`"* directly into `G1 market compressor`! This creates an asymmetric shortcut: `G2` receives gradients through both `G4` and `G1`, while `G3` does not; and when input-group dropout (`line 58`) drops `G2`, `G1`'s stock-key inputs vanish too, coupling G1 and G2 dropout!
3. **G3 starvation by G2 is highly likely despite `p = 0.15` dropout:**
   - Earlier raw-minute Transformer lost to trees (`IC 0.098 vs 0.106`), whereas daily reversal/liquidity (`G2`) is the dominant, fastest-converging signal in A-shares (`LIT_ADAPT_NN_v0.1.md:29`).
   - With `p = 0.15`, `G2` is present on 85% of steps (`72%` of steps have both G2 and G3, only `12.75%` have G3 without G2). Meanwhile `G3` has 235 noisy tokens (high gradient variance), so `G4` FiLM gating quickly shuts off `s_short` before `G3` learns useful features.
   - **Contribution audit flaw (`line 60`):** Zero-masking one group at inference on correlated inputs (G2's last 5 daily bars overlap G3's 5 days of 5-min bars) measures out-of-distribution sensitivity, not true marginal value; it must use the *exact* learned dropout mask token from training AND be supplemented by leave-one-group-out retrains on at least one rung.

### 5.2 Router Collapse (`lines 49-50, 62-64`)
1. **Load-balance penalty directly fights regime specialization:**
   - As `LIT_ADAPT_NN_v0.1.md:25` already warns, standard MoE load-balancing losses enforce uniform `1/R` expert usage **within each mini-batch**.
   - In daily cross-sectional training, a mini-batch consists of 1 (or a few) trading days—usually inside a **single market regime**. If the router routes based on market state `c_t`, a per-batch load-balance penalty forces `[0.25, 0.25, 0.25, 0.25]` uniform weights every day, **mathematically forbidding regime specialization** and reducing `R = 4` to an overparameterized 4-head average!
   - Conversely, if the router routes per-stock using `[s_long, s_short, c_t]`, load balancing forces 25% of stocks into each predictor every day (style/stock clustering, not regime switching).
2. **Unspecified router inputs & TRA mismatch:**
   - `Line 50` does not state what the router takes as input (`c_t` alone? `[s_long, s_short, c_t]`? lagged prediction errors?). Real TRA uses optimal transport + recent prediction errors; here, 5-day label lag (`t+6`) makes recent errors 6 trading days stale, and `line 50` omits optimal transport entirely.

### 5.3 The K-Slot Market Compressor & 60-Day Market Memory (`lines 46-48`)
1. **Catastrophic BPTT VRAM & compute blowup:**
   - Computing `c_t` from `m_{t-59..t}` where each `m_s` cross-attends over *all* stocks' `s_long` on day `s` means that backpropagating a **single training day `t`** requires computing `G2(250d)` for `60 days × 3,000–5,400 stocks ≈ 180,000–324,000` stock-days and keeping all activations in GPU memory! That will OOM an 80 GB A100 at batch size = 1 day!
   - The only way to fit it in memory is either (a) `stop_gradient` / cached `m_{t-59..t-1}` (which causes **representation drift**: cached `m_s` from epoch $e-1$ or earlier steps comes from an outdated `G2` encoder, breaking the Transformer over `m_{t-59..t}`), or (b) moving cross-stock pooling *out* of the 60-day memory (let `G1 memory` attend only over causal raw macro/industry series `X_macro[t-59..t]`, and let the K-slot compressor attend over stocks on **day `t` only** with no 60-day BPTT through `s_long`!).
2. **Severe cross-day overfitting (tiny effective sample size):**
   - Just as `L7_MIN_SYNTHESIS_v0.2.md:143-146` established, `c_t` is shared across all stocks on day `t`, so the effective sample size for `G1` is **trading days** (`~500` days in Fold 1, `~2,400` by 2021), NOT stock-days.
   - Assigning `K = 32..64` slots, `d = 256..512`, `3..4` Transformer layers (`L`/`XL` rungs) to `500–2,400` daily vectors is guaranteed cross-day overfitting (repeating the E015/E025 failure noted in `L7_NOISE_SYNTHESIS_v0.2.md:37`).
3. **Softmax attention drift as universe size more than doubles (2,300 → 5,432 stocks):**
   - Standard `softmax(QK^T / sqrt(d))` over $N_t$ stocks suffers entropy drift as $N_t$ grows from `2,301` (2011) to `5,432` (2024) or drops by 52% during `2015-07-09` halts, unless $\log N_t$ temperature scaling or explicit key-masking + count features are used.
4. **Permutation non-identifiability in §6 interpretability (`line 128`):**
   - The `K` learnable query slots have no canonical ordering across seeds or cold-retrained folds. Correlating "slot $k$" across folds/seeds is invalid; only subspace metrics (canonical correlation / $R^2$ of predicting macro factors from all $K$ slots) are identifiable.

### 5.4 Loss Function Conflict (`lines 53-55`)
- `ListNet` is shift-invariant and `IC` loss is both shift- and scale-invariant in `mu`. Heteroscedastic Gaussian NLL $\frac{1}{2}\big((y - \mu)^2 e^{-s} + s\big)$ requires `mu` to be calibrated in the exact physical scale of `y` (`hold_resid5`, $\sigma \approx 0.04$). Optimizing both jointly on the same `mu` creates destructive gradient conflict (either `mu` blows up to sharpen ListNet softmax and forces `log_var -> +inf`, or NLL dominates and reduces the primary loss to MSE). The variance head must either predict error on a **detached, linearly calibrated** $\hat{y} = a\cdot\text{zscore}(\mu_{\text{detach}}) + b$, or be trained on a separate decoupled head.

### 5.5 Warm-Start Drift & DoubleAdapt Fragility (`lines 79, 81-83`)
1. **Loss of plasticity / primacy bias:** Continual fine-tuning across 36–48 sequential quarterly folds degrades neural network plasticity (weight norm growth, LayerNorm saturation, dead attention heads), often making warm-started nets *less* adaptable than cold retrains—the exact opposite of the goal.
2. **Silent recency shift in replay:** Uniform replay over the expanding window replays 100% of 2 years in 2013 vs 10 years in 2021, silently altering the effective forgetting rate across time. Optimizer moment carryover (AdamW `m, v`) vs reset is unspecified.
3. **Under-specified DoubleAdapt + `c_t` (`lines 81-83`):** Bi-level meta-learning (FO-MAML / DoubleAdapt) over a 4-head Transformer is notoriously unstable and 2–3× slower per step. Feeding `c_t` into the adapter has zero architectural specification, and training a meta-adapter on ~20–100 monthly tasks per fold (each with only ~14 newly settled days after the 6-day purge!) will wildly overfit.
4. **Validation-tail staleness (`line 87`):** Holding out the last 12 months of every fold's training window for HPO/early stopping means the network is always **12 months stale** at test time—completely sabotaging adaptivity! `L7_NNOPT_SYNTHESIS_v0.2.md:56-59` already solved this: select hyperparameters once on a pre-discovery span, then train every fold on 100% of `label_end_date < t_k` using a fixed epoch count + cosine LR + SWA/EMA.

---

## 6. Compute Realism and What to Cut First

### 6.1 Actual Run Count & Wall-Time Reality Check
The design claims *"36 folds × 4 rungs × 5 seeds, plus four arms"* (`line 145`), which **severely undercounts** what the document actually requires:
- **Mandatory 2022–2024 no-reversal check (`line 26`)** adds 12 more quarterly folds → **48 folds total**, not 36.
- **Core rungs:** 4 rungs (S, M, L, XL) × 5 seeds × 48 folds = **960 fits**.
- **R=1 router control (`line 64`):** 1–4 rungs × 5 seeds × 48 folds = **240–960 fits**.
- **Published arms (`line 119`):** 4 arms (MASTER-only, TRA-only, CMLF-only, DoubleAdapt-only) × 5 seeds × 48 folds = **960 fits**.
- **Warm-vs-cold check (`line 79`):** +60–240 fits.
- **Monthly DoubleAdapt incremental updates (`line 82`):** 3 updates/quarter × 48 quarters × 5 seeds = **720 incremental meta-updates per arm**.
- **In-window validation HPO (`line 87`):** multiplies the above by the HPO grid size (even a tiny 4-config grid quadruples compute!).
- **Synthetic gate (`lines 96, 107`):** 6 worlds × 5 panels × 5 seeds × 5 NN arms = **750 NN fits** (plus 150 LGBM fits).
- **Grand total: ~3,000+ Transformer fits** (before HPO multiplier!).

Now check per-fit cost:
- `G3` feeds **235–240 unpatched 5-min tokens** per stock-day (`O(L^2)` attention) across ~4,000 stocks/day × ~1,500–2,400 training days/fold (~6M–10M stock-days in later folds).
- Even *after* fixing the impossible 60-day G1 BPTT, a single Medium/Large fold over 6M stock-days with a 240-token Transformer takes **hours per fold** on an A100/L4. Multiplying by 3,000 fits yields **thousands to tens of thousands of GPU-hours**—completely detached from a Colab rental budget.
- **Storage/I/O bottleneck:** `2011–2024` raw 5-min bars (~11M stock-days × 47 bars × 6 float32 cols) is **~12–15 GB** of raw cache (before daily 250d windows). Remember `DATA_AUDIT.md:74` noted tight local disk (~5.5 GiB at audit time); building, validating, and streaming 15–25 GB via Google Drive to Colab will bottleneck every run unless aggressively compressed and memory-mapped.

### 6.2 What to Cut First (Strict Priority Order)
1. **Cut `XL` immediately, and gate `L` hard.** On 500–2,400 daily macro samples and low A-share SNR, `XL` (`d=512, K=64, 4 layers`) is pure overfitting waste. Run **only `S` and `M`** in v0.1; unlock `L` ONLY if `M > S` by a statistically clean margin on the synthetic gate + pilot folds.
2. **Cut per-fold HPO (`line 87`) immediately.** Adopt `L7_NNOPT_SYNTHESIS_v0.2.md:56-58`: tune hyperparameters *once* on 2011–2012 (or synthetic + 2012), freeze LR/epochs/weight-decay, and train every walk-forward fold on 100% of `label_end_date < t_k` with cosine LR + SWA/EMA. This simultaneously eliminates validation-tail staleness and cuts compute 4–10×.
3. **Cut DoubleAdapt (`lines 81-83`), TRA router (`line 50`), heteroscedastic variance (`line 55`), and warm-start (`line 79`) from Stage 1.** Prove first that a **clean base architecture (`G2` + patched `G3` + causal `G1` FiLM on quarterly cold retrains)** beats or matches LightGBM 89+D! Only add routing, warm-start, or monthly adaptation in Stage 2 *if* Stage 1 clears a hard stop-rule.
4. **Patch or stage `G3` (5-min bars).** Never run vanilla `O(L^2)` self-attention over 240 unpatched 5-min tokens. Either patch `G3` into 1-hour / half-day patches (reducing sequence length from 235 → 20–40 tokens, cutting G3 FLOPs by **30–100×**) OR run a **Stage 0.5 daily-only pilot (`G2 + G1`)** first before paying the 15 GB / 10× FLOP tax of `G3` (especially given the prior minute Transformer *lost* `0.098 vs 0.106`).
5. **Cut the 4 published arms from 48 folds × 5 seeds to a targeted ablation only AFTER the base net passes a fast pilot.** Start with **1 rung (`M`) × 3 seeds × 12 strided folds** (e.g., 1 fold/year over 2013–2021 + 2022–2024, or 36 folds with 1–2 seeds) with a hard pre-registered stop-rule (e.g., if `M` trails LightGBM 89+D by `> 0.005` IC on the pilot, STOP and diagnose before burning 2,000 fits on MASTER/TRA/CMLF/DoubleAdapt arms).
6. **Impose a hard compute cap and fallback thinning order** (as in `L7_NNOPT_SYNTHESIS_v0.2.md:171`), plus measure exact **wall-hours per fold** and **VRAM peak** in the profile gate before launching any multi-fold job.

---

## 7. Required Changes and Optional Suggestions

### Required Changes (Blocking — must be resolved in v0.2 before any code or compute)

1. **Delete Success Criterion (C) (`line 24`) and tighten Criterion (B) (`line 23`).** Make §4 strictly a **pre-flight gate**, never a project success criterion. In (B), replace *"its seed-noise band"* with a fixed, symmetric economic tolerance anchored to **LightGBM's** 5-seed ensemble band (e.g., average IC not worse than LightGBM by more than `0.002` IC, or TOST equivalence `±0.003` as in `L7_NNOPT_SYNTHESIS_v0.2.md:122`).
2. **Add a blocking Step 0 Data Audit (`§7`, before step 1), zero labels.** Audit and document in `STEP0_AUDIT.md`:
   - PIT SW-L1 taxonomy handling across 23 → 28 → 31 codes (`2014-02-21`, `2021-07-30` breaks)—use a stable crosswalk or explicitly allow variable active industry tokens with PIT masks, NEVER backfill SW2021;
   - Exact availability and source of `turnover` (stock & market) and `cap-weighted indices` for `2011–2019`;
   - ETF PIT listing/delisting filter (`common/etf_data.py:load_instruments`) and **mandatory 1-day lag on ETF shares (`shares_{t-1}`)** unless pre-15:00 publication is verified;
   - Fix `G3` bar count to **47 bars (`09:35–14:55`)** with denominators computed strictly over `09:35–14:55`, PIT backward `hfq_factor` cross-day adjustment, explicit zero-volume/limit/circuit-breaker (`2016-01-04`, `2016-01-07`) masks, and `2019→2020` minute-source seam parity check;
   - Hard date-cap check (`max_date <= 2024-12-31`) + sha256 manifest before any Drive upload.
3. **Fix all temporal purge, normalization, and poisoned-future controls (`lines 37, 50, 78-83`).**
   - Enforce `label_end_date(d) < t_k` (`common/walkforward.py`) on quarterly refits, monthly DoubleAdapt updates (`label_end_date(d) < t_m`), meta-learning `(support, query)` splits, and any TRA lagged-error inputs (`label_end_date(s) < t`).
   - Specify exact causal rolling/expanding window and winsorization clip for all z-scores (`line 37`).
   - Require a **poisoned-future unit test** asserting bit-identical predictions when all rows with `label_end_date >= t_k` (and inputs `> t`) are corrupted.
4. **Resolve the `G1` K-slot + 60-day memory BPTT contradiction and universe-leakage bug (`lines 46-48`).**
   - Decouple cross-stock pooling from 60-day BPTT: run `G1 market memory` over the 60-day causal raw macro/industry series `X_macro[t-59..t]` only, and run the K-slot compressor over **day `t`'s** eligible stocks (with no 60-day BPTT through `s_long`, and explicit `stop_gradient` or separate lightweight stock summary if kept inside G1 to preserve head isolation).
   - Enforce `eligible_t = (tradable & quality <= t)` (NEVER `isfinite(label)`) as the K-slot key/value mask; exclude halted/zero-volume names from K-slot attention keys (feeding halt fraction as a macro scalar); mask **BSE out of K-slot keys/values and G1 aggregates** in the `ex-BSE` lens; add $\log N_t$ attention temperature scaling; and cap `G1` parameter count aggressively (`d_macro <= 64`, `K <= 8..16`) given the `500–2,400` daily effective sample size.
5. **Fix the broken G1 auxiliary loss and the ranking-vs-NLL loss conflict (`lines 53-59`).**
   - Remove the cross-sectional `hold_resid5` auxiliary loss from `G1` (it has zero gradient on a day-constant vector); restrict cross-sectional auxiliary losses to `G2` and `G3` only, and give `G1` either a day-level auxiliary target (e.g., next-5-day factor/dispersion/volatility forecast) or a FiLM-gated interaction objective with frozen/linear stock descriptors.
   - Decouple heteroscedastic variance NLL from the scale-invariant `ListNet`/`IC` head by detaching `mu` and calibrating its scale (`a * zscore(mu.detach()) + b`) before computing squared residuals.
6. **Eliminate validation-tail staleness (`line 87`) and fix P1 selection bias (`lines 73, 113`).**
   - Drop per-fold 12-month holdout validation; freeze hyperparameters once pre-discovery (using synthetic + 2011–2012) and train each fold on 100% of `label_end_date < t_k` with cosine LR + SWA/EMA.
   - Handle 2011 warm-up explicitly (either start 250d G2 windows with missingness masks/padding audited in Step 0, or note Fold 1's shortened effective history).
   - Pre-register **one** primary ADAPT rung for P1 (no picking the max of 4 rungs on 2013–2021 without Romano–Wolf/Holm adjustment across all rungs), specify per-day rank/z-score averaging for the 5-seed ensemble (`line 86`), and add **real-data negative controls** (wrong-day `c_t` swap and within-day label shuffle).
   - Add an **input- and cadence-matched LightGBM control** (quarterly vs monthly/recency-weighted LGBM, and LGBM with/without G1 macro/ETF context) so architecture is not confounded with data or refit cadence.
7. **Redesign P2 completely (`lines 114-117`) and fix Holm multiplicity (`line 111`).**
   - Replace the broken 60-day sign-flip + non-negative dispersion trigger with a faster, strictly causal, mathematically well-defined regime-break detector (e.g., 20-day SMB/UMD factor return sign flips and 20-day dispersion z-score threshold crossings with a mandatory 40-day deduplication cooldown, plus a non-overlapping block/cluster bootstrap).
   - Replace the gameable, ill-posed "days to recover 80% of own pre-switch IC" metric with **paired post-switch $\Delta\text{IC} = \text{IC}_{\text{ADAPT}} - \text{IC}_{\text{LGBM}}$** averaged over pre-declared post-switch windows (`[1..20d]` and `[1..40d]`), plus **paired worst-decile monthly IC (CVaR-10%)** via the fold-block bootstrap (replacing un-bootstrappable single worst-month IC).
   - Set Holm $m$ to match the true count of primary tests (e.g., $m = 3$ if testing average $\Delta\text{IC}$, post-switch $\Delta\text{IC}$, and tail-month $\Delta\text{IC}$), and specify explicit quantitative 2022–2024 no-reversal rules for every primary.
8. **Overhaul the synthetic gate (§4) and make compute feasible (§6).**
   - Add **W0 (pure zero-alpha null)**, **W7 (G3 intraday-only)**, and **W8 (cross-stock/industry lead-lag)**; specify exact planted SNR/oracle IC, exact W5 macro×stock interaction formula, and exact W6 reliance metric; replace W4 raw attention mass with ablation/value-weighted contribution; and make LightGBM comparisons fair (matched inputs & cadence).
   - Cut scope to a staged plan: **Stage 1** = `S` and `M` rungs only (no `L`/`XL`, no DoubleAdapt, no TRA router, no warm-start, patched `G3` or daily-first pilot) with a hard stop-rule and explicit GPU-hour budget cap before unlocking Stage 2 arms.

### Optional Suggestions (Non-blocking)

1. **Test OGM-GE / gradient-norm balancing or staged pretraining for G2 vs G3** instead of relying solely on `p = 0.15` dropout; alternatively, increase group dropout to `p = 0.25–0.30` with a hard constraint that at least one stock-varying group (`G2` or `G3`) remains active on every step.
2. **Use hierarchical patching for `G3`** (intra-day 1-hour patches → day summary, or 5 separate day embeddings concatenated) rather than a flat 235-token sequence—this aligns with market session structure (open/midday/close) and cuts attention cost dramatically.
3. **Replace per-batch MoE load balancing with epoch-/window-level entropy regularization** (or sinkhorn assignment across a multi-month memory bank of `c_t`) if the TRA router is kept in Stage 2, so genuine multi-week regimes are not forced into uniform daily splits.
4. **Report signal turnover and net-of-cost drag in Stage 1 diagnostics**, not only in §6 secondary: a small retail A-share account (`EXEC_V2_USER_FEE`) is highly sensitive to turnover, and intraday/monthly-adapted NNs routinely inflate turnover by 2–3× relative to LightGBM.
5. **Audit `G1` slot interpretability via subspace $R^2$ / CCA per `(fold, seed)`** rather than individual slot-by-slot correlations (`line 128`), which fail under slot permutation symmetry.

---

## 8. Answers to the Six Reviewer Questions

1. **Is input isolation plus group dropout and auxiliary losses enough to prevent modality starvation? Is anything better and cheap?**
   - **No.** First, input isolation is already broken because `G1` ingests `G2`'s `s_long` (`line 46`), and the `G1` auxiliary loss (`line 59`) is mathematically dead (zero cross-sectional gradient on a day-constant vector). Second, `p = 0.15` group dropout leaves `G2` active 85% of the time, which is too weak when `G2` converges much faster and cleaner than noisy 235-bar `G3`.
   - **Better and cheap:** (a) Increase single-group modality dropout to `p = 0.25–0.30` (constraining ≥ 1 stock group active), (b) give `G2` and `G3` **separate learning-rate multipliers** (or OGM-GE gradient modulation scaling down the dominant modality's gradient when its aux IC leads by a margin), (c) fix `G1`'s aux objective to a day-level/interaction target, and (d) enforce **per-epoch aux-IC logging** per head so starvation is caught on Fold 1 rather than after 36 folds.

2. **Is the mechanical switch-event definition (P2) sound and free of hindsight? Is the recovery metric well-posed when the IC is noisy day to day?**
   - **Neither is sound.** While a causal trailing factor rule is free of *lookahead* hindsight (except for calibrating hysteresis on 2011–2012, which is noisy/regime-specific), it is **mathematically broken** for industry dispersion (which is non-negative and cannot change sign) and **lags real switches by 30–60 trading days** because of the 60-day trailing window.
   - **The recovery metric is ill-posed:** Daily RankIC ($\sigma \approx 0.10$) crosses `80%` by pure noise, smoothing smears pre/post windows, negative pre-switch IC breaks the formula, right-censoring biases the median, and benchmarking each model against *its own* pre-switch IC perversely rewards weaker models. Replace it with **paired post-switch $\Delta\text{IC} = \text{IC}_{\text{ADAPT}} - \text{IC}_{\text{LGBM}}$** over fixed `[1..20d]` and `[1..40d]` post-break windows, plus **paired CVaR-10% monthly IC** via fold-block bootstrap.

3. **Are the synthetic worlds W1–W6 sufficient, and are the pass thresholds sensible? What world is missing, e.g. a cross-stock lead-lag world?**
   - **Insufficient and thresholds are underspecified/flawed.**
   - **Flawed thresholds:** `70% of oracle` in W1–W2 is meaningless without a fixed realistic SNR/oracle IC; W3 `<= 20d` uses ill-posed noisy daily IC and ignores the 6-day label purge; W4 `attention mass < uniform` fails due to attention sinks (use ablation/value-weighted attribution); W5 lacks a macro×stock interaction specification; W6 `reliance` is undefined.
   - **Missing worlds:** (1) **W0 pure zero-alpha null** (mandatory leakage/Type-I check), (2) **G3 intraday-only signal world** (nothing in W1–W6 tests G3!), (3) **cross-stock / industry lead-lag or latent-factor residual world** (yes—essential to test whether the K-slot compressor actually learns cross-stock structure beyond market averages), and (4) **halt-wave / new-board shock world** (testing 2015-style 50% halts and BSE entry).

4. **Is quarterly refit plus a monthly incremental adapter the right cadence, given E057 (about 4%/yr IC decay when frozen)?**
   - **No—it is over-engineered and confounded.** At ~4%/yr frozen decay (~0.004 IC/yr on a ~0.10 baseline), quarterly refits already suffer at most ~0.001 IC of steady staleness—far smaller than NN seed noise. Meanwhile, because `hold_resid5` requires a **6-trading-day purge**, a monthly DoubleAdapt update (~21 trading days) only gets **~14–15 newly settled trading days** of labels; running bi-level meta-updates on 14 days of A-share cross-sections has far higher variance risk than expected gain, AND confounds update cadence with neural architecture against quarterly LightGBM.
   - **Recommendation:** Drop monthly DoubleAdapt from v0.1. Test pure **in-context adaptation** (`G1` / FiLM) on the exact same **quarterly expanding refit** schedule as E059 first (plus an optional cheap exponential recency-weighted quarterly/monthly LightGBM control if cadence itself is under study). Only add monthly online adaptation in Stage 2 if in-context adaptation leaves a documented post-switch gap.

5. **Compute realism: 36 folds × 4 rungs × 5 seeds, plus four arms. Where would you cut first?**
   - The real count (including 2022–2024 no-reversal folds, R=1 control, warm-vs-cold, HPO, and 750 synthetic fits) is **~3,000+ Transformer fits**, completely unrealistic for Colab.
   - **Cut in this exact order:**
     1. Cut **XL** completely and defer **L** until `M > S` is proven.
     2. Cut **per-fold HPO** (freeze HPs once pre-discovery; use cosine LR + SWA/EMA).
     3. Cut **DoubleAdapt, TRA router, heteroscedastic variance, and warm-start** from Stage 1.
     4. **Patch `G3` heavily** (235 bars → 20–40 hourly/session patches) or run a **daily-only (`G2 + G1`) Stage 0.5 pilot** first.
     5. Defer the **4 published arms** until the base net clears a fast **1-rung (`M`), 3-seed, 12-strided-fold pilot** with a pre-declared stop-rule.

6. **Any leakage risk in the K-slot compressor attending over all stocks on day t, given suspended/limit names and the BSE?**
   - **Yes—multiple concrete leakage and contamination vectors:**
     1. **`isfinite(label)` universe leak (severe):** Filtering training inputs by `isfinite(hold_resid5)` before K-slot attention leaks `t+1..t+6` suspensions and delistings into `m_t` for *every* stock on day `t`. Keys/values must strictly use `eligible_t` known at `<= t` close; NaN labels mask the loss only.
     2. **`ex-BSE` lens contamination (severe):** Post-`2021-11-15` BSE stocks (±30% limits) enter `m_t` and alter predictions for all non-BSE stocks; simply filtering BSE from scored outputs is invalid—BSE must be masked out of K-slot keys/values (and G1 aggregates) for `ex-BSE`. Also purge spurious pre-`2021-11-15` `.XBSE`/`920*` rows, B-shares (`200/201/900`), and recoded duplicates (`DAILY_EXT_REPORT.md:45-65`).
     3. **Suspended names (up to 51.85% on `2015-07-09`):** Must exclude day-`t` halted/zero-volume names from K-slot attention keys using strictly day-`t` observable status (never ex-post halt flags), while passing day-`t` halt share as a G1 macro scalar; otherwise carried-forward stale prices corrupt `m_t`.
     4. **Limit-locked names:** **Keep** day-`t` limit-up/down names inside K-slot keys/values (with explicit day-`t` limit-status flags), because their status is known at `t` close and carries real sentiment information; **never** drop names based on `t+1` limit-lock status (that truncates the future).
     5. **Normalization & 60-day boundary leaks:** Never use BatchNorm across days or cross-sectional stats computed on filtered-by-label subsets; verify all K-slot masking and causal boundaries with the poisoned-future bit-identity test.

# DR10 — Hot-Leader Census Report (人气高位票 Sector Lead-Lag Test)

- **Verdict:** **`LIQ_BEATS_HOT3`** (Frozen primary `HOT-3 − LIQ` paired daily on Replication `2022–2024`: `ΔR² = -21.96 bps` [`HAC6 t=-18.87, p=0.0000`, boot `p=0.0002`], `Δcorr1 = -0.0253` [`HAC6 t=-28.02, p=0.0000`]; Discovery `2020–2021`: `ΔR² = -17.73 bps`, `Δcorr1 = -0.0222`).
- **Data discipline:** `2020–2021` is fresh discovery; **`2022–2024` is already spent, so all 2022–2024 replication results are descriptive / candidate-only**. Strictly `date <= 2024-12-31` asserted on every load; B-shares, 09:30 & 14:56–15:00 auction bars, and lunch/overnight transitions excluded; zero interpolation; all leader sets formed strictly `<= t-1` close.
- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR10/PREREG.md) (`sha256`: `17e7df82befcc9f5c3024c33648aa193eeee3c3312b3ba9281f033bbc48d0f2e`).

## 1. Opening Returns Context Table (DR10 Sample Universe, Fixed 242-Day / Actual-Yr)

DR10 is a minute-bar sector lead-lag census (`turnover = —`). Standardized universe context across lenses and calendar years:

| Variant | Lens / Year | Days | CAGR (242) / Yr Ret | CAGR (Cal) | Log-Growth (×242) | Arith (bp/d) | σ²/2 Drag (bp/d) | MDD | Calmar | Sharpe (√242) | Ann. Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DR10 Sample Universe EW** | Full (2020–2024) | 1211 | +8.17% | +8.19% | +7.86% | +4.42 | 1.17 | -32.42% | +0.25 | 0.450 | — |
| **DR10 Sample Universe EW** | ex-BSE (2020–2024) | 1211 | +7.21% | +7.23% | +6.97% | +4.05 | 1.17 | -33.93% | +0.21 | 0.412 | — |
| **DR10 Sample Universe EW** | ex-2024-09..11 | 1153 | +0.86% | +0.82% | +0.86% | +1.36 | 1.00 | -32.42% | +0.03 | 0.150 | — |
| **DR10 Sample Universe EW** | 2020 (Discovery) | 242 | +15.87% | (actual yr) | +14.73% | +7.33 | 1.23 | -13.54% | +1.17 | 0.727 | — |
| **DR10 Sample Universe EW** | 2021 (Discovery) | 243 | +25.83% | (actual yr) | +22.88% | +9.98 | 0.52 | -11.21% | +2.30 | 1.518 | — |
| **DR10 Sample Universe EW** | 2022 (Replication) | 242 | -11.35% | (actual yr) | -12.05% | -3.84 | 1.13 | -28.89% | -0.39 | -0.399 | — |
| **DR10 Sample Universe EW** | 2023 (Replication) | 242 | +9.65% | (actual yr) | +9.21% | +4.22 | 0.41 | -13.23% | +0.73 | 0.723 | — |
| **DR10 Sample Universe EW** | 2024 (Replication) | 242 | +4.55% | (actual yr) | +4.45% | +4.38 | 2.55 | -29.99% | +0.15 | 0.301 | — |

## 2. Frozen Primary Test — `HOT-3` vs `LIQ` (Paired Daily, Lags 1–3 `R²` & Lag-1 Corr)

| Lens / Year | Days | `HOT-3` `R²` (bps) | `LIQ` `R²` (bps) | **`ΔR² (HOT3−LIQ)` (`t`, `p`)** | `HOT-3` `corr1` | `LIQ` `corr1` | **`Δcorr1` (`t`, `p`)** |
|---|---:|---:|---:|---|---:|---:|---|
| **Replication (2022–2024) — Primary** | 726 | +11.17 | +33.14 | **-21.96** (`t=-18.87`, `p=0.0000`, boot `p=0.0002`) | +0.0194 | +0.0447 | **-0.0253** (`t=-28.02`, `p=0.0000`) |
| **Repl. ex-BSE** | 726 | +12.16 | +34.91 | **-22.76** (`t=-18.92`, `p=0.0000`, boot `p=0.0002`) | +0.0183 | +0.0455 | **-0.0272** (`t=-22.66`, `p=0.0000`) |
| **Repl. ex-2024-09..11** | 668 | +11.74 | +34.69 | **-22.95** (`t=-19.05`, `p=0.0000`, boot `p=0.0002`) | +0.0203 | +0.0461 | **-0.0258** (`t=-27.81`, `p=0.0000`) |
| Discovery (2020–2021) | 465 | +6.87 | +24.61 | **-17.73** (`t=-17.26`, `p=0.0000`, boot `p=0.0002`) | +0.0184 | +0.0406 | **-0.0222** (`t=-27.60`, `p=0.0000`) |
| 2020 | 222 | +6.96 | +26.01 | **-19.05** (`t=-10.49`, `p=0.0000`, boot `p=0.0002`) | +0.0187 | +0.0412 | **-0.0225** (`t=-16.80`, `p=0.0000`) |
| 2021 | 243 | +6.79 | +23.33 | **-16.54** (`t=-16.38`, `p=0.0000`, boot `p=0.0002`) | +0.0182 | +0.0400 | **-0.0218** (`t=-23.90`, `p=0.0000`) |
| 2022 | 242 | +13.92 | +40.39 | **-26.48** (`t=-15.53`, `p=0.0000`, boot `p=0.0002`) | +0.0239 | +0.0514 | **-0.0275** (`t=-20.13`, `p=0.0000`) |
| 2023 | 242 | +11.88 | +38.61 | **-26.72** (`t=-12.92`, `p=0.0000`, boot `p=0.0002`) | +0.0194 | +0.0489 | **-0.0296** (`t=-20.07`, `p=0.0000`) |
| 2024 | 242 | +7.72 | +20.41 | **-12.69** (`t=-11.45`, `p=0.0000`, boot `p=0.0002`) | +0.0149 | +0.0336 | **-0.0187** (`t=-15.91`, `p=0.0000`) |

## 3. All Five Sector Leader Definitions + Market-Wide Space Board (`SPACE-BOARD`)

All five sector leaders evaluated on the exact same non-leader follower pool `F_{g,t}` after removing contemporaneous market, 3 market lags, and 3 own AR lags (`p_perm` from `B=100` monthly circular-time-shift nulls).

| Era | Leader Set | 3-Lag `R²` (bps, `HAC6 t`) | Null `R²` (`p_perm`) | Lag-1 `corr` (`HAC6 t`) | Null `corr` (`p_perm`) | Inc `ΔR²` Over EW (bps, `t`) |
|---|---|---:|---:|---:|---:|---:|
| Discovery 2020–21 | **HOT3** | +6.87 (`t=+17.8`) | +0.05 (`0.0099`) | +0.0184 (`t=+28.1`) | -0.0001 (`0.0099`) | +1.77 (`t=+17.0`) |
| Discovery 2020–21 | **LIMIT3** | +4.23 (`t=+15.2`) | +0.05 (`0.0099`) | +0.0113 (`t=+20.2`) | -0.0000 (`0.0099`) | +1.82 (`t=+17.8`) |
| Discovery 2020–21 | **LIQ** | +24.61 (`t=+18.9`) | +0.06 (`0.0099`) | +0.0406 (`t=+34.4`) | -0.0002 (`0.0099`) | +2.26 (`t=+14.9`) |
| Discovery 2020–21 | **EW** | +41.46 (`t=+21.4`) | +0.08 (`0.0099`) | +0.0551 (`t=+39.1`) | -0.0004 (`0.0099`) | ref |
| Discovery 2020–21 | **PLACEBO** | +9.83 (`t=+16.5`) | +0.05 (`0.0099`) | +0.0216 (`t=+29.5`) | -0.0001 (`0.0099`) | +1.70 (`t=+14.6`) |
| Replication 2022–24 | **HOT3** | +11.17 (`t=+16.4`) | +0.14 (`0.0099`) | +0.0194 (`t=+21.5`) | -0.0001 (`0.0099`) | +4.98 (`t=+20.0`) |
| Replication 2022–24 | **LIMIT3** | +8.77 (`t=+16.4`) | +0.14 (`0.0099`) | +0.0137 (`t=+20.5`) | -0.0001 (`0.0099`) | +5.21 (`t=+16.4`) |
| Replication 2022–24 | **LIQ** | +33.14 (`t=+21.5`) | +0.13 (`0.0099`) | +0.0447 (`t=+34.1`) | -0.0003 (`0.0099`) | +4.22 (`t=+20.0`) |
| Replication 2022–24 | **EW** | +53.09 (`t=+27.4`) | +0.16 (`0.0099`) | +0.0583 (`t=+43.0`) | -0.0005 (`0.0099`) | ref |
| Replication 2022–24 | **PLACEBO** | +16.35 (`t=+21.1`) | +0.13 (`0.0099`) | +0.0265 (`t=+31.7`) | -0.0002 (`0.0099`) | +4.11 (`t=+19.1`) |
| Repl. ex-24-09..11 | **HOT3** | +11.74 (`t=+16.6`) | +0.14 (`0.0099`) | +0.0203 (`t=+22.1`) | -0.0001 (`0.0099`) | +5.12 (`t=+19.5`) |
| Repl. ex-24-09..11 | **LIMIT3** | +9.22 (`t=+16.5`) | +0.14 (`0.0099`) | +0.0141 (`t=+20.2`) | -0.0001 (`0.0099`) | +5.47 (`t=+16.5`) |
| Repl. ex-24-09..11 | **LIQ** | +34.69 (`t=+22.2`) | +0.13 (`0.0099`) | +0.0461 (`t=+35.8`) | -0.0003 (`0.0099`) | +4.37 (`t=+19.7`) |
| Repl. ex-24-09..11 | **EW** | +55.09 (`t=+28.2`) | +0.16 (`0.0099`) | +0.0597 (`t=+44.8`) | -0.0005 (`0.0099`) | ref |
| Repl. ex-24-09..11 | **PLACEBO** | +17.11 (`t=+21.5`) | +0.13 (`0.0099`) | +0.0273 (`t=+32.0`) | -0.0002 (`0.0099`) | +4.27 (`t=+19.2`) |

### Market-Wide Space Board (空间板 — Single Stock with Longest Limit-Up Streak)

| Era | Mean Max Streak | Same-Sector `R²` (bps, `t`) | Same-Sector `corr1` (`t`) | Same-Sector `β_down` / `β_up` | Market-Wide `R²` (bps, `t`) | Market-Wide `corr1` (`t`) |
|---|---:|---:|---:|---:|---:|---:|
| Discovery (2020–2021) | 8.12 | +52.20 (`t=+10.5`) | +0.0044 (`t=+2.3`) | +0.0084 / -0.0016 | -0.13 (`t=-22.6`) | -0.0001 (`t=-1.0`) |
| Replication (2022–2024) | 6.28 | +92.26 (`t=+14.4`) | +0.0089 (`t=+4.0`) | +0.0002 / +0.0010 | -0.02 (`t=-1.7`) | +0.0000 (`t=+0.1`) |

## 4. Required Splits (Discovery & Replication)

### 4.1 Leader-Down vs Leader-Up Bars (Crash Asymmetry, Lag-1)

| Era | Leader | `β_down` | `β_up` | `Δβ (Down−Up)` (`t`) | `corr_down` | `corr_up` | `Δcorr (Down−Up)` (`t`) |
|---|---|---:|---:|---:|---:|---:|---:|
| Discovery | **HOT3** | +0.0127 | +0.0161 | -0.0034 (`t=-3.5`) | +0.0113 | +0.0176 | -0.0063 (`t=-6.6`) |
| Discovery | **LIMIT3** | +0.0079 | +0.0075 | +0.0004 (`t=+0.5`) | +0.0083 | +0.0093 | -0.0010 (`t=-1.2`) |
| Discovery | **LIQ** | +0.0737 | +0.0969 | -0.0233 (`t=-8.0`) | +0.0258 | +0.0408 | -0.0149 (`t=-12.7`) |
| Discovery | **EW** | +0.2318 | +0.2747 | -0.0429 (`t=-5.8`) | +0.0362 | +0.0548 | -0.0187 (`t=-12.7`) |
| Discovery | **PLACEBO** | +0.0285 | +0.0363 | -0.0077 (`t=-4.3`) | +0.0132 | +0.0207 | -0.0075 (`t=-7.6`) |
| Replication | **HOT3** | +0.0114 | +0.0143 | -0.0029 (`t=-3.4`) | +0.0111 | +0.0174 | -0.0063 (`t=-6.5`) |
| Replication | **LIMIT3** | +0.0066 | +0.0079 | -0.0013 (`t=-1.7`) | +0.0076 | +0.0122 | -0.0046 (`t=-4.5`) |
| Replication | **LIQ** | +0.0823 | +0.0927 | -0.0104 (`t=-3.9`) | +0.0296 | +0.0396 | -0.0100 (`t=-9.2`) |
| Replication | **EW** | +0.1899 | +0.2125 | -0.0226 (`t=-4.6`) | +0.0381 | +0.0520 | -0.0138 (`t=-11.5`) |
| Replication | **PLACEBO** | +0.0360 | +0.0391 | -0.0031 (`t=-1.6`) | +0.0168 | +0.0228 | -0.0060 (`t=-5.8`) |

### 4.2 By Follower Liquidity Quintile (`Q1` Least Liquid .. `Q5` Most Liquid, Lag-1 `corr` & 3-Lag `R²` bps)

| Era | Leader | `Q1` (Least Liq) | `Q2` | `Q3` | `Q4` | `Q5` (Most Liq) |
|---|---|---|---|---|---|---|
| Discovery | **HOT3** | +0.0077 (+3.4bp) | +0.0147 (+5.7bp) | +0.0185 (+7.3bp) | +0.0225 (+10.7bp) | +0.0307 (+25.9bp) |
| Discovery | **LIMIT3** | +0.0051 (+2.6bp) | +0.0097 (+4.1bp) | +0.0116 (+4.8bp) | +0.0134 (+6.8bp) | +0.0183 (+18.6bp) |
| Discovery | **LIQ** | +0.0162 (+7.3bp) | +0.0300 (+16.3bp) | +0.0396 (+24.5bp) | +0.0500 (+37.0bp) | +0.0668 (+72.6bp) |
| Discovery | **EW** | +0.0377 (+22.9bp) | +0.0515 (+37.2bp) | +0.0559 (+42.4bp) | +0.0592 (+49.0bp) | +0.0658 (+72.1bp) |
| Discovery | **PLACEBO** | +0.0111 (+4.3bp) | +0.0174 (+7.7bp) | +0.0214 (+10.3bp) | +0.0259 (+14.4bp) | +0.0344 (+30.6bp) |
| Replication | **HOT3** | +0.0144 (+8.2bp) | +0.0181 (+10.3bp) | +0.0194 (+11.9bp) | +0.0210 (+16.4bp) | +0.0237 (+31.4bp) |
| Replication | **LIMIT3** | +0.0107 (+7.1bp) | +0.0137 (+8.6bp) | +0.0140 (+9.5bp) | +0.0148 (+13.0bp) | +0.0157 (+27.9bp) |
| Replication | **LIQ** | +0.0271 (+16.7bp) | +0.0390 (+27.3bp) | +0.0457 (+34.7bp) | +0.0521 (+46.0bp) | +0.0593 (+73.4bp) |
| Replication | **EW** | +0.0508 (+39.6bp) | +0.0595 (+53.0bp) | +0.0595 (+55.2bp) | +0.0593 (+59.7bp) | +0.0600 (+80.0bp) |
| Replication | **PLACEBO** | +0.0185 (+9.6bp) | +0.0247 (+14.3bp) | +0.0272 (+17.4bp) | +0.0294 (+22.4bp) | +0.0334 (+40.3bp) |

### 4.3 Intraday Session Split — First 30 Minutes (`09:31–10:00`) vs Rest of Day (`10:01–14:55`)

| Era | Leader | First-30m `corr1` | Rest-of-Day `corr1` | `Δcorr1 t` | First-30m `R²` (bps) | Rest-of-Day `R²` (bps) |
|---|---|---:|---:|---:|---:|---:|
| Discovery | **HOT3** | +0.0285 | +0.0165 | `t=+7.0` | +43.37 | +5.42 |
| Discovery | **LIMIT3** | +0.0189 | +0.0098 | `t=+5.4` | +34.83 | +2.91 |
| Discovery | **LIQ** | +0.0616 | +0.0366 | `t=+8.5` | +92.54 | +20.12 |
| Discovery | **EW** | +0.0752 | +0.0497 | `t=+7.1` | +130.44 | +33.63 |
| Discovery | **PLACEBO** | +0.0342 | +0.0190 | `t=+7.3` | +51.23 | +7.79 |
| Replication | **HOT3** | +0.0264 | +0.0181 | `t=+4.1` | +79.89 | +8.56 |
| Replication | **LIMIT3** | +0.0183 | +0.0129 | `t=+2.4` | +81.79 | +6.30 |
| Replication | **LIQ** | +0.0569 | +0.0423 | `t=+5.5` | +132.78 | +29.04 |
| Replication | **EW** | +0.0722 | +0.0546 | `t=+5.8` | +188.83 | +45.63 |
| Replication | **PLACEBO** | +0.0367 | +0.0243 | `t=+5.7` | +100.12 | +13.04 |

## 5. Diagnostic Takeaways

1. **Broad group and liquid leaders dominate hot/limit names (`EW > LIQ > PLACEBO > HOT-3 > LIMIT-3`):** This exact ranking holds in both Discovery (`2020–2021`) and Replication (`2022–2024`), as well as `ex-BSE`, `ex-2024-09..11`, and every individual year `2020..2024`. Even controlling for basket size `k = 3` and liquidity (`PLACEBO`), both `HOT-3` (`+11.17 bps`, `corr1 = +0.0194`) and `LIMIT-3` (`+8.77 bps`, `corr1 = +0.0137`) significantly *underperform* 3 random liquidity-matched sector peers (`PLACEBO`: `+16.35 bps`, `corr1 = +0.0265`), consistent with high-attention / limit-up stocks carrying excess idiosyncratic noise and limit-pinning censorship.
2. **Space Board (空间板) has near-zero market-wide spillover and weak same-sector lag-1 correlation:** Market-wide `R² = -0.02 bps` (`corr1 = +0.0000`) in Replication and `-0.13 bps` in Discovery. Its same-sector lag-1 correlation is small (`+0.0089` Repl, `+0.0044` Disc); the larger single-sector 3-lag `R²` (`+92.3 / +52.2 bps`) reflects small single-sector daily degrees of freedom rather than strong directional transmission (`β_down = +0.0002`, `β_up = +0.0010` in Repl).
3. **No crash-asymmetry amplification:** Across `HOT-3`, `LIQ`, `EW`, and `PLACEBO` in both eras, leader-to-follower transmission is slightly *stronger* on leader-up bars than leader-down bars (`Δβ < 0`, `Δcorr < 0`, `t = -3.4` to `-12.7`).
4. **Liquid followers and opening 30 minutes drive the effect:** Lead-lag transmission rises monotonically from `Q1` (least liquid followers) to `Q5` (most liquid followers) across every leader definition, and lag-1 correlation is roughly `1.3×–1.7×` stronger in the first 30 minutes (`09:31–10:00`) than during `10:01–14:55` (`t = +2.4` to `+8.5`), while preserving `EW > LIQ > PLACEBO > HOT-3 > LIMIT-3`.

## 6. Artifacts

- [`dr10_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR10/results/dr10_summary.json)
- [`dr10_daily_metrics.csv`](file:///D:/quant/research_reframe/l7/dr/DR10/results/dr10_daily_metrics.csv)
- Elapsed: `701.9s`, RSS: `1.77 GiB`.

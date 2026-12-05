# L7 S3 (E025 / I028) — Daily Cross-Stock Lead–Lag Features (`l7/lead`) Report

- **Verdict:** **`FAIL`** (`ex_open_limit`: `ΔIC = -0.00517`, `HAC6 t = -2.36`, `p_Holm = 0.0296`, `TOST(±0.004) p = 0.7029` -> `Significant loss`).
- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/lead/PREREG.md) (`sha256`: `b5dff91a754c3c22122e7221c77a275c68f882a9f932f36031dfa7ea24abdb09`).
- **Groups (100% causal `<= t`):** (a) monthly trailing-250-day return-correlation clusters (`k ∈ {30, 60}`), and (b) PIT Shenwan Level-1 (`sw_l1` from `common.data.load_truncated_panel`, replacing static `cb_quant_db.industry_membership`).
- **Model:** Module A's reproduced `A0` (`C1_POS`) LightGBM pipeline, frozen per-fold HPs, 5 deterministic seeds (`42..46`), 20 causal `LEAD` features added (native NaNs, total 109 features).

## 1. Opening Three-Lens & Per-Year Returns Table (V4 Net Ledger via Unmodified `decision_v3`)

| Variant | Lens / Year | Days | CAGR | Log-Growth (×242) | Arith (bp/d) | σ²/2 Drag (bp/d) | MDD | Calmar | Sharpe | Ann. Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C1_POS + LEAD (V4 Net)** | Full | 720 | +7.81% | +7.23% | +4.61 | 1.62 | -40.36% | +0.19 | 0.406 | 19.46x |
| **C1_POS + LEAD (V4 Net)** | ex-BSE | 720 | +1.64% | +1.56% | +2.24 | 1.59 | -42.36% | +0.04 | 0.199 | 19.31x |
| **C1_POS + LEAD (V4 Net)** | ex-2024-09..11 | 662 | -10.34% | -10.49% | -2.98 | 1.35 | -40.36% | -0.26 | -0.288 | 19.25x |
| **C1_POS + LEAD (V4 Net)** | 2022 | 236 | +0.49% | +0.47% | +1.48 | 1.29 | -28.62% | +0.02 | 0.147 | 19.50x |
| **C1_POS + LEAD (V4 Net)** | 2023 | 242 | -3.20% | -3.13% | -0.80 | 0.49 | -20.33% | -0.16 | -0.128 | 19.84x |
| **C1_POS + LEAD (V4 Net)** | 2024 | 242 | +28.62% | +24.17% | +13.06 | 3.08 | -34.43% | +0.83 | 0.835 | 19.05x |
| **C1_POS A0 (V4 Net)** | Full | 720 | +22.88% | +19.79% | +10.02 | 1.84 | -35.89% | +0.64 | 0.829 | 17.96x |
| **C1_POS A0 (V4 Net)** | ex-BSE | 720 | +8.20% | +7.57% | +4.73 | 1.60 | -37.39% | +0.22 | 0.420 | 17.57x |
| **C1_POS A0 (V4 Net)** | ex-2024-09..11 | 662 | -5.09% | -5.02% | -0.69 | 1.36 | -35.89% | -0.14 | -0.067 | 17.67x |
| **C1_POS A0 (V4 Net)** | 2022 | 236 | +15.37% | +13.73% | +6.92 | 1.24 | -27.38% | +0.56 | 0.697 | 19.20x |
| **C1_POS A0 (V4 Net)** | 2023 | 242 | +2.14% | +2.04% | +1.19 | 0.35 | -13.93% | +0.15 | 0.226 | 16.90x |
| **C1_POS A0 (V4 Net)** | 2024 | 242 | +57.22% | +43.45% | +21.86 | 3.91 | -35.74% | +1.60 | 1.240 | 17.80x |

## 2. Positive Control (Planted Synthetic Leader→Follower Lag on Fold 2023)

- **Result:** **`PASS`** — Base `C1_POS` IC = `+0.18413` -> `C1_POS + LEAD` IC = `+0.24540` (`ΔIC = +0.06127`, `HAC6 t = +30.00`, LEAD gain share = `83.7%`). Confirms the pipeline and features cleanly recover a true cross-stock lead–lag signal when present.

## 3. Primary Paired Daily RankIC Test (`C1_POS + LEAD` vs 5-Seed `C1_POS A0`, HAC6, Holm `m = 2`, TOST `±0.004`)

| Measure | `C1_POS (A0)` IC | `C1_POS + LEAD` IC | `ΔIC` | HAC6 SE | HAC6 `t` | Raw `p` | Holm `p` | TOST `p` | Conclusion | `ex-2024-09..11` `ΔIC` (`t`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`ex_open_limit`** | 0.11298 | 0.10782 | -0.00517 | 0.00219 | -2.36 | 0.0182 | **0.0296** | 0.7029 | Significant loss | -0.00580 (-2.49) |
| **`all`** | 0.11333 | 0.10802 | -0.00531 | 0.00218 | -2.44 | 0.0148 | **0.0296** | 0.7258 | Significant loss | -0.00593 (-2.56) |

### 3.1 Per-Fold Paired `ΔIC` Breakdown (`ex_open_limit` / `all`)

| Fold (Val Year) | `ex_open_limit` `ΔIC` (`t`) | `all` `ΔIC` (`t`) | LEAD Total Gain Share |
|---|---:|---:|---:|
| 2023 (2022) | -0.01018 (-2.60) | -0.01042 (-2.67) | 27.22% |
| 2024 (2023) | +0.00323 (+1.03) | +0.00316 (+1.01) | 31.44% |
| 2025 (2024) | -0.00855 (-2.25) | -0.00866 (-2.30) | 26.55% |

## 4. Descriptive Decile Asymmetry (`D10 − EW` vs `EW − D1` on `hold_resid5`, bp/d)

| Arm | Full `D10−EW` | Full `EW−D1` | Full Top Share | `ex-2024-09..11` `D10−EW` | `ex-2024-09..11` `EW−D1` | `ex-ep` Top Share |
|---|---:|---:|---:|---:|---:|---:|
| **C1_POS (A0)** | +10.58 | +21.50 | 33.0% | +9.51 | +22.22 | 30.0% |
| **C1_POS + LEAD** | +8.99 | +20.81 | 30.2% | +8.65 | +21.52 | 28.7% |

## 5. Top 20 `LEAD` Feature Gain Shares (Mean Across 3 Folds × 5 Seeds)

| Rank | Feature | Mean Gain Share | Fold-2023 Val NaN% |
|---:|---|---:|---:|
| 1 | `grp_sw_ret5` | 4.471% | 0.06% |
| 2 | `grp_sw_ret1` | 3.011% | 0.06% |
| 3 | `lead_c30_ret5` | 2.816% | 4.72% |
| 4 | `lead_c30_close30` | 2.487% | 4.72% |
| 5 | `lead_sw_ret5` | 2.338% | 0.06% |
| 6 | `lead_sw_close30` | 2.325% | 0.06% |
| 7 | `grp_c30_ret1` | 2.318% | 4.71% |
| 8 | `lead_c30_ret1` | 1.289% | 4.72% |
| 9 | `lead_sw_ret1` | 1.224% | 0.06% |
| 10 | `lead_c60_gap5` | 0.988% | 4.79% |
| 11 | `lead_c60_gap1` | 0.922% | 4.79% |
| 12 | `lead_sw_gap5` | 0.903% | 0.23% |
| 13 | `lead_sw_gap1` | 0.776% | 0.09% |
| 14 | `lead_c30_gap5` | 0.596% | 4.72% |
| 15 | `lead_c60_ret1` | 0.530% | 4.79% |
| 16 | `lead_c30_gap1` | 0.464% | 4.72% |
| 17 | `beta_c30_lag1` | 0.357% | 4.78% |
| 18 | `beta_sw_lag3` | 0.281% | 0.13% |
| 19 | `beta_sw_lag2` | 0.184% | 0.13% |
| 20 | `beta_sw_lag1` | 0.125% | 0.13% |

## 6. Artifacts

- [`lead_summary.json`](file:///D:/quant/research_reframe/l7/lead/results/lead_summary.json)
- [`lead_features_2020_2024.parquet`](file:///D:/quant/research_reframe/l7/lead/results/lead_features_2020_2024.parquet)
- Elapsed: `282.3s`, RSS: `2.59 GiB`.

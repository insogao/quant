# E049 (`nnopt_seedvar_b1`) — Descriptive Seed-Variance Analysis

> **DESCRIPTIVE ONLY:** Evaluated on the spent `2022–2024` (`726d`) span, strictly `<= 2024-12-31`, using L4 `bf16` jobs `j1–j6` (`s101/s202/s303`) alongside local `orig` (`fp32`). No new pass/fail decisions; nothing adopted.

## N2_expanding_M

| Seed | `IC Full` | `IC ex-BSE` | `IC ex-ep` | `2022/23/24` | `StdB Full/ex-BSE/ex-ep` (`EXEC_v2`) | `LiqBal Full/ex-BSE/ex-ep` (`EXEC_v2`) | `50/50 + L4 ΔIC` |
|---|---:|---:|---:|---|---|---|---|
| `orig` | `0.11374` | `0.11366` | `0.11683` | `0.1176/0.1128/0.1108` | `+12.57% / +11.02% / +3.83%` | `+8.88% / +8.89% / +4.38%` | `+0.00159` (`t=+1.41`) |
| `s101 (j1)` | `0.11417` | `0.11381` | `0.11733` | `0.1186/0.1118/0.1121` | `+16.23% / +13.15% / +6.35%` | `+11.99% / +10.71% / +6.65%` | `+0.00174` (`t=+1.61`) |
| `s202 (j2)` | `0.11280` | `0.11265` | `0.11563` | `0.1169/0.1117/0.1098` | `+12.95% / +11.89% / +4.87%` | `+11.74% / +10.31% / +6.70%` | `+0.00111` (`t=+0.99`) |
| `s303 (j3)` | `0.11451` | `0.11433` | `0.11821` | `0.1200/0.1124/0.1110` | `+14.69% / +12.75% / +6.25%` | `+10.62% / +8.85% / +4.70%` | `+0.00199` (`t=+1.74`) |

- **3-seed L4 bf16 `sd` (`s101/202/303`):** `IC_all sd = 0.00091` (range `0.00171`), `ex-BSE sd = 0.00086`, `ex-ep sd = 0.00131`; `EXEC_v2 StdB LogG sd = 1.64 pp` (ex-ep `0.83 pp`), `LiqBal LogG sd = 0.73 pp` (ex-ep `1.14 pp`); `50/50+L4 ΔIC sd = 0.00045`.
- **4-seed all `sd` (`orig + 3 bf16`):** `IC_all sd = 0.00074`, `StdB Full sd = 1.69 pp`, `LiqBal Full sd = 1.42 pp`, `50/50+L4 ΔIC sd = 0.00037`.
- **Mean pairwise daily rank correlation:** `3 bf16 seeds = 0.9852`, `orig vs bf16 = 0.9857`.
- **3-seed average (descriptive):** rank-avg `IC = 0.11423` (ex-BSE `0.11398`, ex-ep `0.11747`), `StdB Full/ex-ep = +15.28% / +5.83%`, `LiqBal Full/ex-ep = +11.35% / +5.88%`.
- **Context vs E047:** `{'e047_dae_delta_ic': -0.00281, 'dae_abs_over_3seed_nn_sd': 3.09, 'dae_abs_over_4seed_nn_sd': 3.8, 'e047_b1_n4dae_l4_delta_ic': 0.00481, 'b1_delta_over_3seed_nn_sd': 5.29, 'b1_delta_over_3seed_blend_sd': 10.69, 'b1_delta_over_4seed_blend_sd': 13.0}`

## N4_pre_expanding_M

| Seed | `IC Full` | `IC ex-BSE` | `IC ex-ep` | `2022/23/24` | `StdB Full/ex-BSE/ex-ep` (`EXEC_v2`) | `LiqBal Full/ex-BSE/ex-ep` (`EXEC_v2`) | `50/50 + L4 ΔIC` |
|---|---:|---:|---:|---|---|---|---|
| `orig` | `0.11355` | `0.11311` | `0.11609` | `0.1164/0.1072/0.1172` | `+11.34% / +11.60% / +2.95%` | `+12.56% / +13.26% / +7.04%` | `+0.00196` (`t=+1.18`) |
| `s101 (j4)` | `0.11480` | `0.11461` | `0.11794` | `0.1160/0.1107/0.1178` | `+13.90% / +12.04% / +6.30%` | `+14.65% / +13.72% / +9.52%` | `+0.00264` (`t=+1.76`) |
| `s202 (j5)` | `0.11581` | `0.11536` | `0.11889` | `0.1163/0.1100/0.1213` | `+12.37% / +11.41% / +3.60%` | `+12.81% / +14.96% / +7.21%` | `+0.00302` (`t=+1.93`) |
| `s303 (j6)` | `0.11537` | `0.11421` | `0.11774` | `0.1170/0.1099/0.1193` | `+9.68% / +7.62% / +0.41%` | `+10.98% / +11.22% / +5.57%` | `+0.00276` (`t=+1.75`) |

- **3-seed L4 bf16 `sd` (`s101/202/303`):** `IC_all sd = 0.00051` (range `0.00101`), `ex-BSE sd = 0.00058`, `ex-ep sd = 0.00061`; `EXEC_v2 StdB LogG sd = 2.14 pp` (ex-ep `2.95 pp`), `LiqBal LogG sd = 1.84 pp` (ex-ep `1.98 pp`); `50/50+L4 ΔIC sd = 0.00019`.
- **4-seed all `sd` (`orig + 3 bf16`):** `IC_all sd = 0.00098`, `StdB Full sd = 1.77 pp`, `LiqBal Full sd = 1.50 pp`, `50/50+L4 ΔIC sd = 0.00045`.
- **Mean pairwise daily rank correlation:** `3 bf16 seeds = 0.964`, `orig vs bf16 = 0.9631`.
- **3-seed average (descriptive):** rank-avg `IC = 0.11631` (ex-BSE `0.11565`, ex-ep `0.11918`), `StdB Full/ex-ep = +12.24% / +3.98%`, `LiqBal Full/ex-ep = +14.20% / +9.62%`.
- **Context vs E047:** `{'e047_dae_delta_ic': 0.00224, 'dae_abs_over_3seed_nn_sd': 4.39, 'dae_abs_over_4seed_nn_sd': 2.29, 'e047_b1_n4dae_l4_delta_ic': 0.00481, 'b1_delta_over_3seed_nn_sd': 9.43, 'b1_delta_over_3seed_blend_sd': 25.32, 'b1_delta_over_4seed_blend_sd': 10.69}`

## Precision Bridge (Refit-1 `2022-01`)
```json
{
  "same_seed_orig_bf16_vs_local_fp32_refit1": {
    "path": "G:\\\u6211\u7684\u4e91\u7aef\u786c\u76d8\\quant_colab\\nnopt_seedvar_b1\\results\\sanity_colab\\N4_pre_expanding_M_orig_f1.parquet",
    "n_rows": 88972,
    "n_days": 19,
    "date_min": "2022-01-04",
    "date_max": "2022-01-28",
    "local_fp32_ic": 0.15355,
    "cand_bf16_ic": 0.15708,
    "delta_ic": 0.00353,
    "mean_daily_rank_corr": 0.9932,
    "pooled_pearson_corr": 0.9917,
    "mean_abs_diff": 0.73192,
    "max_abs_diff": 5.54294
  },
  "diff_seed_j4_s101_bf16_vs_local_fp32_refit1": {
    "path": "D:\\quant\\research_reframe\\l7\\nnopt\\results\\seedvar_b1\\j4\\N4_pre_expanding_M_s101.parquet",
    "n_rows": 88972,
    "n_days": 19,
    "date_min": "2022-01-04",
    "date_max": "2022-01-28",
    "local_fp32_ic": 0.15355,
    "cand_bf16_ic": 0.14446,
    "delta_ic": -0.00909,
    "mean_daily_rank_corr": 0.9525,
    "pooled_pearson_corr": 0.9516,
    "mean_abs_diff": 0.953,
    "max_abs_diff": 9.05314
  }
}
```

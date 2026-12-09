# L7 IND1 Part B (I048): CB-Implied Volatility — Report (`REPORT_B.md`)

- **Verdict:** **`FAIL_CLOSED`** (`B-a pass=False`, `B-c pass=False`)
- **Span:** `2020-01-01..2024-12-31` (hard cap `<= 2024-12-31`)
- **Pre-registration (`PREREG_B.md`) `sha256`:** `a900a08913c340938ac27852ac463d1da7ec4ff3dfe4e5f291513bec57ee5b67`
- **Protocol Notice (verbatim):**
  > 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

## 1. B1 PIT Terms & Censoring Audit
- Eligible CB-days: `192,354` / `505,025` (`38.1%`), primary `r=5%` non-solve rate = `0.01849`.
- Prospectus coupons loaded: `True`; Eastmoney `PUREBONDVALUE` loaded: `True`.

## 2. B-a Alpha (Orthogonal RankIC of `sigma_imp_neut` vs `hold_resid5`)
- **`2022–2024` Primary (net of `-RV20`, `abn_prem`, `L1_expanding_M`):** `IC = 0.01213`, `HAC t = 1.377`, `p = 0.168527`, blocks = `5/5`, `ex-2024-09..11 t = 1.807`, `ex-BSE t = 1.377`.
- **`2020–2021` Separate (no-L1 orth):** `IC = 0.00109`, `HAC t = 0.138`.
- **Within-Day Shuffle Control:** `IC = 0.00118`, `HAC t = 0.392`.

### B-a 7-Spec Romano–Wolf Family
| Spec | Days | Mean IC | HAC `t` | RW `p_adj` |
|---|---:|---:|---:|---:|
| `B_a_Primary_sigma_imp_neut` | 720 | 0.01213 | 1.377 | 0.5273 |
| `B_a_Standalone_sigma_imp_neut` | 720 | -0.00395 | -0.433 | 0.9146 |
| `B_a_Delta5d_sigma_imp_neut` | 720 | 0.00409 | 0.818 | 0.9146 |
| `B_a_AbnPrem_ModelFree` | 720 | 0.00293 | 0.254 | 0.9146 |
| `B_a_Floor4pct_sigma_imp_neut` | 720 | 0.01278 | 1.472 | 0.4743 |
| `B_a_Floor6pct_sigma_imp_neut` | 720 | 0.01179 | 1.325 | 0.5601 |
| `B_a_EastmoneyFloor_sigma_imp_neut` | 720 | 0.00447 | 0.659 | 0.9146 |

## 3. B-c Crash Filter (`EXEC_v2` CB-Issuer Sleeve `M = 20, h = 5`, `2022–2024`)
- Full-book `Module B` (`M=100`) CB-issuer count: mean `4.77` / 100 (`4.8%`).

| Execution Lens | Period Lens | Base LogG | Base Calmar | Filtered LogG | Filtered Calmar | `ΔLogG` (pp) | `ΔCalmar` | Perm Pct (`B=1000`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `EXEC_v2` | `Full` | -16.39% | -0.309 | -17.86% | -0.32 | -1.47 | -0.011 | 17.2% |
| `EXEC_v2` | `ex-2024-09..11` | -22.45% | -0.429 | -23.74% | -0.434 | -1.29 | -0.005 | 45.2% |
| `EXEC_v2` | `ex-BSE` | -16.39% | -0.309 | -17.86% | -0.32 | -1.47 | -0.011 | 15.8% |
| `VWAP5` | `Full` | -16.31% | -0.312 | -17.68% | -0.322 | -1.37 | -0.01 | — |
| `VWAP5` | `ex-2024-09..11` | -22.07% | -0.429 | -23.29% | -0.433 | -1.22 | -0.004 | — |
| `VWAP5` | `ex-BSE` | -16.31% | -0.312 | -17.68% | -0.322 | -1.37 | -0.01 | — |
| `NearLimit50` | `Full` | -16.26% | -0.307 | -17.74% | -0.318 | -1.48 | -0.011 | — |
| `NearLimit50` | `ex-2024-09..11` | -22.45% | -0.429 | -23.74% | -0.434 | -1.29 | -0.005 | — |
| `NearLimit50` | `ex-BSE` | -16.26% | -0.307 | -17.74% | -0.318 | -1.48 | -0.011 | — |

## 4. Final IND1 `m = 4` Holm-Bonferroni Across All Four Primaries
| Primary | Raw `p` | Holm `p_adj` (`m=4`) | Study Pass |
|---|---:|---:|:---:|
| B-a (CB-IV Alpha) | 0.168527 | 0.337054 | False |
| B-c (CB-IV Crash Filter) | 0.8551 | 0.8551 | False |
| C (E052 Theme Contagion) | 0.0376 | 0.1128 | False |
| D (E051 CB->Stock Lead) | 5.66e-05 | 0.000226 | True |

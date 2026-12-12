# E067 ROTATION v0.4 — Zero-Return Step 0 Re-check (`REPORT_STEP0_V04.md`)

**Date:** 2026-12-11  
**Spec:** [L7_ROTATION_SYNTHESIS_v0.4.md](file:///d:/quant/research_reframe/l7_design/L7_ROTATION_SYNTHESIS_v0.4.md) §4 Steps 1–3  
**Discipline:** **ZERO discovery (`2014-03-03..2021-12-10`) or replication (`2022–24`) returns computed.** Noise scale $\hat{\sigma}$ estimated strictly from the `2011-01..2014-02` warm-up (**variance ONLY**, no mean or effect). No prereg written; no git commit.  
**Artifacts:** [step0_v04_power.json](file:///d:/quant/research_reframe/l7/rotation/results/step0/step0_v04_power.json) · [step0_v04_power.py](file:///d:/quant/research_reframe/l7/rotation/step0_v04_power.py) · [test_rotation.py](file:///d:/quant/research_reframe/l7/rotation/test_rotation.py) (**15/15 passed**)

---

## 1. Warm-Up Noise Scale ($\hat{\sigma}$, Variance Only)

- **Window:** `2011-01-01..2014-02-28` (`t+6 <= 2014-02-28`, SW2014, unified eligible EW-sector benchmark + causal 120d rolling `beta_hat`).
- **Warm-up eligible `L` events with finite `beta_hat`:** `167`
- **Estimated 5-day beta-adjusted excess return SD:** **`σ̂ = 4.152%`** (vs prior assumed `3.50%`, `+18.6%` higher; `icc = 0.25`).

---

## 2. Event Counts, Exclusions & Super-Episodes (Zero Returns)

| Window (SW Version) | `a_dd` | Raw `L` | Excl Right-Bnd | Excl Self-Reb | Excl 5d-Repeat | Valid Events | `A=1` (`%`) | Super-Eps (Total / w/ Ev / `≥2` Ev) | Relay Events (`≥2` Ep) | Sym Clusters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Discovery (`2014-03-03..2021-12-10`, SW2014)** | **8%** | 834 | 2 | 4 | 180 | **644** | **157** (`24.38%`) | **27 / 25 / 21** | **153** | **143** |
| Discovery (`2014-03-03..2021-12-10`, SW2014) | 6% | 834 | 2 | 5 | 181 | 642 | 311 (`48.44%`) | 49 / 46 / 39 | 304 | 132 |
| **Replication (`2022-01-04..2024-12-31`, SW2021)** | **8%** | 552 | 0 | 1 | 126 | **410** | **192** (`46.83%`) | **16 / 15 / 13** | **179** | **56** |

---

## 3. Exact Cluster-Robust MDE80 ($\hat{\sigma} = 4.152\%$, $\text{ICC} = 0.25$)

*(1-sided $\alpha=0.05$ uses $2.4865 \times \text{SE}$; 2-sided $\alpha=0.05$ uses $2.8016 \times \text{SE}$. `H1-relay` is per 1-SD of causal `link_{s,m}` with super-episode FE + 8 controls; `H1-state` has 8 controls + Year FE; `Placebo-A` is frequency-matched in the joint regression.)*

| Window | `a_dd` | **H1-relay (`β_link` 1-SD)** SE / 1-sided / 2-sided MDE80 | **H1-state (`β_A`)** SE / 1-sided / 2-sided MDE80 | **Placebo Diff (`β_A − β_pl`)** `a_pl` (`n_PlA1`, `corr`) / 1-sided / 2-sided MDE80 |
|---|---:|---|---|---|
| **Discovery SW2014** | **8%** | **`0.352%` / `0.876%` / `0.987%`** *(21 clusters)* | `0.728%` / `1.811%` / `2.040%` | `8.5%` (147, `r=+0.096`) · **`2.488%` / `2.804%`** |
| Discovery SW2014 | 6% | **`0.239%` / `0.593%` / `0.669%`** *(39 clusters)* | `0.564%` / `1.403%` / `1.580%` | `6.0%` (316, `r=+0.068`) · `1.844%` / `2.077%` |
| **Replication SW2021** | **8%** | **`0.298%` / `0.741%` / `0.835%`** *(13 clusters)* | `0.876%` / `2.178%` / `2.454%` | `7.5%` (165, `r=-0.082`) · `2.706%` / `3.049%` |

### Key Observations for Architect Review
1. **H1-relay (sole primary criterion) is well powered** on both Discovery (`1-sided MDE80 = 0.876%` at `a=8%`, `0.593%` at `a=6%`) and 2022–24 Replication (`1-sided MDE80 = 0.741%`), though note that `a=8%` has `21` `≥2`-event super-episodes on Discovery and `13` on Replication (versus `39` on Discovery at `a=6%`), making Rademacher WCR wild cluster bootstrap essential.
2. **H1-state and Placebo-A difference** have substantially larger MDE80 (`1.81%` and `2.49%` 1-sided at `a=8%`) once relative-drawdown `A`, symmetric super-episode / 10-day-block clustering, 8 controls + Year FE, and empirical warm-up $\hat{\sigma} = 4.152\%$ are used — confirming v0.4's decision to make **H1-relay** the sole primary criterion and keep H1-state / Placebo-A as secondary.

---

**STOPPED for architect review.** No discovery or replication returns computed; no prereg written; no git commit.

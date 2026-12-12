# E067 ROTATION v0.4 — Pre-Registered Discovery & 2022–24 Gate Report

**Date:** 2026-12-11T12:31:40  
**Prereg:** [PREREG_ROTATION_v04.md](file:///d:/quant/research_reframe/l7/rotation/PREREG_ROTATION_v04.md) (`sha256 = e070c66d024b12b0f8b44b9b299d68df935741f330632e30cb03fad4972b11a4`)  
**Spec:** [L7_ROTATION_SYNTHESIS_v0.4.md](file:///d:/quant/research_reframe/l7_design/L7_ROTATION_SYNTHESIS_v0.4.md) + §5 Amendment A1 (`a = 6%`, `v = 2.0`, `H = 5d`, `min_constituents = 10`, WCR 9,999, SESOI `0.40%`).  
**Artifact:** [rotation_v04_summary.json](file:///d:/quant/research_reframe/l7/rotation/results/rotation_v04_summary.json)

---

## 1. Primary Verdict Table — H1-relay (`β_link` per 1-SD of Causal `link_{s,m}`, Super-Episode FE)

| Window | `n_events` (`≥2` Ep) | Super-Eps | `β_link` (1-SD) | CR1 SE | `t_obs` | **WCR `p` (1-sided, 9999)** | **90% CI** | 95% CI | Pos Years | **Verdict / Gate** |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| **Discovery (`2014-03-03..2021-12-10`, SW2014)** | 304 | 39 | **`-0.056%`** | `0.362%` | `-0.15` | **`0.5586`** | `[-0.666, +0.559]%` | `[-0.782, +0.683]%` | `4/8` | **`INCONCLUSIVE`** |
| **2022–24 Gate (`2022-01-04..2024-12-31`, SW2021)** | 296 | 20 | **`-0.320%`** | `0.292%` | `-1.09` | **`0.8281`** | `[-0.935, +0.291]%` | `[-1.065, +0.422]%` | `1/3` | `NO_GATE_PASS` |

> **Terminology Rule (v0.4 §0):** Because H1-relay did NOT pass, this report does NOT claim sector relay ('接力').

## 2. Per-Year `link_std × Year` Interactions (Discovery `2014..2021` & `2022..2024`)

| Year | `n_events` | `n_super_eps` | `β_link` (1-SD) | Positive? | Note |
|---|---:|---:|---:|---|---|
| 2014 | 27 | 6 | `-2.072%` | no |  |
| 2015 | 29 | 4 | `+0.473%` | YES |  |
| 2016 | 15 | 1 | — | no | sparse (<2 ep or <3 ev) |
| 2017 | 28 | 4 | `+0.489%` | YES |  |
| 2018 | 31 | 6 | `-1.160%` | no |  |
| 2019 | 57 | 7 | `-0.392%` | no |  |
| 2020 | 65 | 8 | `+0.873%` | YES |  |
| 2021 | 52 | 7 | `+1.234%` | YES |  |
| 2022 | 75 | 7 | `-0.243%` | no |  |
| 2023 | 83 | 8 | `+0.186%` | YES |  |
| 2024 | 138 | 6 | `-0.630%` | no |  |

## 3. Descriptive Secondary Results (Not in Verdict per §5 A1)

| Result | Window | `n` (`clusters`) | Estimate | CR1 SE | WCR `p` (1-sided) | 90% CI |
|---|---|---:|---:|---:|---:|---|
| Temporal Placebo (`[-20, -1]` pre-trigger `β_link`) | Disc | 245 (34) | `-0.243%` | `0.356%` | `0.7753` | — |
| H1-state (`β_A`) | Disc | 642 (132) | `+0.278%` | `0.399%` | `0.2577` | `[-0.443, +0.983]%` |
| Placebo-A Joint Diff (`β_A − β_pl`, `a_pl=0.06`) | Disc | 642 (132) | `+0.677%` | `0.524%` | `0.1132` | `[-0.237, +1.577]%` |
| H1-state (`β_A`) | Rep 22–24 | 409 (45) | `+0.779%` | `0.499%` | `0.0727` | `[-0.107, +1.678]%` |
| Placebo-A Joint Diff (`β_A − β_pl`, `a_pl=0.06`) | Rep 22–24 | 409 (45) | `+1.161%` | `0.713%` | `0.0739` | `[-0.165, +2.458]%` |

## 4. Sensitivities & 60-Day Give-Back (Discovery, Descriptive Only)

| Sensitivity | `n_events` (`≥2` Ep) | Super-Eps | `β_link` (1-SD) | CR1 SE | WCR `p` (1-sided) | 90% CI |
|---|---:|---:|---:|---:|---:|---|
| Excl. Banks & Non-Bank Financials | 274 | 39 | `+0.074%` | `0.292%` | `0.4060` | `[-0.405, +0.539]%` |
| `a = 8%` | 153 | 21 | `+0.543%` | `0.400%` | `0.1430` | `[-0.238, +1.347]%` |
| `a = 10%` | 73 | 14 | `+0.660%` | `0.521%` | `0.1470` | `[-0.431, +1.713]%` |
| `v = 1.5` | 678 | 48 | `-0.015%` | `0.195%` | `0.5257` | `[-0.339, +0.310]%` |
| `v = 2.5` | 139 | 28 | `-0.362%` | `0.557%` | `0.7087` | `[-1.387, +0.687]%` |
| Holding `H = 1d` (`t+1 → t+2 open`) | 305 | 39 | `+0.000%` | `0.154%` | `0.5133` | `[-0.278, +0.282]%` |
| Holding `H = 10d` (`t+1 → t+11 open`) | 301 | 38 | `+0.895%` | `0.399%` | `0.0433` | `[+0.050, +1.711]%` |
| Holding `H = 20d` (`t+1 → t+21 open`) | 301 | 38 | `+0.781%` | `0.481%` | `0.0803` | `[-0.161, +1.687]%` |
| 60-Day Cumulative (`t+1 → t+61 open`) | 282 | 37 | `-0.405%` | `0.824%` | `0.7107` | `[-1.815, +0.961]%` |
| 60-Day Give-Back (`t+6 → t+61 open`) | 282 | 37 | `-0.118%` | `0.657%` | `0.5823` | `[-1.203, +0.928]%` |

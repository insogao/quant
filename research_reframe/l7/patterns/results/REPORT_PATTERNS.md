# E070 PATTERN-EVENTS — Study A (VWAP Support) & Study B (First Red Brick)

**Date:** 2026-12-11T12:23:33  
**Spec:** [L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md](file:///d:/quant/research_reframe/l7_design/L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md)  
**Scope:** Discovery `2013-04-01..2021-12-31` + Replication `2022-01-04..2024-12-31` (sign check only); strictly `<= 2024-12-31`, official PIT ST, v2 monthly 1m via [load_1m.py](file:///d:/quant/research_reframe/common/load_1m.py), B2 against FROZEN `L1_orig` preds (never `L_V1`).  
**Artifact:** [patterns_summary.json](file:///d:/quant/research_reframe/l7/patterns/results/patterns_summary.json)

---

## 1. Primary Three-State Verdicts (Holm `m = 3`, Discovery `2013-04..2021-12`)

| Test | Description | Min/Point Effect (bp) | SESOI (bp) | `p_raw` (HAC) | **`p_holm` (`m=3`)** | 90% CI Upper (bp) | Pos Years | 2022–24 Sign Check | **Three-State Verdict** |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **A** | VWAP Support Peak IU (`d=0` vs `-0.25` & `+0.25`) | `-11.70` | `10` | `0.8224` | **`1.0000`** | `+7.48` | `4/9` | `-2.7` / `+6.2` bp | **`EQUIVALENCE_NEGATION`** |
| **B1** | First Red Brick IU (vs 2b same-bg & 2c matched) | `-36.50` | `20` | `0.7018` | **`1.0000`** | `+76.87` | `1/9` | `-15.6` / `-9.8` bp | **`INCONCLUSIVE`** |
| **B2** | First Red Brick Incremental over Frozen `L1_orig` | `+17.59` | `20` | `0.3335` | **`1.0000`** | `+84.82` | `2/9` | `-8.7` bp | **`INCONCLUSIVE`** |

---

## 2. Study A — Yesterday VWAP Support (`I087-A`)

### 2.1 Distance Grid (Confounder-Isolated Sample, `d=0` vs Neighbors & Transplanted Placebo)

| Grid Point | Disc Touches | Disc Primary `m+1→t+1 open` (bp) | Disc 5d Excess (bp) | Disc 30m Ternary | Disc Excluded-Slice (bp) | Rep Primary (bp) |
|---|---:|---:|---:|---:|---:|---:|
| `d=-1.00` | 274,481 | `+56.86` (t=`13.98`) | `-66.09` | `+0.1682` | `+63.59` (551,346) | `+36.56` |
| `d=-0.75` | 371,995 | `+48.12` (t=`12.73`) | `-72.45` | `+0.1476` | `+58.34` (953,777) | `+30.33` |
| `d=-0.50` | 418,521 | `+39.76` (t=`10.71`) | `-72.98` | `+0.1445` | `+53.48` (1,583,199) | `+21.99` |
| `d=-0.25` | 332,185 | `+68.36` (t=`1.99`) | `-61.12` | `+0.1364` | `+37.93` (2,231,584) | `+16.38` |
| `d=+0.00` | 375,112 | `+56.84` (t=`2.56`) | `-55.41` | `+0.1646` | `+32.32` (1,733,922) | `+13.66` |
| `d=+0.25` | 350,621 | `+56.42` (t=`2.31`) | `-100.32` | `+0.1406` | `+10.47` (505,756) | `+7.41` |
| `d=+0.50` | 142,108 | `+0.59` (t=`0.13`) | `-80.16` | `+0.0771` | `-26.70` (137,149) | `-10.99` |
| `d=+0.75` | 58,725 | `-33.06` (t=`-5.75`) | `-91.36` | `+0.0328` | `-66.73` (53,449) | `-42.70` |
| `d=+1.00` | 30,864 | `-74.21` (t=`-11.65`) | `-109.08` | `+0.0151` | `-96.49` (27,440) | `-75.73` |

### 2.2 Paired Contrast Summary (Discovery & 2022–24)

| Contrast | Disc Mean (bp) | Disc SE (bp) | Disc HAC t | Disc `p_hac` / `p_boot` | Disc 90% CI Upper | Disc Pos Yrs | Rep Mean (bp) |
|---|---:|---:|---:|---|---:|---:|---:|
| `d=0` minus `d=-0.25` | `-11.70` | `12.65` | `-0.93` | `0.8224` / `1.0000` | `+9.11` | `4/9` | `-2.72` |
| `d=0` minus `d=+0.25` | `+1.46` | `3.66` | `0.40` | `0.3451` / `0.3436` | `+7.48` | `6/9` | `+6.25` |
| `d=0` minus Transplanted Placebo | `+17.04` | `9.18` | `1.86` | `0.0318` / `0.0270` | `+32.16` | `8/9` | `-2.12` |

---

## 3. Study B — First Red Brick (`I088-①`)

- **Discovery events:** `708,303` eligible, `1,585` (`0.22%`) unfilled due to `t+1` opening limit-up, **`706,718` filled**.
- **Replication (`2022–24`) events:** `404,576` eligible, `706` (`0.17%`) unfilled, **`403,870` filled**.
- **Hold-until-brick-turns-green (descriptive):** Disc mean `+77.54` bp, win rate `39.1%`, avg hold `3.51`d; Rep mean `+28.41` bp, win rate `34.9%`, avg hold `3.16`d.

### 3.1 Study B Contrasts (5-Day Open-to-Open Excess, `t+1 open → t+6 open`)

| Contrast | Disc Mean (bp) | Disc SE (bp) | Disc HAC t | Disc `p_hac` / `p_boot` | Disc 90% CI Upper | Disc Pos Yrs | Rep Mean (bp) |
|---|---:|---:|---:|---|---:|---:|---:|
| Raw Event 5d Excess vs Univ | `-5.90` | `38.58` | `-0.15` | `0.5608` / `1.0000` | `+57.59` | `2/9` | `-17.67` |
| Event minus 2a (Still-Green) | `+16.77` | `45.52` | `0.37` | `0.3563` / `0.3098` | `+91.68` | `2/9` | `-17.81` |
| **B1a:** Event minus 2b (`≥2` Green Stayed Green) | `+22.25` | `45.65` | `0.49` | `0.3130` / `0.3158` | `+97.38` | `1/9` | `-15.59` |
| **B1b:** Event minus 2c (Same-Day Matched) | `-36.50` | `68.90` | `-0.53` | `0.7018` / `1.0000` | `+76.87` | `5/9` | `-9.77` |
| **B2:** Daily OLS `β_event` over Frozen `L1_orig` Rank | `+17.59` | `40.86` | `0.43` | `0.3335` / `0.3223` | `+84.82` | `2/9` | `-8.71` |
| B2 Diag: Within `L1_orig` Top 10% (D10) | `-25.79` | `5.33` | `-4.84` | `1.0000` / `1.0000` | `-17.03` | `1/9` | `-3.40` |

### 3.2 Per-Year Breakdown (Discovery `2013..2021` & Replication `2022..2024`, bp)

| Year | A: `d=0 − (-0.25)` | A: `d=0 − (+0.25)` | B1a: `Ev − 2b` | B1b: `Ev − 2c` | B2: `β_event | L1_orig` |
|---|---:|---:|---:|---:|---:|
| 2013 | `+1.0` | `+11.9` | `+466.4` | `-394.9` | `+393.6` |
| 2014 | `+3.7` | `+7.0` | `-58.0` | `-31.6` | `-17.6` |
| 2015 | `+4.3` | `+0.4` | `-30.6` | `+19.8` | `-18.5` |
| 2016 | `-118.7` | `-4.4` | `-24.3` | `-19.6` | `-75.1` |
| 2017 | `+17.6` | `-24.3` | `-3.2` | `+7.3` | `+13.9` |
| 2018 | `-5.0` | `+8.3` | `-6.8` | `+2.7` | `-11.7` |
| 2019 | `-3.5` | `+11.4` | `-13.3` | `+0.8` | `-21.1` |
| 2020 | `-1.9` | `+7.2` | `-3.7` | `+0.9` | `-6.0` |
| 2021 | `-0.8` | `-1.8` | `-15.6` | `-2.2` | `-5.8` |
| 2022 | `-7.0` | `+3.5` | `-28.4` | `-9.0` | `-17.5` |
| 2023 | `-2.0` | `+4.6` | `-3.1` | `-0.9` | `-6.8` |
| 2024 | `+0.9` | `+10.7` | `-15.2` | `-19.7` | `-1.6` |

### 3.3 Study B Pre-Declared Attribute Terciles (Discovery, Descriptive Only — No Grid Picking)

| Attribute | T1 (Low) bp | T2 (Mid) bp | T3 (High) bp | `T3 − T1` (bp) | Monotonic? |
|---|---:|---:|---:|---:|---|
| `engulf_ratio` | `+50.06` | `-15.93` | `-26.85` | `-76.91` | YES |
| `brick_height` | `+39.65` | `-9.78` | `-22.60` | `-62.25` | YES |
| `vol_ratio` | `+32.56` | `-6.23` | `-17.48` | `-50.04` | YES |
| `pos250` | `+47.68` | `-2.53` | `-38.14` | `-85.82` | YES |
| `trend60` | `+47.68` | `+1.17` | `-39.09` | `-86.77` | YES |
| `trend120` | `+48.88` | `-0.46` | `-38.84` | `-87.72` | YES |
| `prior_green_len` | `+16.81` | `-11.26` | `-8.14` | `-24.95` | no |
| `purged_follow_rate` | `+22.92` | `-12.15` | `-3.50` | `-26.42` | no |

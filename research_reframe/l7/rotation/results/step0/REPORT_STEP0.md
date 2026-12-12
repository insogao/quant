# E067 ROTATION — Step 0 Report (`REPORT_STEP0.md`)

**Date:** 2026-12-11  
**Spec:** [L7_ROTATION_SYNTHESIS_v0.2.md](file:///D:/quant/research_reframe/l7_design/L7_ROTATION_SYNTHESIS_v0.2.md) §6 (Step 0) & §12 (Step 0 Amendments: `2014-03-03` Discovery Start + `n_constituents >= 10` Thin-Sector Rule)  
**Data:** R005 `sw_member_2014.parquet` (SW2014, L2 sectors, no cross-version splicing) + `datahub/stock/1d/2011..2021.parquet` + `adj_factor/history/all.parquet` + `share_capital.parquet` (float-mcap weighted on `t-1` weights).  
**Strict Step 0 Rule:** **Coverage audit, event counts, `C` availability, MDE80, and hand-over recognition ONLY. ZERO returns or outcome metrics computed. Hard date cap `<= 2021-12-31` for Discovery Step 0 (`<= 2024-12-31` global).**  
**Artifacts:** [step0_counts.json](file:///D:/quant/research_reframe/l7/rotation/results/step0/step0_counts.json) · [step0_coverage_gap.json](file:///D:/quant/research_reframe/l7/rotation/results/step0/step0_coverage_gap.json)

---

## 1. Coverage Gap Audit (`2011–2024`) & §12.1 Discovery Start Resolution (`2014-03-03`)

Because SW2014 officially launched on **`2014-02-21`**, `2011–2013` had `11.67%–14.77%` of float mcap unclassified (`> 5%`), while every year `2014–2024` is `<= 2.16%`:

| Year | SW Version | Unclassified Rows (%) | Unclassified Symbols | **Unclassified Float Mcap (%)** | Role (`§12.1`) |
|---|---|---:|---:|---:|---|
| 2011 | SW2014 | `22.353%` (`114,486 / 512,177`) | `778 / 2,305` | `14.770%` | Warm-up only *(survivorship caveat)* |
| 2012 | SW2014 | `18.530%` (`104,954 / 566,395`) | `599 / 2,464` | `11.735%` | Warm-up only *(survivorship caveat)* |
| 2013 | SW2014 | `18.531%` (`104,672 / 564,855`) | `493 / 2,477` | `11.673%` | Warm-up only *(survivorship caveat)* |
| **2014** | SW2014 | `2.681%` (`15,310 / 571,036`) | `600 / 2,612` | **`1.477%`** | **Discovery (`>= 2014-03-03`, PASS)** |
| **2015** | SW2014 | `1.121%` (`6,446 / 575,124`) | `316 / 2,885` | **`0.071%`** | **Discovery (PASS)** |
| **2016** | SW2014 | `1.825%` (`11,904 / 652,356`) | `361 / 3,157` | **`0.057%`** | **Discovery (PASS)** |
| **2017** | SW2014 | `1.682%` (`12,679 / 753,826`) | `607 / 3,617` | **`0.068%`** | **Discovery (PASS)** |
| **2018** | SW2014 | `0.947%` (`7,807 / 824,331`) | `278 / 3,724` | **`0.043%`** | **Discovery (PASS)** |
| **2019** | SW2014 | `1.669%` (`14,922 / 893,842`) | `380 / 3,924` | **`0.150%`** | **Discovery (PASS)** |
| **2020** | SW2014 | `5.401%` (`52,043 / 963,629`) | `710 / 4,361` | **`0.923%`** | **Discovery (PASS)** |
| **2021** | SW2014 (`<=12-10`) / SW2021 (`>=12-13`) | `8.628%` (`93,600 / 1,084,788`) | `928 / 4,837` | **`2.158%`** | **Discovery (`<= 2021-12-10`, PASS)** |
| 2022 | SW2021 | `0.931%` (`10,980 / 1,179,040`) | `153 / 5,181` | `0.200%` | Replication (PASS) |
| 2023 | SW2021 | `0.151%` (`1,905 / 1,258,734`) | `49 / 5,381` | `0.097%` | Replication (PASS) |
| 2024 | SW2021 | `0.108%` (`1,393 / 1,293,893`) | `12 / 5,433` | `0.074%` | Replication (PASS) |

- **§12.1 Resolution:** Discovery starts **`2014-03-03`** (`2014-03-03..2021-12-10`, all years `<= 2.16%` unclassified float mcap -> **Coverage PASS**). `2011-01..2014-02` is warm-up only (indices built from classified members ~85–88% of float mcap to feed causal P/M/C history; zero signals scored before `2014-03-03`; survivorship caveat recorded in §12.1).

---

## 2. Step 0 Event-Count & MDE80 Gate (`2014-03-03..2021-12-10`, SW2014) — **`STEP0_FAIL` (Underpowered Under §12.2 Rule)**

### 2.1 Thin-Sector Constituent Diagnostics (`2014-03-03..2021-12-10`, Valid `t-1` Float Mcap Members)
- **`801013.SI` (`农林牧渔/农业综合`):** `min = 1`, `median = 2.0`, `max = 2` constituents (`100.0%` of `1,892` trading days have `< 10` constituents).
- **Total thin SW2014 L2 sectors (`median < 10` constituents):** **`22` sectors**.
- Without the §12.2 rule, thin (`< 10`-constituent) sectors account for **`68.4%` (`54 / 79`)** of primary signals at `a = 8%` and **`66.0%` (`62 / 94`)** at `a = 6%`.

### 2.2 With-Rule (`min_constituents >= 10`, §12.2) vs Without-Rule Comparison (`2014-03-03..2021-12-10`)

| Configuration | `min_const` | `a` / `v` | `A` Episodes (≥25) | `L` Events | `LP` Events | Primary Days | Primary Events (≥80) | Clusters | `C` Avail in `LP` | MDE80 (≤1.50%) | Gate Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Without rule (center) | 1 | `8% / 2.0` | 148 | 1,554 | 575 | 73 | 79 | 38 | 97.22% | 1.442% | FAIL (`79 < 80`) |
| Without rule (fallback) | 1 | `6% / 2.0` | 192 | 1,554 | 575 | 86 | 94 | 45 | 97.22% | 1.275% | PASS *(thin-sector artifact)* |
| **With §12.2 rule (center)** | **10** | **`8% / 2.0`** | **116** | **874** | **307** | **24** | **25** | **16** | **86.32%** | **2.219%** | **FAIL** |
| **With §12.2 rule (fallback)** | **10** | **`6% / 2.0`** | **160** | **874** | **307** | **31** | **32** | **23** | **86.32%** | **1.914%** | **FAIL (`STEP0_FAIL`)** |

- **Verdict: `STEP0_FAIL` (Underpowered).** Even after applying the single pre-declared fallback (`a = 6%`), the §12.2 eligible universe yields **`32` primary events** (`< 80`) across `23` clusters with **`MDE80 = 1.914%`** (`> 1.50%`).

---

## 3. Per-Year Event Count Breakdown (`2014-03-03..2021-12-10`, With §12.2 Rule)

| Year | `A` Episodes (`a=8%` / `6%`) | `L` Events | `LP` Events | Primary Events (`a=8%` / `6%`) | `C` Avail in `LP` |
|---|---:|---:|---:|---:|---:|
| 2014 (`>=03-03`) | 5 / 9 | 105 | 14 | 2 / 2 | 71.43% |
| 2015 | 27 / 31 | 70 | 14 | 0 / 0 | 92.86% |
| 2016 | 19 / 22 | 63 | 38 | 7 / 8 | 97.37% |
| 2017 | 11 / 15 | 92 | 30 | 2 / 3 | 73.33% |
| 2018 | 20 / 29 | 98 | 69 | 0 / 0 | 79.71% |
| 2019 | 14 / 21 | 144 | 59 | 4 / 4 | 86.44% |
| 2020 | 15 / 22 | 167 | 37 | 7 / 8 | 86.49% |
| 2021 (`<=12-10`) | 12 / 22 | 135 | 46 | 3 / 7 | 97.83% |
| **Total** | **116 / 160** | **874** | **307** | **25 / 32** | **86.32%** |

---

## 4. Hand-Over Recognition Check (With §12.2 Rule, Zero Returns)

- **`2019` Semiconductors / Pork Cycle / Core Assets (`a=8%`):**
  - Top `M` sectors: `801014.SI` 饲料 (`102d`), `801085.SI` 电子制造 (`78d`), `801017.SI` 畜禽养殖 (`65d`), `801123.SI` 饮料制造 (`53d`), `801081.SI` 半导体 (`47d`), `801083.SI` 元件 (`47d`).
  - Primary signals (`4`): `801084.SI` 光学光电子, `801101.SI` 计算机设备, `801171.SI` 港口, `801191.SI` 银行 (`1` each; `801013.SI` eliminated).
- **`2020–2021` Baijiu / New Energy / Cyclicals (`a=8%`):**
  - Top `M` sectors: `801054.SI` 稀有金属 (`109d`), `801214.SI` 旅游综合 (`90d`), `801094.SI` 汽车整车 (`75d`), `801733.SI` 电源设备 (`75d`), `801176.SI` 航运 (`74d`), `801081.SI` 半导体 (`67d`).
  - Primary signals (`10`): `801744.SI` 船舶制造 (`2`), `801123.SI` 饮料制造 (`1`), `801131.SI` 纺织制造 (`1`), `801155.SI` 生物制品 (`1`), `801163.SI` 燃气 (`1`), `801171.SI` 港口 (`1`), `801178.SI` 物流 (`1`), `801181.SI` 房地产开发 (`1`).

---

**STOPPED for architect review.** Zero returns or outcome metrics computed; no prereg written.

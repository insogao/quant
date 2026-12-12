# E070 Amendment B4: Position × Volume × Trend × First Red Brick (`REPORT_B4_STATE.md`)

- **Spec:** `research_reframe/l7_design/L7_PATTERN_EVENTS_SYNTHESIS_v0.2.md` §5 (frozen before seeing any B4 result)
- **Data Window:** Discovery `2013-04-01..2021-12-31` + Sign Check `2022-01-04..2024-12-31` (strictly `<= 2024-12-31`; zero `>= 2025` access)
- **Look Ledger:** B-family **3rd look** (`E070_B4` logged in `research_reframe/research_log/attempts.jsonl`)
- **State `S_B4` (strictly `<= t-1`):** `P_low` (`cl_adj[t-1]` in `<= 40%` of 250d range) ∧ `Acc` (`t-10..t-1` range `<= 8%`, `avg5_amt >= 1.3 * med60_amt`, `>= 3` days `> med60_amt`) ∧ `Non-Downtrend` (`MA60[t-1] >= MA60[t-21]`).
- **Primary Rule (§5):** Holm-Bonferroni (`m=2`) across Outcome ② (B3 `14:55` swing expectancy, primary) and Outcome ① (`t+1 open -> t+6 open` 5d excess); entry-date clustered SE; requires `n_disc >= 300`, `p_holm < 0.05`, `>= 6/9` Discovery years positive, and `2022–24` positive to enter V1.1 candidate pool; otherwise close. SESOI = `+20 bp` for `EQUIVALENCE_NEGATION`.

---

## 0. Three-State Verdict Table (B4a: First Red Brick ∧ `S_B4` vs Non-Red-Brick in `S_B4`)

| Control | Outcome | Disc `n_ev` / `n_ct` | Disc `Δ` (bp) | `SE_cl` (bp) | `t_cl` | `p_raw` | `p_Holm` | 90% Upper (bp) | Disc Pos Yrs | Rep `22–24` `Δ` (bp) | **Verdict** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Same-Day Same-State | **② B3 Swing Exp (Primary)** | `2,576 / 11,456` | `+32.36` | `12.86` | `2.52` | `0.0061` | `0.0121` | `+53.5` | `4/8` | `+30.9` | **INCONCLUSIVE** |
| Same-Day Same-State | ① 5d Excess (`t+1→t+6`) | `2,766 / 11,310` | `+13.61` | `12.88` | `1.06` | `0.1455` | `0.1455` | `+34.8` | `4/8` | `+0.3` | **INCONCLUSIVE** |
| Same-Stock Same-State | **② B3 Swing Exp (Primary)** | `2,576 / 12,262` | `+27.48` | `14.10` | `1.95` | `0.0257` | `0.0515` | `+50.7` | `3/9` | `+18.5` | **INCONCLUSIVE** |
| Same-Stock Same-State | ① 5d Excess (`t+1→t+6`) | `2,766 / 12,125` | `-3.00` | `13.11` | `-0.23` | `0.5906` | `0.5906` | `+18.6` | `4/9` | `-19.3` | **EQUIVALENCE_NEGATION** |

**B3 Swing Daily Average Return (`bp/day`, companion to ②):**
- **Same-Day Same-State:** Discovery `-0.3` bp (SE `5.1`, `t=-0.06`, `p=0.5256`, 90%U `+8.1`); Replication `2022–24` `-2.2` bp (SE `8.3`, `t=-0.26`, `p=0.6027`, 90%U `+11.6`).
- **Same-Stock Same-State:** Discovery `-6.2` bp (SE `5.6`, `t=-1.10`, `p=0.8642`, 90%U `+3.1`); Replication `2022–24` `-10.9` bp (SE `8.4`, `t=-1.30`, `p=0.9022`, 90%U `+3.0`).

---

## 1. State Funnel & Sample Sizes

| Span | Eligible `14:55` Stock-Days | `P_low` (`<=40%`) | `Acc` (Low+Tight+Vol) | `S_B4` (`Acc ∧ Non-Down`) | **B4a `14:55` Events** | B4a `5d` EOD Events | B4c `Top` `14:55` Events |
|---|---:|---:|---:|---:|---:|---:|---:|
| Discovery (2013-04..2021-12) | 6,274,633 | 3,193,902 | 109,911 | 26,570 | **2,576** | 2,766 | 9,984 |
| Replication (2022–24) | 3,542,246 | 2,074,985 | 51,121 | 16,557 | **1,815** | 1,900 | 3,043 |

### 1.1 B4a Swing Trade Profile (`14:55` Entry → First Green Brick `14:55` Exit, T+1, 60d Cap, User Fees)

| Span | Group | `n` | Win Rate | P/L Ratio | `MFE/|MAE|` | Expectancy (bp) | Daily Ret (bp/d) | Avg Hold (d) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Disc | **B4a Event (`FirstRed ∧ S_B4`)** | 2,576 | `38.35%` | `2.133` | `2.187` | `+32.89` | `+10.85` | `3.03` |
| Disc | Ctrl Same-Day (`~Red ∧ S_B4`) | 11,456 | `38.23%` | `1.627` | `1.613` | `+0.53` | `+0.29` | `1.83` |
| Disc | Ctrl Same-Stock (`~Red ∧ S_B4`) | 12,262 | `40.63%` | `1.570` | `1.609` | `+5.40` | `+2.89` | `1.87` |
| Rep 22–24 | **B4a Event (`FirstRed ∧ S_B4`)** | 1,815 | `33.61%` | `2.358` | `2.129` | `+19.60` | `+6.91` | `2.84` |
| Rep 22–24 | Ctrl Same-Day (`~Red ∧ S_B4`) | 7,845 | `36.12%` | `1.505` | `1.630` | `-11.32` | `-6.44` | `1.76` |
| Rep 22–24 | Ctrl Same-Stock (`~Red ∧ S_B4`) | 6,753 | `38.81%` | `1.603` | `1.785` | `+1.14` | `+0.62` | `1.84` |

---

## 2. Secondary Test B4b (Does the State `S_B4` Itself Beat Random Eligible Days?)

| Span | Control | ② B3 Swing Exp `Δ` (bp) | ② B3 Swing Daily `Δ` (bp/d) | ① 5d Excess `Δ` (bp) |
|---|---|---|---|---|
| Discovery | vs Same-Day Random | `-5.0` bp (SE `5.2`, `t=-0.96`, `p=0.8326`, 90%U `+3.5`) | `+16.6` bp (SE `1.7`, `t=9.75`, `p=0.0000`, 90%U `+19.4`) | `-1.5` bp (SE `7.1`, `t=-0.21`, `p=0.5836`, 90%U `+10.2`) |
| Discovery | vs Same-Stock Random | `-183.7` bp (SE `179.5`, `t=-1.02`, `p=0.8469`, 90%U `+111.7`) | `-27.9` bp (SE `45.0`, `t=-0.62`, `p=0.7328`, 90%U `+46.1`) | `-189.8` bp (SE `202.7`, `t=-0.94`, `p=0.8255`, 90%U `+143.7`) |
| Rep 22–24 | vs Same-Day Random | `+12.8` bp (SE `5.1`, `t=2.52`, `p=0.0060`, 90%U `+21.2`) | `+22.1` bp (SE `2.3`, `t=9.51`, `p=0.0000`, 90%U `+25.9`) | `+28.3` bp (SE `7.6`, `t=3.74`, `p=0.0001`, 90%U `+40.7`) |
| Rep 22–24 | vs Same-Stock Random | `-13.4` bp (SE `11.1`, `t=-1.21`, `p=0.8864`, 90%U `+4.8`) | `+13.8` bp (SE `5.3`, `t=2.60`, `p=0.0047`, 90%U `+22.4`) | `+32.0` bp (SE `7.0`, `t=4.61`, `p=0.0000`, 90%U `+43.5`) |

---

## 3. Directional Check B4c (`First Red Brick ∧ Top`, High-Position High-Volume; Expected Negative)

| Span | `n_1455` | Event Swing Exp (bp) | ② B3 Swing `Δ` vs Same-Day Non-Red (bp) | ① 5d Excess `Δ` vs Same-Day Non-Red (bp) |
|---|---:|---:|---|---|
| Discovery | 9,983 | `+32.1` | `-1.8` bp (SE `13.2`, `t=-0.13`, `p=0.5533`, 90%U `+19.9`) | `-59.4` bp (SE `28.8`, `t=-2.06`, `p=0.9804`, 90%U `-12.0`) |
| Rep 22–24 | 3,043 | `-79.7` | `-72.9` bp (SE `21.0`, `t=-3.47`, `p=0.9997`, 90%U `-38.3`) | `-132.2` bp (SE `27.3`, `t=-4.84`, `p=1.0000`, 90%U `-87.1`) |

---

## 4. Incremental Check Within Frozen `L1_orig` Top 10% (D10, Descriptive Only)

| Span | `n_ev / n_ct` (`14:55`) | ② B3 Swing Exp `Δ` in D10 (bp) | ② B3 Swing Daily `Δ` in D10 (bp/d) | ① 5d Excess `Δ` in D10 (bp) |
|---|---:|---|---|---|
| Discovery | `467 / 3,345` | `+25.8` bp (SE `20.4`, `t=1.26`, `p=0.1037`, 90%U `+59.5`) | `+0.9` bp (SE `8.1`, `t=0.12`, `p=0.4544`, 90%U `+14.2`) | `-20.2` bp (SE `18.8`, `t=-1.08`, `p=0.8595`, 90%U `+10.7`) |
| Rep 22–24 | `477 / 3,187` | `+34.3` bp (SE `27.5`, `t=1.25`, `p=0.1062`, 90%U `+79.6`) | `+7.3` bp (SE `11.1`, `t=0.66`, `p=0.2545`, 90%U `+25.6`) | `+1.8` bp (SE `32.7`, `t=0.06`, `p=0.4779`, 90%U `+55.7`) |

---

## 5. Per-Year Breakdown of B4a (`2013..2024`, vs Same-Day Same-State Non-Red-Brick)

| Year | `14:55` `n_ev / n_ct` | Event Swing Exp (bp) | Ctrl Swing Exp (bp) | ② Swing `Δ` (bp) | `5d` `n_ev / n_ct` | ① 5d Excess `Δ` (bp) |
|---|---:|---:|---:|---:|---:|---:|
| 2013 | `47 / 66` | `-21.8` | `+9.6` | `-31.4` | `45 / 58` | `+65.5` |
| 2014 | `387 / 1233` | `+105.0` | `+54.4` | `+50.6` | `404 / 1103` | `-11.1` |
| 2016 | `397 / 2124` | `-21.7` | `-7.0` | `-14.7` | `422 / 2053` | `+24.5` |
| 2017 | `422 / 2605` | `-27.8` | `-21.6` | `-6.2` | `465 / 2521` | `+38.8` |
| 2018 | `121 / 425` | `-75.0` | `-101.9` | `+27.0` | `133 / 450` | `-7.7` |
| 2019 | `351 / 957` | `+163.1` | `+47.5` | `+115.6` | `366 / 1017` | `-19.4` |
| 2020 | `359 / 1427` | `+32.1` | `-17.1` | `+49.2` | `389 / 1488` | `+39.6` |
| 2021 | `491 / 2619` | `+12.1` | `+12.1` | `-0.0` | `541 / 2620` | `-1.0` |
| 2022 | `331 / 1518` | `-18.5` | `-29.2` | `+10.7` | `333 / 1489` | `+6.9` |
| 2023 | `1235 / 5779` | `-11.3` | `-11.2` | `-0.1` | `1303 / 5733` | `+14.8` |
| 2024 | `249 / 548` | `+223.5` | `+37.0` | `+186.5` | `264 / 527` | `-31.6` |

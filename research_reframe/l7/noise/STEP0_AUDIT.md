# L7 NOISE (I071 / E059) — Step 0 Data Audit (`STEP0_AUDIT.md`)

- **Generated:** `2026-12-08T14:00:45` (elapsed `23.0s`, peak RSS `5.89 GiB`).
- **Zero-label guarantee:** Strictly ZERO label columns read (`hold_resid*`, `y_rank*` never loaded); ZERO features built; ZERO IC or returns computed.
- **Hard date cap:** `<= 2024-12-31` asserted on every input; explicit `2011..2024` minute allow-list (no glob).

## 1. PIT SW-L1 Industry Coverage, Taxonomy Switches, & Back-Dated Revision Audit (§0.1)

### 1.1 Back-Dated Revision & `update_time` Audit (`sw_industry_pit.parquet`, `start_date <= 2024-12-31`)
- Total intervals (`start_date <= 2024-12-31`): **`12,573`** (`update_time` non-null: `12,573`).
- Duplicate `(symbol, start_date)` keys: **`0`**; keys where `sw_l1` differs across duplicates: **`0`**.
- Revision lag `update_date - start_date`: `<= 0d`: `404`; `> 30d`: **`10,470`**; `> 365d`: **`9,503`**; quantiles (days): `min=-1`, `p50=1412.0`, `p90=4927.0`, `max=12700`.
- Top `update_date` timestamps (bulk-dump vs incremental check): `2015-10-27` (3,899), `2025-10-15` (1,143), `2024-09-27` (1,060), `2021-07-31` (973), `2019-08-09` (809), `2025-01-08` (324)
  - **Root cause of large `update_date - start_date` lags:** Vendor bulk ETL / historical re-export timestamps, NOT lookahead back-dated stock revisions:
    - `2015-10-27` (`3,899` rows, `start_date 1990-02-26..2015-10-26`): initial historical SW2003/SW2014 load.
    - `2021-07-31` (`973` rows, `972` on `start_date=2021-07-30`): SW2021 launch load (+1 day).
    - `2024-09-27` (`1,060` rows, `1,058` on `start_date=2014-02-21`): vendor re-export of SW2014 launch records.
    - `2025-10-15` (`1,143` rows, `758` on `start_date=2021-07-30`): vendor re-export of SW2021 records.
  - Because there are **`0` duplicate `(symbol, start_date)` keys** and zero mixed-taxonomy days, `start_date <= date` is clean PIT membership (filtering on `update_time <= date` would wrongly drop historical taxonomy loads).
- Top `start_date` spikes (taxonomy switches): `2021-07-30` (3,069 rows, 31 L1 codes), `2014-02-21` (1,124 rows, 16 L1 codes), `2011-10-10` (421 rows, 20 L1 codes), `2022-07-29` (259 rows, 28 L1 codes), `2017-06-29` (211 rows, 25 L1 codes)
- `2020–2021` overlap `sw_l1` mismatch (`meta_11_21` vs `meta_20_24`): **`0`** / `2,012,116`.
- `2022–2024` fresh `attach_sw_pit_unified` parity vs `meta_20_24`: **`0`** diffs.

### 1.2 Era Daily Active Code Counts & Taxonomy Switch Windows
- `SW2003_pre_2014-02-21`: `756` days, daily active `sw_l1` codes `min=23`, `median=23.0`, `max=23`.
- `SW2014_2014-02-21_to_2021-07-29`: `1815` days, daily active `sw_l1` codes `min=28`, `median=28.0`, `max=28`.
- `SW2021_post_2021-07-30`: `830` days, daily active `sw_l1` codes `min=31`, `median=31.0`, `max=31`.
- Switch 1 (`2014-02-21`): `2014-02-18`=23, `2014-02-19`=23, `2014-02-20`=23, `2014-02-21`=28, `2014-02-24`=28, `2014-02-25`=28, `2014-02-26`=28
- Switch 2 (`2021-07-30`): `2021-07-27`=28, `2021-07-28`=28, `2021-07-29`=28, `2021-07-30`=31, `2021-08-02`=31, `2021-08-03`=31, `2021-08-04`=31

### 1.3 Per-Year PIT SW-L1 Coverage & Peer Counts (`2011–2024`, Eligible Rows)
| Year | Eligible Rows | SW-L1 Cov (%) | Non-BSE Cov (%) | BSE Eligible | BSE SW-L1 Cov (%) | Unique Codes | Ind Size min/p05/med | `< 3` Peers (%) | `< 15` Peers (%) |
|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 2011 | 511,455 | 100.00 | 100.00 | 0 | N/A | 23 | 24/31/77 | 0.0000 | 0.000 |
| 2012 | 565,675 | 100.00 | 100.00 | 0 | N/A | 23 | 25/32/82 | 0.0000 | 0.000 |
| 2013 | 564,168 | 100.00 | 100.00 | 0 | N/A | 23 | 27/32/88 | 0.0000 | 0.000 |
| 2014 | 569,948 | 99.93 | 99.93 | 0 | N/A | 34 | 15/26/71 | 0.0000 | 0.011 |
| 2015 | 569,698 | 99.98 | 99.98 | 0 | N/A | 28 | 14/25/68 | 0.0000 | 0.140 |
| 2016 | 641,546 | 99.97 | 99.97 | 0 | N/A | 28 | 15/28/80 | 0.0000 | 0.058 |
| 2017 | 743,239 | 100.00 | 100.00 | 0 | N/A | 28 | 23/29/91 | 0.0000 | 0.000 |
| 2018 | 816,988 | 99.99 | 99.99 | 0 | N/A | 28 | 25/29/101 | 0.0000 | 0.000 |
| 2019 | 884,867 | 100.00 | 100.00 | 0 | N/A | 28 | 28/32/109 | 0.0000 | 0.000 |
| 2020 | 945,962 | 99.98 | 99.98 | 0 | N/A | 28 | 32/34/112 | 0.0000 | 0.000 |
| 2021 | 1,061,535 | 99.98 | 99.98 | 2,673 | 100.00 | 32 | 27/36/114 | 0.0000 | 0.000 |
| 2022 | 1,171,995 | 99.88 | 100.00 | 25,733 | 94.76 | 31 | 23/30/119 | 0.0000 | 0.000 |
| 2023 | 1,258,471 | 99.97 | 100.00 | 49,004 | 99.25 | 31 | 21/31/125 | 0.0000 | 0.000 |
| 2024 | 1,293,649 | 99.99 | 100.00 | 60,447 | 99.85 | 31 | 19/33/127 | 0.0000 | 0.000 |

## 2. Minute Data Availability & Schema Parity (`2011–2024`, §0.2)
- Files present: **`14/14`** (explicit allow-list, strictly `<= 2024-12-31`).
- Distinct schemas: **`1`**.
  - Schema 1 (years `[2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]`): `{'ts': 'Int64', 'symbol': 'String', 'open': 'Float64', 'high': 'Float64', 'low': 'Float64', 'close': 'Float64', 'volume': 'Float64', 'amount': 'Float64', 'source': 'String', 'ingested_at': 'Int64'}`

| Year | File | Size (MB) | TZ Conv | Rows | Days | Syms | Min..Max Date | mod | `09:30` | `09:31` | `14:55` | `15:00` | Lunch |
|---:|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 2011 | `data_quark/minute/2011.parquet` | 1430.4 | `epoch_ms_utc+8h` | 129,294,572 | 244 | 2323 | `2011-01-04..2011-12-30` | 570..900 | 536,492 | 536,492 | 536,492 | 536,492 | 0 |
| 2012 | `data_quark/minute/2012.parquet` | 1479.3 | `epoch_ms_utc+8h` | 141,363,611 | 243 | 2475 | `2012-01-04..2012-12-31` | 570..900 | 586,571 | 586,571 | 586,571 | 586,571 | 0 |
| 2013 | `data_quark/minute/2013.parquet` | 1517.4 | `epoch_ms_utc+8h` | 141,627,988 | 238 | 2474 | `2013-01-04..2013-12-31` | 570..900 | 587,668 | 587,668 | 587,668 | 587,668 | 0 |
| 2014 | `data_quark/minute/2014.parquet` | 1607.2 | `epoch_ms_utc+8h` | 149,463,621 | 245 | 2595 | `2014-01-02..2014-12-31` | 570..900 | 620,181 | 620,181 | 620,181 | 620,181 | 0 |
| 2015 | `data_quark/minute/2015.parquet` | 1848.7 | `epoch_ms_utc+8h` | 143,967,616 | 244 | 2815 | `2015-01-05..2015-12-31` | 570..900 | 597,376 | 597,376 | 597,376 | 597,376 | 0 |
| 2016 | `data_quark/minute/2016.parquet` | 1927.1 | `epoch_ms_utc+8h` | 168,199,443 | 244 | 3037 | `2016-01-04..2016-12-30` | 570..900 | 697,923 | 697,923 | 697,923 | 697,923 | 0 |
| 2017 | `data_quark/minute/2017.parquet` | 2157.1 | `epoch_ms_utc+8h` | 192,577,316 | 244 | 3473 | `2017-01-03..2017-12-29` | 570..900 | 799,076 | 799,076 | 799,076 | 799,076 | 0 |
| 2018 | `data_quark/minute/2018.parquet` | 2276.3 | `epoch_ms_utc+8h` | 206,487,595 | 243 | 3574 | `2018-01-02..2018-12-28` | 570..900 | 856,795 | 856,795 | 856,795 | 856,795 | 0 |
| 2019 | `data_quark/minute/2019.parquet` | 2238.2 | `epoch_ms_utc+8h` | 214,196,944 | 244 | 3771 | `2019-01-02..2019-12-31` | 570..900 | 888,784 | 888,784 | 888,784 | 888,784 | 0 |
| 2020 | `data_quark/minute/2020.parquet` | 2645.0 | `epoch_ms_utc+8h` | 229,500,926 | 243 | 4194 | `2020-01-02..2020-12-31` | 570..900 | 952,286 | 952,286 | 952,286 | 952,286 | 0 |
| 2021 | `2021.parquet` | 3037.3 | `epoch_ms_utc+8h` | 258,914,253 | 243 | 4706 | `2021-01-04..2021-12-31` | 570..900 | 1,074,333 | 1,074,333 | 1,074,333 | 1,074,333 | 0 |
| 2022 | `2022.parquet` | 3385.2 | `epoch_ms_utc+8h` | 283,088,963 | 242 | 5146 | `2022-01-04..2022-12-30` | 570..900 | 1,174,643 | 1,174,643 | 1,174,643 | 1,174,643 | 0 |
| 2023 | `2023.parquet` | 3520.5 | `epoch_ms_utc+8h` | 306,752,994 | 242 | 5461 | `2023-01-03..2023-12-29` | 570..900 | 1,272,834 | 1,272,834 | 1,272,834 | 1,272,834 | 0 |
| 2024 | `2024.parquet` | 3729.3 | `epoch_ms_utc+8h` | 316,531,328 | 242 | 5510 | `2024-01-02..2024-12-31` | 570..900 | 1,313,408 | 1,313,408 | 1,313,408 | 1,313,408 | 0 |

### 2.1 Circuit-Breaker Days (`2016-01-04`, `2016-01-07`)
- `2016-01-04`: `656,243` raw rows (`2,723` syms, `mod=570..900` vendor forward-filled flat after halt), **`volume > 0` rows = `359,981`**, `max_mod(vol > 0) = 815` (`13:35`, `p99 = 814`), **`vol > 0` rows in `14:30..14:55` = `0`**.
- `2016-01-07`: `657,930` raw rows (`2,730` syms, `mod=570..900` vendor forward-filled flat after halt), **`volume > 0` rows = `43,948`**, `max_mod(vol > 0) = 600` (`10:00`, `p99 = 600`), **`vol > 0` rows in `14:30..14:55` = `0`**.
- **Action for intraday builder:** Explicitly set `14:30–14:55` residual move to `NaN` on circuit-breaker days (and require `volume > 0` / non-halted market bars when building 5-min bars so post-halt flat fills never create spurious zero returns).

## 3. Warm-Up Seeding & Seam Continuity Audit (§0.3)
- `daily_ext_2011_2019.parquet` trading days: from `2019-06-01`: **`145`**; from `2018-12-01`: **`264`**; from `2018-06-01`: **`388`**.
- `2020` trading days before `FC_START=2020-04-10`: **`64`**.
- Effective obs in `[s-250, s-21]` beta window (needs `>= 120` obs):
  - Seeding from `2019-06-01`: `124` obs on `2020-01-02`, `188` obs on `2020-04-10` (passes `min_obs=120`, though `< 250` full window until ~`2020-07`; note 60d residual momentum on `2020-01-02` needs 60 prior days of `e_s`!).
  - Combined `2011–2024` panel (per §2 Replication: *"Extend the quarterly refits through 2024 ... using the combined 2011–2024 panel"*): full `250 + 60` warm-up on every day from `2012-05` onward, ZERO warm-up hole at `2020-01` or `2022-01`!
- `2019-12-31 → 2020-01-02` seam (`daily_ext` → `panel_20_24`): `3,750` common symbols, factor match (`< 1e-4`): **`3,750/3,750`** (`mismatch=0`, `max_rel_err=5.8956537873910975e-08`), tradable `|ret| > 15%`: `0`.
- `2020–2021` overlap (`panel_11_21` vs `panel_20_24`): `2,012,116` common rows (`11_21=2,012,116`, `20_24=2,012,417`), `max|close_diff|=0.0`, `max|factor_diff|=0.0`.
- Existing 89-feature caches: `x_raw_11_21=[8178698, 89]` (`float32`, meta rows `8,178,698`), `x_raw_20_24=[5756879, 89]` (`float32`, meta rows `5,756,879`).

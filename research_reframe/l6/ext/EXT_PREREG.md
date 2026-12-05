# EXT: Extending Training History — Pre-registration v0.1 (architect, 2026-12-03, written before any extended-data results)

## Motivation
- Training currently starts in 2020 (≈485 trading days before the first validation year). Power is limited, and the panel contains only one bull/bear cycle.
- The QDC dataset (same source as the existing 1m files: the 2020 minute file is SHA-256-identical) gives 1m and daily bars for 2011–2020 including delisted stocks. 2020 daily cross-check vs panel: close mismatch 0.06%, amount 0.8%.

## Data build (step 1, no model fitting)
- Rebuild `panel` for 2011-01-01..2019-12-31 from `D:\quant\data_quark\minute\*.parquet`, using the **identical** aggregation code that built `research_reframe/data/panel.parquet`. The 2020 overlap must reproduce the existing panel exactly; any difference is a bug.
- Adjustment factors: `D:\quant\复权因子\all.parquet` (ex-date semantics verified).
- Rerun the L3 feature pipeline + POS on the extended panel. Apply the new corporate-action detector (`l6/data_audit/corporate_actions.py`). Report coverage by year: symbols, delisted share, valid rows.
- Audit the 16,993 rows that are in the QDC daily file but not in the panel (2020).

## Experiments (step 2)
- Arms (C1_POS features, identical LightGBM hyperparameters, identical validation 2022/2023/2024, identical even-day subsampling and ES rule):
  - **X0:** current training start, 2020 (= C1_POS);
  - **X1:** start 2016;
  - **X2:** start 2011.
- **Primary Holm family (m = 2):** X1 − X0 on `ex_open_limit` and `all`. HAC6, TOST 0.004. X2 − X0 is descriptive, as is an **expanding vs rolling 5-year window** comparison (relevant to the user's "old operators decay" view).
- Also report the R0-style net-return backtest for X0/X1/X2.

## Constraints
- Never read ≥ 2025-01-01 (stock test years) or sealed ≥ 2026-10-01.
- Process RSS ≤ 5GB (stream per year with DuckDB/pyarrow; minute years are 1.5–2.8GB each).
- All fits are logged to attempts.jsonl.

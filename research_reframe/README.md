# Research reframe — L0–L3

Independent daily prediction benchmark; legacy directories are read-only inputs.
For all new experiments, **import from [`research_reframe/common`](common/README.md)** (sealed-date loaders with cached truncated panel, `decision_v3` presets, HAC/bootstrap/TOST/Shapley stats, 3-lens tables, UTF-8-SIG logging, and benchmarked Windows CPU defaults).

```powershell
# Run from D:\quant (Windows PowerShell, using D:\quant\.venv\Scripts\python.exe)
$env:POLARS_MAX_THREADS="12"; $env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
.\.venv\Scripts\python.exe -m pytest research_reframe\tests research_reframe\common\tests -q
.\.venv\Scripts\python.exe -m research_reframe.run --smoke
.\.venv\Scripts\python.exe -m research_reframe.run
```

`--stage build|fit|report` resumes individual stages. The default all-stage run reuses an existing final panel; `--stage build` explicitly rebuilds it. Monthly aggregate shards were removed after the final compact panel was validated to conserve disk. Existing daily month shards (when retained) and predictions are reused. Smoke outputs and models are isolated under smoke paths and cannot overwrite official outputs. If code, targets or hyperparameters change, use a new run directory or remove the corresponding derived predictions before rerunning; never mix incompatible runs. Minute source files are never changed. No minute intermediate tables are stored. Daily shards, full panel and predictions use zstd and float32. Byte-stream split is enabled for the compact panel only after exact roundtrip verification. Falling below 2GiB disk raises an error.

Training: train through Y-2, validate Y-1, test Y, first test 2022. All levels use the same alternate-trading-date training subsample (`day_id % 2 == 0`); validation and test remain complete. LightGBM uses six CPU threads. The stored panel contains classic features and labels; L3 reconstructs its 54 filters from each symbol's first observation through the test year, preserving recursive initialization across year boundaries. Label maximum endpoint T+6; purged labels plus 6 trading-session embargo on both sides of the boundary. Training medians/scaling are frozen on training data. All valid contemporaneous test candidates receive forecasts even if their future label is missing. RankIC inference is clustered by trading date, not by stock row.

Official report: `reports/PHASE1_BASELINES.md`. Machine-readable: `returns.csv`, `predictive_metrics.csv`, `metrics_by_year.csv`, `increments.csv`, `state_metrics.csv`, `calibration.csv`. Logs distinguish `scope=smoke/full`; all hyperparameters and selection are recorded. Test gate runs before writing the official report.

The 1/5-day decision targets are next-open to the open 1/5 sessions later, respecting stock T+1 sale settlement. The original next-open to close targets remain diagnostics. Unknown historical ST/industry data is never synthesized. Current implementation explicitly uses a trailing-turnover-amount size proxy, not a market capitalization claim.

An additional exploratory `L2raw` control uses the same LightGBM with classic features plus raw `log_amount` and minute realized volatility. It trains only the two executable return targets, as one separate trial family. `L2raw-L2` identifies the new input channels; `L3-L2raw` identifies the remaining multiscale contribution. These four exploratory paired comparisons receive separate Holm adjustment. The default official fit runs this control after the original ladder.

The decision layer enforces cash affordability before every buy/sell, including minimum commissions. An unaffordable sell is rejected without a charge and held for retry; cash borrowing is forbidden. Final generation asserts nonnegative cash/NAV and daily returns no worse than -100% for every strategy. Zero capital is a defensive absorbing state.

## V2 execution audit and ranking controls

The new review report is `reports/PHASE1_BASELINES_V2.md`; v1 remains unchanged. Run heavy stages **serially**, never aggregation and fitting together:

```powershell
$env:POLARS_MAX_THREADS="12"; $env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
.\.venv\Scripts\python.exe -m research_reframe.ranking_v2
.\.venv\Scripts\python.exe -m research_reframe.execution_v2 --build
.\.venv\Scripts\python.exe -m research_reframe.exec_control_v2
.\.venv\Scripts\python.exe -m research_reframe.ranking_v2 --evaluate
.\.venv\Scripts\python.exe -m research_reframe.execution_v2
.\.venv\Scripts\python.exe -m research_reframe.portfolio_v2
.\.venv\Scripts\python.exe -m research_reframe.report_v2
.\.venv\Scripts\python.exe -m research_reframe.chart_v2
```

`models_v2/` and `data/v2/predictions/` hold 130 final annual model/prediction pairs (9 primary models and 4 train-exclusion controls, two horizons, five test years). New models share alternate-date plus deterministic 1,024-stock-per-training-date sampling. Validation/test are complete. All candidate grids and fixed-control refits are registered in `research_log/attempts.jsonl`.

`decision_v2.py` uses float64 financial arithmetic, explicit fee components, opening cash identities, final asset PnL identity, corporate-action total-return units, candidate price bands, and immediate next-session retries of pending exits. The H5 buffered single portfolio has N **total** holdings, reviews every five sessions and retains old holdings within Top-2N. Both buy-limit definitions (full-day one-price; opening at upper candidate price), gross/net paths and carry/20-session writeoff assumptions are reported. The narrow full-day condition is ex-post; neither scenario establishes opening-auction fill probability. Historical ST membership, official daily bands, suspensions and delisting cash settlements remain missing. Carry marks and mechanical writeoffs must not be described as verified realizable returns or rigorous upper/lower bounds.

`reconcile_v2.py` and `trace_v1.py` preserve observational audit results of the original decision rules. P0 and P2 CSVs, ledgers and daily NAVs live in `reports/v2/` and `data/v2/`. The new report has its own test gate. A cache signature prevents reusing portfolio ledgers across different engine code, prediction sources or policies; training refits require deliberately new prediction paths if model logic changes.

## V2 addendum: exposure, selection bias and suspected ST

`reports/PHASE1_V2_ADDENDUM.md` adds fixed-prediction diagnostics. No models are retrained. Pre-computation choices are in `research_log/addendum_protocol.json`; immutable model/forecast hashes in `addendum_immutable_inputs.json`. Run stages serially:

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"; $env:POLARS_MAX_THREADS="12"; $env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
.\.venv\Scripts\python.exe -m research_reframe.addendum
.\.venv\Scripts\python.exe -m research_reframe.addendum_report
```

Factor groups use previous-close eligible stocks, lagged amount and ret5; they are idealized zero-cost style diagnostics. CSI2000 and historical industry membership are unavailable. All360, net180 and a matched18 model family have separate cluster/DSR/PBO tables; these are not independent/nested model-validation proofs. Stock-level PnL reconstruction closes to existing NAVs. The suspected-ST primary gate uses only 5% one-price events observed by the signal close, and never retroactively changes earlier classifications; the all-period ticker-exclusion comparison is explicitly hindsight-only. New small artifacts live under `data/addendum/` and `reports/addendum/`.

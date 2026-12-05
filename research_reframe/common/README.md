# `research_reframe.common` — Shared Research Scaffold

> **Rule #1 for all agents: Import, don't rewrite.**
> Never re-implement date guards, label recomputation, `decision_v3` presets, HAC / stationary bootstrap / Holm / TOST / Shapley, returns tables, or `attempts.jsonl` / CSV loggers. Import them from `research_reframe.common`.

- **Python interpreter (Windows):** `D:\quant\.venv\Scripts\python.exe`
- **Hard boundaries:** Never read `date >= 2025-01-01` or `>= 2026-10-01`. Never interpolate missing/halted prices (halts stay `NULL`). Never touch `D:\quant\qmt`.
- **Tests:** `D:\quant\.venv\Scripts\python.exe -m pytest research_reframe\common\tests -v`

---

## 1. Module Map & Quickstart Imports

| Module | What it provides | Source extracted from |
|---|---|---|
| [config.py](file:///D:/quant/research_reframe/common/config.py) | Canonical paths, `MAX_ALLOWED_DATE = 2024-12-31`, `assert_max_date_le_2024`, `filter_minute_files_le_2024`, benchmarked CPU/RAM defaults, `apply_cpu_env_defaults`, `recommended_pool_workers` | `l7/diag/config.py` + `bench_cpu.py` |
| [data.py](file:///D:/quant/research_reframe/common/data.py) | Sealed-date-guarded loaders: `load_truncated_panel` (**content-hashed parquet cache** under `research_reframe/data/cache/` with recomputed `hold_exec5`/`hold_resid5`/`hold_resid5_exbse`, causal `st_proxy`, `board`/`is_bse`, `size_group`, `ipo_age_days`, PIT `sw_l1`), `load_explicit_predictions` (no glob), `load_index_daily` (deduped), `load_daily_ew_sg0`, `build_diag_market_data`, monthly-chunked `load_minute_vwap_for_keys` | `l7/diag/data_loader.py`, `data/ext_build/cleaning.py` |
| [ledger.py](file:///D:/quant/research_reframe/common/ledger.py) | Thin wrappers around unmodified `decision_v3`: `PRESETS` (`V0`..`V4`), `make_policy`, `run_preset` (`structure="sleeves"\|"single"`, `costfree`, `ex_bse`), `ledger_o2o_returns`, parallel Null B (`build_fold_strata`, `make_null_b_permuted_pred`, `run_null_b_ledgers`) | `l7/e/run_e.py`, `l7/diag/shapley_nulls.py` |
| [stats.py](file:///D:/quant/research_reframe/common/stats.py) | `newey_west_mean` (lag rule `max(horizon, 6)` + `n_eff` + `mde_80`), `hac_stats`, paired `stationary_bootstrap_sharpe_diff` (+ Ledoit–Wolf HAC), `stationary_bootstrap_channel_ranking`, `holm_adjust`, `tost_stats` / `tost_conclusion` / `paired_ic_comparison`, `fwer_max_stat_pvalues`, `shapley_values` / `shapley_matrix_weights`, `compounding_bridge`, `mde_80` | `l7/diag/stats.py`, `l7/t/stats_eval.py`, `l5/e0/stats.py` |
| [report.py](file:///D:/quant/research_reframe/common/report.py) | `get_lens_masks`, `purge_label_window_dates` (`ex-2024-09..11` label-window purge), `summarize_three_lens_returns` (Full / ex-BSE / ex-2024-09..11 + per-year Net Ann, MDD, Sharpe, Turnover), `format_three_lens_returns_table`, `format_waterfall_table` | `l7/diag/waterfall.py`, `l7/diag/report.py`, `l7/e/run_e.py` |
| [logging.py](file:///D:/quant/research_reframe/common/logging.py) | `log_attempt` (`research_log/attempts.jsonl` with live process-tree RSS), idempotent UTF-8-SIG `append_idea_csv` (`ideas/ideas.csv`) and `append_experiment_csv` (`ideas/experiments.csv`) | `l7/diag/config.py`, `l7/diag/run_diag.py` |
| [resources.py](file:///D:/quant/research_reframe/common/resources.py) | Direct re-export of `l4.engineering_v2.resources` (`tree_memory`, `enforce_tree_limit`, `Monitor` for RSS + `nvidia-smi` + CUDA peak memory) + `tree_rss_gib`, `available_ram_gib`, `check_memory_headroom` | `l4/engineering_v2/resources.py` |

### Minimal Usage Pattern

```python
from research_reframe.common.config import apply_cpu_env_defaults, LGBM_N_JOBS
apply_cpu_env_defaults()  # call BEFORE importing polars/numpy

import datetime as dt
from research_reframe.common import data, ledger, stats, report, logging as clog, resources

# 1. Instant reload of truncated <= 2024-12-31 panel with recomputed labels & ST proxy
panel = data.load_truncated_panel(use_cache=True)
pred = data.load_explicit_predictions()
csi1000 = data.load_index_daily("sh000852")

# 2. Run unmodified decision_v3 preset (V0..V4, single/sleeves, costfree, ex_bse)
work = data.trim_panel_to_work_window(panel, dt.date(2021, 11, 1))
prepared = ledger.prepare_market(work.select([
    "date", "symbol", "day_id", "open", "high", "low", "close",
    "factor", "vol20", "size_proxy", "amount", "prev_close", "suspect_action",
]))
d_full, _, _ = ledger.run_preset("V4", pred, prepared=prepared, costfree=False)
d_exbse, _, _ = ledger.run_preset("V4", pred, prepared=prepared, costfree=False, ex_bse=True)

# 3. Standard three-lens + per-year returns table & HAC stats
rows = report.summarize_three_lens_returns(d_full, d_exbse, variant="V4")
print(report.format_three_lens_returns_table(rows))
nw = stats.newey_west_mean(d_full["return_"].to_numpy(), horizon=10)

# 4. Resource check & audit logging
resources.check_memory_headroom("after_backtest")
clog.log_attempt("my_family", {"status": "completed", "v4_ann": rows[0]["annual_return"]}, fits=0)
```

---

## 2. Benchmarked CPU & Memory Defaults (Ryzen 9 7945HX, 16C/32T, 31.19 GiB RAM)

Measured via [bench_cpu.py](file:///D:/quant/research_reframe/common/bench_cpu.py) (raw data in [bench_results.json](file:///D:/quant/research_reframe/common/bench_results.json), strictly `<= 2024-12-31`). Defaults are selected to keep **≥ 2–4 physical cores** and **≥ 6 GiB RAM** free.

### Chosen Defaults (`common/config.py`)

| Setting | Old (Mac-era) | **New Default** | Rationale |
|---|---:|---:|---|
| `POLARS_MAX_THREADS` | `3` | **`12`** | `0.97s` vs `1.43s` (`1.48×` faster); avoids `≥24` SMT contention (`1.37s`) and leaves 4 physical cores free |
| `LGBM_N_JOBS` | `6` | **`12`** | `1.73s` vs `2.76s` (`1.60×` faster); bit-for-bit identical predictions (`diff = 0.0`) with `deterministic=True` |
| `POOL_WORKERS` | `3–4` | **`8`** | `2.91 runs/s` (99% of peak); peak tree RSS `7.71 GiB`, leaves `10.98 GiB ≥ 6 GiB` free (auto-capped by `recommended_pool_workers()`) |
| `OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS` | `1` | **`1`** | Prevents BLAS oversubscription inside Polars / LightGBM / workers (`WORKER_POLARS_THREADS = 1`) |
| `MAX_TREE_RSS_GIB` / `MIN_FREE_RAM_GIB` | `5.0` / — | **`12.0` / `6.0`** | Matches `l4/engineering_v2` 12 GiB cap while reserving ≥ 6 GiB system RAM |

### Benchmark Measurements

**(a) Polars 2020–2024 panel load (`5.76M` rows) + rolling windows + recomputed labels + groupby:**

| `POLARS_MAX_THREADS` | Load (s) | Compute (s) | **Total (s)** | Peak RSS (GiB) | Min Free RAM (GiB) |
|---:|---:|---:|---:|---:|---:|
| 3 | 0.27 | 1.16 | 1.43 | 1.42 | 16.95 |
| 8 | 0.12 | 0.88 | 1.00 | 1.45 | 16.97 |
| **12 ★** | **0.12** | **0.85** | **0.97** | **1.44** | **16.86** |
| 16 | 0.10 | 0.87 | 0.96 | 1.47 | 16.90 |
| 24 | 0.09 | 1.28 | 1.37 | 1.66 | 16.70 |
| 32 | 0.08 | 1.31 | 1.39 | 1.69 | 16.65 |

**(b) LightGBM deterministic fit on representative `C1_POS`-size matrix (`493,568 × 89`, `num_leaves=63`, `min_child_samples=2000`, `deterministic=True`, `force_col_wise=True`):**

| `n_jobs` | Fit Time (s) | Best Iter | Max `|Δpred|` vs `n=6` | Exact Bit-Equal? | Peak RSS (GiB) |
|---:|---:|---:|---:|---|---:|
| 6 | 2.76 | 46 | `0.00e+00` | Yes | 3.20 *(incl. initial build)* |
| 8 | 2.09 | 46 | `0.00e+00` | Yes | 1.81 |
| **12 ★** | **1.73** | **46** | **`0.00e+00`** | **Yes** | **1.82** |
| 16 | 1.69 | 46 | `0.00e+00` | Yes | 1.83 |
| 24 | 1.60 | 46 | `0.00e+00` | Yes | 1.84 |

**(c) `ProcessPoolExecutor` Null B ledger workload (`64` `decision_v3` V4 runs, Windows `spawn`, `WORKER_POLARS_THREADS=1`):**

| `workers` | Wall Time (s) | Throughput (runs/s) | Peak Tree RSS (GiB) | Min Free RAM (GiB) |
|---:|---:|---:|---:|---:|
| 4 | 28.27 | 2.26 | 4.21 | 14.31 |
| **8 ★** | **21.97** | **2.91** | **7.71** | **10.98** |
| 12 | 21.71 | 2.95 | 11.22 | 7.94 |
| 16 | 23.66 | 2.71 | 13.12 | 6.12 |

---

## 3. Mandatory Rules for GPU / Neural Work (`l4/engineering_v2`)

Any future GPU or neural experiment **MUST reuse `research_reframe/l4/engineering_v2`** rather than writing a custom training loop, custom memmap loader, or custom GPU monitor:

1. **Single production training loop:** Call `l4.engineering_v2.engine.train` ([engine.py](file:///D:/quant/research_reframe/l4/engineering_v2/engine.py)) with CUDA fused AdamW, BF16 compute + FP32 master weights, device-accumulated loss, and optimizer-step checkpointing.
2. **Packed memmap dataset:** Reuse `l4.engineering_v2.data.PackedDataset` and `prepare_arrays` ([data.py](file:///D:/quant/research_reframe/l4/engineering_v2/data.py)) with F16 packed storage, `pin_memory=True`, `non_blocking=True`, and spawn-safe memmap workers.
3. **Profiling gate (`GPU >= 70%` per stage):** Before launching any multi-epoch training run, run a bounded profiling pass wrapped in `common.resources.Monitor()` (which re-exports `l4.engineering_v2.resources.Monitor`) and verify **`mean_gpu_utilization >= 70%`** per training stage (confirming the pipeline is not CPU/IO-starved).
4. **RSS & RAM guards:** Call `common.resources.enforce_tree_limit()` (12 GiB tree limit) and `common.resources.check_memory_headroom()` (≥ 6 GiB free RAM; drop DataLoader workers if free RAM approaches 3 GiB, per hardening D9).
5. **Reference hardening & speed audits:**
   - [HARDENING_REPORT.md](file:///D:/quant/research_reframe/l4/engineering_v2/HARDENING_REPORT.md) (D1–D13 contracts, F16 equivalence, shared-daily throughput, 12 GiB tree limit)
   - [S_STAGE_REPORT.md](file:///D:/quant/research_reframe/l4/engineering_v2/S_STAGE_REPORT.md) (1M/10M end-to-end epoch budgets, GPU utilization & power/clock telemetry, worker backoff)

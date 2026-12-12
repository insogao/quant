# `research_reframe/` Scaffold & Engineering Handoff (`SCAFFOLD_README.md`)

> **Target audience:** Any new implementation session (Opus / DeepSeek) starting research or coding in `D:\quant\research_reframe\`.
> **Python runtime:** ALWAYS use `D:\quant\.venv\Scripts\python.exe` (system/conda Python lacks `polars`/`lightgbm`/`torch`).
> **Hardware:** Local PC = 32 GiB RAM, RTX 4060 Laptop 8 GB (**NO heavy N_V1 training on local GPU** after 12-10 BSOD; local GPU only for tiny synthetic/unit runs `<= 5 GB` VRAM). Cloud GPU runs go through `D:\quant\OPS_QUEUE.md`.

---

## 1. Directory Map

### 1.1 `research_reframe/common/` (Core Reusable Library)
| Module | Purpose | Key Signatures |
|---|---|---|
| `paths.py` | Root resolution (`QUANT_DATA_ROOT`, default `D:\quant`) | `quant_root() -> Path` |
| `config.py` | Date cutoffs, thread/RAM caps, window policy guards | `MAX_ALLOWED_DATE = 2024-12-31`, `HARD_CUTOFF_DATE = 2025-01-01`, `RESEARCH_POLICY = WindowPolicy("research", max_date=2024-12-31)`, `apply_cpu_env_defaults(polars_threads=12, openblas_threads=1, mkl_threads=1)`, `assert_max_date_le_2024(df, label, date_col="date")`, `assert_policy_date(max_d, label, policy)`, `sha256_file(path)` |
| `data.py` | Truncated panel, frozen `L1_orig` preds, index & SG0/EW loaders | `load_explicit_predictions(max_date=2024-12-31, *, path=None)`, `load_truncated_panel(start_date, max_date, *, use_cache=True, columns=None)`, `load_index_daily(symbol, max_date)`, `load_open_based_sg0_and_ew(max_date)` |
| `load_1m.py` | Dual-layout (`v2_monthly` / legacy yearly) 1m bar reader with path pre-filter & holdout guard | `resolve_1m_files(start, end, *, layout="auto", window_policy, root=None)`, `iter_1m_months(start, end, *, layout="auto", window_policy=RESEARCH_POLICY, root=None)`, `load_1m(start, end, symbols=None, *, columns=None, layout="auto", window_policy=RESEARCH_POLICY, add_beijing_cols=False, root=None)` — default `layout="auto"` prefers `v2_monthly` when the year dir exists |
| `reference.py` | PIT reference tables (calendar, securities, ST, shares, limits, SW sectors) | `load_trade_calendar(max_date)`, `load_securities_master(max_date)`, `load_st_history(max_date)`, `load_share_capital(max_date)`, `load_price_limits(years, symbols, max_date)`, `load_sw_members(version, max_date)`, `attach_sw_members_pit(panel_df, members_df, *, version, sector_col, max_date)` |
| `fund_data.py` | PIT fundamentals & share-capital as-of joins (pandas, not polars) | `load_fund(table, end, symbols, columns, allow_test=False, mask_contaminated=True, restructure_window_years=3.0)`, `asof_join(panel, fund, value_cols, ...)`, `shares_asof(panel, capital, date_col, symbol_col, cols)`; `table` ∈ `announcements, fin_first, fin_latest, forecasts, restatements, capital` |
| `etf_data.py` | ETF bar & instrument loaders with sealed-data guard | `load_etf_table(table, start, end, codes, columns, allow_test=False, allow_sealed=False)`, `load_instruments(as_of, ...)` |
| `exec_v2.py` | Statutory board/date/ST limits, user fees, LOT rounding, PIT ST array | `build_pit_st_array(...)` (lives here, not in `reference.py`), `compute_user_fees(value, sigma, amount, sell, date, price, spread_mode)`, `lot_round_buy_exec_v2(...)`, `statutory_limit_rate(symbol, date, *, is_st, ...)`, `statutory_limit_price(symbol, date, reference, up, *, is_st, ...)`, `at_limit_exec_v2(...)`, `is_near_limit_exec_v2(..., band)` |
| `ledger.py` | Portfolio backtest engine (`EXEC_V2_USER_FEE`) & Null-B | `make_policy(preset, *, structure, costfree, buffer, lots, n, h, buy_blocks, sell_blocks)`, `run_preset(preset, pred, *, prepared, panel, ...)`, `run_loser_exit_ledger(panel, pred, policy, ...)` |
| `matched_null.py` | Frozen S0b/A3 size- & liquidity-matched random-30 null | `matched_null_sha256()`, `build_pit_float_mcap_array(prepared, elig_by_date, max_date)`, `precompute_strata_plan(...)`, `make_matched_random_signals(plan, n_syms, seed, *, ar1_rho=0.90)`, `run_matched_random_null(...)`, `compute_a3_power_statement(...)` |
| `stats.py` | HAC, bootstrap, clustering, Romano-Wolf, drawdown risk | `newey_west_mean(x, *, lag, horizon)`, `clustered_se_mean(x, clusters)`, `clustered_ols(...)`, `wild_cluster_bootstrap_ols(...)`, `romano_wolf_cluster_stepdown(...)`, `paired_stationary_bootstrap_mean_diff(...)`, `cdar_95(r)`, `ulcer_index(r)`, `top_decile_ic(...)`, `mde_80(se)` |
| `report.py` | Geometric returns, purge, 3-lens & waterfall formatting | `geometric_summary(returns, *, ann_days=242, dates=None)`, `purge_label_window_dates(...)`, `summarize_three_lens_returns(...)`, `format_three_lens_returns_table(rows)` |
| `tabular_nn.py` | PyTorch TabularResMLP + exact `micro_days` grad accum + `amp_dtype` (`bf16`/`fp16`+GradScaler) | `class TabularNNConfig`, `class TabularResMLP`, `class GPUDayPackedDataset`, `compute_day_cross_sectional_loss(...)`, `prepare_nn_inputs(...)`, `train_tabular_nn(ds_train, cfg, ...)`, `predict_tabular_nn(...)` |
| `walkforward.py` | Purged walk-forward schedule & future-poison invariance | `build_refit_schedule(cal, start, end, step)`, `select_train_indices(...)`, `verify_poisoned_future_invariance(...)`, `daily_signal_turnover(...)` |
| `exits.py` | Vectorized exit simulator (trailing/stop/time exits) | `class ExitSpec`, `build_dense(panel)`, `simulate_exits(d, spec, *, struct_stop)` |
| `logging.py` | Append-only look ledger & idea/experiment CSVs | `log_attempt(trial_family, row, *, experiment, idea_id, test_access, holdout_access, max_date_read)` |
| `resources.py` | Live RSS & free-RAM headroom guards | `tree_rss_gib()`, `available_ram_gib()`, `check_memory_headroom(label, max_tree_rss_gib=12.0, min_free_ram_gib=6.0)` |

### 1.2 `research_reframe/l7/` & `holdout/` Research Directories
- `l7/v1_converge/`: **Active V1 critical path (E065)** — S0b hard gate (`study_s0b.py`), realism studies (`study_realism.py`), `L_V1`/`N_V1`/`B_V1` convergence (`run_preds.py`, `n_v1.py`, `blend.py`, `study_step0_rest.py`, `shadow_job.py`; parity checks `check_micro_parity.py`, `check_fp16_sanity.py`). There are no `run_v1_*.py` / `blend_v1.py` files.
- `holdout/exam_runner.py`: **ONLY authorized gateway** for `>= 2025-01-01` exam execution (unified dry-run on `2022–24` + real exam mode via explicit authorization).
- `l7/patterns/`: **E070 PATTERN-EVENTS** — `first_red.py`, `vwap_support.py`, `study_b3_swing.py`, `study_b4_state.py`, `study_b5_personality.py`, `study_b6_level.py`, `study_a2_vwap_sr.py`, plus cached `results/ohlc_1455_2013_2024.parquet`.
- `l7/rotation/`: **E067 ROTATION v0.4** — `sectors.py`, `events.py`, `run_v04_exam.py` (Discovery `INCONCLUSIVE`, closed).
- `l7/adapt/` & `l7/hop/`: **E064 ADAPT v0.3.1** & **E066 HOP Phase 0/1** — synthetic regime-adaptation NN scaffolds (paused).
- `l7/histx/`: Historical 2011–2024 panel/pred path resolvers (`resolve_histx_paths(ROOT)`) and `L1_orig` (`E061`) books.
- `l7/{A,B,alloc,ballast,bdyn,cbx,concn,conf,diag,dr,e,exitlabel,i020,ind1,intrat,lead,ma,mf,mft,nnopt,noise,nsurf,o,p,rearview,roles,sizing,stale,t,x}/`: Earlier L7 exploratory & diagnostic studies (archived/reference).

---

## 2. Data Layout, Loaders, PIT Rules & Hard Boundaries

| Dataset | On-Disk Path (under `D:\quant\`) | Loader | PIT / Version Rule |
|---|---|---|---|
| Daily 1d OHLCV | `datahub/stock/1d/{YYYY}.parquet` | `pl.scan_parquet` + `assert_max_date_le_2024` | Raw prices! Multiply by `hfq_factor` (`datahub/stock/adj_factor/history/all.parquet`, `join_asof` backward) for adjusted returns/indicators. |
| 1-minute OHLCV | `datahub/stock/1m/{YYYY}/{YYYY-MM}.part-NN.parquet` (v2_monthly; legacy yearly `datahub/stock/1m/history/{YYYY}.parquet`) | `common/load_1m.py` (`iter_1m_months`, `load_1m`) | **Always stream month-by-month** (`layout="v2_monthly"`, `window_policy=RESEARCH_POLICY`). Filters year-month in path before opening files. |
| PIT ST status | `datahub/reference/st_history.parquet` | `reference.load_st_history(max_date)` / `exec_v2.build_pit_st_array` | **NEVER use price-heuristic `st_proxy` (F05).** Official PIT ST table + date-dependent statutory limits (`exec_v2.statutory_limit_price`). |
| PIT share capital | `datahub/reference/share_capital.parquet` | `reference.load_share_capital` + `fund_data.shares_asof` | Strict `available_date <= t` backward as-of join. Float mcap = `float_shares * raw_close`. |
| PIT fundamentals | `research_reframe/data/fund/research/{table}.parquet` (2025–26 in `data/fund/local_only_year=2025-2026/`, only with `allow_test=True` — research never sets it). `datahub/reference/{fund_pit,valuation_pit}/` exist but are **not** what `fund_data` reads. Note `fund_data.ROOT` is file-relative, not `quant_root()`. | `fund_data.load_fund` + `asof_join` | Strict announcement-date (`available_date`) PIT; `mask_contaminated=True` masks restatement/restructure windows. |
| SW sector members | `datahub/reference/sw_member_{2014,2021}.parquet` | `reference.load_sw_members(version, max_date)` | **NO cross-version splicing!** `sw_member_2014` for `t <= 2021-12-10` (launched 2014-02-21, so discovery starts `2014-03-03`); `sw_member_2021` for `t >= 2021-12-13`. `out_date` is inclusive. |
| Frozen `L1_orig` preds | Resolved via `l7/histx/data_histx.resolve_histx_paths(ROOT)` | `data.load_explicit_predictions` or `pl.read_parquet(hpaths[...])` | Use **frozen `L1_orig` (`E061`)** for all cross-study stratification/controls (never `L_V1`). |
| NEEQ / pre-BSE filter | `datahub/reference/bse_code_map.parquet` | `reference.load_bse_code_map()` | Pre-BSE cutoff = `max(listing_date, 2021-11-15)` (F15/N004). |

### F26 Timestamp Convention (CRITICAL)
- `ts` is **UTC milliseconds since epoch** (`pl.from_epoch(pl.col("ts"), time_unit="ms")`).
- **Anchor on `2015-01-05`:**
  - `1d` bar: `ts = 1,420,416,000,000` (`2015-01-05 00:00:00 UTC` → `.dt.date()` gives `2015-01-05`).
  - First `1m` bar (`09:30` Beijing / `01:30` UTC): `ts = 1,420,421,400,000`. Use `load_1m(..., add_beijing_cols=True)` to get exact `date` and `hhmm_bj` (`930..1500`).

### Hard Data Wall (NEVER Violate)
- **Research/Discovery (`2013-04-01..2021-12-31`) & Replication Sign Check (`2022-01-04..2024-12-31`) ONLY.**
- **ALL data `>= 2025-01-01` is STRICTLY FORBIDDEN** in research code, exploratory scripts, and dry runs. Always pass `max_date=MAX_ALLOWED_DATE` (`2024-12-31`) and `window_policy=RESEARCH_POLICY`.
- The **ONLY** path allowed to touch `>= 2025-01-01` is `holdout/exam_runner.py` with explicit user/architect exam authorization.

---

## 3. Standard Practices & Conventions

1. **New Study Template:** start from `l7/_template/study_template.py`. It already wires: thread caps set before imports, an RSS guard, guarded loaders with a hard date assert, `--out-dir` (default `<study>/results/`), a refusal to run on trading days 15:00–16:30 (`--allow-qmt-window` overrides it, tiny runs only), and the honest ledger append with `--kind look|replay`.
   - **Every new study script must take `--out-dir`** (architect, 2026-12-11). Old scripts get it when they are next used. Until then, replay an old script by monkeypatching its module-level `OUT_DIR`.
   - Read the frozen spec in `research_reframe/l7_design/` **before** running any outcome metric.
   - Reuse `_load_daily_matrices()` (`l7/patterns/run_patterns.py`), `common/{stats,report,exec_v2,ledger,matched_null,load_1m,reference}`.
   - Write strict causality / append-invariance / no-`>=2025` unit tests **before** running the full study.
2. **Standard Portfolio / Ledger Convention (`EXEC_V2_USER_FEE`):**
   - `M = 30` stocks, `H = 5` trading-day holding period (5 staggered layers, `q = 30%` buffer), `t+1` open execution (VWAP5 & NearLimit50 sensitivity), 100-share LOT rounding (`200 + 1` on STAR), PIT ST exclusion, IPO `>= 60` trading days, statutory board-aware limit-up buy blocks & limit-down sell blocks.
   - **User fees:** Buy `0.85bp` comm + `0.10bp` transfer = `0.95bp`; Sell adds `10bp` stamp tax before `2023-08-28` (`10.95bp`) and `5bp` from `2023-08-28` onward (`5.95bp`).
   - **Plus per-side frictions in `compute_user_fees`:** half-spread `max(5bp, 0.5·0.01/price)` (`spread_mode="tick"`; `"flat"` = 5bp) and sqrt impact `min(10%, sigma·sqrt(value/amount))`. So `EXEC_V2_USER_FEE` is not only commission + stamp.
   - **Primary V1 Benchmark (S0b / A3):** `B >= 250` size- & liquidity-matched random-30 books (`common/matched_null.py`, `K=50` nearest twins in `(pit_mcap_pct, amt20_pct)`, `ar1_rho=0.90`). Primary GO: LogG > null median AND `>= 80th` percentile under both VWAP5 & NearLimit50; MDD `<=` null median MDD & `<= EW_MicroCap_Q1_Net`.
3. **Standard ML Label (`y_rank5`) & Mandatory Assertion:**
   - `y_rank5` = daily cross-sectional rank of 5-day open-to-open return (`t+1 open → t+6 open`) mapped symmetrically to **`[-0.5, +0.5]`** (`(rank - 0.5) / N - 0.5`).
   - **MANDATORY runtime assertion in every training & resume script:** verify `label_name == "y_rank5"` and `np.nanmax(np.abs(y)) <= 0.5001`! Resume logic MUST refuse any checkpoint whose recorded `label != "y_rank5"`.
4. **Look Ledger (`research_reframe/research_log/attempts.jsonl`):**
   - **Convention (architect, 2026-12-11):** an engineering re-run with the same code, the same data and a verification-only purpose is written as `kind: "replay"` and is **not** a look. Changing any definition or parameter makes the run a new look (`kind: "look"`, the default).
   - **Honest append, never dedup.** Use `common.logging.log_attempt(..., kind=...)`, or `append_attempt_record(record, kind=...)` for a study's own record schema. The kind can also come from env `QUANT_ATTEMPT_KIND=replay`. The old "skip if `experiment_id` already in file" logic in `l7/patterns/study_{a2_vwap_sr,b4_state,b5_personality,b6_level}.py` is removed.
   - Each study look appends one JSONL line recording `experiment_id`, `family`, `look_number`, `window`, `max_date_read: "2024-12-31"`, `test_access: false`, `holdout_access: false`, and headline metrics.
   - **No hard cap on looks:** the ledger honestly tracks look count to calibrate multiplicity/thresholds (never label a look `"final look"`).
5. **Where Tests Live:**
   - Core library: `research_reframe/common/tests/`, `research_reframe/common/test_exec_v2.py`, and `research_reframe/tests/` (`test_reference_loader.py`, `test_load_1m.py`).
   - Study-specific: `research_reframe/l7/<study>/test_<study>.py` (e.g. `l7/patterns/test_patterns.py`, `l7/rotation/test_rotation.py`, `l7/v1_converge/test_realism.py`, `l7/v1_converge/test_exam_and_shadow.py`).
   - Cloud/mirror tooling: `tools/kaggle/test_launch_atomic.py`, `tools/mirror/test_mirror_tiers.py`.

---

## 4. Pitfalls & Hard-Won Lessons

1. **`y_rank5` vs `hold_resid5` Label Incident (J002 → J003):**
   - Running `N_V1` with `hold_resid5` instead of `y_rank5` invalidated an entire cloud batch (~50 CU wasted). **Lesson:** Always run a 1-fold baseline reproduction check first (`|y| <= 0.5`, finite preds, local `L_V1` matches S3 anchor) before launching multi-fold cloud jobs, and store `label` metadata inside every `.npz` checkpoint.
2. **Single-Process Thread & RAM Budget (Local CPU):**
   - Always set `POLARS_MAX_THREADS=12`, `OMP_NUM_THREADS=12`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, single process, `<= 12 GB` RSS. Never spawn unbounded multiprocessing pools alongside Polars/LightGBM.
   - **(Fixed 2026-12-11) 3.9 GiB P0 watchdog:** `p0/p0_1_tick_cost.py` used to call `p0.common.watchdog()` at import time, so any process that ran `ledger.run_preset` with fees (via `decision_v3.load_tick_engine`) died with `os._exit(3)` above 3.9 GiB RSS. That call now sits under `if __name__ == "__main__":`, so importers no longer inherit it and `P0_RSS_LIMIT_GIB` is not needed. Other `p0/`, `s1/`, `s4/`, `s5/`, `s6/` scripts still arm it at import time. **Never import those modules from new code.** The file's sha256 changed, so old RUN_MANIFESTs record the previous hash; that is provenance only and nothing enforces it.
   - **`common/` is not self-contained. It imports legacy top-level code:**
     - `common/ledger.py` → `research_reframe/decision_v3.py` → `decision_v2.py` plus `p0/p0_1_tick_cost.py:tick_engine()` (tick half-spread fees);
     - `common/data.py` → `research_reframe/data/ext_build/cleaning.py` and `l7/diag/data_loader.py`;
     - `common/resources.py` → `l4/engineering_v2/resources.py`;
     - `common/config.py` / `common/paths.py` → `QUANT_DATA_ROOT`.
     Changes to any of these silently change `common` behaviour, and `exec_v2`/ledger results with them. Treat them as frozen core code. Execution-engine edits go through the research architect.
3. **1m Data MUST Be Streamed Month-by-Month:**
   - Never `read_parquet` a full multi-year 1m glob into RAM. Use `iter_1m_months(...)` + `load_1m(...)` + `del df_m; gc.collect()` per month. For dense per-stock-day intraday ops (like A2), scatter each month's eligible stock-days into a contiguous `(G, 245)` NumPy array (~135 MB/month) rather than running dozens of Polars `.over()` passes.
4. **Kaggle Atomic Build (F29):**
   - `tools/kaggle/launch.py` (`snapshot_and_pack_code`) snapshots files once before hashing and tarring so concurrent local edits cannot cause a code-SHA mismatch at runtime. Never revert to separate hash/pack passes.
5. **Code/Ops Split (`D:\quant\OPS_QUEUE.md`):**
   - Coding sessions write specs/scripts, run unit tests + 1-fold smoke checks, and write an `OPS_QUEUE.md` ticket (`J00x`). **Do NOT babysit long Colab/Kaggle runs**; ops monitors, resumes preempted folds, and harvests checkpoints.
6. **Subtle Modeling & Data Traps:**
   - `micro_days=4` in `tabular_nn.py` is mathematically exact (verified `< 1e-5` with `dropout=0`), but with `dropout=0.25` it diverges like a different seed — `micro_days=4` is frozen as part of the `N_V1` recipe.
   - On Kaggle `2×T4`, use `AMP_DTYPE=fp16` (+ `GradScaler`), NEVER `bf16` (T4 emulates bf16 at >4× slowdown).
   - Never use `st_proxy` (F05), never splice `sw_member_2014` and `sw_member_2021`, and remember `L1_orig` (`E061`) vs `L_V1` (`y_rank5`) have different 2022–24 MDD (`-24.7%` vs `-37.2%` — known, do not tune away).
   - **2013 single-trade outlier in 14:55 swing studies (B5/B6):** `2013` contains an extreme raw return outlier in `r_ev`/`r_2c` that inflates unclipped Discovery `Q3−Q1` magnitudes; always inspect per-year tables (`2014–2024`) alongside pooled averages.
   - **Never `git commit`** unless the user explicitly asks.
   - **`common/` (and anything `common/` imports at runtime) uses ABSOLUTE imports only** (`from research_reframe.common.x import ...`). L8 2026-12-11: a relative `from ..common.reference import ...` inside `l7/diag/data_loader.py` resolved to `research_reframe.l7.common` and crashed every truncated-panel cache rebuild (fixed 12-12).
   - **Truncated panel cache v3 (N005, 2026-12-12):** `load_truncated_panel` now drops BSE rows before the securities_master `pre_bse_cutoff_date`. The legacy V0/V4 test anchors (`test_common.py`) moved: V0 Full +23.90% -> **+24.10%**, V0 ex-2024-09..11 -7.29% -> **-7.11%**, V0 gross CAGR 43.75% -> **43.89%**, V4 Full +26.47% -> **+26.32%**, V4 ex-2024-09..11 -1.39% -> **-1.51%**; V4 ex-BSE (10.17%) and the HAC SE / MDE80 (8.55 / 23.95 bp/d) are unchanged. `load_histx_span`, S0b and the COMBO packs read the PINNED panel file `panel_trunc_2024-12-31_2f47f427f8ef.parquet` (pre-N005), so they are unchanged: S0b 153/153 fields identical, and the L1 M30 replication book held 0 N005 rows. COMBO additionally removes pre-BSE rows from every signal.

---

## 5. Running Tests & Verification Anchors

### 5.1 Test Commands (Windows PowerShell, from `D:\quant`)
```powershell
$env:PYTHONPATH = "D:\quant"; $env:POLARS_MAX_THREADS = "12"
D:\quant\.venv\Scripts\python.exe -m pytest research_reframe/common/tests research_reframe/tests -v
D:\quant\.venv\Scripts\python.exe -m pytest research_reframe/common/test_exec_v2.py -v
D:\quant\.venv\Scripts\python.exe -m pytest research_reframe/l7/patterns/test_patterns.py -v
D:\quant\.venv\Scripts\python.exe -m pytest research_reframe/l7/rotation/test_rotation.py -v
D:\quant\.venv\Scripts\python.exe -m pytest research_reframe/l7/v1_converge/test_exam_and_shadow.py -v
D:\quant\.venv\Scripts\python.exe -m pytest tools/kaggle/test_launch_atomic.py -v
D:\quant\.venv\Scripts\python.exe -m pytest tools/mirror/test_mirror_tiers.py -v
```
The pytest warning `Unknown config option: cache_dir` is harmless. Measured 2026-12-11: the whole set runs in about 1.5 min, and the peak RSS of any suite is ≤ 4.5 GiB.

### 5.2 Known Anchor Numbers (Verify New Code Against These)

**Anchor cost** (local CPU, 12 threads, single process; "n/r" = not recorded):

| Anchor | How to re-run | Wall time | Peak RSS |
|---|---|---|---|
| B6 V0 terciles | `study_b6_level.main()` with `OUT_DIR` patched (reads cached `ohlc_1455_2013_2024.parquet`) | **120 s** (L8 measured) | **6.5 GiB** |
| A2 VWAP S/R | `study_a2_vwap_sr.main()`, streams 1m 2013–2024 | n/r (scans all 1m; expect tens of minutes) | n/r |
| S0b `L1_orig` book + null B=250 | `l7/v1_converge/study_s0b.py` | n/r (250 ledgers; expect ≥ 1 h) | n/r |
| Block D build (E059) | `l7/noise/build_block_d.py` | 299 s | 5.83 GiB (`block_d_manifest.json`) |
| INTRAT cache (E058) | `l7/intrat/build_cache.py` | 1,066 s | n/r (`cache_audit.json`) |
| single-month `load_1m` (all cols) | — | 1.0–1.4 s | 4.0–4.6 GiB (DAYTOKEN review) |

- **`L1_orig` (`E061`) M=30 Book (PIT `st_history`, `CFG_LOT_USER`, `s0b_summary.json`, the CURRENT authoritative file):**
  - Discovery ALL (`2013-04..2021-12`): LogG **`+38.350%/yr`**, MDD **`-43.982%`**, Sharpe `1.61`, Calmar `1.063`, Ann. TO `7.34×`; Replication ALL LogG **`+17.088%/yr`**, MDD **`-24.726%`**.
  - L8 reproduced all 153 L1_M30 fields (ALL/S1/S2/S3/per-year, discovery + replication) bit-for-bit on 2026-12-11, after the `exec_v2` overlay extension. Repro: `load_histx_span` + `run_exec_v2_ledger(..., POL_M30, cfg=CFG_LOT_USER)` + `study_s0b.summarize_returns`.
  - ⚠ The old numbers `+38.61%/yr`, MDD `-43.62%` (and excess `+29.30 pp`, null median `+9.31%`) in `REPORT_S0B.md` are the **pre-F05 `st_proxy`** run (`s0b_summary_pre_f05_st_proxy.json`: 38.612 / −43.625). Do not use them as the anchor.
  - Replication (`2022–24`): excess **`+13.45 pp/yr`** (`100.0%` pctile); `ex-BSE` `+11.28 pp/yr`.
- **Transparent CH-4 Rule vs ML (`REPORT_REALISM.md`, 5-phase mean LogG):**
  - Discovery: CH-4 `+11.26%/yr` vs `L1_orig` `+43.46%/yr` vs `L_V1 (y_rank5)` `+49.10%/yr`.
  - Replication `2022–24`: CH-4 `+1.28%/yr` vs `L1_orig` `+18.17%/yr` vs `L_V1 (y_rank5)` `+16.50%/yr`.
- **E070 Pattern-Events Anchors (all strictly `<= 2024-12-31`):**
  - **B6 `V0` Terciles (`14:55` swing vs `2c`, `REPORT_B6_LEVEL.md`):**
    - Discovery (`n = 264,467 / 206,271 / 178,112`): Daily Ret `Q1 +4.9`, `Q2 0.0`, `Q3 -3.0 bp/d` (`Q3−Q1 = -7.9 bp/d`, `t = -1.77`, `MONO_DN`).
    - Replication `2022–24` (`n = 171,589 / 117,813 / 95,280`): Daily Ret `Q1 +2.4`, `Q2 -2.5`, `Q3 -3.8 bp/d` (`Q3−Q1 = -6.2 bp/d`, `t = -2.52`, `MONO_DN`); fixed `V0 ∈ [0,20)` `Δ` Swing Exp `+104.1 bp` (`t = 2.03`), `Δ` Daily `+24.2 bp/d` (`t = 2.37`).
  - **A2 Intraday VWAP S/R (`N=15` Hold Rate at `d=0.0%`, `REPORT_A2_VWAP_SR.md`):**
    - Discovery: `Y Sup 16.81%`, `Y Res 16.66%`, `R Sup 12.20%`, `R Res 13.58%` (all 4 `EQUIVALENCE_NEGATION`, `0/9` pos yrs).

---

## L8 核对记录（2026-12-11，Claude Opus 5.5）

**核对方法：** 用 `inspect.signature` 逐个导入 §1.1 的 17 个模块，核对表中列出的每个符号；用 `ls` 核对 §1.2、§2、§3.5 和 §5.1 里的每条路径。

**已在正文修正：**
1. 1m 数据路径实际是 `datahub/stock/1m/{YYYY}/{YYYY-MM}.part-NN.parquet`，不是 `1m_v2/year=/month=`。`load_1m` 三个函数的默认 `layout` 是 `"auto"`，不是 `"v2_monthly"`。
2. 基本面数据：`fund_data` 读的是 `research_reframe/data/fund/research/{table}.parquet`，不读 `datahub/fundamental/`（这个目录不存在）。
3. `build_pit_st_array` 在 `exec_v2.py` 里，不在 `reference.py`。
4. `l7/v1_converge/` 里没有 `run_v1_*.py` 和 `blend_v1.py`，实际文件是 `run_preds.py`、`n_v1.py`、`blend.py` 等。
5. 测试路径：`holdout/test_exam_and_shadow.py` 实际在 `l7/v1_converge/`；`tools/test_mirror_tiers.py` 实际在 `tools/mirror/`；补上了 `common/test_exec_v2.py`。
6. `compute_user_fees` 除了佣金和印花税，还包含半价差和平方根冲击成本，已在 §3.2 写明。
7. 新增 §4.2 的坑：p0 的 watchdog 在 import 时就启动，默认 RSS 上限 3.9 GiB，超过后用 exit 3 静默杀进程。默认环境下，README 的第一条测试命令会因此崩溃。

**核对后与描述一致：** 其余模块的签名、`MAX_ALLOWED_DATE`/`RESEARCH_POLICY`、`resolve_histx_paths`、`_load_daily_matrices`、`snapshot_and_pack_code`、adj_factor/ST/share_capital/SW/bse_code_map 的路径，以及 0.95bp 买入费和 10→5bp 印花税切换日 2023-08-28。

**测试结果（设置 `P0_RSS_LIMIT_GIB=12`）：** common+tests 134 passed、1 skipped；test_exec_v2 8 passed；patterns 9 passed；rotation 15 passed；v1_converge/test_exam_and_shadow 11 passed；kaggle 2 passed；mirror 4 passed。各套件的峰值 RSS 都不超过 4.7 GiB。

**锚点复现（B6 V0 三分位）：** 把 `study_b6_level.main()` 的 `OUT_DIR` 指向临时目录后整体重跑，耗时 120 s，峰值 6.5 GiB。新输出的 JSON 和 `results/b6_level_summary.json` 逐叶比较，6485 个叶节点全部一致，0 处差异。Disc：n = 264,467/206,271/178,112，ΔDaily = +4.88/−0.01/−3.01 bp/d；Rep：+2.41/−2.48/−3.77；与 §5.2 一致。已在 attempts.jsonl 记一条 `L8_onboarding_anchor_replay`（工程复现，不算新 look）。

**L8 后续（2026-12-11 晚，架构师批准）：**
- 看门狗已根治：`p0_1_tick_cost.py` 里启动看门狗的调用移进了 `__main__`。不设 `P0_RSS_LIMIT_GIB` 重跑全部测试：common+tests 134 通过、1 跳过；exec_v2 8；patterns 9；rotation 15；v1_converge 11；kaggle 2；mirror 4。全部通过，峰值 4.5 GiB。
- 台账：`log_attempt` 新增 `kind` 参数（look/replay，也可用环境变量 `QUANT_ATTEMPT_KIND`），新增 `append_attempt_record`；4 个 patterns 脚本取消去重，改为如实追加。新增测试 `common/tests/test_logging_kind.py`，2 个用例。
- 新增研究模板 `l7/_template/study_template.py`；README §4.2 补了公共库依赖老代码的说明，§5.2 补了各锚点的耗时和内存。

---

## 6. 协作（L8 写入，2026-12-11；详见 `D:\quant\SESSIONS.md` §3–§6）

1. **汇报：** 顶层 session（L8、数据架构师）完成任务后，**不会**自动通知架构师。所以每完成一项任务，或遇到需要拍板的事，都要用 `t3_thread_send` 发给研究架构师：`threadId = e131db70-1d0f-4b1f-9956-54669f11425d`，`mode = "auto"`。内容写清做了什么、结果数字、文件路径，待决事项标 ⚑。
2. **作业分工：**
   - 云端作业（Colab / Kaggle / 租用 GPU）不论长短，以及预计超过 1 小时或需要过夜盯守的本地作业，都交给**研究运维**（DeepSeek）。
   - 做法：在 `D:\quant\OPS_QUEUE.md` 按 J00x 格式写作业单，包括命令、预期耗时、内存和线程、产出路径、验收条件、禁止事项。然后用 `t3_thread_send` 通知运维线程，并抄送架构师。运维线程的 threadId 是 `thread:delegated-task:command%3Amcp%3A24e4e42e-616f-4ba7-a772-502371349e44%3Adelegate-task%3A6cdb89e8-164c-4b1d-b095-ca9b1671ca53`。
   - 1 小时以内的开发、调试、小规模研究，由研究实施自己跑。**研究实施不盯长作业。**
3. **升级：** 运维发现代码问题，写进作业单的"升级"栏，再升级给当前的研究实施（L8）。核心逻辑（`common/` 的执行引擎、模型、特征、标签、切分、`holdout/`）只能由研究实施修改。
4. **交接文件：**
   - 研究到数据：`DATA_REQUESTS.md`；
   - 研究实施到运维：`OPS_QUEUE.md`；
   - 冻结规格：`l7_design/*SYNTHESIS*.md`；
   - 总方案：`l7_design/RESEARCH_PLAN_v2.md`（发现期自由探索，2022–24 用于筛选，考试只跑一次）。
5. **数据口径的临时裁定：** N005 待数据架构师核实。在此之前，凡 `securities_master` 判定 `pre_bse` 的行，一律**不算 eligible**，即使 V1 meta 把它标成了 eligible。DAYTOKEN 缓存和 COMBO 成绩表都要注明这个口径。
6. **本地算力规则（2026-12-11 23:20 修订，以此为准）：**
   - **蓝屏根因：** 12-10 05:34 与 12-11 18:50 的两次蓝屏都是 0x116 VIDEO_TDR_FAILURE + STATUS_INSUFFICIENT_RESOURCES（驱动 nvlddmkm.sys）。当时都没有跑 GPU 计算，原因是**系统提交内存耗尽**（提交上限约 38 GB），显示驱动无法恢复。
   - **本地不跑 GPU 训练。**
   - **本地 CPU 重作业可以跑，但全机同一时间只能跑一个**，研究侧和数据侧都算在内。重作业由运维按作业单串行执行，并且必须经过 `tools/ops/heavy_lock.py`：全机锁加门槛"空闲提交内存 − 常驻预留 ≥ 12 GB"，配置见 `tools/ops/heavy_lock.json`。
   - 各重作业入口已在 `__main__` 中调用 `heavy_job(...)`。
   - **研究实施**只做代码、单测和 ≤1 个月的冒烟（≤4 GB、≤5 分钟）。冒烟时设 `HEAVY_LOCK_SMOKE=1`，不占独占锁，但扣除预留后的可用提交内存仍须 ≥ 6 GB。

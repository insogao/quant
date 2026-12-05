"""DR3: Cost-Aware, Age-Aware Exit (Marginal Value Theorem + Age Hazard, O2 E1 + R1).

Strictly follows `D:\\quant\\research_reframe\\l7\\dr\\DR3\\PREREG.md`.
1. Age-hazard & Vaupel frailty check on Primary B holdings.
2. Cost-aware MVT rank-hurdle exit + age-aware q(age) grid.
3. Age-matched random exit control (B=200 replicates matching exact per-review age-bucket exit counts).
Frozen primary: Delta log-growth vs Primary B AND p_perm vs age-matched random exit.
2022-2024 is already spent -> descriptive / candidate-only.
"""
from __future__ import annotations

from research_reframe.common.config import apply_cpu_env_defaults

apply_cpu_env_defaults(polars_threads=6)

import datetime as dt
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from research_reframe.common.config import (
    EX_EPISODE_END,
    EX_EPISODE_START,
    EXPERIMENTS_CSV_PATH,
    IDEAS_CSV_PATH,
    MAX_ALLOWED_DATE,
    MKL_NUM_THREADS,
    OPENBLAS_NUM_THREADS,
    REFRAME_ROOT,
    WORKER_POLARS_THREADS,
    recommended_pool_workers,
    sha256_file,
)
from research_reframe.common.logging import (
    append_experiment_csv,
    append_idea_csv,
    log_attempt,
)
from research_reframe.common.report import (
    TRADING_DAYS_PER_YEAR_CN,
    format_three_lens_returns_table,
    geometric_summary,
    summarize_three_lens_returns,
)
from research_reframe.common.resources import check_memory_headroom, tree_rss_gib
from research_reframe.common.stats import paired_stationary_bootstrap_mean_diff
from research_reframe.l7.dr.dr_ledger import ExtendedBPolicy, run_extended_b_ledger
from research_reframe.l7.dr.dr_utils import load_b_market_bundle, next_free_csv_id

DR3_DIR = REFRAME_ROOT / "l7" / "dr" / "DR3"
RESULTS_DIR = DR3_DIR / "results"
PREREG_PATH = DR3_DIR / "PREREG.md"
REPORT_PATH = DR3_DIR / "REPORT.md"

N_RAND_REPS: int = 200
MAX_WORKERS: int = 6
SEED_DR3: int = 2026120403

BUCKET_LABELS: tuple[str, ...] = ("1–5d", "6–10d", "11–20d", "21–40d", "41+d")

_CTX: dict[str, Any] = {}


def _init_worker(payload: dict[str, Any]) -> None:
    os.environ["POLARS_MAX_THREADS"] = str(WORKER_POLARS_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = str(OPENBLAS_NUM_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(MKL_NUM_THREADS)
    _CTX.clear()
    _CTX.update(payload)


def _grid_worker(cfg: dict[str, Any]) -> dict[str, Any]:
    sigs = _CTX["signals_full"] if cfg["lens"] == "full" else _CTX["signals_exbse"]
    pol = ExtendedBPolicy(
        m=100,
        h=5,
        exit_mode=cfg["exit_mode"],
        exit_q=cfg.get("exit_q", 0.30),
        mvt_hurdle_pct=cfg.get("mvt_hurdle_pct", 0.60),
        mvt_cost_scale=cfg.get("mvt_cost_scale", 0.0),
        age_cut_days=cfg.get("age_cut_days", None),
        exit_q_young=cfg.get("exit_q_young", None),
        exit_q_old=cfg.get("exit_q_old", None),
        capital=1e6,
    )
    d, _, st = run_extended_b_ledger(
        None,
        None,
        pol,
        prepared=_CTX["prepared"],
        precomputed_signals=sigs,
        record=False,
        max_allowed_date=MAX_ALLOWED_DATE,
        collect_review_log=bool(cfg.get("collect_log", False)),
    )
    r = d["return_"].to_numpy(dtype=np.float64)
    ep_mask = ((d["date"] >= pd.Timestamp(EX_EPISODE_START)) & (d["date"] <= pd.Timestamp(EX_EPISODE_END))).to_numpy()
    gf = geometric_summary(r)
    ge = geometric_summary(r[~ep_mask])
    return {
        "tag": cfg["tag"],
        "family": cfg["family"],
        "lens": cfg["lens"],
        "full_cagr": gf["cagr"],
        "full_log_growth": gf["log_growth"],
        "full_mdd": gf["mdd"],
        "full_calmar": gf["calmar"],
        "full_sharpe": gf["sharpe"],
        "exep_cagr": ge["cagr"],
        "exep_log_growth": ge["log_growth"],
        "exep_mdd": ge["mdd"],
        "exep_calmar": ge["calmar"],
        "annual_turnover": float(st["annual_turnover"]),
        "weighted_rt_bps": float(st["weighted_rt_bps"]),
        "daily_df": d if cfg.get("keep_df", False) else None,
        "review_log": st.get("review_log") if cfg.get("collect_log", False) else None,
    }


def _age_rand_worker(args: tuple[int, int]) -> dict[str, Any]:
    rep_id, rep_seed = args
    rng = np.random.default_rng(rep_seed)
    pol = ExtendedBPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)
    d, _, st = run_extended_b_ledger(
        None,
        None,
        pol,
        prepared=_CTX["prepared"],
        precomputed_signals=_CTX["signals_full"],
        record=False,
        max_allowed_date=MAX_ALLOWED_DATE,
        age_matched_exit_schedule=_CTX["age_schedule"],
        random_exit_rng=rng,
    )
    r = d["return_"].to_numpy(dtype=np.float64)
    ep_mask = ((d["date"] >= pd.Timestamp(EX_EPISODE_START)) & (d["date"] <= pd.Timestamp(EX_EPISODE_END))).to_numpy()
    gf = geometric_summary(r)
    ge = geometric_summary(r[~ep_mask])
    return {
        "rep": rep_id,
        "full_log_growth": gf["log_growth"],
        "exep_log_growth": ge["log_growth"],
        "full_cagr": gf["cagr"],
        "exep_cagr": ge["cagr"],
        "full_mdd": gf["mdd"],
        "annual_turnover": float(st["annual_turnover"]),
    }


def fit_logit_hazard(df_age: pd.DataFrame) -> dict[str, Any]:
    """Fit discrete-time logistic exit hazard on log(1 + age_days) with & without entry_rank control."""
    y = df_age["exited"].to_numpy(dtype=np.float64)
    x_age = np.log1p(df_age["age_days"].to_numpy(dtype=np.float64))
    x_er = df_age["entry_rank"].to_numpy(dtype=np.float64)
    x_er = np.where(x_er > 0, np.log1p(x_er), 0.0)

    def _fit(X: np.ndarray) -> dict[str, Any]:
        # Standardize non-intercept cols
        Xs = X.copy()
        sds = np.ones(X.shape[1], dtype=np.float64)
        for j in range(1, X.shape[1]):
            sd = float(np.std(X[:, j]))
            sds[j] = sd if sd > 1e-12 else 1.0
            Xs[:, j] = (X[:, j] - np.mean(X[:, j])) / sds[j]

        def nll(b: np.ndarray) -> float:
            z = np.clip(Xs @ b, -30.0, 30.0)
            return float(np.sum(np.logaddexp(0.0, z) - y * z) + 1e-4 * np.sum(b[1:] ** 2))

        def grad(b: np.ndarray) -> np.ndarray:
            z = np.clip(Xs @ b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            g = Xs.T @ (p - y)
            g[1:] += 2e-4 * b[1:]
            return g

        res = minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS")
        b_hat = res.x
        z = np.clip(Xs @ b_hat, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = p * (1.0 - p)
        H = Xs.T @ (Xs * w[:, None]) + np.diag([0.0] + [2e-4] * (X.shape[1] - 1))
        cov = np.linalg.inv(H)
        se = np.sqrt(np.maximum(np.diag(cov), 1e-16))
        # Unstandardize slope j=1 (log age)
        b_age = float(b_hat[1] / sds[1])
        se_age = float(se[1] / sds[1])
        z_age = b_age / se_age
        return {"beta_log_age": b_age, "se_log_age": se_age, "z_log_age": z_age}

    u = _fit(np.column_stack([np.ones(len(y)), x_age]))
    c = _fit(np.column_stack([np.ones(len(y)), x_age, x_er]))

    # Empirical bucket hazard table
    buckets = []
    for b_idx, lbl in enumerate(BUCKET_LABELS):
        sub = df_age[df_age["age_bucket"] == b_idx]
        buckets.append(
            {
                "bucket": lbl,
                "n_obs": int(len(sub)),
                "n_exits": int(sub["exited"].sum()),
                "hazard_rate": float(sub["exited"].mean()) if len(sub) else np.nan,
                "mean_rank_pct": float(sub["rank_pct"].mean()) if len(sub) else np.nan,
            }
        )
    return {"unconditional": u, "controlled_entry_rank": c, "buckets": buckets}


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prereg_sha = sha256_file(PREREG_PATH)
    print(f"[DR3] PREREG sha256: {prereg_sha}")

    bundle = load_b_market_bundle()

    # 1. Run Primary B with position-age log for R1 hazard check
    pol_b = ExtendedBPolicy(m=100, h=5, exit_mode="percentile", exit_q=0.30, capital=1e6)
    d_b_full, _, st_b_full = run_extended_b_ledger(
        None,
        None,
        pol_b,
        prepared=bundle["prepared"],
        precomputed_signals=bundle["signals_full"],
        collect_review_log=True,
        collect_position_age_log=True,
    )
    d_b_exbse, _, _ = run_extended_b_ledger(
        None,
        None,
        pol_b,
        prepared=bundle["prepared"],
        precomputed_signals=bundle["signals_exbse"],
    )
    df_age = pd.DataFrame(st_b_full["pos_age_log"])
    hazard_diag = fit_logit_hazard(df_age)
    pd.DataFrame(hazard_diag["buckets"]).to_csv(RESULTS_DIR / "dr3_age_hazard.csv", index=False)

    # 2. Run MVT grid (9 cells) + age-aware q(age) grid (12 cells) + ex-BSE for MVT_PRIMARY
    cfgs: list[dict[str, Any]] = []
    for hb in (0.50, 0.60, 0.70):
        for cs in (0.0, 0.15, 0.30):
            is_prim = (hb == 0.60 and cs == 0.15)
            cfgs.append(
                {
                    "tag": f"mvt_h{int(hb*100)}_c{int(cs*100)}",
                    "family": "MVT",
                    "lens": "full",
                    "exit_mode": "mvt_rank",
                    "mvt_hurdle_pct": hb,
                    "mvt_cost_scale": cs,
                    "keep_df": is_prim,
                    "collect_log": is_prim,
                }
            )
    cfgs.append(
        {
            "tag": "mvt_primary_exbse",
            "family": "MVT",
            "lens": "ex_bse",
            "exit_mode": "mvt_rank",
            "mvt_hurdle_pct": 0.60,
            "mvt_cost_scale": 0.15,
            "keep_df": True,
            "collect_log": False,
        }
    )
    for ac in (10, 20, 40):
        for qy, qo in ((0.40, 0.20), (0.35, 0.20), (0.30, 0.15), (0.20, 0.35)):
            cfgs.append(
                {
                    "tag": f"age_c{ac}_y{int(qy*100)}_o{int(qo*100)}",
                    "family": "AGE",
                    "lens": "full",
                    "exit_mode": "percentile",
                    "age_cut_days": ac,
                    "exit_q_young": qy,
                    "exit_q_old": qo,
                    "keep_df": (ac == 20 and qy == 0.35 and qo == 0.20),
                    "collect_log": False,
                }
            )

    workers = recommended_pool_workers(max_workers=MAX_WORKERS)
    payload_grid = {
        "prepared": bundle["prepared"],
        "signals_full": bundle["signals_full"],
        "signals_exbse": bundle["signals_exbse"],
    }
    print(f"[DR3] Running {len(cfgs)} MVT/Age grid cells with {workers} workers...")
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(payload_grid,)) as ex:
        grid_res = list(ex.map(_grid_worker, cfgs))

    by_tag = {r["tag"]: r for r in grid_res}
    mvt_prim = by_tag["mvt_h60_c15"]
    d_mvt_full = mvt_prim["daily_df"]
    d_mvt_exbse = by_tag["mvt_primary_exbse"]["daily_df"]
    age_rep = by_tag["age_c20_y35_o20"]["daily_df"]

    # 3. Age-matched random exit control (B = 200) matched to MVT_PRIMARY's exact (date, age_bucket) exits
    age_sched_mvt = {rec["date"].normalize(): rec["age_exit_counts"] for rec in mvt_prim["review_log"]}
    payload_rand = {
        "prepared": bundle["prepared"],
        "signals_full": bundle["signals_full"],
        "age_schedule": age_sched_mvt,
    }
    rand_tasks = [(r, SEED_DR3 + r * 10007) for r in range(N_RAND_REPS)]
    print(f"[DR3] Running {N_RAND_REPS} age-matched random-exit replicates with {workers} workers...")
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(payload_rand,)) as ex:
        rand_res = list(ex.map(_age_rand_worker, rand_tasks))

    df_rand = pd.DataFrame(rand_res)
    df_rand.to_csv(RESULTS_DIR / "dr3_age_matched_random_200.csv", index=False)

    # 4. Primary tests: MVT_PRIMARY vs Primary B & vs Age-Matched Random Exit
    def _paired_lg(df_a: pd.DataFrame, df_b: pd.DataFrame, mask: np.ndarray | None = None) -> dict[str, Any]:
        ra = df_a["return_"].to_numpy(dtype=np.float64)
        rb = df_b["return_"].to_numpy(dtype=np.float64)
        if mask is not None:
            ra, rb = ra[mask], rb[mask]
        la = np.log1p(np.maximum(ra, -0.999999)) * TRADING_DAYS_PER_YEAR_CN
        lb = np.log1p(np.maximum(rb, -0.999999)) * TRADING_DAYS_PER_YEAR_CN
        return paired_stationary_bootstrap_mean_diff(la, lb, mean_block=20.0, n_boot=5000, seed=SEED_DR3)

    ep_mask = ((d_mvt_full["date"] >= pd.Timestamp(EX_EPISODE_START)) & (d_mvt_full["date"] <= pd.Timestamp(EX_EPISODE_END))).to_numpy()
    p_vs_b_full = _paired_lg(d_mvt_full, d_b_full)
    p_vs_b_exbse = _paired_lg(d_mvt_exbse, d_b_exbse)
    p_vs_b_exep = _paired_lg(d_mvt_full, d_b_full, mask=~ep_mask)

    obs_g_full = mvt_prim["full_log_growth"]
    obs_g_exep = mvt_prim["exep_log_growth"]
    p_perm_full = float((1 + np.sum(df_rand["full_log_growth"].to_numpy() >= obs_g_full)) / (N_RAND_REPS + 1))
    p_perm_exep = float((1 + np.sum(df_rand["exep_log_growth"].to_numpy() >= obs_g_exep)) / (N_RAND_REPS + 1))

    beats_null = (p_perm_full < 0.05) and (p_perm_exep < 0.05)
    beats_b = (
        (p_vs_b_full["mean_diff"] > 0 and p_vs_b_full["p_two_sided"] < 0.05)
        or (p_vs_b_exep["mean_diff"] > 0 and p_vs_b_exep["p_two_sided"] < 0.05)
    )
    if beats_null and beats_b:
        verdict = "PASS_CANDIDATE"
    elif beats_null:
        verdict = "BEATS_NULL_NOT_B"
    else:
        verdict = "FAIL"

    grid_csv = [{k: v for k, v in r.items() if k not in ("daily_df", "review_log")} for r in grid_res]
    pd.DataFrame(grid_csv).to_csv(RESULTS_DIR / "dr3_grid.csv", index=False)

    elapsed = time.perf_counter() - t0
    check_memory_headroom("dr3_end")
    rss_now = tree_rss_gib()

    summary = {
        "test_id": "DR3",
        "prereg_sha256": prereg_sha,
        "verdict": verdict,
        "age_hazard": hazard_diag,
        "mvt_vs_b_full": p_vs_b_full,
        "mvt_vs_b_exbse": p_vs_b_exbse,
        "mvt_vs_b_exep": p_vs_b_exep,
        "age_matched_null": {
            "n_reps": N_RAND_REPS,
            "full_mean_g": float(df_rand["full_log_growth"].mean()),
            "full_sd_g": float(df_rand["full_log_growth"].std(ddof=1)),
            "exep_mean_g": float(df_rand["exep_log_growth"].mean()),
            "exep_sd_g": float(df_rand["exep_log_growth"].std(ddof=1)),
            "p_perm_full": p_perm_full,
            "p_perm_exep": p_perm_exep,
        },
        "elapsed_sec": elapsed,
        "rss_gib": rss_now,
    }
    (RESULTS_DIR / "dr3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Opening returns table
    ret_rows = (
        summarize_three_lens_returns(d_mvt_full, d_mvt_exbse, variant="MVT Primary (h=0.60, c=0.15)")
        + summarize_three_lens_returns(d_b_full, d_b_exbse, variant="Primary B (M=100, q=30%)")
        + summarize_three_lens_returns(age_rep, None, variant="Age-Aware (cut=20d, q=35%/20%)")
    )
    ret_md = format_three_lens_returns_table(ret_rows)

    hu = hazard_diag["unconditional"]
    hc = hazard_diag["controlled_entry_rank"]
    lines = [
        "# DR3 — Cost-Aware, Age-Aware Exit Report (MVT + Age Hazard)",
        "",
        f"- **Verdict:** **`{verdict}`** (`MVT_PRIMARY` vs Primary B: Full `Δg = {p_vs_b_full['mean_diff']:+.2%}` [`p={p_vs_b_full['p_two_sided']:.4f}`], `ex-2024-09..11 Δg = {p_vs_b_exep['mean_diff']:+.2%}` [`p={p_vs_b_exep['p_two_sided']:.4f}`]; vs Age-Matched Random Exit `B=200`: Full `p_perm = {p_perm_full:.4f}`, `ex-2024-09..11 p_perm = {p_perm_exep:.4f}`).",
        f"- **Data discipline:** **`2022–2024` is already spent; all results here are descriptive / candidate-only.** Strictly `date <= 2024-12-31` asserted on every load.",
        f"- **Pre-registration:** [`PREREG.md`](file:///D:/quant/research_reframe/l7/dr/DR3/PREREG.md) (`sha256`: `{prereg_sha}`).",
        "",
        "## 1. Opening Returns Table (Full, ex-BSE, ex-2024-09..11, and Per Year)",
        "",
        ret_md,
        "",
        "## 2. Frozen Primary Test (`MVT_PRIMARY` vs Primary B & Age-Matched Random Exit)",
        "",
        "| Comparison / Lens | MVT `g` | Benchmark `g` | `Δ Log-Growth (×242)` | SE / Null SD | `p` |",
        "|---|---:|---:|---:|---:|---:|",
        f"| **MVT vs Primary B — Full** | {p_vs_b_full['mean_a']:+.2%} | {p_vs_b_full['mean_b']:+.2%} | **{p_vs_b_full['mean_diff']:+.2%}** | {p_vs_b_full['boot_se']:.2%} | {p_vs_b_full['p_two_sided']:.4f} |",
        f"| **MVT vs Primary B — ex-BSE** | {p_vs_b_exbse['mean_a']:+.2%} | {p_vs_b_exbse['mean_b']:+.2%} | **{p_vs_b_exbse['mean_diff']:+.2%}** | {p_vs_b_exbse['boot_se']:.2%} | {p_vs_b_exbse['p_two_sided']:.4f} |",
        f"| **MVT vs Primary B — ex-2024-09..11** | {p_vs_b_exep['mean_a']:+.2%} | {p_vs_b_exep['mean_b']:+.2%} | **{p_vs_b_exep['mean_diff']:+.2%}** | {p_vs_b_exep['boot_se']:.2%} | {p_vs_b_exep['p_two_sided']:.4f} |",
        f"| **MVT vs Age-Matched Random (`B=200`) — Full** | {obs_g_full:+.2%} | {df_rand['full_log_growth'].mean():+.2%} | **{obs_g_full - df_rand['full_log_growth'].mean():+.2%}** | {df_rand['full_log_growth'].std(ddof=1):.2%} | **{p_perm_full:.4f}** |",
        f"| **MVT vs Age-Matched Random (`B=200`) — ex-ep** | {obs_g_exep:+.2%} | {df_rand['exep_log_growth'].mean():+.2%} | **{obs_g_exep - df_rand['exep_log_growth'].mean():+.2%}** | {df_rand['exep_log_growth'].std(ddof=1):.2%} | **{p_perm_exep:.4f}** |",
        "",
        "## 3. Holding-Age Hazard & Vaupel Frailty Check (Primary B Holdings, O2 R1)",
        "",
        f"- **Unconditional logit slope on `log(1 + age_days)`:** `β = {hu['beta_log_age']:+.4f} ± {hu['se_log_age']:.4f}` (`z = {hu['z_log_age']:+.2f}`).",
        f"- **Controlled for `log(1 + entry_rank)` (frailty proxy):** `β = {hc['beta_log_age']:+.4f} ± {hc['se_log_age']:.4f}` (`z = {hc['z_log_age']:+.2f}`).",
        "",
        "| Age Bucket | Review Obs | Exits | Exit Hazard Rate | Mean Score Pct |",
        "|---|---:|---:|---:|---:|",
    ]
    for b in hazard_diag["buckets"]:
        lines.append(
            f"| {b['bucket']} | {b['n_obs']} | {b['n_exits']} | {b['hazard_rate']*100:.2f}% | {b['mean_rank_pct']*100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Declared MVT (9 Cells) & Age-Aware `q(age)` (12 Cells) Grid",
            "",
            "| Tag | Family | Full `g` | ex-ep `g` | MDD | Calmar | Ann TO | RT (bps) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in grid_csv:
        if r["lens"] != "full":
            continue
        lines.append(
            f"| {r['tag']} | {r['family']} | {r['full_log_growth']:+.2%} | {r['exep_log_growth']:+.2%} | "
            f"{r['full_mdd']:+.2%} | {r['full_calmar']:+.2f} | {r['annual_turnover']:.2f}x | {r['weighted_rt_bps']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Artifacts",
            "",
            f"- [`dr3_summary.json`](file:///D:/quant/research_reframe/l7/dr/DR3/results/dr3_summary.json)",
            f"- [`dr3_grid.csv`](file:///D:/quant/research_reframe/l7/dr/DR3/results/dr3_grid.csv)",
            f"- [`dr3_age_hazard.csv`](file:///D:/quant/research_reframe/l7/dr/DR3/results/dr3_age_hazard.csv)",
            f"- [`dr3_age_matched_random_200.csv`](file:///D:/quant/research_reframe/l7/dr/DR3/results/dr3_age_matched_random_200.csv)",
            f"- Elapsed: `{elapsed:.1f}s`, RSS: `{rss_now:.2f} GiB`.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    idea_id = next_free_csv_id(IDEAS_CSV_PATH, "I")
    exp_id = next_free_csv_id(EXPERIMENTS_CSV_PATH, "E")
    today_str = dt.date.today().isoformat()

    log_attempt(
        "l7_dr",
        {
            "test_id": "DR3",
            "status": "completed",
            "verdict": verdict,
            "prereg_sha256": prereg_sha,
            "mvt_vs_b_full_dg": p_vs_b_full["mean_diff"],
            "mvt_vs_b_full_p": p_vs_b_full["p_two_sided"],
            "mvt_vs_b_exep_dg": p_vs_b_exep["mean_diff"],
            "mvt_vs_b_exep_p": p_vs_b_exep["p_two_sided"],
            "p_perm_age_matched_full": p_perm_full,
            "p_perm_age_matched_exep": p_perm_exep,
            "age_hazard_beta_uncond": hu["beta_log_age"],
            "age_hazard_z_uncond": hu["z_log_age"],
            "elapsed_sec": round(elapsed, 2),
        },
        experiment=exp_id,
        idea_id=idea_id,
        fits=0,
    )
    append_idea_csv(
        idea_id,
        date_str=today_str,
        source="Dream v2 (O2 E1+R1)",
        category="离场规则/MVT与役龄风险",
        content="DR3 成本感知+役龄感知离场(边际价值定理MVT+役龄故障率检验)，对照B主格与同役龄分布随机离场(B=200)",
        status="已测-有效" if verdict == "PASS_CANDIDATE" else "已测-无效",
        related_exps=exp_id,
        summary=(
            f"DR3 {verdict}: MVT vs B Full Δg={p_vs_b_full['mean_diff']:+.2%}(p={p_vs_b_full['p_two_sided']:.4f}), "
            f"ex-ep Δg={p_vs_b_exep['mean_diff']:+.2%}(p={p_vs_b_exep['p_two_sided']:.4f}); "
            f"vs 役龄匹配随机离场 p_perm={p_perm_full:.4f}/{p_perm_exep:.4f}; 役龄logit斜率β={hu['beta_log_age']:+.3f}(z={hu['z_log_age']:+.2f})"
        ),
        next_step="判断成本/役龄修正是否优于固定q=30%",
    )
    append_experiment_csv(
        exp_id,
        date_str=today_str,
        name="DR3 成本与役龄感知离场(MVT + 役龄风险 + 役龄匹配随机对照B=200)",
        ideas=idea_id,
        metric="Δ对数增长 vs B主格 & p_perm vs 役龄匹配随机离场",
        result=(
            f"MVT-B Full Δg={p_vs_b_full['mean_diff']:+.2%}(p={p_vs_b_full['p_two_sided']:.4f}), "
            f"ex-ep Δg={p_vs_b_exep['mean_diff']:+.2%}(p={p_vs_b_exep['p_two_sided']:.4f}), "
            f"AgeRand p={p_perm_full:.4f}/{p_perm_exep:.4f}"
        ),
        conclusion=f"{verdict} (2022-2024仅描述性/候选)",
        report_path=str(REPORT_PATH),
    )
    print(f"[DR3] Complete in {elapsed:.1f}s | Verdict={verdict} | Logged {idea_id}/{exp_id}")


if __name__ == "__main__":
    main()

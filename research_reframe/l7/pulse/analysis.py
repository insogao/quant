"""E073 analysis: three layers (gross -> break-even cost -> net), matched-control difference, family-wise inference.

Inputs: monthly `agg_U_*.parquet` from run.py (cell x variant x day). Account layer: daily return = CNY P&L / 300k.
- gross_bp_per_trade = gross P&L / traded notional (per round trip)       -> "is there a signal at all"
- breakeven_cost_bp  = gross_bp_per_trade (the round-trip cost at which net = 0)
- net daily return under each cost lens; matched-control-adjusted net = (event net - control net) on the matched pairs
Family-wise inference over ALL cells of a span (main variant, main cost lens):
- max-t: stationary block bootstrap over days (mean block 20), centred, statistic = max_c t_c (one-sided, H1: > 0)
- Romano-Wolf step-down (`common.stats.romano_wolf_cluster_stepdown`, clusters = calendar months)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from research_reframe.common.stats import romano_wolf_cluster_stepdown

CAPITAL = 300_000.0
COST_LENSES = ("main", "c25min5", "cs", "imp2", "imp3")


def load_agg(out_dir: Path, start: str, end: str) -> pd.DataFrame:
    fs = sorted(Path(out_dir).glob("agg_U_*.parquet"))
    df = pl.concat([pl.read_parquet(f) for f in fs], how="diagonal_relaxed").to_pandas()
    df["date"] = pd.to_datetime(df["date"])
    return df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]


def daily_matrix(df: pd.DataFrame, variant: str, value: str, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """(T days x C cells) of daily account returns for `value` in {gross, net_<lens>, ctrl_adj}; days without trades = 0."""
    x = df[df["variant"] == variant].copy()
    if value == "gross":
        x["v"] = x["gross"] / CAPITAL
    elif value.startswith("net_"):
        x["v"] = (x["gross"] - x[f"cost_{value[4:]}"]) / CAPITAL
    elif value == "ctrl_adj":
        x["v"] = ((x["gross_ev_matched"] - x["cost_ev_matched"]) - (x["gross_ctrl"] - x["cost_ctrl"])) / CAPITAL
    else:
        raise ValueError(value)
    m = x.pivot_table(index="date", columns="cell", values="v", aggfunc="sum")
    return m.reindex(calendar).fillna(0.0)


def layers(df: pd.DataFrame, variant: str = "main") -> pd.DataFrame:
    x = df[df["variant"] == variant].groupby("cell").agg(
        days=("date", "nunique"), n_ev=("n_ev", "sum"), n_fill=("n_fill", "sum"), n_acc=("n_acc", "sum"), n_blocked=("n_blocked", "sum"),
        n_thin=("n_thin", "sum"), gross=("gross", "sum"), turnover=("turnover", "sum"),
        **{f"cost_{c}": (f"cost_{c}", "sum") for c in COST_LENSES},
        n_ctrl=("n_ctrl", "sum"), g_ev=("gross_ev_matched", "sum"), c_ev=("cost_ev_matched", "sum"), g_ct=("gross_ctrl", "sum"), c_ct=("cost_ctrl", "sum"),
        n_near_limit=("n_near_limit", "sum"))
    half = x["turnover"] / 2.0  # entry notional
    x["fill_rate"] = x["n_fill"] / x["n_ev"]
    x["blocked_frac"] = x["n_blocked"] / x["n_ev"]
    x["gross_bp_per_trade"] = x["gross"] / half * 1e4
    x["breakeven_cost_bp"] = x["gross_bp_per_trade"]
    for c in COST_LENSES:
        x[f"cost_bp_{c}"] = x[f"cost_{c}"] / half * 1e4
        x[f"net_bp_per_trade_{c}"] = (x["gross"] - x[f"cost_{c}"]) / half * 1e4
    ticket_main = 10_000.0  # main variant ticket (matched control is computed on the main variant only)
    x["ctrl_adj_net_bp_per_trade"] = ((x["g_ev"] - x["c_ev"]) - (x["g_ct"] - x["c_ct"])) / (x["n_ctrl"].replace(0, np.nan) * ticket_main) * 1e4
    x["near_limit_frac"] = x["n_near_limit"] / x["n_acc"].replace(0, np.nan)
    x["unexecutable"] = (x["blocked_frac"] > 0.30) | (x["fill_rate"] < 0.50)
    return x.reset_index()


def stationary_bootstrap_idx(T: int, n_boot: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    p = 1.0 / mean_block
    idx = np.empty((n_boot, T), dtype=np.int64)
    idx[:, 0] = rng.integers(0, T, n_boot)
    jump = rng.random((n_boot, T)) < p
    starts = rng.integers(0, T, (n_boot, T))
    for t in range(1, T):
        idx[:, t] = np.where(jump[:, t], starts[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def max_t_bootstrap(M: np.ndarray, *, n_boot: int = 2000, mean_block: float = 20.0, seed: int = 20261212) -> dict:
    """M: (T, C) daily returns. One-sided family-wise adjusted p-values for H1: mean_c > 0 via max-t over cells."""
    T, Cn = M.shape
    mu = M.mean(axis=0)
    sd = M.std(axis=0, ddof=1)
    se = sd / np.sqrt(T)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(se > 0, mu / se, 0.0)
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_idx(T, n_boot, mean_block, rng)
    Mc = M - mu
    maxt = np.empty(n_boot)
    for b in range(n_boot):
        mb = Mc[idx[b]].mean(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            maxt[b] = np.nanmax(np.where(se > 0, mb / se, -np.inf))
    p_adj = np.array([(maxt >= tc).mean() for tc in t])
    return {"t": t, "mean": mu, "p_maxT": p_adj, "maxt_null_q95": float(np.quantile(maxt, 0.95))}


def family_inference(M: pd.DataFrame, *, n_boot: int = 2000) -> pd.DataFrame:
    mt = max_t_bootstrap(M.to_numpy(), n_boot=n_boot)
    clusters = M.index.to_period("M").astype(str).to_numpy()
    if len(np.unique(clusters)) < 10:  # short samples (smokes): weekly clusters
        clusters = M.index.to_period("W").astype(str).to_numpy()
    if len(np.unique(clusters)) < 2:
        clusters = M.index.astype(str).to_numpy()
    rw = romano_wolf_cluster_stepdown(M.to_numpy().T, clusters, n_boot=n_boot, one_sided=True)
    out = pd.DataFrame({"cell": M.columns, "mean_daily_bp": mt["mean"] * 1e4, "t": mt["t"], "p_maxT": mt["p_maxT"]})
    p_rw = rw.get("rw_p")
    if p_rw is not None:
        out["p_RW"] = np.asarray(p_rw)
    out["maxt_null_q95"] = mt["maxt_null_q95"]
    return out


# ---------------------------------------------------------------------------------------------------------- CLI
SPANS = {"discovery": ("2013-04-01", "2021-12-31"), "replication": ("2022-01-04", "2024-12-31")}
EX_EP = ("2024-09-01", "2024-11-30")


def t_summary(out_dir: Path, start: str, end: str) -> pd.DataFrame:
    fs = sorted(Path(out_dir).glob("agg_T_*.parquet"))
    if not fs:
        return pd.DataFrame()
    t = pl.concat([pl.read_parquet(f).with_columns(pl.lit(f.stem.split("_")[2] if f.stem.count("_") >= 3 else "book").alias("book")) for f in fs],
                  how="diagonal_relaxed").to_pandas()
    t["cell"] = t["book"] + "::" + t["cell"]
    t["date"] = pd.to_datetime(t["date"])
    t = t[(t["date"] >= pd.Timestamp(start)) & (t["date"] <= pd.Timestamp(end))]
    g = t.groupby("cell")
    out = pd.DataFrame({
        "days": g["date"].nunique(), "mean_tables": g["n_table"].mean(),
        "n_sell_first": g["n_sell_first"].sum(), "n_buy_first_c10": g["n_buy_first_c10"].sum(), "n_buy_first_c20": g["n_buy_first_c20"].sum(),
        "recovery_fail_rate": g["n_recovery_fail"].sum() / (g["n_sell_first"].sum() + g["n_buy_first_c20"].sum()).replace(0, np.nan),
    })
    for leg, cols in (("sell_first", ("gross_sell_first", "cost_sell_first")), ("buy_first_c10", ("gross_buy_first_c10", "cost_buy_first_c10")),
                      ("buy_first_c20", ("gross_buy_first_c20", "cost_buy_first_c20"))):
        net = (t[cols[0]] - t[cols[1]]) / CAPITAL
        out[f"net_daily_bp_{leg}"] = net.groupby(t["cell"]).mean() * 1e4
        out[f"gross_daily_bp_{leg}"] = (t[cols[0]] / CAPITAL).groupby(t["cell"]).mean() * 1e4
    return out.reset_index()


def main(argv: list[str] | None = None) -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="E073 scoreboard: U layers + family inference, T summary, E summary")
    ap.add_argument("--ut-dirs", nargs="+", type=Path, required=True, help="output dirs of run.py shards (all spans)")
    ap.add_argument("--e-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    md = ["# E073 INTRADAY-PULSE scoreboard", "", "Account layer: 300k CNY; main variant = next-bar VWAP, latency 1, ticket 10k / 30 slots; main cost = user fees.", ""]
    for span, (s0, s1) in SPANS.items():
        frames = [load_agg(d, s0, s1) for d in a.ut_dirs if list(Path(d).glob("agg_U_*.parquet"))]
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        if df.empty:
            continue
        L = layers(df)
        cal = pd.DatetimeIndex(sorted(df["date"].unique()))
        for value in ("net_main", "ctrl_adj", "gross"):
            fi = family_inference(daily_matrix(df, "main", value, cal), n_boot=a.n_boot).rename(
                columns={c: f"{c}_{value}" for c in ("mean_daily_bp", "t", "p_maxT", "p_RW", "maxt_null_q95")})
            L = L.merge(fi, on="cell", how="left")
        for v in ("open", "worst", "lat3", "lat5", "t30k"):
            sub = layers(df, v)[["cell", "net_bp_per_trade_main", "fill_rate"]].rename(columns={"net_bp_per_trade_main": f"net_bp_{v}", "fill_rate": f"fill_rate_{v}"})
            L = L.merge(sub, on="cell", how="left")
        if span == "replication":
            ex = df[~((df["date"] >= pd.Timestamp(EX_EP[0])) & (df["date"] <= pd.Timestamp(EX_EP[1])))]
            L = L.merge(layers(ex)[["cell", "net_bp_per_trade_main"]].rename(columns={"net_bp_per_trade_main": "net_bp_exEP"}), on="cell", how="left")
        L.insert(0, "span", span)
        L.to_parquet(a.out_dir / f"U_surface_{span}.parquet")
        top = L.sort_values("t_net_main", ascending=False).head(25)
        md += [f"## U {span}: top 25 cells by net t (main lens)", "",
               top[["cell", "n_acc", "fill_rate", "blocked_frac", "gross_bp_per_trade", "cost_bp_main", "net_bp_per_trade_main", "mean_daily_bp_net_main",
                    "t_net_main", "p_maxT_net_main", "p_RW_net_main", "ctrl_adj_net_bp_per_trade", "net_bp_lat3"]].to_markdown(index=False, floatfmt=".3f"), ""]
        T = pd.concat([t_summary(d, s0, s1) for d in a.ut_dirs], ignore_index=True) if a.ut_dirs else pd.DataFrame()
        if len(T):
            T.insert(0, "span", span)
            T.to_parquet(a.out_dir / f"T_summary_{span}.parquet")
            md += [f"## T {span}: top 15 cells by sell-first net daily bp", "",
                   T.sort_values("net_daily_bp_sell_first", ascending=False).head(15).to_markdown(index=False, floatfmt=".3f"), ""]
    if a.e_dir is not None:
        for span in SPANS:
            f = Path(a.e_dir) / f"E_{span}.parquet"
            if f.exists():
                E = pd.read_parquet(f)
                md += [f"## E {span}: top 20 policies by ALL dLogG vs open", "",
                       E.sort_values("ALL_dlogg_vs_open", ascending=False).head(20).to_markdown(index=False, floatfmt=".3f"), ""]
    (a.out_dir / "PULSE_SCOREBOARD.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (a.out_dir / "scoreboard_meta.json").write_text(json.dumps({"ut_dirs": [str(x) for x in a.ut_dirs], "e_dir": str(a.e_dir), "n_boot": a.n_boot}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

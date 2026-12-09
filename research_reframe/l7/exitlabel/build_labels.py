"""EXITLABEL (I056 / batch nnopt_exitlabel_k2) step 2: build exit-aware labels aligned to the NNOPT
2020–2024 feature cache (`l7/nnopt/cache/meta_2020_2024.parquet` row order == `x_raw_2020_2024.npy`).

Spec: `l7_design/L7_EXITLABEL_SYNTHESIS_v0.2.md` §2. CPU only. Output (`l7/exitlabel/cache/`):
  labels_2020_2024.parquet  — one row per meta row, same order:
     eligible_k2 (meta.eligible & not pre-launch NEEQ & finite y_real & finite y_base),
     y_base (hold_resid5, skip -> 0), y_real, y_mfe_R, y_mae_R, skipped, reason, exit_j,
     label_end_hcap (purge date), atr_pct, vol20,
     lens trade returns ret_<lens> (net log, skip -> 0) for E*, no-stop, norise3, breakeven, structural,
     plus training targets t_base (daily centred rank of y_base), t_real / t_mfe / t_mae (daily
     winsorised 1/99% z-scores, eligible rows only).
  labels_manifest.json — code sha256s (exits.py, exec_v2.py, this file), panel cache key, counts.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from research_reframe.common import exits as ex
from research_reframe.common.config import assert_max_date_le_2024
from research_reframe.common.data import load_truncated_panel

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "cache"
NNOPT_META = ROOT.parent / "nnopt" / "cache" / "meta_2020_2024.parquet"
PANEL_START = dt.date(2019, 10, 1)  # ATR20 warm-up before 2020-01-02
LENSES = {
    "estar": ex.E_STAR,
    "nostop": ex.NO_STOP,
    "norise3": ex.ExitSpec(norise_j=3),
    "breakeven": ex.ExitSpec(stop_mode="breakeven"),
    "structural": ex.ExitSpec(stop_mode="structural"),
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def daily_z(y: np.ndarray, day: np.ndarray, elig: np.ndarray, winsor: bool) -> np.ndarray:
    df = pl.DataFrame({"y": y, "d": day, "e": elig}).with_row_index("i")
    e = df.filter(pl.col("e") & pl.col("y").is_finite())
    if winsor:
        e = e.with_columns(pl.col("y").clip(pl.col("y").quantile(0.01).over("d"), pl.col("y").quantile(0.99).over("d")))
    e = e.with_columns(((pl.col("y") - pl.col("y").mean().over("d")) / pl.col("y").std().over("d")).alias("z"))
    out = np.full(len(y), np.nan, dtype=np.float32)
    out[e["i"].to_numpy()] = e["z"].fill_nan(0.0).fill_null(0.0).to_numpy().astype(np.float32)
    return out


def daily_crank(y: np.ndarray, day: np.ndarray, elig: np.ndarray) -> np.ndarray:
    """Centred rank in [-0.5, 0.5] per day (matches the NNOPT y_rank convention)."""
    df = pl.DataFrame({"y": y, "d": day, "e": elig}).with_row_index("i")
    e = df.filter(pl.col("e") & pl.col("y").is_finite()).with_columns(
        ((pl.col("y").rank("average").over("d") - 0.5) / pl.len().over("d") - 0.5).alias("r"))
    out = np.full(len(y), np.nan, dtype=np.float32)
    out[e["i"].to_numpy()] = e["r"].to_numpy().astype(np.float32)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    panel = load_truncated_panel(start_date=PANEL_START, columns=[
        "symbol", "date", "open", "high", "low", "close", "amount", "factor", "suspect_action", "reference_close",
        "vol20", "size_proxy", "st_proxy", "ipo_age_days", "ipo_pre_2020", "hold_resid5"])
    assert_max_date_le_2024(panel, "exitlabel_panel")
    print(f"panel {panel.shape} {panel['date'].min()}..{panel['date'].max()} ({time.perf_counter()-t0:.0f}s)", flush=True)
    d = ex.build_dense(panel)
    print(f"dense T={d['T']} S={d['S']} ({time.perf_counter()-t0:.0f}s)", flush=True)

    frames = {}
    struct = ex.structural_stop_level(d)
    for name, spec in LENSES.items():
        res = ex.simulate_exits(d, spec, struct_stop=struct if spec.stop_mode == "structural" else None)
        fr = ex.to_frame(d, res)
        if name == "estar":
            base_full = fr
        frames[name] = fr.select("symbol", "date", pl.col("y_real").alias(f"ret_{name}"), pl.col("reason").alias(f"reason_{name}"))
        cnt = fr.group_by("reason").len().sort("reason")
        print(f"[{name}] reasons {dict(zip(cnt['reason'].to_list(), cnt['len'].to_list()))} ({time.perf_counter()-t0:.0f}s)", flush=True)
        del res

    meta = pl.read_parquet(NNOPT_META, columns=["symbol", "date", "day_id", "eligible", "is_bse", "hold_resid5", "size_group"])
    base = base_full.select("symbol", "date", "y_real", "y_mfe_R", "y_mae_R", "skipped", "reason", "exit_j",
                                  "label_end_hcap", "atr_pct")
    lab = meta.with_row_index("row").join(base, on=["symbol", "date"], how="left")
    for name in LENSES:
        lab = lab.join(frames[name], on=["symbol", "date"], how="left")
    vol = panel.select("symbol", "date", "vol20")
    lab = lab.join(vol, on=["symbol", "date"], how="left").sort("row")
    assert lab.height == meta.height and (lab["row"].to_numpy() == np.arange(meta.height)).all()

    pre_neeq = lab["is_bse"] & (lab["date"] < pl.lit(dt.date(2021, 11, 15)))
    lab = lab.with_columns(
        pl.when(pl.col("skipped")).then(0.0).otherwise(pl.col("hold_resid5")).alias("y_base"),
        (pl.col("eligible") & ~pre_neeq & pl.col("y_real").is_finite() & pl.col("hold_resid5").is_finite()).fill_null(False).alias("eligible_k2"),
    )
    day = lab["day_id"].to_numpy()
    el = lab["eligible_k2"].to_numpy()
    lab = lab.with_columns(
        pl.Series("t_base", daily_crank(lab["y_base"].to_numpy().astype(np.float64), day, el)),
        pl.Series("t_real", daily_z(lab["y_real"].to_numpy(), day, el, winsor=True)),
        pl.Series("t_mfe", daily_z(lab["y_mfe_R"].to_numpy(), day, el, winsor=False)),
        pl.Series("t_mae", daily_z(lab["y_mae_R"].to_numpy(), day, el, winsor=False)),
    )
    assert_max_date_le_2024(lab, "exitlabel_labels")
    out_p = OUT / "labels_2020_2024.parquet"
    lab.drop("row").write_parquet(out_p, compression="zstd")

    common = ROOT.parent.parent / "common"
    man = {
        "built": dt.datetime.now().isoformat(timespec="seconds"),
        "spec": "l7_design/L7_EXITLABEL_SYNTHESIS_v0.2.md",
        "rows": lab.height, "eligible_k2": int(el.sum()), "pre_launch_neeq_dropped": int(lab.select(pre_neeq.sum()).item()),
        "skipped_share_eligible": float(lab.filter(pl.col("eligible_k2"))["skipped"].mean()),
        "reasons_estar_eligible": {str(k): v for k, v in zip(*lab.filter(pl.col("eligible_k2")).group_by("reason").len().sort("reason").to_dict(as_series=False).values())},
        "sha256": {"exits.py": sha256(common / "exits.py"), "exec_v2.py": sha256(common / "exec_v2.py"),
                   "build_labels.py": sha256(Path(__file__)), "meta_2020_2024.parquet": sha256(NNOPT_META),
                   "labels_2020_2024.parquet": sha256(out_p)},
        "panel_cache_files": sorted(p.name for p in (ROOT.parent.parent / "data" / "cache").glob("panel_trunc_2024-12-31_*.meta.json")),
        "lenses": {k: vars(v) for k, v in LENSES.items()},
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (OUT / "labels_manifest.json").write_text(json.dumps(man, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: man[k] for k in ("rows", "eligible_k2", "pre_launch_neeq_dropped", "skipped_share_eligible", "reasons_estar_eligible", "elapsed_sec")}, indent=1), flush=True)


if __name__ == "__main__":
    main()

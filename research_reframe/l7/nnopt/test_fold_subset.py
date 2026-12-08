"""hist_oos_k3: a fold's N2 predictions must be bit-identical whether run in the full sequence or in an
even/odd `--fold-subset` (each fold is independent: seeds = base + 101k + fi*17, fresh model per fold). CPU only."""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import polars as pl
import pytest

from research_reframe.l7.nnopt import run_seedvar_job as rj


def _make_data(root: Path, tag: str = "t_2021") -> None:
    rng = np.random.default_rng(0)
    dates = [d.date() for d in __import__("pandas").bdate_range("2021-01-04", "2021-05-31")]
    syms = [f"60{i:04d}.XSHG" for i in range(40)]
    rows = [(s, d, di) for di, d in enumerate(dates) for s in syms]
    meta = pl.DataFrame(rows, schema=["symbol", "date", "day_id"], orient="row")
    n = meta.height
    cal = np.array(dates, dtype="datetime64[D]")
    di = meta["day_id"].to_numpy()
    led5 = cal[np.minimum(di + 6, len(cal) - 1)]
    led10 = cal[np.minimum(di + 11, len(cal) - 1)]
    meta = meta.with_columns(
        pl.lit(True).alias("eligible"),
        pl.Series("label_end_h5", led5).cast(pl.Date), pl.Series("label_end_h10", led10).cast(pl.Date),
        *[pl.Series(f"y_rank{h}", rng.uniform(-0.5, 0.5, n).astype(np.float32)) for h in (1, 5, 10)],
    )
    meta.write_parquet(root / f"meta_{tag}.parquet")
    pl.DataFrame({"date": dates, **{c: rng.normal(size=len(dates)).astype(np.float32) for c in rj.MKT_STATE_COLS}}).write_parquet(root / f"mkt_state_{tag}.parquet")
    np.save(root / f"x_raw_{tag}.npy", rng.normal(size=(n, 89)).astype(np.float32))


def _run(tmp: Path, data: Path, subset: str | None, name: str) -> pl.DataFrame:
    rj.WF.update({"start": dt.date(2021, 3, 1), "end": dt.date(2021, 5, 31), "step": "monthly", "fc_start": dt.date(2021, 1, 4),
                  "tag": "t_2021", "cap": dt.date(2021, 12, 31), "fold_subset": subset})
    out = tmp / name
    out.mkdir()
    pq = out / "p.parquet"
    rj.run_n2_job(job_id="h1", pool="test", seed_set_label=101, base_seed=rj.ORIG_SEED + 101 * rj.SEED_SET_STRIDE, data_root=data,
                  output_dir=out, local_tmp_dir=tmp / f"tmp_{name}", out_parquet=pq, done_path=out / "DONE", max_hours=0, max_refits=0,
                  vram_fraction=1.0, device="cpu", device_index=0, amp_dtype="bf16", logger=rj.JobLogger(out / "log.txt"))
    return pl.read_parquet(pq)


def test_fold_subset_predictions_identical(tmp_path, monkeypatch):
    monkeypatch.setattr(rj, "N2_EPOCHS", 1)
    data = tmp_path / "data"; data.mkdir()
    _make_data(data)
    full = _run(tmp_path, data, None, "full")
    even = _run(tmp_path, data, "even", "even")
    odd = _run(tmp_path, data, "odd", "odd")
    assert even.height > 0 and odd.height > 0 and even.height + odd.height == full.height
    merged = pl.concat([even, odd]).sort(["symbol", "date"])
    f = full.sort(["symbol", "date"])
    assert merged.select("symbol", "date").equals(f.select("symbol", "date"))
    assert np.array_equal(merged["prediction"].to_numpy(), f["prediction"].to_numpy())
    assert set(even["date"].dt.month().unique().to_list()).isdisjoint(set(odd["date"].dt.month().unique().to_list()))

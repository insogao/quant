"""`minute` mirror tier: strict <= 2024-12 filename rule (fail-closed), manifest content, pull-side wiring."""
from __future__ import annotations

import json
from pathlib import Path

from tools.mirror import minute_tier as mt


def test_allowed_rule() -> None:
    ok = [
        "datahub/stock/1m/2011/2011-01.part-00.parquet",
        "datahub/stock/1m/2024/2024-12.part-10.parquet",
        "research_reframe/l7/daytoken/cache/blocks_v1/2024-12.blocks.npy",
        "research_reframe/l7/daytoken/cache/blocks_v1/2011-01.index.parquet",
        "research_reframe/l7/daytoken/cache/blocks_v1/manifest.json",
        "research_reframe/l7/daytoken/cache/blocks_v1/daily_ctx.parquet",
    ]
    bad = [
        "datahub/stock/1m/2025/2025-01.part-00.parquet",
        "datahub/stock/1m/2026/2026-10.part-00.parquet",
        "datahub/stock/1m/2024/2025-01.part-00.parquet",   # dir/name mismatch
        "datahub/stock/1m/2024/2024-13.part-00.parquet",   # invalid month
        "datahub/stock/1m/history/2024.parquet",           # legacy yearly
        "datahub/stock/1m/daily/2024-12-31.parquet",
        "datahub/stock/1m/2024/2024-12.part-00.parquet.tmp",
        "research_reframe/l7/daytoken/cache/blocks_v1/2025-01.blocks.npy",
        "research_reframe/l7/daytoken/cache/blocks_v1/2024-12.blocks.npy.tmp",
        "research_reframe/l7/daytoken/cache/blocks_v1/manifest.json.tmp",
        "datahub/stock/1m/2024/notes.txt",
    ]
    assert all(mt.allowed(p) for p in ok)
    assert not any(mt.allowed(p) for p in bad)


def test_manifest_on_synthetic_tree(tmp_path: Path) -> None:
    root = tmp_path / "q"
    files = [
        "datahub/stock/1m/2024/2024-12.part-00.parquet",
        "datahub/stock/1m/2025/2025-01.part-00.parquet",
        "datahub/stock/1m/2026/2026-11.part-00.parquet",
        "datahub/stock/1m/history/2024.parquet",
        "research_reframe/l7/daytoken/cache/blocks_v1/2024-12.blocks.npy",
        "research_reframe/l7/daytoken/cache/blocks_v1/2025-01.index.parquet",
        "research_reframe/l7/daytoken/cache/blocks_v1/manifest.json",
    ]
    for f in files:
        p = root / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f.encode())
    man = mt.build_manifest(root=root, out_dir=tmp_path / "out")
    got = set(man["files"])
    assert got == {files[0], files[4], files[6]}
    assert all("2025" not in k and "2026" not in k for k in got)
    lst = (tmp_path / "out" / "files.txt").read_text(encoding="utf-8").split()
    assert set(lst) == got
    # sha reuse when unchanged
    man2 = mt.build_manifest(root=root, out_dir=tmp_path / "out")
    assert man2["files"] == man["files"]


def test_real_tree_has_no_2025_plus() -> None:
    cands = [c for c in mt.iter_candidates() if mt.allowed(c)]
    if not cands:
        return
    for c in cands:
        y = int(c.split("/")[-1][:4]) if c.split("/")[-1][:4].isdigit() else None
        assert y is None or y <= 2024, c


def test_pull_mirror_knows_minute_tier() -> None:
    src = (Path(__file__).resolve().parent / "pull_mirror.py").read_text(encoding="utf-8")
    assert '"minute": "gdA:quant_colab/_mirror_minute"' in src
    assert "MIRROR_MANIFEST_minute.json" in src


def test_loaders_read_from_quant_data_root_mirror() -> None:
    """With QUANT_DATA_ROOT pointing at a minute-tier-shaped tree, load_1m and cache_api resolve inside it."""
    import os
    import shutil
    import subprocess
    import sys

    src = Path(r"D:\quant")
    if not (src / "research_reframe/l7/daytoken/cache/blocks_v1/2018-08.index.parquet").exists():
        return
    mroot = src / "_ops" / "tmp_minute_mirror_test"
    shutil.rmtree(mroot, ignore_errors=True)
    try:
        rels = [r for r in mt.iter_candidates(src) if mt.allowed(r) and ("2018-08" in r or r.endswith(("manifest.json", "daily_ctx.parquet")))]
        for r in rels:
            d = mroot / r
            d.parent.mkdir(parents=True, exist_ok=True)
            os.link(src / r, d)  # hard links on the same volume: no copy
        code = chr(10).join([
            "import datetime as dt",
            "from research_reframe.common.load_1m import resolve_1m_files",
            "from research_reframe.l7.daytoken import cache_api as c",
            f"root = {str(mroot)!r}",
            "assert str(c.CACHE_DIR).startswith(root), c.CACHE_DIR",
            "fs = resolve_1m_files(dt.date(2018, 8, 1), dt.date(2018, 8, 31))",
            "assert fs and all(str(f).startswith(root) for f in fs), fs[:2]",
            "ms = c.load_month(2018, 8, verify=True)",
            "print('OK', len(fs), ms.index.height)",
        ])
        env = {**os.environ, "QUANT_DATA_ROOT": str(mroot), "PYTHONPATH": str(src)}
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
        assert out.returncode == 0 and out.stdout.startswith("OK"), out.stderr[-2000:]
    finally:
        shutil.rmtree(mroot, ignore_errors=True)


def test_packs_and_holdings_allowed_and_dated_le_2024() -> None:
    import datetime as dt

    import polars as pl

    ok = ["research_reframe/l7/combo/cache/pack_discovery/a_close.npy", "research_reframe/l7/combo/cache/pack_replication/sig_L_V1.npy",
          "research_reframe/l7/combo/cache/pack_replication/state.parquet", "research_reframe/l7/combo/cache/pack_discovery/manifest.json",
          "research_reframe/l7/pulse/out_holdings/holdings_L1_orig_M30_H5_q0.3_replication.parquet"]
    bad = ["research_reframe/l7/combo/cache/pack_recent/a_close.npy", "research_reframe/l7/combo/cache/pack_discovery/a_close.npy.tmp",
           "research_reframe/l7/combo/results/combo_stageA.parquet", "research_reframe/l7/pulse/out_holdings/notes.txt"]
    assert all(mt.allowed(p) for p in ok) and not any(mt.allowed(p) for p in bad)
    root = mt.ROOT
    for span in ("discovery", "replication"):
        man = root / f"research_reframe/l7/combo/cache/pack_{span}/manifest.json"
        if man.exists():
            assert dt.date.fromisoformat(json.loads(man.read_text())["date_max"]) <= dt.date(2024, 12, 31)
    for f in (root / "research_reframe/l7/pulse/out_holdings").glob("holdings_*.parquet"):
        assert pl.read_parquet(f, columns=["date"])["date"].max() <= dt.date(2024, 12, 31)


def test_j008_preds_and_ref_le2024_allowed_and_dated_le_2024() -> None:
    import datetime as dt

    import polars as pl

    ok = ["research_reframe/l7/v1_converge/results/preds/N_V1.parquet", "research_reframe/l7/v1_converge/results/preds/B_V1.parquet",
          "research_reframe/l7/v1_converge/results/preds/PRED_MANIFEST.json", "research_reframe/data/ref_le2024/share_capital.parquet",
          "research_reframe/l7/combo/cache/pack_discovery/pit_mcap.npy"]
    bad = ["research_reframe/l7/v1_converge/results/preds/N_V1_s20261205.parquet", "research_reframe/l7/v1_converge/results/preds/_ckpt_N_V1/x.npz",
           "research_reframe/data/ref_le2024/name_history.parquet", "datahub/reference/share_capital.parquet"]
    assert all(mt.allowed(p) for p in ok) and not any(mt.allowed(p) for p in bad)
    root = mt.ROOT
    for n in ("N_V1", "B_V1", "L_V1"):
        f = root / f"research_reframe/l7/v1_converge/results/preds/{n}.parquet"
        if f.exists():
            assert pl.scan_parquet(f).select(pl.col("date").max()).collect().item() <= dt.date(2024, 12, 31)
    f = root / "research_reframe/data/ref_le2024/share_capital.parquet"
    if f.exists():
        assert pl.read_parquet(f, columns=["available_date"])["available_date"].max() < dt.date(2025, 1, 1)
    f = root / "research_reframe/data/ref_le2024/adj_factor_all.parquet"
    if f.exists():
        assert pl.read_parquet(f, columns=["d"])["d"].max() <= dt.date(2024, 12, 31)


def test_j007_daily_v2_and_1455_cache_rules() -> None:
    import datetime as dt

    import polars as pl

    ok = ["datahub/stock/1d/2012.parquet", "datahub/stock/1d/2024.parquet", "research_reframe/l7/patterns/results/ohlc_1455_2013_2024.parquet",
          "research_reframe/data/ref_le2024/adj_factor_all.parquet", "research_reframe/data/ref_le2024/REF_LE2024.json"]
    bad = ["datahub/stock/1d/2025.parquet", "datahub/stock/1d/2026.parquet", "datahub/stock/1d/history/2015.parquet",
           "datahub/stock/1d/daily/2026.parquet", "research_reframe/l7/patterns/results/b6_level_summary.json",
           "research_reframe/l7/patterns/results/b7/b7_trades.parquet"]
    assert all(mt.allowed(p) for p in ok) and not any(mt.allowed(p) for p in bad)
    f = mt.ROOT / "research_reframe/l7/patterns/results/ohlc_1455_2013_2024.parquet"
    if f.exists():
        assert pl.scan_parquet(f).select(pl.col("date").max()).collect().item() <= dt.date(2024, 12, 31)


def test_v11_blockg_and_f046_rules() -> None:
    ok = ["research_reframe/l7/daytoken/blockg_opus/out/blockg_2011.parquet", "research_reframe/l7/daytoken/blockg_opus/out/blockg_2024.parquet",
          "research_reframe/l7/daytoken/blockg_opus/out/blockg_summary.json",
          "research_reframe/l7/v1_converge/results/preds/_ckpt_N_V1/s20261205_f046_2024-10-08.npz"]
    bad = ["research_reframe/l7/daytoken/blockg_opus/out/blockg_2025.parquet", "research_reframe/l7/daytoken/blockg_opus/out/blockg_raw_2015.parquet",
           "research_reframe/l7/v1_converge/results/preds/_ckpt_N_V1/s20261205_f045_2024-07-01.npz"]
    assert all(mt.allowed(p) for p in ok) and not any(mt.allowed(p) for p in bad)

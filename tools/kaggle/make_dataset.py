r"""Build (and optionally upload/version) a shared, content-grouped Kaggle dataset for cloud jobs.

    python tools/kaggle/make_dataset.py <name> [--upload] [--register-only --kaggle-id insoga/<existing>]

Groups are defined in GROUPS (paths relative to the data root, i.e. the D:\quant layout). Every file must pass the same
exclusion rules as the research mirror (tools/mirror/build_mirror.py: HARD_EXCLUDE patterns, secret markers, and no
date-like value >= 2025-01-01). Files are hard-linked flat into tools/kaggle/datasets/<name>/ next to QUANT_DATASET.json
({relpath: {file, sha256, size}}); the registry tools/kaggle/datasets.json records every dataset for launch.py.
Uploads use TMP/TEMP on D: (Kaggle zips into %TEMP%; C: is small).
"""
from __future__ import annotations

import argparse, datetime as dt, hashlib, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "mirror"))
import build_mirror as bm  # noqa: E402  (exclusion rules + secret markers live there)

OUT = ROOT / "tools" / "kaggle" / "datasets"
REG = ROOT / "tools" / "kaggle" / "datasets.json"
OWNER = "insoga"
GROUPS: dict[str, list[str]] = {
    "quant-panels": [
        "research_reframe/data/cache/panel_trunc_2024-12-31_2f47f427f8ef.parquet",
        "research_reframe/data/cache/panel_trunc_2024-12-31_2f47f427f8ef.meta.json",
        "research_reframe/data/hist_oos/panel_2011_2021.parquet",
        "research_reframe/data/hist_oos/cache/meta_2011_2021.parquet",
        "research_reframe/data/hist_oos/cache/mkt_state_2011_2021.parquet",
    ],
    "quant-preds": [
        "research_reframe/data/hist_oos/preds/L1_expanding_M_hist.parquet",
        "research_reframe/data/hist_oos/preds/L1_folds.json",
        "research_reframe/data/hist_oos/preds/N2_expanding_M_hist.parquet",
        "research_reframe/data/hist_oos/preds/N2_folds_l4.json",
        "research_reframe/l7/nnopt/results/preds/L1_expanding_M.parquet",
    ],
    "quant-histx-cache": [
        "research_reframe/l7/histx/cache/vwap_1455_2013_2024.parquet",
        "research_reframe/l7/rearview/results/m5_vwap_2013_2019.parquet",
        "research_reframe/l7/ind1/results/m5_vwap_2020_2021.parquet",
        "research_reframe/l7/ind1/results/open_auction_2022_2024.parquet",
        "research_reframe/l7/rearview/results/i060b_flags_2013_2024.parquet",
    ],
    "quant-intrat-cache": [
        "research_reframe/l7/intrat/cache/intrat_2011_2021.parquet",
        "research_reframe/l7/intrat/cache/intrat_2022_2024.parquet",
        "research_reframe/l7/intrat/cache/cache_audit.json",
    ],
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def policy_check(rel: str, p: Path) -> None:
    assert not bm.excluded(rel), f"{rel} matches mirror HARD_EXCLUDE"
    if p.suffix in (".py", ".md", ".json", ".txt", ".toml", ".ini", ".cfg", ".sh") and p.stat().st_size < 5_000_000:
        t = p.read_text(encoding="utf-8", errors="ignore")
        assert not any(s in t for s in bm.SECRET_MARKERS), f"credential-like content in {rel}"
    if p.suffix in (".parquet", ".csv"):
        # same rule as the mirror: observation date first, then event, then existence date; contract/term dates and
        # sentinel label-end dates are not observation dates. Any row >= 2025-01-01 -> refuse (never ship test data).
        tmp = ROOT / "tools" / "kaggle" / "tmp" / ("policy_" + p.name)
        info = bm.date_filter(p, tmp)
        if tmp.exists():
            tmp.unlink()
        assert not (info and "filtered_on" in info), f"{rel} has rows >= 2025-01-01 on {info.get('filtered_on')} (policy)"


def load_reg() -> dict:
    return json.loads(REG.read_text(encoding="utf-8")) if REG.exists() else {}


def save_reg(reg: dict) -> None:
    REG.write_text(json.dumps(reg, indent=1, sort_keys=True), encoding="utf-8")


def build(name: str, files: list[str], kaggle_id: str | None = None) -> dict:
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    man = {}
    for rel in files:
        src = ROOT / rel
        policy_check(rel, src)
        flat = Path(rel).name
        assert flat not in {v["file"] for v in man.values()}, f"flat-name clash {flat}"
        dst = d / flat
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                import shutil; shutil.copy2(src, dst)
        man[rel] = {"file": flat, "sha256": sha256(dst), "size": dst.stat().st_size}
    meta = {"dataset": name, "kaggle_id": kaggle_id or f"{OWNER}/{name}", "built": dt.datetime.now().isoformat(timespec="seconds"),
            "files": man}
    (d / "QUANT_DATASET.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (d / "dataset-metadata.json").write_text(json.dumps({"title": name, "id": meta["kaggle_id"], "licenses": [{"name": "CC0-1.0"}]}))
    return meta


def upload(name: str, new: bool, msg: str) -> None:
    env = dict(os.environ, TMP=str(ROOT / "tools/kaggle/tmp"), TEMP=str(ROOT / "tools/kaggle/tmp"))
    cmd = ["kaggle", "datasets", "create", "-p", "."] if new else ["kaggle", "datasets", "version", "-p", ".", "-m", msg]
    subprocess.run(cmd, cwd=OUT / name, env=env, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--register-only", action="store_true", help="register an already-uploaded dataset (no staging copy)")
    ap.add_argument("--kaggle-id", default=None)
    ap.add_argument("--files", nargs="*", default=None, help="override GROUPS[name]")
    ap.add_argument("-m", "--message", default="update")
    a = ap.parse_args()
    files = a.files or GROUPS[a.name]
    reg = load_reg()
    if a.register_only:
        man = {}
        for rel in files:
            p = ROOT / rel; policy_check(rel, p)
            man[rel] = {"file": Path(rel).name, "sha256": sha256(p), "size": p.stat().st_size}
        meta = {"dataset": a.name, "kaggle_id": a.kaggle_id, "built": dt.datetime.now().isoformat(timespec="seconds"), "files": man,
                "note": "registered pre-existing dataset; files located by name and sha256-verified in the kernel"}
    else:
        meta = build(a.name, files, a.kaggle_id)
        if a.upload:
            upload(a.name, new=a.name not in reg or not reg[a.name].get("uploaded"), msg=a.message)
            meta["uploaded"] = dt.datetime.now().isoformat(timespec="seconds")
    reg[a.name] = meta
    save_reg(reg)
    print(f"{a.name}: {len(meta['files'])} files, {sum(v['size'] for v in meta['files'].values())/2**30:.2f} GiB -> {meta['kaggle_id']}")


if __name__ == "__main__":
    main()

"""Launch a pre-registered cloud job (tools/jobs/<job_id>.json) as one or more Kaggle CPU kernels.

    python tools/kaggle/launch.py <job_id> [--shard i/N | --all-shards] [--dry-run] [--no-code-update]
    python tools/kaggle/launch.py <job_id> --collect        # download outputs of all shards into the job's local dir

* inputs: each `inputs` relpath must be in a registered dataset (tools/kaggle/datasets.json, built by make_dataset.py);
  its sha256 is re-checked against the local file so a stale dataset is caught before pushing.
* code: the `quant-code` dataset (all mirror code files, secret-scanned, stamped with git HEAD + dirty list) is
  re-versioned when its content hash changed.
* kernel: kernel_template.py with the spec embedded; metadata attaches quant-code + the datasets holding the inputs.
* --local: run the same template on this PC against the local data root (no upload), detached, log + RUN_MANIFEST in
  <outputs.local_dir>/local_<tag>/; total local threads capped by --max-threads (default 22) and total estimated
  private RAM capped by --max-ram-gb (default 12.0 GiB; Windows spawn workers reload data, so spec must declare
  resources.ram_gib_local_peak, ram_gib_per_worker, or ram_gib_peak before launching).
* thread budget: spec resources.workers x max(env *_THREADS) must be <= 4 on Kaggle (4 vCPU), checked before pushing.
* sharding: spec `shards` = list of extra CLI args, one kernel per entry (`<job_id>-s<i>`); spec `collect` = local
  command run after --collect to merge shard outputs (CPU, local).
"""
from __future__ import annotations

import argparse, datetime as dt, hashlib, json, os, subprocess, sys, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "mirror"))
import build_mirror as bm  # noqa: E402

KDIR = ROOT / "tools" / "kaggle"
REG = KDIR / "datasets.json"
OWNER = "insoga"
ENV = dict(os.environ, TMP=str(KDIR / "tmp"), TEMP=str(KDIR / "tmp"))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def kaggle(*args: str, cwd: Path | None = None) -> str:
    p = subprocess.run(["kaggle", *args], cwd=cwd, env=ENV, capture_output=True, text=True)
    out = (p.stdout + p.stderr).strip()
    if p.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed: {out}")
    return out


def snapshot_and_pack_code(
    root: Path,
    rel_paths: list[str],
    out_tar: Path | None,
    *,
    check_secrets: bool = True,
    on_before_pack: callable | None = None,
) -> tuple[dict[str, str], str, list[str]]:
    """F29: Snapshot files once into memory, hash the snapshot, pack that exact snapshot atomically,
    and detect/warn if any packaged file changed on disk during the build."""
    import io

    snap: dict[str, tuple[bytes, int, float]] = {}
    files: dict[str, str] = {}
    for rel in sorted(set(rel_paths)):
        r = Path(rel).as_posix()
        p = root / r
        st = p.stat()
        data = p.read_bytes()
        if check_secrets and p.suffix in (".py", ".md", ".json", ".txt", ".toml", ".ini", ".cfg", ".sh") and len(data) < 5_000_000:
            t = data.decode("utf-8", errors="ignore")
            assert not any(s in t for s in bm.SECRET_MARKERS), f"credential-like content in {r}"
        snap[r] = (data, st.st_mode & 0o777, st.st_mtime)
        files[r] = hashlib.sha256(data).hexdigest()

    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:16]
    if on_before_pack is not None:
        on_before_pack()

    if out_tar is not None:
        tmp_tar = out_tar.with_name(out_tar.name + ".tmp")
        with tarfile.open(tmp_tar, "w:gz") as tf:
            for r in sorted(snap):
                data, mode, mtime = snap[r]
                ti = tarfile.TarInfo(name=r)
                ti.size = len(data)
                ti.mode = mode or 0o644
                ti.mtime = int(mtime)
                tf.addfile(ti, io.BytesIO(data))
        tmp_tar.replace(out_tar)

    changed: list[str] = []
    for r, expected_sha in files.items():
        p = root / r
        if not p.exists() or sha256(p) != expected_sha:
            changed.append(r)
    if changed:
        print(
            f"[WARN] F29: {len(changed)} packaged file(s) changed on disk during build "
            f"(tarball matches frozen snapshot {digest}): {', '.join(changed)}",
            flush=True,
        )
    return files, digest, changed


def update_code(dry: bool) -> str:
    """Stage all mirror code files into a tarball dataset atomically (F29); version only if changed."""
    d = KDIR / "datasets" / "quant-code"
    d.mkdir(parents=True, exist_ok=True)
    rels = [Path(rel).as_posix() for rel in bm.iter_code() if not bm.excluded(Path(rel).as_posix())]
    meta_p = d / "QUANT_CODE.json"
    old = json.loads(meta_p.read_text()) if meta_p.exists() else {}

    # F29: Snapshot + hash + atomic pack from the exact same bytes
    tp = d / "code.tar.gz"
    files, digest, _changed = snapshot_and_pack_code(ROOT, rels, tp, check_secrets=True)
    if old.get("uploaded_digest") == digest:
        return digest

    git = bm.git_state()
    meta = {"digest": digest, "git": git, "built": dt.datetime.now().isoformat(timespec="seconds"), "files": files,
            "note": f"code {digest} @ {git.get('head', '')[:10]}"}
    meta_p.write_text(json.dumps(meta, indent=0))  # must be in the uploaded dataset (kernel checks its digest)
    (d / "dataset-metadata.json").write_text(json.dumps({"title": "quant-code", "id": f"{OWNER}/quant-code", "licenses": [{"name": "CC0-1.0"}]}))
    if not dry:
        try:
            kaggle("datasets", "version", "-p", ".", "-m", meta["note"], cwd=d)
        except RuntimeError as e:
            if any(x in str(e).lower() for x in ("not found", "404", "403", "does not exist", "access")):
                kaggle("datasets", "create", "-p", ".", cwd=d)
            else:
                raise
        meta["uploaded_digest"] = digest  # recorded locally only (written below, after upload)
        import time
        time.sleep(90)  # status reports the previous version as ready right after an upload
        for _ in range(60):  # wait until the new version is processed, else kernels mount the previous one
            try:
                if "ready" in kaggle("datasets", "status", f"{OWNER}/quant-code").lower():
                    break
            except RuntimeError:
                pass
            time.sleep(15)
    meta_p.write_text(json.dumps(meta, indent=0))
    print(f"quant-code -> {digest} ({len(files)} files, git {git.get('head', '')[:10]})")
    return digest


def resolve_inputs(spec: dict) -> tuple[dict, list[str]]:
    reg = json.loads(REG.read_text(encoding="utf-8"))
    inputs, datasets = {}, set()
    for rel in spec["inputs"]:
        local = ROOT / rel
        holders = sorted([m for m in reg.values() if rel in m["files"]], key=lambda m: "note" in m)  # prefer quant-* groups
        assert holders, f"input {rel} is in no registered dataset; run make_dataset.py first"
        h = holders[0]["files"][rel]
        if local.exists():
            assert sha256(local) == h["sha256"], f"{rel}: local file changed since dataset {holders[0]['dataset']} was built"
        want = spec["inputs"][rel]
        if want and want != h["sha256"]:
            raise AssertionError(f"{rel}: spec sha {want[:12]} != dataset sha {h['sha256'][:12]}")
        inputs[rel] = {"sha256": h["sha256"], "size": h["size"]}
        datasets.add(holders[0]["kaggle_id"])
    return inputs, sorted(datasets)


def push(spec: dict, inputs: dict, datasets: list[str], shard: dict | None, dry: bool) -> str:
    kid = spec["kaggle_kernel"] + (f"-s{shard['index']}" if shard else "")
    kd = KDIR / "kernels" / kid
    kd.mkdir(parents=True, exist_ok=True)
    code_digest = json.loads((KDIR / "datasets" / "quant-code" / "QUANT_CODE.json").read_text())["digest"]
    job = {**spec, "inputs": inputs, "shard": shard, "code_digest": code_digest}
    tpl = (KDIR / "kernel_template.py").read_text(encoding="utf-8")
    js = json.dumps(job)
    assert "'''" not in js
    (kd / "run.py").write_text(tpl.replace("__JOB_JSON__", js), encoding="utf-8")
    (kd / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{OWNER}/{kid}", "title": kid, "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": bool(spec.get("resources", {}).get("gpu", False)), "enable_internet": True,
        "dataset_sources": [f"{OWNER}/quant-code", *datasets], "competition_sources": [], "kernel_sources": []}, indent=1))
    if not dry:
        print(kaggle("kernels", "push", "-p", ".", cwd=kd))
    return f"{OWNER}/{kid}"


KAGGLE_VCPU = 4
LOCAL_MAX_RAM_GIB = 12.0
LOCAL_RUNS = KDIR / "local_runs"


def thread_budget(spec: dict) -> int:
    env = spec.get("env", {})
    thr = max([int(v) for k, v in env.items() if k.endswith(("_THREADS",)) and not k.startswith(("OPENBLAS", "MKL", "NUMEXPR"))] or [1])
    return int(spec.get("resources", {}).get("workers", 1)) * thr


def ram_budget_gib(spec: dict) -> float:
    """Estimated private RAM (GiB) on local Windows (no fork COW: spawn workers reload data)."""
    res = spec.get("resources", {})
    if res.get("ram_gib_local_peak") is not None:
        return float(res["ram_gib_local_peak"])
    if res.get("ram_gib_per_worker") is not None:
        return float(res["ram_gib_per_worker"]) * int(res.get("workers", 1))
    if res.get("ram_gib_peak") is not None:
        return float(res["ram_gib_peak"])
    raise AssertionError(
        f"{spec.get('job_id')}: --local requires resources.ram_gib_local_peak, ram_gib_per_worker, or ram_gib_peak "
        "(estimate per-worker RSS before launching)"
    )


def local_running() -> list[dict]:
    LOCAL_RUNS.mkdir(parents=True, exist_ok=True)
    live = []
    for f in LOCAL_RUNS.glob("*.json"):
        r = json.loads(f.read_text())
        alive = subprocess.run(["tasklist", "/FI", f"PID eq {r['pid']}"], capture_output=True, text=True).stdout
        if str(r["pid"]) in alive:
            live.append(r)
        else:
            f.unlink()
    return live


def launch_local(
    spec: dict,
    inputs: dict,
    shard: dict | None,
    max_threads: int,
    max_ram_gb: float = LOCAL_MAX_RAM_GIB,
    dry: bool = False,
    pending_threads: int = 0,
    pending_ram_gb: float = 0.0,
) -> tuple[int, float]:
    live = local_running()
    need = thread_budget(spec)
    used = sum(r["threads"] for r in live) + pending_threads
    assert used + need <= max_threads, f"local thread cap: running {used} + this {need} > {max_threads}"
    need_ram = ram_budget_gib(spec)
    used_ram = sum(float(r.get("ram_gib", 0.0)) for r in live) + pending_ram_gb
    assert need_ram <= max_ram_gb, f"local RAM cap per job: {need_ram:.1f} GiB > {max_ram_gb:.1f} GiB"
    assert used_ram + need_ram <= max_ram_gb, f"local RAM cap total: running {used_ram:.1f} + this {need_ram:.1f} > {max_ram_gb:.1f} GiB"
    tag = spec["job_id"] + (f"_shard{shard['index']}of{shard['count']}" if shard else "")
    out = ROOT / spec["outputs"]["local_dir"] / f"local_{tag}"
    if dry:
        print(f"dry-run local {tag}: {need} threads (total {used + need}/{max_threads}), {need_ram:.1f} GiB (total {used_ram + need_ram:.1f}/{max_ram_gb:.1f}) -> {out}")
        return need, need_ram
    out.mkdir(parents=True, exist_ok=True)
    job = {**spec, "inputs": inputs, "shard": shard}
    tpl = (KDIR / "kernel_template.py").read_text(encoding="utf-8")
    run_py = out / "run_job.py"
    run_py.write_text(tpl.replace("__JOB_JSON__", json.dumps(job)), encoding="utf-8")
    env = dict(os.environ, QJOB_LOCAL_ROOT=str(ROOT), QJOB_OUT=str(out))
    py = ROOT / ".venv" / "Scripts" / "python.exe"
    flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP (survives this shell)
    p = subprocess.Popen([str(py), "-u", str(run_py)], cwd=ROOT, env=env, stdout=open(out / "console.log", "a"),
                         stderr=subprocess.STDOUT, creationflags=flags)
    (LOCAL_RUNS / f"{tag}.json").write_text(json.dumps({"tag": tag, "pid": p.pid, "threads": need, "ram_gib": need_ram, "out": str(out),
                                                        "started": dt.datetime.now().isoformat(timespec="seconds")}))
    print(f"local {tag}: pid {p.pid}, {need} threads, {need_ram:.1f} GiB -> {out}")
    return need, need_ram


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job_id")
    ap.add_argument("--shard", default=None, help="i/N: launch only shard i (0-based) of the spec's N shards")
    ap.add_argument("--all-shards", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-code-update", action="store_true")
    ap.add_argument("--skip-gate-tests", action="store_true", help="Skip running spec gate_tests locally")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--local", action="store_true", help="run on this PC against the local data root")
    ap.add_argument("--max-threads", type=int, default=22, help="--local: cap on total threads of running local jobs")
    ap.add_argument("--max-ram-gb", type=float, default=LOCAL_MAX_RAM_GIB, help="--local: cap on total private RAM (GiB) of running local jobs")
    a = ap.parse_args()
    spec = json.loads((ROOT / "tools" / "jobs" / f"{a.job_id}.json").read_text(encoding="utf-8"))
    assert sha256(ROOT / spec["prereg_path"]) == spec["prereg_sha256"], "PREREG changed since the spec was frozen"
    if spec.get("gate_tests") and not a.collect and not a.dry_run and not a.skip_gate_tests:
        gt = spec["gate_tests"]
        tpaths = [str(ROOT / p) for p in gt.get("paths", [])]
        if tpaths:
            env_gt = dict(os.environ, PYTHONPATH=str(ROOT))
            cmd_gt = [sys.executable, "-m", "pytest", *tpaths, "-q"]
            r_gt = subprocess.run(cmd_gt, cwd=ROOT, env=env_gt)
            assert r_gt.returncode == 0, f"gate_tests failed (rc={r_gt.returncode}) for {a.job_id}"
    shards = spec.get("shards") or []
    if a.collect:
        dest = ROOT / spec["outputs"]["local_dir"]
        kids = [spec["kaggle_kernel"] + (f"-s{i}" if shards else "") for i in range(max(1, len(shards)))]
        for k in kids:
            kaggle("kernels", "output", f"{OWNER}/{k}", "-p", str(dest / "_kaggle" / k))
        if spec.get("collect"):
            subprocess.run(spec["collect"].replace("{LOCAL_DIR}", str(dest)), shell=True, cwd=ROOT, check=True)
        print(f"collected -> {dest}")
        return
    if a.local:
        inputs = {}
        for rel in spec["inputs"]:
            p = ROOT / rel
            inputs[rel] = {"sha256": sha256(p), "size": p.stat().st_size}
            if spec["inputs"][rel]:
                assert inputs[rel]["sha256"] == spec["inputs"][rel], f"{rel} sha differs from spec"
        todo = [None]
        if shards:
            idx = range(len(shards)) if (a.all_shards or not a.shard) else [int(a.shard.split("/")[0])]
            todo = [{"index": i, "count": len(shards), "args": shards[i]} for i in idx]
        pend_t, pend_r = 0, 0.0
        for sh in todo:
            dt_i, dr_i = launch_local(spec, inputs, sh, a.max_threads, a.max_ram_gb, dry=a.dry_run,
                                      pending_threads=pend_t if a.dry_run else 0,
                                      pending_ram_gb=pend_r if a.dry_run else 0.0)
            pend_t += dt_i; pend_r += dr_i
        return
    tb = thread_budget(spec)
    assert tb <= KAGGLE_VCPU, f"workers x threads = {tb} > {KAGGLE_VCPU} vCPU on Kaggle; fix resources.workers / env"
    if not a.no_code_update:
        update_code(a.dry_run)
    inputs, datasets = resolve_inputs(spec)
    todo = [None]
    if shards:
        idx = range(len(shards)) if (a.all_shards or not a.shard) else [int(a.shard.split("/")[0])]
        todo = [{"index": i, "count": len(shards), "args": shards[i]} for i in idx]
    for sh in todo:
        print("pushed" if not a.dry_run else "built", push(spec, inputs, datasets, sh, a.dry_run))


if __name__ == "__main__":
    main()

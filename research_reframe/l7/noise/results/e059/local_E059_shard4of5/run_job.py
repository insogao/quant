# Generic Kaggle kernel for pre-registered cloud jobs. launch.py fills JOB (the tools/jobs/<job_id>.json spec, plus
# shard info and the resolved per-input sha256) and pushes this file as the kernel script. Steps:
#   1. locate every input in the mounted datasets (by relpath or file name), verify sha256, link into a QUANT_DATA_ROOT tree
#   2. install code from the quant-code dataset (sha256-checked against its manifest), verify the PREREG hash
#   3. pip-install the pinned requirements (wheel cache dataset if mounted, else online)
#   4. run the gate tests (declared local-only skips are deselected by -k and recorded)
#   5. run the command; 6. copy outputs (minus `drop` patterns) + RUN_MANIFEST.json to /kaggle/working/<job_id>[_shard]
#   7. optional: rclone the outputs to Drive if an rclone.conf was provided via a Kaggle secret (not used by default)
# LOCAL mode (launch.py --local; env QJOB_LOCAL_ROOT=<data root>, QJOB_OUT=<dir>): same gate/command/manifest flow on this
# PC against the local data root: inputs are sha256-checked in place (no copies), code = the working tree (git state
# recorded), deps = the current interpreter's (the pinned .venv), thread caps from the spec env.
import fnmatch, glob, hashlib, json, os, re, shutil, subprocess, sys, tarfile, time
from pathlib import Path

JOB = json.loads(r'''{"job_id": "E059", "idea": "I071", "name": "NOISE decomposition features (Block D, 18 features) on 2013-2021 discovery + 2022-2024 replication", "prereg_path": "research_reframe/l7/noise/PREREG_NOISE.md", "prereg_sha256": "746adc7902b8d2dcf7bf919620b5a73114481b99700ea8a847cc708321d42470", "inputs": {"research_reframe/data/hist_oos/cache/meta_2011_2021.parquet": {"sha256": "d5082801b63459aab647655505e91974eb2e30d8d3acf91acdc815aa19f53241", "size": 245882239}, "research_reframe/data/hist_oos/cache/x_raw_2011_2021.npy": {"sha256": "1e15912755293013c9f03c8d61421d68fd8b61a5ee597b617766b71f0b333c53", "size": 2911616616}, "research_reframe/data/hist_oos/preds/L1_expanding_M_hist.parquet": {"sha256": "811c914bc894191ddfcf5a252fbc2d1eb619249cb2e560b7ad5b08c4f79c1f41", "size": 26051816}, "research_reframe/l7/nnopt/cache/meta_2020_2024.parquet": {"sha256": "f43a9243809de09f9467d27a1faa32fc1223db0e68cecd08d8076aa1a2e0f1ed", "size": 175598986}, "research_reframe/l7/nnopt/cache/x_raw_2020_2024.npy": {"sha256": "796735ffb157a6557b08b2798df471eda1ca610eef463cfea0c39efac3973937", "size": 2049449052}, "research_reframe/l7/noise/cache/x_block_d_2011_2024.npy": {"sha256": "c3396ffb82868b863ce35d83864b962a72b30e475c62deefbe9a3b72a33b1ec6", "size": 857445752}, "research_reframe/l7/noise/cache/mkt_state_2011_2024.parquet": {"sha256": "1af2b93f23b9fbf58d608971ca792eb921430adf09f31dbbca7e5fbc0270a679", "size": 83458}}, "inputs_note": "meta_2011_2021 + x_raw_2011_2021 are already in quant-hist-x (insoga/hist-oos-k3-data) and L1_expanding_M_hist is in quant-preds (insoga/quant-preds). Before Kaggle push, upload the 4 remaining files (~3.08 GB total: x_block_d_2011_2024.npy, mkt_state_2011_2024.parquet, meta_2020_2024.parquet, x_raw_2020_2024.npy) via tools/kaggle/make_dataset.py. Local --collect also reads panel_2011_2021 + panel_trunc_2024-12-31 for secondary Module B translation.", "code_paths": ["research_reframe/common/", "research_reframe/decision_v2.py", "research_reframe/decision_v3.py", "research_reframe/dataset.py", "research_reframe/l7/noise/", "research_reframe/l7/histx/", "research_reframe/p0/"], "gate_tests": {"paths": ["research_reframe/l7/noise/test_noise.py"], "expect_passed": 8, "local_only": [], "local_note": "8/8 passed locally 2026-12-08 (including Base Fold 0 bit-parity vs L1_expanding_M_hist.parquet and user fee arithmetic); common/test_exec_v2.py also 8/8 passed locally."}, "command": "python -u -m research_reframe.l7.noise.study_noise --output-dir {OUT_DIR} --n-jobs 4", "shards": ["--arms base", "--arms test", "--arms seed_null", "--arms shuffle", "--arms context"], "env": {"NOISE_THREADS": 4, "POLARS_MAX_THREADS": 4, "OMP_NUM_THREADS": 4, "OPENBLAS_NUM_THREADS": 1, "MKL_NUM_THREADS": 1, "NUMEXPR_MAX_THREADS": 4}, "outputs": {"keep": ["*"], "drop": [], "local_dir": "research_reframe/l7/noise/results/e059"}, "resources": {"ram_gib_peak": 8.5, "ram_gib_per_worker": 8.5, "ram_gib_local_peak": 8.5, "ram_note": "Single-process LightGBM (n_jobs=4); x_raw (89) and x_block_d (18) are numpy memmapped so peak private RSS stays <= 8.5 GiB even on the largest replication folds (48 folds max). Max 1 concurrent local shard under 12 GiB cap.", "runtime_min_expected": 35, "platform": "kaggle_cpu", "workers": 1}, "kaggle_kernel": "quant-e059", "code_sha256": {"research_reframe/l7/noise/build_block_d.py": "17b00463b6ba458b14236de3190a328222bd0c95ccc098581fdb5242817275e9", "research_reframe/l7/noise/study_noise.py": "284093f9b0d21d25f44c1ff68cff9683e337af702284ccf66c48627e12bb7484", "research_reframe/l7/noise/test_noise.py": "16a1078509bdc5f5a09b450563160447868b4d033cbf557c83b775051362a781"}, "collect": "python -u -m research_reframe.l7.noise.study_noise --output-dir {LOCAL_DIR} --boot-draws 5000 --aggregate-only", "sharding_note": "5 core arm shards (base, test, seed_null, shuffle, context); base/test/seed_null run 36 discovery + 12 replication folds (48), shuffle/context run 36 discovery folds. Optional secondary sub-block ablations can be launched as an extra shard with --arms ablations before --aggregate-only.", "shard": {"index": 4, "count": 5, "args": "--arms context"}}''')

t0 = time.time()
LOCAL = os.environ.get("QJOB_LOCAL_ROOT")
PY = f'"{sys.executable}"' if LOCAL else "python"
tag = JOB["job_id"] + (f"_shard{JOB['shard']['index']}of{JOB['shard']['count']}" if JOB.get("shard") else "")
if LOCAL:
    Q = Path(LOCAL); OUT = Path(os.environ["QJOB_OUT"]); RUN = OUT / "run"
else:
    Q = Path("/tmp/quant"); RUN = Path("/tmp/run"); OUT = Path("/kaggle/working") / tag
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "run_log.txt", "a")
man = {"job_id": JOB["job_id"], "shard": JOB.get("shard"), "platform": "local_pc" if LOCAL else "kaggle_cpu", "cpus": os.cpu_count()}


def log(msg):
    print(msg, flush=True); LOG.write(msg + "\n"); LOG.flush()


def sh(cmd, env=None):
    """Stream output line by line (visible live via `kaggle kernels logs`), with a heartbeat every 10 min."""
    log(f"$ {cmd}")
    p = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    last = time.time()
    for line in p.stdout:
        print(line, end="", flush=True); LOG.write(line); LOG.flush()
        last = time.time()
    return p.wait()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def finish(rc, **kw):
    man.update(rc=rc, wall_s=round(time.time() - t0), finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **kw)
    (OUT / "RUN_MANIFEST.json").write_text(json.dumps(man, indent=1))
    sys.exit(0 if rc == 0 else 1)


# --- 1. code -------------------------------------------------------------------------------------------------------
def git_state():
    try:
        head = subprocess.run(["git", "-C", str(Q), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(Q), "status", "--porcelain"], capture_output=True, text=True).stdout.splitlines()
        return {"head": head, "dirty_n": len(dirty)}
    except Exception as e:
        return {"error": str(e)}


if LOCAL:
    man["code_git"] = git_state()
    man["code_sha256"] = {r: sha(Q / r) for cp in JOB.get("code_paths", []) for r in
                          ([cp] if (Q / cp).is_file() else [p.relative_to(Q).as_posix() for p in (Q / cp).rglob("*.py")])}
code_man_p = [] if LOCAL else [Path(p) for p in glob.glob("/kaggle/input/**/QUANT_CODE.json", recursive=True)]
assert LOCAL or code_man_p, "quant-code dataset not mounted"
code_man = json.loads(code_man_p[0].read_text()) if code_man_p else {}
if LOCAL:
    code_man = {"files": {}}
croot = None
croot = code_man_p[0].parent if code_man_p else None
if not LOCAL and JOB.get("code_digest") and code_man.get("digest") != JOB["code_digest"]:
    log(f"mounted quant-code {code_man.get('digest')} != launched {JOB['code_digest']} (dataset version not processed yet?)")
    man["code_digest_mounted"] = code_man.get("digest"); finish(-9, error="code_version_mismatch")
if croot is not None and not (croot / "research_reframe").is_dir():  # Kaggle may or may not auto-extract the tarball
    tars = list(croot.glob("*.tar*")) + [Path(p) for p in glob.glob(str(croot / "**/*.tar*"), recursive=True)]
    extracted = [Path(p).parent for p in glob.glob(str(croot / "**/research_reframe/__init__.py"), recursive=True)]
    if extracted:
        croot = extracted[0].parent
    else:
        with tarfile.open(tars[0]) as tf:
            tf.extractall("/tmp/code_x")
        croot = Path("/tmp/code_x")
bad = []
for rel, h in code_man["files"].items():
    s = croot / rel
    if not s.exists() or sha(s) != h:
        bad.append(rel); continue
    d = Q / rel; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(s, d)
if not LOCAL:
    man["code_git"] = code_man.get("git"); man["code_dataset_version_note"] = code_man.get("note")
if bad:
    log(f"code sha mismatch: {bad[:10]}"); finish(-10, error="code_sha_mismatch", bad=bad)

# --- 2. inputs -----------------------------------------------------------------------------------------------------
ds_mans = {}
for p in glob.glob("/kaggle/input/**/QUANT_DATASET.json", recursive=True):
    ds_mans[Path(p).parent] = json.loads(Path(p).read_text())
inputs_ok, missing = {}, []
for rel, want in JOB["inputs"].items():
    if LOCAL:
        p = Q / rel
        if p.exists() and p.stat().st_size == want["size"] and sha(p) == want["sha256"]:
            inputs_ok[rel] = want["sha256"]
        else:
            missing.append(rel)
        continue
    cands = []
    for root, m in ds_mans.items():
        if rel in m["files"]:
            cands.append(root / m["files"][rel]["file"])
    name = Path(rel).name
    cands += [Path(p) for p in glob.glob(f"/kaggle/input/**/{rel}", recursive=True)]
    cands += [Path(p) for p in glob.glob(f"/kaggle/input/**/{name}", recursive=True)]
    hit = next((c for c in cands if c.exists() and c.stat().st_size == want["size"] and sha(c) == want["sha256"]), None)
    if hit is None:
        missing.append(rel); continue
    d = Q / rel; d.parent.mkdir(parents=True, exist_ok=True)
    if d.exists() or d.is_symlink():
        d.unlink()
    os.symlink(hit, d); inputs_ok[rel] = want["sha256"]
man["inputs_sha256"] = inputs_ok
if missing:
    log(f"inputs missing/mismatched: {missing}"); finish(-11, error="input_missing_or_sha_mismatch", missing=missing)

prereg = sha(Q / JOB["prereg_path"])
man["prereg_sha256"] = prereg
if prereg != JOB["prereg_sha256"]:
    finish(-12, error="prereg_sha_mismatch")

# --- 3. deps -------------------------------------------------------------------------------------------------------
wheels = [] if LOCAL else glob.glob("/kaggle/input/**/wheels", recursive=True)
pip = f"{PY} -m pip install -q --target /tmp/pydeps -r {Q}/research_reframe/requirements.txt"
if wheels:
    pip += f" --no-index --find-links {wheels[0]}"
if not LOCAL and sh(pip) != 0:
    finish(-13, error="pip_failed")
env = dict(os.environ, PYTHONUNBUFFERED="1", QUANT_DATA_ROOT=str(Q), PYTHONPATH=str(Q) if LOCAL else f"/tmp/pydeps:{Q}", **{k: str(v) for k, v in JOB.get("env", {}).items()})
sh(f"{PY} -c \"import polars,numpy,pandas,scipy,lightgbm;print('versions',polars.__version__,numpy.__version__,pandas.__version__,scipy.__version__,lightgbm.__version__)\"", env)

# --- 4. gate -------------------------------------------------------------------------------------------------------
g = JOB["gate_tests"]
skips = g.get("local_only", [])
k = (' -k "' + " and ".join("not " + t.split("::")[-1] for t in skips) + '"') if skips else ""
rc_t = sh(f"cd {Q} && {PY} -m pytest -q -rA -p no:cacheprovider {' '.join(g['paths'])}{k}", env)
passed = re.findall(r"^PASSED (\S+)", (OUT / "run_log.txt").read_text(), re.M)
man.update(pytest_rc=rc_t, pytest_vm_passed=passed, pytest_vm_n_passed=len(passed), pytest_local_only=skips,
           pytest_local_note=g.get("local_note"))
if rc_t != 0 or len(passed) != g["expect_passed"]:
    finish(-14, error=f"gate failed: rc={rc_t} passed={len(passed)} expected={g['expect_passed']}")

# --- 5. run --------------------------------------------------------------------------------------------------------
cmd = JOB["command"].replace("{OUT_DIR}", str(RUN)).replace("{Q}", str(Q))
if cmd.startswith("python "):
    cmd = PY + cmd[len("python"):]
if JOB.get("shard"):
    cmd += " " + JOB["shard"]["args"]
rc = sh(f"cd {Q} && {cmd}", env)

# --- 6. outputs ----------------------------------------------------------------------------------------------------
drop = JOB.get("outputs", {}).get("drop", [])
keep = JOB.get("outputs", {}).get("keep", ["*"])
if RUN.exists() and not LOCAL:  # local: outputs stay in OUT/run; drop patterns applied below
    for p in RUN.rglob("*"):
        r = p.relative_to(RUN).as_posix()
        if p.is_dir() or any(fnmatch.fnmatch(r, d) or r.startswith(d.rstrip("/*") + "/") for d in drop):
            continue
        if any(fnmatch.fnmatch(r, kp) or r.startswith(kp.rstrip("/*") + "/") for kp in keep):
            dst = OUT / "out" / r; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dst)
if LOCAL:
    for d in drop:
        for p in RUN.glob(d.rstrip("/*")):
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink()
finish(rc)

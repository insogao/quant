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

JOB = json.loads(r'''{"job_id": "E060", "idea": "I070", "name": "SIZING v0.2 discrete p/b Kelly tilt (Leg A primary A1; Leg B FAILED_STAGE0 descriptive)", "prereg_path": "research_reframe/l7/sizing/PREREG_SIZING.md", "prereg_sha256": "f0953fa990ff9dc678bc5a1c7b533301d6ae936cd84231150df28363ff01c577", "inputs": {"research_reframe/data/hist_oos/panel_2011_2021.parquet": {"sha256": "11c5611c428f4e0a702b87e2177718c47ef4524d124a1145182799583b236c9f", "size": 1092888061}, "research_reframe/data/cache/panel_trunc_2024-12-31_2f47f427f8ef.parquet": {"sha256": "41d82359a5bfd6490308cfba457363ba79531f03fb1de54d8c1903f46e8e78ce", "size": 398793452}, "research_reframe/data/cache/panel_trunc_2024-12-31_2f47f427f8ef.meta.json": {"sha256": "42129805661d5dba38d4d447d0f82d8720ea1eac4792dac41cefb59bc7f43cde", "size": 498}, "research_reframe/data/hist_oos/preds/L1_expanding_M_hist.parquet": {"sha256": "811c914bc894191ddfcf5a252fbc2d1eb619249cb2e560b7ad5b08c4f79c1f41", "size": 26051816}, "research_reframe/data/hist_oos/preds/N2_expanding_M_hist.parquet": {"sha256": "92fc40c5dcb998cf638c8c595889685283c487d9f6e9bbcfc17016b2ff411b97", "size": 26802230}, "research_reframe/l7/nnopt/results/preds/L1_expanding_M.parquet": {"sha256": "45c65df8d583ef5c43842fe11affec009f8304463b43f4b1a7817424f556557b", "size": 14204444}, "research_reframe/l7/rearview/results/m5_vwap_2013_2019.parquet": {"sha256": "ed71c58451197480fa5bd6d41911e79d8491dd0172692bb57493dc235fa5aaf2", "size": 17860577}, "research_reframe/l7/ind1/results/m5_vwap_2020_2021.parquet": {"sha256": "a882148297293ac7380429dcabf6c0bd3c8f7f17045ffcf0bb996f58222641ac", "size": 24499250}, "research_reframe/l7/ind1/results/open_auction_2022_2024.parquet": {"sha256": "e423bb1319a0d10e962d6be8cd5aace972617b3809fcdbab4ec490e1b0e2276d", "size": 76135770}}, "inputs_note": "ALL 9 input files are already uploaded and registered in quant-panels, quant-preds, and quant-histx-cache (zero new Kaggle datasets needed!).", "code_paths": ["research_reframe/common/", "research_reframe/decision_v2.py", "research_reframe/decision_v3.py", "research_reframe/dataset.py", "research_reframe/l7/sizing/", "research_reframe/l7/histx/", "research_reframe/p0/"], "gate_tests": {"paths": ["research_reframe/l7/sizing/test_sizing.py"], "expect_passed": 8, "local_only": [], "local_note": "8/8 passed locally 2026-12-08 (including exact <1e-11 EW parity vs common.exec_v2.run_exec_v2_ledger, strict exit-date purge, exact_net_payoff breakeven, cap/floor projection, Stage 0 CT/CW, Ulcer/RW/Holm m=3 aggregate-only)."}, "command": "python -u -m research_reframe.l7.sizing.study_sizing --output-dir {OUT_DIR}", "shards": ["--group core", "--group leg_b", "--group sec_kelly", "--group sec_rebal_models"], "env": {"SIZING_THREADS": 4, "POLARS_MAX_THREADS": 4, "OMP_NUM_THREADS": 4, "OPENBLAS_NUM_THREADS": 1, "MKL_NUM_THREADS": 1, "NUMEXPR_MAX_THREADS": 4, "P0_RSS_LIMIT_GIB": 10}, "outputs": {"keep": ["*"], "drop": [], "local_dir": "research_reframe/l7/sizing/results/e060"}, "resources": {"ram_gib_peak": 4.0, "ram_gib_per_worker": 4.0, "ram_gib_local_peak": 4.0, "ram_note": "Single-process span loader (<= 3.5 GiB peak RSS per shard); never loads x_raw feature matrices. Max 2 concurrent local shards under 12 GiB cap.", "runtime_min_expected": 10, "platform": "kaggle_cpu", "workers": 1}, "kaggle_kernel": "quant-e060", "code_sha256": {"research_reframe/l7/sizing/calibration.py": "8ed523f9910f26565b3ff15523c0bb47dba226f3a16ce05f72f71f73e58005b0", "research_reframe/l7/sizing/stage0_gate.py": "9554632ca5ef887f269bb95ab2ab0d72c25c792577710ca58cdd5ae03d734c17", "research_reframe/l7/sizing/study_sizing.py": "02add6ef8a9ee5c38adae3acf6b5ee8a1d76512778e600b469cdd569db46dd28", "research_reframe/l7/sizing/test_sizing.py": "b7a5269466078fee190418f9056ca745853cc769226a6da11701db7566b476ff"}, "collect": "python -u -m research_reframe.l7.sizing.study_sizing --output-dir {LOCAL_DIR} --boot-draws 5000 --rw-boot-draws 2000 --shuf-draws 500 --aggregate-only", "sharding_note": "4 variant-group shards (core, leg_b, sec_kelly, sec_rebal_models) covering V0_EW, A1 (+ canonical/VWAP5/NearLimit50/ex-BSE lenses), InvVar control, descriptive Leg B (FAILED_STAGE0), and all M_sec=14 secondaries including add-on-dip vs drift.", "shard": {"index": 0, "count": 4, "args": "--group core"}}''')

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

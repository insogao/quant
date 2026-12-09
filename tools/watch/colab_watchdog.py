"""Local Colab watchdog, run every 10 min by Windows Task Scheduler (task "quant-colab-watchdog").
Independent of any Claude session. For each job in tools/watch/jobs.json:
  - DONE on Drive  -> copy the Drive dir to the local archive, stop the Colab session, write <archive>/.ARCHIVED, log.
  - FAILED on Drive -> log only (needs a human/agent diagnosis); the VM releases itself.
  - no DONE/FAILED and the newest log on Drive is older than stale_min (or the session is gone)
      -> stop the session (if any), get a new L4 and run the job's resume launcher (pulls ckpts back, resumes),
         at most once per relaunch_cooldown_min, at most max_relaunch times.
State/log: tools/watch/state.json, tools/watch/watchdog.log. Wake-up messages to the agent are a separate T3 schedule.
"""
import datetime as dt, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "tools" / "watch"
RCLONE = r"D:/download/rclone-v1.76.0-windows-amd64/rclone-v1.76.0-windows-amd64/rclone.exe"
BASH = r"C:/Program Files/Git/bin/bash.exe"
LOG = W / "watchdog.log"
# Task Scheduler starts us with a bare PATH: add the colab CLI, Git's coreutils (timeout, base64, sha256sum) and rclone.
os.environ["PATH"] = os.pathsep.join([str(Path.home() / ".local" / "bin"), r"C:\Program Files\Git\usr\bin",
                                      os.path.dirname(RCLONE), os.environ.get("PATH", "")])


def log(msg):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(args, timeout=300, stdout_only=False, stdin=None):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout, cwd=ROOT, encoding="utf-8", errors="replace", input=stdin)
        return p.returncode, (p.stdout or "") + ("" if stdout_only else (p.stderr or ""))
    except subprocess.TimeoutExpired:
        return -1, "timeout"


def drive_listing(d):
    rc, out = run([RCLONE, "lsjson", "-R", "--files-only", d], timeout=300, stdout_only=True)
    if rc != 0:
        return None
    return json.loads(out)


def session_alive(acct, sess):
    """True = answered, False = Colab says the session is gone, None = unknown (connection error etc.)."""
    rc, out = run([BASH, "tools/colab/colabx.sh", acct, "exec", "-s", sess, "--timeout", "60"], timeout=150,
                  stdin="!echo WATCHDOG_\"ALIVE\"\n")  # quoted so the echoed command text itself never matches
    if "WATCHDOG_ALIVE" in out:
        return True, out
    if "not found" in out or "No active sessions" in out:
        return False, out
    return None, out


def main():
    jobs = json.loads((W / "jobs.json").read_text(encoding="utf-8"))
    sp = W / "state.json"
    state = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    for job in jobs:
        if not job.get("enabled", True):
            continue
        name = job["name"]; st = state.setdefault(name, {"relaunches": 0, "last_relaunch": 0})
        arch = ROOT / job["archive"]
        if (arch / ".ARCHIVED").exists():
            continue
        files = drive_listing(job["drive"])
        if files is None:
            log(f"{name}: rclone listing failed"); continue
        paths = {f["Path"] for f in files}
        if "DONE" in paths:
            arch.mkdir(parents=True, exist_ok=True)
            rc, out = run([RCLONE, "copy", job["drive"], str(arch), "--checksum", "--transfers", "8"], timeout=3600)
            if rc != 0:
                log(f"{name}: DONE but archive copy failed: {out[-300:]}"); continue
            run([BASH, "tools/colab/colabx.sh", job["acct"], "stop", "-s", job["session"]], timeout=180)
            (arch / ".ARCHIVED").write_text(dt.datetime.now().isoformat())
            log(f"{name}: DONE -> archived to {arch}, session stopped"); continue
        if "FAILED" in paths:
            if not st.get("failed_logged"):
                log(f"{name}: FAILED on Drive -> needs diagnosis (no auto-relaunch)"); st["failed_logged"] = True
            continue
        logs = [f for f in files if f["Path"].startswith(job.get("log_prefix", "vm_logs/"))]
        newest = max((dt.datetime.fromisoformat(f["ModTime"].replace("Z", "+00:00")) for f in logs), default=None)
        age_min = (dt.datetime.now(dt.timezone.utc) - newest).total_seconds() / 60 if newest else 1e9
        alive, aout = session_alive(job["acct"], job["session"])
        if alive is None:
            alive, aout = session_alive(job["acct"], job["session"])
        n_ck = sum(1 for f in files if f["Path"].endswith(job.get("ckpt_suffix", ".npz")))
        if alive is None and age_min <= job["stale_min"]:
            log(f"{name}: liveness unknown ({aout.strip()[-120:]!r}) but log age {age_min:.0f} min -> ok"); continue
        if alive is None:
            log(f"{name}: liveness unknown and log age {age_min:.0f} min -> treating as stale")
        if alive and age_min <= job["stale_min"]:
            log(f"{name}: ok (session up, log age {age_min:.0f} min, ckpts {n_ck}/{job.get('ckpt_target', '?')})"); continue
        since = (time.time() - st["last_relaunch"]) / 60
        if since < job["relaunch_cooldown_min"]:
            log(f"{name}: unhealthy (alive={alive}, log age {age_min:.0f} min) but relaunched {since:.0f} min ago; waiting"); continue
        if st["relaunches"] >= job["max_relaunch"]:
            log(f"{name}: unhealthy and max_relaunch reached -> needs attention"); continue
        log(f"{name}: DEAD/STALE (alive={alive}, log age {age_min:.0f} min, ckpts {n_ck}) -> relaunching")
        st["last_relaunch"] = time.time(); st["relaunches"] += 1
        sp.write_text(json.dumps(state, indent=1))
        if alive is not False:
            run([BASH, "tools/colab/colabx.sh", job["acct"], "stop", "-s", job["session"]], timeout=180)
        rc, out = run([BASH, "tools/colab/l4_retry.sh", job["acct"], job["session"], "120", "1500"], timeout=1700)
        if "GOT_L4" not in out:
            log(f"{name}: no L4 this round ({out.strip().splitlines()[-1] if out.strip() else rc}); will retry next run")
            st["last_relaunch"] = 0; st["relaunches"] -= 1; continue
        rc, out = run([BASH] + job["resume_cmd"], timeout=2400)
        log(f"{name}: resume launcher rc={rc}: {' | '.join(out.strip().splitlines()[-3:])}")
    sp.write_text(json.dumps(state, indent=1))


if __name__ == "__main__":
    lock = W / ".lock"
    if lock.exists() and time.time() - lock.stat().st_mtime < 3600:
        sys.exit(0)  # previous run (e.g. a relaunch) still in progress
    lock.write_text(str(os.getpid()))
    try:
        main()
    except Exception as e:
        log(f"watchdog error: {e!r}")
    finally:
        lock.unlink(missing_ok=True)

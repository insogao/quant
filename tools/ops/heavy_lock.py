"""Machine-wide heavy-job lock + commit-memory gate (ops rule 2026-12-11, after two BSODs 0x116 VIDEO_TDR_FAILURE /
STATUS_INSUFFICIENT_RESOURCES caused by system commit exhaustion; commit limit ~38 GB on this PC).

Rule: at most ONE heavy local CPU job at a time on the whole machine (research AND data side), and only when
    free commit (Win32_OperatingSystem.FreeVirtualMemory) - resident_reserve >= min_free_commit   (12 GB, 4 GB default)
Thresholds live in the shared config `tools/ops/heavy_lock.json` (CLI flags override). `resident_reserve_gib` budgets
resident processes that are NOT under the lock (QMT client + tick download).

Light jobs (architect 2026-12-12): a job whose resident memory is O(tens of MB) and which only streams I/O —
e.g. reading 41 GB to compute sha256 — is NOT a heavy job. It never adds meaningful commit pressure; what the
gate protects against is a process that *allocates* gigabytes (QMT backtests, in-memory passes, mirror copies).
Light jobs may therefore run inside the `HEAVY_LOCK_SMOKE=1` envelope (no exclusive lock, `smoke_min_free_commit_gib`
floor) in <= 4 GB / <= 5 min slices; `datahub/tools/hash_v2_tree.py --segmented` is the reference implementation.
Do not lower `min_free_commit_gib` for an allocating job to make it pass.

Python use (in every heavy entry point):

    from tools.ops.heavy_lock import heavy_job
    with heavy_job("E072_blockg_full", session="L8", job="J004"):   # raises HeavyLockError if busy / commit too low
        main()

CLI use (ops, wraps any command; the lock is released when the command exits, even if it crashes):

    python tools/ops/heavy_lock.py status
    python tools/ops/heavy_lock.py check [--min-free-commit-gib 12]
    python tools/ops/heavy_lock.py run --label blockg --session ops --job J004 [--wait 0] [--abort-below-gib 4] -- <command ...>
    python tools/ops/heavy_lock.py clean     # remove holder info left by a dead process (the OS lock itself never goes stale)

Implementer smoke runs (<= 1 month of data, <= 4 GB, <= 5 min) set HEAVY_LOCK_SMOKE=1: no exclusive lock is taken,
but usable commit (free - resident reserve) must still be >= smoke_min_free_commit_gib (default 6).

Lock = OS byte-range lock (msvcrt.locking / fcntl.flock) on `<QUANT_ROOT>/_ops/heavy.lock`: the OS drops it when
the holding process dies, so the lock itself can never be stale. Holder info (session, job id, label, pid, start time,
host) is written to `heavy.lock.json`; `status` reports whether that pid is alive and whether the hold exceeds
`max_hold_hours` (flagged "overdue" for a human/ops decision; a live holder is never broken automatically). Holder
info left behind by a crashed process is detected as stale and overwritten / removed (`clean`).
Free commit is read with GlobalMemoryStatusEx.ullAvailPageFile (same quantity as WMI FreeVirtualMemory; no
subprocess is spawned). `--abort-below-gib` (CLI) / `abort_below_gib=` (Python) adds a watchdog that stops the job
if free commit falls below the floor while running.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import datetime as dt
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Iterator

DEFAULT_MIN_FREE_COMMIT_GIB = 12.0
GIB = 2**30
CONFIG_PATH = Path(__file__).resolve().with_name("heavy_lock.json")
_DEFAULTS = {"min_free_commit_gib": 12.0, "resident_reserve_gib": 4.0, "abort_below_gib": None, "max_hold_hours": 12.0, "lock_dir": "_ops",
             "smoke_min_free_commit_gib": 6.0}


def load_config(path: Path | None = None) -> dict:
    cfg = dict(_DEFAULTS)
    p = path or CONFIG_PATH
    if p.exists():
        cfg.update({k: v for k, v in json.loads(p.read_text(encoding="utf-8")).items() if not k.startswith("_")})
    return cfg


class HeavyLockError(RuntimeError):
    pass


def _root() -> Path:
    return Path(os.environ.get("QUANT_DATA_ROOT") or Path(__file__).resolve().parents[2])


def lock_path() -> Path:
    p = _root() / load_config().get("lock_dir", "_ops") / "heavy.lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------------------------------------- memory probes
class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def memory_status() -> dict[str, float]:
    """GiB: commit limit / free commit (= WMI TotalVirtualMemorySize / FreeVirtualMemory), physical total / available."""
    if os.name != "nt":
        import psutil  # non-Windows fallback (cloud nodes): available RAM + free swap

        vm, sw = psutil.virtual_memory(), psutil.swap_memory()
        return {"commit_limit_gib": (vm.total + sw.total) / GIB, "free_commit_gib": (vm.available + sw.free) / GIB,
                "phys_total_gib": vm.total / GIB, "phys_avail_gib": vm.available / GIB}
    st = _MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        raise OSError("GlobalMemoryStatusEx failed")
    return {"commit_limit_gib": st.ullTotalPageFile / GIB, "free_commit_gib": st.ullAvailPageFile / GIB,
            "phys_total_gib": st.ullTotalPhys / GIB, "phys_avail_gib": st.ullAvailPhys / GIB}


def free_commit_gib() -> float:
    return memory_status()["free_commit_gib"]


# ------------------------------------------------------------------------------------------------- file lock
def _try_lock(fh) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(fh) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def holder_info() -> dict | None:
    p = lock_path().with_suffix(".lock.json")
    try:
        info = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    try:
        import psutil

        info["pid_alive"] = psutil.pid_exists(int(info.get("pid", -1)))
    except Exception:
        info["pid_alive"] = None
    try:
        age_h = (dt.datetime.now() - dt.datetime.fromisoformat(info["started"])).total_seconds() / 3600.0
        info["age_hours"] = round(age_h, 2)
        info["overdue"] = age_h > float(load_config()["max_hold_hours"])
    except Exception:
        pass
    return info


def clean_stale() -> bool:
    """Remove holder info whose process is gone and whose lock is free. Returns True if something was removed."""
    info = holder_info()
    if info is not None and not is_locked() and info.get("pid_alive") is not True:
        with contextlib.suppress(Exception):
            lock_path().with_suffix(".lock.json").unlink()
        return True
    return False


def is_locked() -> bool:
    with open(lock_path(), "a+b") as fh:
        if _try_lock(fh):
            _unlock(fh)
            return False
        return True


def _watchdog(floor_gib: float, on_breach, stop: threading.Event, period_s: float = 2.0) -> None:
    while not stop.wait(period_s):
        fc = free_commit_gib()
        if fc < floor_gib:
            on_breach(fc)
            return


@contextlib.contextmanager
def heavy_job(label: str, *, session: str | None = None, job: str | None = None, min_free_commit_gib: float | None = None,
              resident_reserve_gib: float | None = None, wait_s: float = 0.0, abort_below_gib: float | None = None,
              poll_s: float = 15.0, token: str | None = None) -> Iterator[dict]:
    """Acquire the machine-wide heavy-job lock and verify free commit >= `min_free_commit_gib`.

    - Busy lock: raise HeavyLockError immediately (wait_s=0) or poll until `wait_s` seconds elapse.
    - Commit too low: release the lock and raise HeavyLockError (job does not start).
    - abort_below_gib: background watchdog; if free commit drops below it, the process exits (code 75) with a message.
    Set env HEAVY_LOCK_DISABLE=1 only inside unit tests.
    """
    if os.environ.get("HEAVY_LOCK_DISABLE") == "1":
        yield {"label": label, "disabled": True}
        return
    tok = os.environ.get("HEAVY_LOCK_TOKEN")
    if tok:
        h = holder_info()
        if h is not None and h.get("token") == tok and is_locked():
            # nested: launched by `heavy_lock.py run`, which already holds the machine lock for this job
            yield {**h, "nested": True, "label_inner": label}
            return
    cfg = load_config()
    if os.environ.get("HEAVY_LOCK_SMOKE") == "1":
        # implementer smoke runs (<= 1 month, <= 4 GB, <= 5 min): no exclusive lock, smaller commit floor
        mem = memory_status()
        usable = mem["free_commit_gib"] - float(cfg["resident_reserve_gib"])
        if usable < float(cfg["smoke_min_free_commit_gib"]):
            raise HeavyLockError(f"smoke: usable commit {usable:.1f} GiB < {cfg['smoke_min_free_commit_gib']} GiB; refusing '{label}'")
        yield {"label": label, "smoke": True, "usable_commit_gib": round(usable, 2)}
        return
    min_free = float(cfg["min_free_commit_gib"] if min_free_commit_gib is None else min_free_commit_gib)
    reserve = float(cfg["resident_reserve_gib"] if resident_reserve_gib is None else resident_reserve_gib)
    if abort_below_gib is None and cfg.get("abort_below_gib") is not None:
        abort_below_gib = float(cfg["abort_below_gib"])
    session = session or os.environ.get("QUANT_SESSION", "unknown")
    fh = open(lock_path(), "a+b")
    t0 = time.time()
    while not _try_lock(fh):
        if time.time() - t0 >= wait_s:
            fh.close()
            raise HeavyLockError(f"heavy-job lock busy (held by: {holder_info()}); refusing to start '{label}'")
        time.sleep(poll_s)
    stop = threading.Event()
    try:
        mem = memory_status()
        usable = mem["free_commit_gib"] - reserve
        if usable < min_free:
            raise HeavyLockError(
                f"free commit {mem['free_commit_gib']:.1f} GiB - resident reserve {reserve:.1f} = {usable:.1f} GiB < {min_free:.1f} GiB "
                f"(commit limit {mem['commit_limit_gib']:.1f}); refusing '{label}'"
            )
        import socket

        info = {"session": session, "job": job, "label": label, "pid": os.getpid(), "host": socket.gethostname(), "token": token,
                "started": dt.datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
                "rule": {"min_free_commit_gib": min_free, "resident_reserve_gib": reserve, "abort_below_gib": abort_below_gib},
                "mem_at_start": {k: round(v, 2) for k, v in mem.items()}}
        lock_path().with_suffix(".lock.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        if abort_below_gib is not None:
            def _breach(fc: float) -> None:
                sys.stderr.write(f"\n[heavy_lock] free commit {fc:.1f} GiB < floor {abort_below_gib} GiB: aborting '{label}'\n")
                sys.stderr.flush()
                os._exit(75)

            threading.Thread(target=_watchdog, args=(abort_below_gib, _breach, stop), daemon=True).start()
        yield info
    finally:
        stop.set()
        with contextlib.suppress(Exception):
            lock_path().with_suffix(".lock.json").unlink()
        _unlock(fh)
        fh.close()


# ------------------------------------------------------------------------------------------------- CLI
def _kill_tree(pid: int) -> None:
    try:
        import psutil

        p = psutil.Process(pid)
        for c in p.children(recursive=True):
            c.kill()
        p.kill()
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="machine-wide heavy-job lock + commit gate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("clean")
    c = sub.add_parser("check")
    c.add_argument("--min-free-commit-gib", type=float, default=None)
    c.add_argument("--resident-reserve-gib", type=float, default=None)
    r = sub.add_parser("run")
    r.add_argument("--label", required=True)
    r.add_argument("--session", default=None)
    r.add_argument("--job", default=None)
    r.add_argument("--min-free-commit-gib", type=float, default=None)
    r.add_argument("--resident-reserve-gib", type=float, default=None)
    r.add_argument("--wait", type=float, default=0.0, help="seconds to wait for a busy lock (default: fail at once)")
    r.add_argument("--abort-below-gib", type=float, default=None, help="kill the job if free commit falls below this")
    r.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    mem = memory_status()
    cfg = load_config()
    if a.cmd == "status":
        locked = is_locked()
        h = holder_info()
        print(json.dumps({"locked": locked, "holder": h, "stale_holder_info": bool(h) and not locked, "config": cfg,
                          **{k: round(v, 2) for k, v in mem.items()}}, indent=1, default=str))
        return 0
    if a.cmd == "clean":
        print(json.dumps({"removed_stale_info": clean_stale()}))
        return 0
    if a.cmd == "check":
        mn = cfg["min_free_commit_gib"] if a.min_free_commit_gib is None else a.min_free_commit_gib
        rs = cfg["resident_reserve_gib"] if a.resident_reserve_gib is None else a.resident_reserve_gib
        usable = mem["free_commit_gib"] - rs
        ok = usable >= mn and not is_locked()
        print(json.dumps({"ok": ok, "locked": is_locked(), "usable_commit_gib": round(usable, 2), "min_free_commit_gib": mn,
                          "resident_reserve_gib": rs, **{k: round(v, 2) for k, v in mem.items()}}))
        return 0 if ok else 1
    cmd = a.command[1:] if a.command and a.command[0] == "--" else a.command
    import uuid

    token = uuid.uuid4().hex
    if not cmd:
        ap.error("run: missing command after --")
    try:
        with heavy_job(a.label, session=a.session, job=a.job, min_free_commit_gib=a.min_free_commit_gib,
                       resident_reserve_gib=a.resident_reserve_gib, wait_s=a.wait, token=token):
            proc = subprocess.Popen(cmd, env={**os.environ, "HEAVY_LOCK_TOKEN": token})
            stop = threading.Event()
            breached = {}
            if a.abort_below_gib is not None:
                def _breach(fc: float) -> None:
                    breached["fc"] = fc
                    _kill_tree(proc.pid)

                threading.Thread(target=_watchdog, args=(a.abort_below_gib, _breach, stop), daemon=True).start()
            rc = proc.wait()
            stop.set()
            if breached:
                print(f"[heavy_lock] job '{a.label}' killed: free commit {breached['fc']:.1f} GiB < {a.abort_below_gib}", file=sys.stderr)
                return 75
            return rc
    except HeavyLockError as e:
        print(f"[heavy_lock] {e}", file=sys.stderr)
        return 73


if __name__ == "__main__":
    sys.exit(main())

"""tools/ops/heavy_lock.py tests: exclusivity across processes, commit gate with resident reserve, release on crash,
holder info + stale cleanup, WMI cross-check of the commit probe."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.ops import heavy_lock as hl  # noqa: E402

PY = sys.executable
HOLD = """
import os, sys, time
sys.path.insert(0, {root!r})
from tools.ops.heavy_lock import heavy_job
with heavy_job("child", session="test", job="T1", min_free_commit_gib=0, resident_reserve_gib=0):
    open({flag!r}, "w").write("held")
    time.sleep({secs})
    if {crash}:
        os._exit(9)
"""


@pytest.fixture()
def iso_root(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANT_DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("HEAVY_LOCK_DISABLE", raising=False)
    return tmp_path


def _spawn_holder(tmp_path: Path, secs: float, crash: bool = False) -> subprocess.Popen:
    flag = tmp_path / "held.flag"
    code = HOLD.format(root=str(Path(__file__).resolve().parents[2]), flag=str(flag), secs=secs, crash=crash)
    p = subprocess.Popen([PY, "-c", code], env={**os.environ})
    for _ in range(200):
        if flag.exists():
            return p
        time.sleep(0.05)
    p.kill()
    raise RuntimeError("holder did not start")


def test_exclusive_across_processes_and_release(iso_root) -> None:
    p = _spawn_holder(iso_root, secs=3)
    assert hl.is_locked()
    info = hl.holder_info()
    import psutil

    family = {p.pid} | {c.pid for c in psutil.Process(p.pid).children(recursive=True)}  # venv launcher -> real python child
    assert info["session"] == "test" and info["job"] == "T1" and info["pid"] in family and info["pid_alive"] is True
    with pytest.raises(hl.HeavyLockError, match="busy"):
        with hl.heavy_job("me", min_free_commit_gib=0, resident_reserve_gib=0):
            pass
    p.wait()
    with hl.heavy_job("me", min_free_commit_gib=0, resident_reserve_gib=0, session="test2") as inf:
        assert inf["session"] == "test2" and hl.is_locked()  # byte-range lock is per handle: a 2nd handle sees it held
    assert not hl.is_locked()


def test_released_when_holder_crashes_and_stale_info_cleaned(iso_root) -> None:
    p = _spawn_holder(iso_root, secs=0.5, crash=True)
    p.wait()
    assert p.returncode == 9
    assert not hl.is_locked()  # OS dropped the lock with the process
    h = hl.holder_info()
    assert h is not None and h["pid_alive"] is False  # info left behind by the crash
    assert hl.clean_stale() is True and hl.holder_info() is None
    with hl.heavy_job("after_crash", min_free_commit_gib=0, resident_reserve_gib=0):
        pass


def test_commit_gate_uses_resident_reserve(iso_root) -> None:
    free = hl.free_commit_gib()
    with pytest.raises(hl.HeavyLockError, match="resident reserve"):
        with hl.heavy_job("x", min_free_commit_gib=free - 1.0, resident_reserve_gib=2.0):  # free - 2 < free - 1
            pass
    assert not hl.is_locked()  # lock released after refusal
    with hl.heavy_job("y", min_free_commit_gib=max(free - 3.0, 0.0), resident_reserve_gib=1.0):  # free - 1 >= free - 3
        pass


def test_config_file_defaults() -> None:
    cfg = hl.load_config()
    assert cfg["min_free_commit_gib"] == 12.0 and cfg["resident_reserve_gib"] >= 0
    assert "max_hold_hours" in cfg


def test_cli_run_wraps_command_and_returns_rc(iso_root) -> None:
    rc = hl.main(["run", "--label", "cli", "--session", "t", "--job", "J0", "--min-free-commit-gib", "0", "--resident-reserve-gib", "0",
                  "--", PY, "-c", "import sys; sys.exit(3)"])
    assert rc == 3 and not hl.is_locked()
    rc2 = hl.main(["run", "--label", "cli", "--min-free-commit-gib", "1e9", "--", PY, "-c", "print(1)"])
    assert rc2 == 73


@pytest.mark.skipif(os.name != "nt", reason="WMI cross-check is Windows only")
def test_commit_probe_matches_wmi() -> None:
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_OperatingSystem | Select-Object FreeVirtualMemory,TotalVirtualMemorySize | ConvertTo-Json)"],
                         capture_output=True, text=True, timeout=60)
    w = json.loads(out.stdout)
    wmi_free_gib = float(w["FreeVirtualMemory"]) * 1024 / 2**30  # KB -> GiB
    wmi_total_gib = float(w["TotalVirtualMemorySize"]) * 1024 / 2**30
    m = hl.memory_status()
    assert abs(m["free_commit_gib"] - wmi_free_gib) < 1.5
    assert abs(m["commit_limit_gib"] - wmi_total_gib) < 1.5


def test_cli_run_child_can_nest(iso_root) -> None:
    code = "\n".join([
        f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})",
        "from tools.ops.heavy_lock import heavy_job",
        "with heavy_job('inner', min_free_commit_gib=0, resident_reserve_gib=0) as i:",
        "    sys.exit(0 if i.get('nested') else 5)",
    ])
    rc = hl.main(["run", "--label", "outer", "--min-free-commit-gib", "0", "--resident-reserve-gib", "0", "--", PY, "-c", code])
    assert rc == 0


def test_smoke_mode_skips_lock_but_checks_commit(iso_root, monkeypatch) -> None:
    p = _spawn_holder(iso_root, secs=2)
    monkeypatch.setenv("HEAVY_LOCK_SMOKE", "1")
    if hl.free_commit_gib() - hl.load_config()["resident_reserve_gib"] >= hl.load_config()["smoke_min_free_commit_gib"]:
        with hl.heavy_job("smoke") as i:  # allowed even though a heavy job holds the lock
            assert i["smoke"] is True
    p.wait()

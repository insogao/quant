"""Logs to logs/power_errors.log whenever the machine is on battery (DC) while the I075 pulls run.
Read-only: GetSystemPowerStatus; changes no power settings. Runs up to 14 days, polling every 60 s;
logs only on AC<->battery transitions (plus a line every 30 min while on battery)."""
import ctypes
import datetime as dt
import time
from pathlib import Path

LOG = Path(r"D:\quant\research_reframe\holdout\data\fund\_raw\logs\power_errors.log")


class SPS(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte), ("BatteryLifePercent", ctypes.c_byte),
                ("SystemStatusFlag", ctypes.c_byte), ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]


def status():
    s = SPS()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
    return s.ACLineStatus, s.BatteryLifePercent


def w(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


end = time.time() + 14 * 86400
last, last_note = None, 0.0
w("power_watch started (AC=1 battery=0)")
while time.time() < end:
    ac, pct = status()
    if ac != last:
        w(("ERROR running on BATTERY" if ac == 0 else "on AC power") + f" (ACLineStatus={ac}, battery={pct}%)")
        last, last_note = ac, time.time()
    elif ac == 0 and time.time() - last_note > 1800:
        w(f"ERROR still on BATTERY ({pct}%) - DC standby is 10 min; pulls may be interrupted")
        last_note = time.time()
    time.sleep(60)
w("power_watch exiting (14-day limit)")

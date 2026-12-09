"""Shared helpers for P0 diagnostics. Read-only use of existing modules; writes only to p0/ and data/p0/."""
import os
os.environ.setdefault('POLARS_MAX_THREADS', '6')
os.environ.setdefault('OMP_NUM_THREADS', '6')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import sys, json, hashlib, threading, time, datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root (== D:\quant locally)
from research_reframe.common.paths import quant_root as _quant_root
sys.path.insert(0, str(_quant_root()))
import psutil
import polars as pl

OUT = _quant_root() / 'research_reframe'  # QUANT_DATA_ROOT env var, default D:\quant (common/paths.py)
P0 = OUT / 'p0'
DP0 = OUT / 'data/p0'
ATTEMPTS = OUT / 'research_log/attempts.jsonl'
CUTOFF = datetime.date(2026, 10, 1)   # holdout: never read >= this date
DEFAULT_RSS_LIMIT_GIB = 3.9


def resolve_rss_limit_bytes(default_gib: float = DEFAULT_RSS_LIMIT_GIB) -> float:
    raw = os.environ.get("P0_RSS_LIMIT_GIB")
    gib = float(raw) if raw not in (None, "") else default_gib
    if gib <= 0:
        raise ValueError(f"P0_RSS_LIMIT_GIB must be > 0, got {gib}")
    return gib * 2**30


RSS_LIMIT = resolve_rss_limit_bytes()
_peak = {'rss': 0}


def watchdog(limit=None):
    eff_limit = resolve_rss_limit_bytes() if limit is None else limit
    proc = psutil.Process()
    def run():
        while True:
            r = proc.memory_info().rss
            _peak['rss'] = max(_peak['rss'], r)
            if r > eff_limit:
                print(f'WATCHDOG: RSS {r/2**30:.2f} GiB > limit ({eff_limit/2**30:.2f} GiB), aborting', flush=True)
                os._exit(3)
            time.sleep(0.5)
    threading.Thread(target=run, daemon=True).start()


def peak_gib():
    return _peak['rss'] / 2**30


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log_attempt(row):
    row = {'trial_family': 'p0_diagnostics', 'scope': 'p0', 'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(), **row}
    with ATTEMPTS.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, default=str, ensure_ascii=False) + '\n')


def scan_panel():
    """Lazy panel scan with explicit holdout filter."""
    return pl.scan_parquet(OUT / 'data/panel.parquet').filter(pl.col('date') < CUTOFF)


def read_panel(cols, start=None):
    q = scan_panel()
    if start is not None:
        q = q.filter(pl.col('date') >= start)
    d = q.select(cols).collect()
    assert d['date'].max() < CUTOFF
    return d

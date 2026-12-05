from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'cb_quant_db' / 'data'
OUT = ROOT / 'output'
REPORTS = ROOT / 'reports'
START, END = '2020-01-02', '2026-09-30'
SEGMENTS = {'S1': (START, '2022-07-31'), 'S2': ('2022-08-01','2023-12-31'), 'S3': ('2024-01-01',END)}
LOW_TURNOVER = 1_000_000

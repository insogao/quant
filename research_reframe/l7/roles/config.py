"""Configuration, constants, paths, and Shenwan L1 metadata for L7 Roles study.

Hard rules:
- NEVER read or retain data dated >= 2025-01-01 or >= 2026-10-01.
- NO interpolation of missing / suspended / warmup values.
- NEVER touch D:\\quant\\qmt.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from research_reframe.common.paths import quant_root as _quant_root

# Hard date boundaries
HARD_CUTOFF_DATE: dt.date = dt.date(2025, 1, 1)
HOLDOUT_CUTOFF_DATE: dt.date = dt.date(2026, 10, 1)
MAX_ALLOWED_DATE: dt.date = dt.date(2024, 12, 31)

# Study window
STOCK_LOAD_START_DATE: dt.date = dt.date(2018, 1, 1)  # Warmup for trailing 60d amount & 120d windows
STUDY_START_DATE: dt.date = dt.date(2019, 1, 1)
STUDY_END_DATE: dt.date = dt.date(2024, 12, 31)
SW2021_TRANSITION_DATE: dt.date = dt.date(2021, 7, 30)

# Paths
QUANT_ROOT: Path = _quant_root()  # QUANT_DATA_ROOT env var, default D:\quant (common/paths.py)
REFRAME_ROOT: Path = QUANT_ROOT / "research_reframe"
DATA_DIR: Path = REFRAME_ROOT / "data"
ROLES_DIR: Path = REFRAME_ROOT / "l7" / "roles"
RESULTS_DIR: Path = ROLES_DIR / "results"
FIGURES_DIR: Path = ROLES_DIR / "figures"
REPORT_PATH: Path = ROLES_DIR / "ROLES_REPORT.md"
ATTEMPTS_LOG_PATH: Path = REFRAME_ROOT / "research_log" / "attempts.jsonl"

INDEX_PARQUET_DIR: Path = (
    QUANT_ROOT / "cb_quant_db" / "data" / "parquet" / "index_daily" / "source=pytdxdata"
)
DAILY_EXT_PATH: Path = DATA_DIR / "daily_ext_2011_2019.parquet"
PANEL_PATH: Path = DATA_DIR / "panel.parquet"
MARKET_DAILY_PATH: Path = DATA_DIR / "market_daily_2011_2024.parquet"
SW_PIT_PATH: Path = DATA_DIR / "sw_industry_pit.parquet"
FACTOR_PATH: Path = QUANT_ROOT / "复权因子" / "all.parquet"

TRIAL_FAMILY: str = "l7_roles"

# Cap-weighted benchmark indices
INDEX_SYMBOLS: tuple[str, ...] = ("sh000001", "sh000300")
INDEX_LABELS: dict[str, str] = {
    "sh000001": "SSE Composite (sh000001)",
    "sh000300": "CSI 300 (sh000300)",
}

# Six big state-owned commercial banks (四大行 + 交行 + 邮储)
BIG6_BANKS: tuple[str, ...] = (
    "601398.XSHG",  # 工商银行 ICBC
    "601939.XSHG",  # 建设银行 CCB
    "601288.XSHG",  # 农业银行 ABC
    "601988.XSHG",  # 中国银行 BOC
    "601328.XSHG",  # 交通银行 BoCom
    "601658.XSHG",  # 邮储银行 PSBC (IPO 2019-12-10)
)

BIG6_BANK_NAMES: dict[str, str] = {
    "601398.XSHG": "ICBC 工商银行",
    "601939.XSHG": "CCB 建设银行",
    "601288.XSHG": "ABC 农业银行",
    "601988.XSHG": "BOC 中国银行",
    "601328.XSHG": "BoCom 交通银行",
    "601658.XSHG": "PSBC 邮储银行",
}

# Rolling windows (trading days, strictly causal)
WINDOWS: tuple[int, ...] = (20, 60, 120)
CORE_TOP_K: int = 10
TRAIL_AMT_WINDOW: int = 60  # Strictly [t-60, t-1] calendar trading days
SEVERE_DOWN_THRESH: float = -0.01  # Index daily return < -1%
FWD_END_OFFSET: int = 20  # Forward window [t, t+20] (21 trading days inclusive)

# Role metric specifications
METRICS: tuple[str, ...] = (
    "up_beta",
    "down_beta",
    "downside_capture",
    "down_day_up_share",
    "down_day_excess_ret",
)

METRIC_LABELS: dict[str, str] = {
    "up_beta": "Up-Beta (Index > 0)",
    "down_beta": "Down-Beta (Index < 0)",
    "downside_capture": "Downside Capture (Index < 0)",
    "down_day_up_share": "Down-Day Up-Share (Index < -1%)",
    "down_day_excess_ret": "Down-Day Excess Return (Index < -1%)",
}

# Verified Shenwan L1 code -> (Chinese name, concise English name, regime)
SW_L1_META: dict[str, tuple[str, str, str]] = {
    "110000": ("农林牧渔", "Agriculture", "2018-2024"),
    "210000": ("采掘", "Mining (SW14)", "2018-2021.07"),
    "220000": ("基础化工", "Chemicals", "2018-2024"),
    "230000": ("钢铁", "Steel", "2018-2024"),
    "240000": ("有色金属", "Nonferrous", "2018-2024"),
    "270000": ("电子", "Electronics", "2018-2024"),
    "280000": ("汽车", "Autos", "2018-2024"),
    "330000": ("家用电器", "Appliances", "2018-2024"),
    "340000": ("食品饮料", "Food & Bev", "2018-2024"),
    "350000": ("纺织服饰", "Textiles", "2018-2024"),
    "360000": ("轻工制造", "Light Mfg", "2018-2024"),
    "370000": ("医药生物", "Healthcare", "2018-2024"),
    "410000": ("公用事业", "Utilities", "2018-2024"),
    "420000": ("交通运输", "Transport", "2018-2024"),
    "430000": ("房地产", "Real Estate", "2018-2024"),
    "450000": ("商贸零售", "Retail", "2018-2024"),
    "460000": ("社会服务", "Social Svc", "2018-2024"),
    "480000": ("银行", "Banks", "2018-2024"),
    "490000": ("非银金融", "Non-Bank Fin", "2018-2024"),
    "510000": ("综合", "Conglom", "2018-2024"),
    "610000": ("建筑材料", "Build Mat", "2018-2024"),
    "620000": ("建筑装饰", "Construction", "2018-2024"),
    "630000": ("电力设备", "Power Equip", "2018-2024"),
    "640000": ("机械设备", "Machinery", "2018-2024"),
    "650000": ("国防军工", "Defense", "2018-2024"),
    "710000": ("计算机", "Computers", "2018-2024"),
    "720000": ("传媒", "Media", "2018-2024"),
    "730000": ("通信", "Telecom", "2018-2024"),
    "740000": ("煤炭", "Coal (SW21)", "2021.07-2024"),
    "750000": ("石油石化", "Oil&Petro (SW21)", "2021.07-2024"),
    "760000": ("环保", "Environ (SW21)", "2021.07-2024"),
    "770000": ("美容护理", "Beauty (SW21)", "2021.07-2024"),
}


def sw_display_label(code: str, include_zh: bool = True) -> str:
    zh, en, _ = SW_L1_META.get(code, (code, code, ""))
    if include_zh:
        return f"{en} {zh} ({code})"
    return f"{en} ({code})"


def group_display_label(group_id: str, include_zh: bool = True) -> str:
    if group_id == "BIG6_BANKS":
        return "Big-6 State Banks 六大行" if include_zh else "Big-6 State Banks"
    if group_id == "BIG6_BANKS_TAW":
        return "Big-6 Banks (Trail60d AW)"
    prefix, code = group_id.split(":", 1)
    zh, en, _ = SW_L1_META.get(code, (code, code, ""))
    if prefix == "SW_ALL":
        return f"{en} {zh} ({code})" if include_zh else f"{en} ({code})"
    if prefix == "SW_CORE":
        return f"{en} {zh} Core-10" if include_zh else f"{en} Core-10 ({code})"
    if prefix == "SW_REST":
        return f"{en} {zh} Rest" if include_zh else f"{en} Rest ({code})"
    return group_id

"""Standard three-lens + per-year returns tables and waterfall Markdown formatters.

Extracted from `l7/diag/waterfall.py`, `l7/diag/report.py`, and `l7/e/run_e.py`.
Implements the project convention:
- Three lenses: `full`, `ex_bse`, `ex_2024_09_11` (with label-window purge helper for multi-day labels)
- Per-year rows (`2022`, `2023`, `2024`)
- Standard metrics: Net Ann (CAGR), MDD, Sharpe, Annual Turnover
- Opening waterfall table formatter (Excess & Raw, bp/day ± HAC SE and Ann%).
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ..decision import performance
from ..l7.diag.waterfall import get_lens_masks
from .config import EX_EPISODE_END, EX_EPISODE_START

__all__ = [
    "TRADING_DAYS_PER_YEAR_CN",
    "get_lens_masks",
    "purge_label_window_dates",
    "geometric_summary",
    "summarize_three_lens_returns",
    "format_three_lens_returns_table",
    "format_waterfall_table",
]

TRADING_DAYS_PER_YEAR_CN: float = 242.0


def geometric_summary(
    returns: np.ndarray | Sequence[float],
    *,
    ann_days: float = TRADING_DAYS_PER_YEAR_CN,
    cagr_days: float = TRADING_DAYS_PER_YEAR_CN,
    dates: Sequence[Any] | pd.Series | pd.DatetimeIndex | None = None,
) -> dict[str, float]:
    """Compute geometric & arithmetic return summary with A-share 242-day annualisation:
    log-growth (x242), trading-day CAGR (`242/n`), optional calendar-time CAGR
    (`365.25 / ((last_date - first_date).days + 1)` when `dates` is provided),
    MDD, Calmar, Sharpe (`sqrt(242)`), and sigma^2/2 volatility drag."""
    r_raw = np.asarray(returns, dtype=np.float64)
    ok = np.isfinite(r_raw)
    r = r_raw[ok]
    n = len(r)
    if n == 0:
        return {
            "days": 0,
            "cal_span_days": 0,
            "arith_bp_d": float("nan"),
            "vol_drag_bp_d": float("nan"),
            "log_ret_bp_d": float("nan"),
            "ann_vol_drag": float("nan"),
            "log_growth": float("nan"),
            "cagr": float("nan"),
            "cagr_cal": float("nan"),
            "cumulative": float("nan"),
            "ann_vol": float("nan"),
            "sharpe": float("nan"),
            "mdd": float("nan"),
            "calmar": float("nan"),
            "calmar_cal": float("nan"),
        }

    mean_r = float(np.mean(r))
    var_r = float(np.var(r, ddof=1)) if n > 1 else 0.0
    sd_r = float(np.sqrt(var_r))
    log_r = np.log1p(np.maximum(r, -0.999999999))
    mean_log_r = float(np.mean(log_r))

    nav = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
    mdd = float(np.min(nav / peak - 1.0))
    cum = float(nav[-1] - 1.0)
    cagr = float(nav[-1] ** (cagr_days / n) - 1.0) if nav[-1] > 0.0 else -1.0
    log_growth = float(mean_log_r * ann_days)
    calmar = float(cagr / abs(mdd)) if mdd < -1e-12 else float("nan")
    ann_vol = float(sd_r * np.sqrt(cagr_days))
    sharpe = float(mean_r / sd_r * np.sqrt(cagr_days)) if sd_r > 0.0 else float("nan")

    cal_span_days = 0
    cagr_cal = float("nan")
    calmar_cal = float("nan")
    if dates is not None:
        d_idx = pd.to_datetime(pd.Index(dates))[ok]
        if len(d_idx) > 0:
            span = int((d_idx.max() - d_idx.min()).days) + 1
            cal_span_days = max(span, 1)
            cagr_cal = float(nav[-1] ** (365.25 / cal_span_days) - 1.0) if nav[-1] > 0.0 else -1.0
            calmar_cal = float(cagr_cal / abs(mdd)) if mdd < -1e-12 else float("nan")

    return {
        "days": int(n),
        "cal_span_days": int(cal_span_days),
        "arith_bp_d": float(mean_r * 1e4),
        "vol_drag_bp_d": float(0.5 * var_r * 1e4),
        "log_ret_bp_d": float(mean_log_r * 1e4),
        "ann_vol_drag": float(0.5 * var_r * ann_days),
        "log_growth": log_growth,
        "cagr": cagr,
        "cagr_cal": cagr_cal,
        "cumulative": cum,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "mdd": mdd,
        "calmar": calmar,
        "calmar_cal": calmar_cal,
    }


def purge_label_window_dates(
    cal_dates: pd.DatetimeIndex | Sequence[dt.date],
    *,
    horizon: int = 5,
    ep_start: dt.date = EX_EPISODE_START,
    ep_end: dt.date = EX_EPISODE_END,
) -> set[dt.date]:
    """Return signal dates whose forward label window `[t+1, t+horizon+1]` touches `[ep_start, ep_end]`.

    Matches L7 Module D Ruling R2 label-window purging for `ex-2024-09..11`.
    """
    d_list = [d.date() if hasattr(d, "date") else d for d in cal_dates]
    n = len(d_list)
    purged: set[dt.date] = set()
    for idx, d in enumerate(d_list):
        for k in range(1, horizon + 2):
            if idx + k < n and ep_start <= d_list[idx + k] <= ep_end:
                purged.add(d)
                break
    return purged


def _slice_perf_row(
    df: pd.DataFrame,
    *,
    variant: str,
    lens: str,
    capital: float,
    return_col: str,
    is_calendar_year: bool = False,
) -> dict[str, Any]:
    d = df.sort_values("date").copy()
    r = d[return_col].to_numpy(dtype=np.float64)
    geo = geometric_summary(r, dates=d["date"])
    if "turnover_notional" in d.columns and "nav" in d.columns:
        prev_nav = d["nav"].shift(1, fill_value=float(capital)).replace(0.0, np.nan)
        ann_to = float((0.5 * d["turnover_notional"] / prev_nav).mean() * TRADING_DAYS_PER_YEAR_CN)
    else:
        ann_to = float("nan")
    # Per-year rows report actual calendar-year compounded return prod(1+r)-1, NOT an annualised figure
    headline_ret = float(geo["cumulative"]) if is_calendar_year else float(geo["cagr"])
    mdd = float(geo["mdd"])
    calmar = float(headline_ret / abs(mdd)) if mdd < -1e-12 else float("nan")
    return {
        "variant": variant,
        "lens": lens,
        "is_calendar_year": bool(is_calendar_year),
        "days": int(geo["days"]),
        "cal_span_days": int(geo["cal_span_days"]),
        "annual_return": headline_ret,
        "cagr_242": float(geo["cagr"]),
        "cagr_cal": float(geo["cagr_cal"]),
        "log_growth": float(geo["log_growth"]),
        "arith_bp_d": float(geo["arith_bp_d"]),
        "vol_drag_bp_d": float(geo["vol_drag_bp_d"]),
        "ann_vol_drag": float(geo["ann_vol_drag"]),
        "ann_vol": float(geo["ann_vol"]),
        "max_drawdown": mdd,
        "calmar": calmar,
        "calmar_cal": float(geo["calmar_cal"]),
        "sharpe": float(geo["sharpe"]),
        "annual_turnover": ann_to,
        "cumulative": float(geo["cumulative"]),
    }


def summarize_three_lens_returns(
    daily_full: pd.DataFrame,
    daily_exbse: pd.DataFrame | None = None,
    *,
    variant: str = "V4",
    capital: float = 1e6,
    return_col: str = "return_",
) -> list[dict[str, Any]]:
    """Compute standard Full / ex-BSE / ex-2024-09..11 + per-year (2022, 2023, 2024) return rows.

    Multi-year lenses use A-share 242-day annualisation (and also expose calendar-time `cagr_cal`).
    Per-year rows (`2022`, `2023`, `2024`) report actual calendar-year compounded return `prod(1+r) - 1`.
    """
    df_f = daily_full.copy()
    df_f["date"] = pd.to_datetime(df_f["date"])
    df_f = df_f.sort_values("date").reset_index(drop=True)
    masks = get_lens_masks(pd.DatetimeIndex(df_f["date"]))

    rows: list[dict[str, Any]] = [
        _slice_perf_row(df_f[masks["full"]], variant=variant, lens="Full", capital=capital, return_col=return_col, is_calendar_year=False),
    ]
    if daily_exbse is not None and len(daily_exbse) > 0:
        df_b = daily_exbse.copy()
        df_b["date"] = pd.to_datetime(df_b["date"])
        df_b = df_b.sort_values("date").reset_index(drop=True)
        rows.append(
            _slice_perf_row(df_b, variant=variant, lens="ex-BSE", capital=capital, return_col=return_col, is_calendar_year=False)
        )
    rows.append(
        _slice_perf_row(df_f[masks["ex_2024_09_11"]], variant=variant, lens="ex-2024-09..11", capital=capital, return_col=return_col, is_calendar_year=False)
    )
    for yr in ("2022", "2023", "2024"):
        if masks[yr].any():
            rows.append(
                _slice_perf_row(df_f[masks[yr]], variant=variant, lens=yr, capital=capital, return_col=return_col, is_calendar_year=True)
            )
    return rows


def format_three_lens_returns_table(rows: Sequence[dict[str, Any]]) -> str:
    """Render standard three-lens + per-year returns Markdown table (242-day & calendar-time CAGR,
    actual compounded per-year returns, log-growth, Calmar, Sharpe sqrt(242), and vol drag)."""
    has_cal = any(np.isfinite(r.get("cagr_cal", np.nan)) for r in rows)
    if has_cal:
        lines = [
            "| Variant | Lens / Year | Days | CAGR (242) / Yr Ret | CAGR (Cal) | Log-Growth (×242) | Arith (bp/d) | σ²/2 Drag (bp/d) | MDD | Calmar | Sharpe (√242) | Ann. Turnover |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    else:
        lines = [
            "| Variant | Lens / Year | Days | CAGR / Yr Ret | Log-Growth (×242) | Arith (bp/d) | σ²/2 Drag (bp/d) | MDD | Calmar | Sharpe (√242) | Ann. Turnover |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    for r in rows:
        to_str = f"{r['annual_turnover']:.2f}x" if np.isfinite(r.get("annual_turnover", np.nan)) else "—"
        lg_str = f"{r['log_growth']:+.2%}" if np.isfinite(r.get("log_growth", np.nan)) else "—"
        ar_str = f"{r['arith_bp_d']:+.2f}" if np.isfinite(r.get("arith_bp_d", np.nan)) else "—"
        vd_str = f"{r['vol_drag_bp_d']:.2f}" if np.isfinite(r.get("vol_drag_bp_d", np.nan)) else "—"
        cal_str = f"{r['calmar']:+.2f}" if np.isfinite(r.get("calmar", np.nan)) else "—"
        sh_str = f"{r['sharpe']:.3f}" if np.isfinite(r.get("sharpe", np.nan)) else "—"
        if has_cal:
            if r.get("is_calendar_year", False):
                ccal_str = "(actual yr)"
            else:
                ccal_v = r.get("cagr_cal", np.nan)
                ccal_str = f"{ccal_v:+.2%}" if np.isfinite(ccal_v) else "—"
            lines.append(
                f"| **{r['variant']}** | {r['lens']} | {r['days']} | "
                f"{r['annual_return']:+.2%} | {ccal_str} | {lg_str} | {ar_str} | {vd_str} | "
                f"{r['max_drawdown']:+.2%} | {cal_str} | {sh_str} | {to_str} |"
            )
        else:
            lines.append(
                f"| **{r['variant']}** | {r['lens']} | {r['days']} | "
                f"{r['annual_return']:+.2%} | {lg_str} | {ar_str} | {vd_str} | "
                f"{r['max_drawdown']:+.2%} | {cal_str} | {sh_str} | {to_str} |"
            )
    return "\n".join(lines)


def _fmt_bp_cell(bp: float | None, se: float | None, ann: float | None) -> str:
    if bp is None or not np.isfinite(bp):
        return "—"
    if se is None or not np.isfinite(se):
        return f"{bp:+.2f} ({ann:+.1%})" if (ann is not None and np.isfinite(ann)) else f"{bp:+.2f}"
    ann_s = f" ({ann:+.1%})" if (ann is not None and np.isfinite(ann)) else ""
    return f"{bp:+.2f} ± {se:.2f}{ann_s}"


def format_waterfall_table(step_rows: Sequence[dict[str, Any]]) -> str:
    """Format the standard opening waterfall Markdown table across Full / ex-BSE / ex-2024-09..11.

    Each item in `step_rows` is a dict with keys:
      `step`, `desc`, and optional nested dicts `full`, `ex_bse`, `ex_2024_09_11` containing
      `ex_bp`, `ex_se_bp`, `ex_ann`, `raw_bp`, `raw_se_bp`, `raw_ann`.
    """
    lines = [
        "| Step | Description | Full Excess bp/d (Ann%) | Full Raw bp/d (Ann%) | "
        "ex-BSE Excess bp/d (Ann%) | ex-BSE Raw bp/d (Ann%) | "
        "ex-24-09..11 Excess bp/d (Ann%) | ex-24-09..11 Raw bp/d (Ann%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in step_rows:
        cells = []
        for lk in ("full", "ex_bse", "ex_2024_09_11"):
            d = r.get(lk) or {}
            cells.append(_fmt_bp_cell(d.get("ex_bp"), d.get("ex_se_bp"), d.get("ex_ann")))
            cells.append(_fmt_bp_cell(d.get("raw_bp"), d.get("raw_se_bp"), d.get("raw_ann")))
        lines.append(f"| **{r['step']}** | {r['desc']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)

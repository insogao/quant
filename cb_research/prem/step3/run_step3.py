"""End-to-end orchestrator for CB-PREM Step 3 (PREREG v1.0 §§3-5).

Runs in strict pre-registered order:
1. E-H2 (daily interaction + QMT 09:35 VWAP + tradable portfolios)
2. Part T: T-H1 & T-H2 (frozen-t0 abnormal premium + causal episodes + call-counter controls)
3. T-H3 (2025-12..2026-09 tail-session 14:50-14:55 VWAP -> next 09:35 / 10:00 VWAP)
4. Builds D:/quant/cb_research/prem/reports/STEP3_REPORT.md
"""
from __future__ import annotations

import gc

from cb_research.prem.config import current_rss_gb
from cb_research.prem.step3.eh2 import run_eh2_all
from cb_research.prem.step3.part_t import run_part_t_all
from cb_research.prem.step3.report import build_step3_report
from cb_research.prem.step3.th3 import run_th3_all


def main() -> None:
    print(f"[Step 3] Starting E-H2... (RSS={current_rss_gb():.2f} GB)")
    r1 = run_eh2_all()
    print(f"[Step 3] E-H2 complete (RSS={r1['rss_gb']:.2f} GB)")
    del r1
    gc.collect()

    print(f"[Step 3] Starting Part T (T-H1 / T-H2)... (RSS={current_rss_gb():.2f} GB)")
    r2 = run_part_t_all()
    print(f"[Step 3] Part T complete (RSS={r2['rss_gb']:.2f} GB)")
    del r2
    gc.collect()

    print(f"[Step 3] Starting T-H3... (RSS={current_rss_gb():.2f} GB)")
    r3 = run_th3_all()
    print(f"[Step 3] T-H3 complete (RSS={r3['rss_gb']:.2f} GB)")
    del r3
    gc.collect()

    report_path = build_step3_report()
    print(f"[Step 3] Report written to: {report_path} (RSS={current_rss_gb():.2f} GB)")


if __name__ == "__main__":
    main()

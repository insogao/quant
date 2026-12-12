"""Unit tests for `l7/combo/report_v1.py` — synthetic only (J008 has not produced the real result files yet).

The fixtures follow SPEC_COMBO_V1_REPORT_v1 §1.1 / §1.2 column naming exactly, so a schema drift in the report code
shows up here even though the inputs are fake.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from research_reframe.l7.combo.report_v1 import (
    ANCHOR_CELL,
    BLEND_SOURCES,
    IDENTITY_SOURCES,
    RANKED_SOURCES,
    OVERLAYS,
    build_report,
    main,
)

ALL_SOURCES = RANKED_SOURCES + IDENTITY_SOURCES
Y_DISC = [f"Y{y}" for y in range(2013, 2022)]
Y_REPL = ["Y2022", "Y2023", "Y2024"]
LEDGER = [(30, 5, 0.3, False, "expiry"), (20, 3, 0.5, True, "lim3")]


# ----------------------------------------------------------------------------------------------- synthetic schema
def _base_metric_cols() -> list[str]:
    cols = []
    for span in ("disc", "repl"):
        for seg in ("ALL", "S1", "S2", "S3"):
            for m in ("log_growth_pct", "mdd_pct", "calmar", "sharpe", "annual_turnover"):
                cols.append(f"{span}_{seg}_{m}")
        cols += [f"repl_exEP_{m}" for m in ("log_growth_pct", "mdd_pct", "calmar")]
    for y in Y_DISC:
        cols.append(f"disc_{y}_mdd_pct")
    for y in Y_REPL:
        cols.append(f"repl_{y}_mdd_pct")
    return cols


def _variant_targets() -> list[str]:
    cols = []
    for c in _base_metric_cols():
        if c.endswith(("_ALL_log_growth_pct", "_ALL_mdd_pct", "_ALL_calmar")) or c.startswith("repl_exEP") \
                or (c.endswith("_mdd_pct") and "_Y" in c):
            cols.append(c)
    return cols


def _row(rng: np.random.Generator, src: str, M: int, H: int, q: float, n5: bool, exit_: str, ov: str) -> dict:
    rec: dict[str, object] = {"source": src, "M": M, "H": H, "q": q, "n5": n5, "exit": exit_, "overlay_id": ov}
    for c in _base_metric_cols():
        if c.endswith("mdd_pct"):
            rec[c] = -float(rng.uniform(5.0, 40.0))
        elif c.endswith("log_growth_pct"):
            rec[c] = float(rng.uniform(5.0, 60.0))
        elif c.endswith("calmar"):
            rec[c] = float(rng.uniform(0.0, 2.0))
        elif c.endswith("annual_turnover"):
            rec[c] = float(rng.uniform(1.0, 9.0))
        else:  # sharpe
            rec[c] = float(rng.uniform(0.5, 2.5))
    for c in _variant_targets():
        for tag in ("vwap5", "nl50", "exbse"):
            rec[f"{c}__{tag}"] = rec[c] * float(rng.uniform(0.9, 1.1))
    return rec


def make_cells(seed: int = 0, ledger=LEDGER) -> pd.DataFrame:
    """7 ranked sources × ledger cells × 6 overlays, plus the 2 identity sources on the anchor cell only."""
    rng = np.random.default_rng(seed)
    rows = []
    for src in RANKED_SOURCES:
        for (M, H, q, n5, ex) in ledger:
            for ov in OVERLAYS:
                rows.append(_row(rng, src, M, H, q, n5, ex, ov))
    for src in IDENTITY_SOURCES:
        rows.append(_row(rng, src, ANCHOR_CELL["M"], ANCHOR_CELL["H"], ANCHOR_CELL["q"],
                            ANCHOR_CELL["n5"], ANCHOR_CELL["exit"], ANCHOR_CELL["overlay_id"]))
    return pd.DataFrame(rows)


def add_ranks(c: pd.DataFrame) -> pd.DataFrame:
    c = c.copy()
    c["rank_disc"] = c["disc_ALL_calmar"].rank(ascending=False, method="min")
    c["rank_repl"] = c["repl_ALL_calmar"].rank(ascending=False, method="min")
    c["rank_repl_exEP"] = c["repl_exEP_calmar"].rank(ascending=False, method="min")
    c["rank_worst"] = c[["rank_disc", "rank_repl", "rank_repl_exEP"]].max(axis=1)
    return c


def make_d() -> pd.DataFrame:
    """Two spans × one top cell (breadth overlay) + its no-overlay twin."""
    base = dict(M=30, H=5, q=0.3, n5=False, exit="expiry", source="B_V1")
    rows = []
    for span in ("discovery", "replication"):
        rows.append(dict(base, overlay_id="breadth_ma20<>0.4|e0.5|capNone", span=span, role="top",
                         real_logg=40.0, null_logg_med=10.0, null_logg_p95=25.0,
                         p_logg=0.004, p_calmar=0.020, p_mdd=0.040, p_exEP_logg=0.030,
                         B_ok=250, B_fail=0))
        rows.append(dict(base, overlay_id="none", span=span, role="twin",
                         real_logg=35.0, null_logg_med=10.0, null_logg_p95=25.0,
                         p_logg=0.120, p_calmar=0.310, p_mdd=0.420, p_exEP_logg=0.220,
                         B_ok=248, B_fail=2))
    return pd.DataFrame(rows)


def sections(text: str) -> dict[str, str]:
    out: dict[str, list[str]] = {}
    cur = None
    for line in text.splitlines():
        if line.startswith("## "):
            cur = line
            out[cur] = []
        elif cur is not None:
            out[cur].append(line)
    return {k: "\n".join(v) for k, v in out.items()}


def section(text: str, n: int) -> str:
    for k, v in sections(text).items():
        if re.match(rf"^## {n}\.", k):
            return v
    raise AssertionError(f"section {n} missing")


def table_rows(block: str) -> list[str]:
    return [ln for ln in block.splitlines() if ln.startswith("|") and "---" not in ln]


def _split_row(ln: str) -> list[str]:
    """Split a markdown row on unescaped pipes (overlay ids contain `\\|`)."""
    s = ln.strip()
    s = s[1:] if s.startswith("|") else s
    s = s[:-1] if s.endswith("|") else s
    return [c.strip() for c in re.split(r"(?<!\\)\|", s)]


def table_dicts(block: str) -> list[dict[str, str]]:
    """Rows of the first markdown table in `block`, keyed by the header text."""
    rows = table_rows(block)
    if not rows:
        return []
    hdr = _split_row(rows[0])
    return [dict(zip(hdr, _split_row(ln))) for ln in rows[1:]]


# ----------------------------------------------------------------------------------------------- 1. structure
def test_report_has_all_sections_and_hides_identity_from_scoreboard():
    cells = add_ranks(make_cells())
    text = build_report(cells, make_d())
    for n in range(1, 9):
        assert re.search(rf"^## {n}\. ", text, re.M), f"missing section heading {n}"
    s1 = section(text, 1)
    rows = table_rows(s1)
    assert rows, "§1 has no table"
    assert not any("BL_L1B_w000" in ln or "BL_L1B_w100" in ln for ln in rows)
    for src in RANKED_SOURCES:
        assert any(ln.startswith(f"| {src} ") for ln in rows), f"{src} missing from the scoreboard"
    # identity sources do appear where they belong
    assert "BL_L1B_w000" in section(text, 8)
    assert "BL_L1B_w100" in section(text, 8)


# ----------------------------------------------------------------------------------------------- 2. breadth pairing
def test_breadth_pairing_reports_plus_five_and_full_improvement():
    cells = add_ranks(make_cells())
    # every ledgers' breadth cover is exactly 5 points shallower than its no-overlay counterpart
    base = cells["overlay_id"].isin(["none", "none|cap0.3"])
    cov = cells["overlay_id"].str.startswith("breadth_ma20")
    cells.loc[base, "repl_Y2024_mdd_pct"] = -20.0
    cells.loc[cov, "repl_Y2024_mdd_pct"] = -15.0
    text = build_report(cells, None)
    s3 = section(text, 3)
    row = [r for r in table_dicts(s3) if r["source"] == "L1_orig" and r["breadth 阈值"] == "0.40"
           and r["cap"] == "—"][0]
    assert row["ΔY2024 MDD med"] == "5.00", row
    assert row["改善占比 (ΔMDD>0)"] == "100.00%", row


# ----------------------------------------------------------------------------------------------- 3. medians and IQR
def test_fusion_medians_and_iqr_from_known_values():
    cols = _base_metric_cols() + [f"{c}__{t}" for c in _variant_targets() for t in ("vwap5", "nl50", "exbse")]
    rows = []
    for src in BLEND_SOURCES:
        for i, lg in enumerate((1.0, 2.0, 3.0, 4.0), start=1):
            rec = {c: np.nan for c in cols}
            rec.update(dict(source=src, M=10 * i, H=5, q=0.3, n5=False, exit="expiry", overlay_id="none",
                            repl_ALL_log_growth_pct=lg, disc_ALL_log_growth_pct=lg,
                            disc_ALL_calmar=lg, repl_ALL_calmar=lg, repl_exEP_calmar=lg))
            rows.append(rec)
    cells = add_ranks(pd.DataFrame(rows))
    text = build_report(cells, None)
    s2 = section(text, 2)
    row = [r for r in table_dicts(s2) if r["w (B_V1 权重)"] == "0.00"][0]
    assert row["repl_ALL_log_growth_pct med"] == "2.50", row   # median of 1,2,3,4
    assert row["repl_ALL_log_growth_pct IQR"] == "1.50", row   # Q3 - Q1 = 3.25 - 1.75


# ----------------------------------------------------------------------------------------------- 4. stage D absent
def test_stage_d_missing_is_reported_not_fatal():
    text = build_report(add_ranks(make_cells()), None)
    assert "阶段 D 待补" in section(text, 7)
    assert "B_ok" not in section(text, 7)


# ----------------------------------------------------------------------------------------------- 5. top vs twin
def test_stage_d_twin_p_values_sit_on_the_top_row():
    text = build_report(add_ranks(make_cells()), make_d())
    s7 = section(text, 7)
    rows = [r for r in table_dicts(s7) if r["source"] == "B_V1" and "breadth" in r["overlay_id"]]
    assert rows, "no top row in §7"
    row = rows[0]
    for col, p in (("p_logg", "0.004"), ("p_calmar", "0.020"), ("p_mdd", "0.040"),
                   ("twin p_calmar", "0.310"), ("twin p_mdd", "0.420")):
        assert row[col] == p, (col, row[col], row)
    repl = [r for r in rows if r["span"] == "replication"]
    assert repl and repl[0]["p_exEP_logg"] == "0.030", repl
    disc = [r for r in rows if r["span"] == "discovery"]
    assert disc and disc[0]["p_exEP_logg"] == "—", disc
    assert "B_ok = " in s7 and "B_fail = " in s7


# ----------------------------------------------------------------------------------------------- 6. identity check
def test_identity_flag_appears_only_when_difference_exceeds_threshold():
    cells = add_ranks(make_cells(seed=1))
    # pin the identity rows onto their pure counterparts -> no flag
    for ident, pure in (("BL_L1B_w000", "L1_orig"), ("BL_L1B_w100", "B_V1")):
        anchor = (cells["M"] == ANCHOR_CELL["M"]) & (cells["H"] == ANCHOR_CELL["H"]) & (cells["q"] == ANCHOR_CELL["q"]) \
            & (~cells["n5"].astype(bool)) & (cells["exit"] == ANCHOR_CELL["exit"]) & (cells["overlay_id"] == "none")
        src_rows = cells[anchor & (cells["source"] == pure)].iloc[0]
        for c in ("disc_ALL_log_growth_pct", "disc_ALL_mdd_pct", "repl_ALL_log_growth_pct", "repl_ALL_mdd_pct"):
            cells.loc[anchor & (cells["source"] == ident), c] = float(src_rows[c])
    clean = build_report(cells, None)
    assert "⚑" not in section(clean, 8)

    cells.loc[(cells["source"] == "BL_L1B_w000") & (cells["overlay_id"] == "none"), "disc_ALL_log_growth_pct"] += 0.05
    flagged = build_report(cells, None)
    assert "⚑" in section(flagged, 8)
    assert "|差值| > 0.01" in section(flagged, 8)


# ----------------------------------------------------------------------------------------------- 7. misc contracts
def test_main_reads_parquet_and_writes_the_default_path(tmp_path):
    cells = add_ranks(make_cells())
    cells.to_parquet(tmp_path / "combo_stageV1_cells.parquet")
    make_d().to_parquet(tmp_path / "combo_stageD.parquet")
    main(["--results-dir", str(tmp_path)])
    out = tmp_path / "REPORT_COMBO_V1.md"
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "## 7. " in text and "阶段 D 待补" not in section(text, 7)

    (tmp_path / "combo_stageD.parquet").unlink()
    main(["--results-dir", str(tmp_path), "--out", str(tmp_path / "no_d.md")])
    assert "阶段 D 待补" in (tmp_path / "no_d.md").read_text(encoding="utf-8")


def test_missing_cells_file_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        main(["--results-dir", str(tmp_path)])


def test_empty_cells_raises_and_identity_only_cells_do_not_crash():
    with pytest.raises(ValueError):
        build_report(pd.DataFrame(), None)
    ident = make_cells()[lambda d: d["source"].isin(IDENTITY_SOURCES)]
    text = build_report(add_ranks(ident), None)   # only §8 has data; the rest must degrade to "no data"
    assert "## 8. " in text

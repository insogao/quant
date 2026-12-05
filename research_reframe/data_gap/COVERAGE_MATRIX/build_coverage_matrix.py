"""Build initial Coverage Matrix v0 (symbol x trade_date x period) strictly for trade_date < 2026-10-01.

Respects HOLDOUT_POLICY.md:
- Never reads or emits rows with trade_date >= 2026-10-01.
- Never fabricates 1m bars from 1d or 5m data.
- Keeps memory <= 1.5GB and threads <= 2.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

OUT_DIR = Path(r"D:\quant\research_reframe\data_gap\COVERAGE_MATRIX")
CUTOFF = "2026-10-01"
UPDATED_AT = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def list_real_parquets(root: str) -> list[str]:
    return [
        str(p).replace("\\", "/")
        for p in Path(root).rglob("*.parquet")
        if "_skeleton" not in str(p)
    ]


def main() -> None:
    con = duckdb.connect(":memory:")
    con.execute("SET threads=2; SET memory_limit='1.5GB';")

    # 1. Reference trading calendar (< 2026-10-01) from panel.parquet (1,636 trading days)
    con.execute(f"""
        CREATE TEMP TABLE cal AS
        SELECT DISTINCT CAST(date AS DATE) AS trade_date
        FROM read_parquet('D:/quant/research_reframe/data/panel.parquet')
        WHERE date < DATE '{CUTOFF}'
        ORDER BY 1
    """)
    cal_cnt, cal_min, cal_max = con.execute(
        "SELECT count(*), min(trade_date), max(trade_date) FROM cal"
    ).fetchone()
    assert str(cal_max) < CUTOFF, f"Holdout violation in calendar: {cal_max}"
    print(f"Calendar: {cal_cnt} trading days ({cal_min}..{cal_max})")

    # 2. A-share stock universe & 1m coverage (derived from panel.parquet bars/volume, < 2026-10-01)
    print("Building A-share 1m coverage matrix...")
    con.execute(f"""
        CREATE TEMP TABLE stock_obs AS
        SELECT
            symbol,
            CAST(date AS DATE) AS trade_date,
            CAST(bars AS INTEGER) AS bar_count,
            (volume > 0 AND volume IS NOT NULL) AS volume_gt0,
            (amount IS NOT NULL AND isfinite(amount)) AS amount_present
        FROM read_parquet('D:/quant/research_reframe/data/panel.parquet')
        WHERE date < DATE '{CUTOFF}'
    """)
    con.execute("""
        CREATE TEMP TABLE stock_span AS
        SELECT symbol, min(trade_date) AS first_obs, max(trade_date) AS last_obs
        FROM stock_obs
        GROUP BY symbol
    """)
    con.execute(f"""
        CREATE TEMP TABLE stock_matrix_1m AS
        SELECT
            s.symbol,
            'stock' AS asset_type,
            c.trade_date,
            '1m' AS period,
            CASE
                WHEN o.trade_date IS NOT NULL AND o.bar_count >= 240 AND o.volume_gt0 AND o.amount_present THEN 'complete'
                WHEN o.trade_date IS NOT NULL AND o.bar_count > 0 AND o.bar_count < 240 THEN 'partial'
                WHEN o.trade_date IS NOT NULL AND (NOT o.volume_gt0) THEN 'unknown'
                WHEN c.trade_date < s.first_obs THEN 'unknown'
                WHEN c.trade_date > s.last_obs THEN 'unknown'
                ELSE 'unknown'
            END AS status,
            COALESCE(o.bar_count, 0) AS bar_count,
            241 AS expected_bars,
            COALESCE(o.volume_gt0, FALSE) AS volume_gt0,
            COALESCE(o.amount_present, FALSE) AS amount_present,
            CASE WHEN o.trade_date IS NOT NULL THEN 'qdc_1m_panel' ELSE 'none' END AS source,
            CASE WHEN o.trade_date IS NOT NULL THEN 'raw_market' ELSE 'none' END AS provenance_class,
            CASE
                WHEN o.trade_date IS NOT NULL AND o.bar_count >= 240 AND o.volume_gt0 AND o.amount_present THEN 'ok'
                WHEN o.trade_date IS NOT NULL AND o.bar_count > 0 AND o.bar_count < 240 THEN 'short_minute_bars'
                WHEN o.trade_date IS NOT NULL AND (NOT o.volume_gt0) THEN 'zero_volume_filled_bar'
                WHEN c.trade_date < s.first_obs THEN 'pre_first_obs_unverified_ipo'
                WHEN c.trade_date > s.last_obs THEN 'post_last_obs_unverified_delist'
                ELSE 'in_span_gap_unverified_suspension'
            END AS reason_code,
            '{UPDATED_AT}' AS updated_at
        FROM stock_span s
        CROSS JOIN cal c
        LEFT JOIN stock_obs o
          ON s.symbol = o.symbol AND c.trade_date = o.trade_date
    """)
    print("  stock_matrix_1m rows:", con.execute("SELECT count(*) FROM stock_matrix_1m").fetchone()[0])

    # 3. Convertible Bond universe (union of bond_terms + jisilu_delisted_snapshot, pure CB 11/12/10 + 404)
    print("Building Convertible Bond universe and 1d/5m/1m/tick coverage matrix...")
    bt_files = list_real_parquets(r"D:\quant\cb_quant_db\data\parquet\bond_terms")
    con.execute("""
        CREATE TEMP TABLE cb_terms_raw AS
        SELECT
            CAST(bond_code AS VARCHAR) AS bond_id,
            exchange,
            TRY_CAST(listing_date AS DATE) AS list_dt,
            TRY_CAST(delisting_date AS DATE) AS delist_dt
        FROM read_parquet($1, union_by_name=True)
    """, [bt_files])
    con.execute("""
        CREATE TEMP TABLE cb_jsl_raw AS
        SELECT
            CAST(bond_id AS VARCHAR) AS bond_id,
            CASE WHEN CAST(bond_id AS VARCHAR) LIKE '11%' OR CAST(bond_id AS VARCHAR) LIKE '10%' THEN 'SH'
                 WHEN CAST(bond_id AS VARCHAR) LIKE '12%' THEN 'SZ'
                 ELSE 'OTHER' END AS exchange,
            TRY_CAST(issue_dt AS DATE) AS issue_dt,
            TRY_CAST(delist_dt AS DATE) AS jsl_delist_dt
        FROM read_parquet('D:/quant/cb_quant_db/data/exit_sources/jisilu_delisted_snapshot.parquet')
        WHERE CAST(bond_id AS VARCHAR) LIKE '11%' OR CAST(bond_id AS VARCHAR) LIKE '12%' OR CAST(bond_id AS VARCHAR) LIKE '10%'
    """)
    con.execute("""
        CREATE TEMP TABLE cb_universe AS
        WITH u AS (
            SELECT
                COALESCE(t.bond_id, j.bond_id) AS bond_id,
                COALESCE(NULLIF(t.exchange, ''), j.exchange) AS exchange,
                t.list_dt,
                COALESCE(j.jsl_delist_dt, t.delist_dt) AS delist_dt
            FROM cb_terms_raw t
            FULL OUTER JOIN cb_jsl_raw j ON t.bond_id = j.bond_id
        )
        SELECT
            bond_id || '.' || COALESCE(NULLIF(exchange, ''), CASE WHEN bond_id LIKE '12%' THEN 'SZ' ELSE 'SH' END) AS symbol,
            bond_id,
            min(list_dt) AS list_dt,
            min(delist_dt) AS delist_dt
        FROM u
        WHERE regexp_matches(bond_id, '^((10|11|12)[0-9]{4}|404[0-9]{3})$')
        GROUP BY 1, 2
    """)
    cb_n = con.execute("SELECT count(*) FROM cb_universe").fetchone()[0]
    print(f"  cb_universe symbols: {cb_n}")

    # 3a. CB 1d observations (< 2026-10-01)
    bd_files = list_real_parquets(r"D:\quant\cb_quant_db\data\parquet\bond_daily")
    con.execute(f"""
        CREATE TEMP TABLE cb_obs_1d AS
        SELECT
            regexp_extract(CAST(symbol AS VARCHAR), '([0-9]{{6}})', 1) AS bond_id,
            TRY_CAST(trading_date AS DATE) AS trade_date,
            count(*) AS bar_count,
            max(CASE WHEN volume > 0 AND volume IS NOT NULL THEN 1 ELSE 0 END) = 1 AS volume_gt0,
            max(CASE WHEN amount IS NOT NULL AND isfinite(amount) AND amount > 0 THEN 1 ELSE 0 END) = 1 AS amount_present,
            string_agg(DISTINCT CAST(source AS VARCHAR), '+' ORDER BY CAST(source AS VARCHAR)) AS source
        FROM read_parquet($1, union_by_name=True)
        WHERE TRY_CAST(trading_date AS DATE) >= DATE '2020-01-02'
          AND TRY_CAST(trading_date AS DATE) < DATE '{CUTOFF}'
        GROUP BY 1, 2
    """, [bd_files])

    # 3b. CB 1m observations (bond_minute + supplement/1m, strictly < 2026-10-01)
    bm_files = list_real_parquets(r"D:\quant\cb_quant_db\data\parquet\bond_minute")
    sup1m_files = list_real_parquets(r"D:\quant\cb_quant_db\data\supplement\1m")
    con.execute(f"""
        CREATE TEMP TABLE cb_obs_1m_a AS
        SELECT
            regexp_extract(CAST(symbol AS VARCHAR), '([0-9]{{6}})', 1) AS bond_id,
            TRY_CAST(trading_date AS DATE) AS trade_date,
            count(*) AS bar_count,
            max(CASE WHEN volume > 0 THEN 1 ELSE 0 END) = 1 AS volume_gt0,
            max(CASE WHEN amount IS NOT NULL AND amount > 0 THEN 1 ELSE 0 END) = 1 AS amount_present,
            'cb_bond_minute' AS source
        FROM read_parquet($1, union_by_name=True)
        WHERE TRY_CAST(trading_date AS DATE) >= DATE '2020-01-02'
          AND TRY_CAST(trading_date AS DATE) < DATE '{CUTOFF}'
        GROUP BY 1, 2
    """, [bm_files])
    con.execute(f"""
        CREATE TEMP TABLE cb_obs_1m_b AS
        SELECT
            regexp_extract(CAST(code AS VARCHAR), '([0-9]{{6}})', 1) AS bond_id,
            make_date(CAST(year AS INTEGER), CAST(month AS INTEGER), CAST(day AS INTEGER)) AS trade_date,
            count(*) AS bar_count,
            max(CASE WHEN vol > 0 THEN 1 ELSE 0 END) = 1 AS volume_gt0,
            max(CASE WHEN amount IS NOT NULL AND amount > 0 THEN 1 ELSE 0 END) = 1 AS amount_present,
            'tdx_sup_1m' AS source
        FROM read_parquet($1, union_by_name=True)
        WHERE make_date(CAST(year AS INTEGER), CAST(month AS INTEGER), CAST(day AS INTEGER)) >= DATE '2020-01-02'
          AND make_date(CAST(year AS INTEGER), CAST(month AS INTEGER), CAST(day AS INTEGER)) < DATE '{CUTOFF}'
        GROUP BY 1, 2
    """, [sup1m_files])
    con.execute("""
        CREATE TEMP TABLE cb_obs_1m AS
        SELECT
            bond_id, trade_date,
            max(bar_count) AS bar_count,
            bool_or(volume_gt0) AS volume_gt0,
            bool_or(amount_present) AS amount_present,
            string_agg(DISTINCT source, '+' ORDER BY source) AS source
        FROM (SELECT * FROM cb_obs_1m_a UNION ALL SELECT * FROM cb_obs_1m_b)
        GROUP BY 1, 2
    """)

    # 3c. CB 5m observations (supplement/5m, strictly < 2026-10-01)
    sup5m_files = list_real_parquets(r"D:\quant\cb_quant_db\data\supplement\5m")
    con.execute(f"""
        CREATE TEMP TABLE cb_obs_5m AS
        SELECT
            regexp_extract(CAST(code AS VARCHAR), '([0-9]{{6}})', 1) AS bond_id,
            make_date(CAST(year AS INTEGER), CAST(month AS INTEGER), CAST(day AS INTEGER)) AS trade_date,
            count(*) AS bar_count,
            max(CASE WHEN vol > 0 THEN 1 ELSE 0 END) = 1 AS volume_gt0,
            max(CASE WHEN amount IS NOT NULL AND amount > 0 THEN 1 ELSE 0 END) = 1 AS amount_present,
            'tdx_sup_5m' AS source
        FROM read_parquet($1, union_by_name=True)
        WHERE make_date(CAST(year AS INTEGER), CAST(month AS INTEGER), CAST(day AS INTEGER)) >= DATE '2020-01-02'
          AND make_date(CAST(year AS INTEGER), CAST(month AS INTEGER), CAST(day AS INTEGER)) < DATE '{CUTOFF}'
        GROUP BY 1, 2
    """, [sup5m_files])

    # Build CB matrices for 1d, 5m, 1m, tick
    # Note: for CB 1d, first_obs/last_obs supplements missing list_dt
    con.execute("""
        CREATE TEMP TABLE cb_span AS
        SELECT
            u.symbol, u.bond_id,
            COALESCE(u.list_dt, d.first_1d) AS eff_list_dt,
            u.delist_dt AS eff_delist_dt
        FROM cb_universe u
        LEFT JOIN (
            SELECT bond_id, min(trade_date) AS first_1d, max(trade_date) AS last_1d
            FROM cb_obs_1d GROUP BY bond_id
        ) d ON u.bond_id = d.bond_id
    """)

    con.execute(f"""
        CREATE TEMP TABLE cb_matrix_1d AS
        SELECT
            s.symbol,
            'cb' AS asset_type,
            c.trade_date,
            '1d' AS period,
            CASE
                WHEN s.eff_list_dt IS NOT NULL AND c.trade_date < s.eff_list_dt THEN 'not_listed'
                WHEN s.eff_delist_dt IS NOT NULL AND c.trade_date > s.eff_delist_dt THEN 'delisted'
                WHEN o.trade_date IS NOT NULL AND o.volume_gt0 AND o.amount_present THEN 'complete'
                WHEN o.trade_date IS NOT NULL AND (NOT o.amount_present) THEN 'partial'
                WHEN o.trade_date IS NOT NULL THEN 'unknown'
                ELSE 'unknown'
            END AS status,
            COALESCE(o.bar_count, 0) AS bar_count,
            1 AS expected_bars,
            COALESCE(o.volume_gt0, FALSE) AS volume_gt0,
            COALESCE(o.amount_present, FALSE) AS amount_present,
            COALESCE(o.source, 'none') AS source,
            CASE WHEN o.trade_date IS NOT NULL THEN 'raw_market' ELSE 'none' END AS provenance_class,
            CASE
                WHEN s.eff_list_dt IS NOT NULL AND c.trade_date < s.eff_list_dt THEN 'before_list_date'
                WHEN s.eff_delist_dt IS NOT NULL AND c.trade_date > s.eff_delist_dt THEN 'after_delist_date'
                WHEN o.trade_date IS NOT NULL AND o.volume_gt0 AND o.amount_present THEN 'ok'
                WHEN o.trade_date IS NOT NULL AND (NOT o.amount_present) THEN 'missing_amount'
                WHEN o.trade_date IS NOT NULL THEN 'zero_volume'
                ELSE 'missing_quote_unverified'
            END AS reason_code,
            '{UPDATED_AT}' AS updated_at
        FROM cb_span s
        CROSS JOIN cal c
        LEFT JOIN cb_obs_1d o ON s.bond_id = o.bond_id AND c.trade_date = o.trade_date
    """)

    con.execute(f"""
        CREATE TEMP TABLE cb_matrix_1m AS
        SELECT
            s.symbol,
            'cb' AS asset_type,
            c.trade_date,
            '1m' AS period,
            CASE
                WHEN s.eff_list_dt IS NOT NULL AND c.trade_date < s.eff_list_dt THEN 'not_listed'
                WHEN s.eff_delist_dt IS NOT NULL AND c.trade_date > s.eff_delist_dt THEN 'delisted'
                WHEN o.trade_date IS NOT NULL AND o.bar_count >= 235 AND o.volume_gt0 AND o.amount_present THEN 'complete'
                WHEN o.trade_date IS NOT NULL AND o.bar_count > 0 THEN 'partial'
                WHEN c.trade_date < DATE '2025-12-01' THEN 'out_of_history_range'
                ELSE 'untested'
            END AS status,
            COALESCE(o.bar_count, 0) AS bar_count,
            240 AS expected_bars,
            COALESCE(o.volume_gt0, FALSE) AS volume_gt0,
            COALESCE(o.amount_present, FALSE) AS amount_present,
            COALESCE(o.source, 'none') AS source,
            CASE WHEN o.trade_date IS NOT NULL THEN 'raw_market' ELSE 'none' END AS provenance_class,
            CASE
                WHEN s.eff_list_dt IS NOT NULL AND c.trade_date < s.eff_list_dt THEN 'before_list_date'
                WHEN s.eff_delist_dt IS NOT NULL AND c.trade_date > s.eff_delist_dt THEN 'after_delist_date'
                WHEN o.trade_date IS NOT NULL AND o.bar_count >= 235 AND o.volume_gt0 AND o.amount_present THEN 'ok'
                WHEN o.trade_date IS NOT NULL AND o.bar_count > 0 THEN 'short_minute_bars'
                WHEN c.trade_date < DATE '2025-12-01' THEN 'exceeds_qmt_broker_1y_and_tdx_1m_window'
                ELSE 'missing_local_1m'
            END AS reason_code,
            '{UPDATED_AT}' AS updated_at
        FROM cb_span s
        CROSS JOIN cal c
        LEFT JOIN cb_obs_1m o ON s.bond_id = o.bond_id AND c.trade_date = o.trade_date
    """)

    con.execute(f"""
        CREATE TEMP TABLE cb_matrix_5m AS
        SELECT
            s.symbol,
            'cb' AS asset_type,
            c.trade_date,
            '5m' AS period,
            CASE
                WHEN s.eff_list_dt IS NOT NULL AND c.trade_date < s.eff_list_dt THEN 'not_listed'
                WHEN s.eff_delist_dt IS NOT NULL AND c.trade_date > s.eff_delist_dt THEN 'delisted'
                WHEN o.trade_date IS NOT NULL AND o.bar_count >= 48 AND o.volume_gt0 AND o.amount_present THEN 'complete'
                WHEN o.trade_date IS NOT NULL AND o.bar_count > 0 THEN 'partial'
                WHEN s.eff_delist_dt IS NOT NULL AND s.eff_delist_dt < DATE '2026-10-01' THEN 'out_of_history_range'
                WHEN c.trade_date < DATE '2024-11-01' THEN 'out_of_history_range'
                ELSE 'untested'
            END AS status,
            COALESCE(o.bar_count, 0) AS bar_count,
            48 AS expected_bars,
            COALESCE(o.volume_gt0, FALSE) AS volume_gt0,
            COALESCE(o.amount_present, FALSE) AS amount_present,
            COALESCE(o.source, 'none') AS source,
            CASE WHEN o.trade_date IS NOT NULL THEN 'raw_market' ELSE 'none' END AS provenance_class,
            CASE
                WHEN s.eff_list_dt IS NOT NULL AND c.trade_date < s.eff_list_dt THEN 'before_list_date'
                WHEN s.eff_delist_dt IS NOT NULL AND c.trade_date > s.eff_delist_dt THEN 'after_delist_date'
                WHEN o.trade_date IS NOT NULL AND o.bar_count >= 48 AND o.volume_gt0 AND o.amount_present THEN 'ok'
                WHEN o.trade_date IS NOT NULL AND o.bar_count > 0 THEN 'short_5m_bars'
                WHEN s.eff_delist_dt IS NOT NULL AND s.eff_delist_dt < DATE '2026-10-01' THEN 'delisted_not_in_tdx_sup_5m'
                WHEN c.trade_date < DATE '2024-11-01' THEN 'exceeds_tdx_5m_window'
                ELSE 'missing_local_5m'
            END AS reason_code,
            '{UPDATED_AT}' AS updated_at
        FROM cb_span s
        CROSS JOIN cal c
        LEFT JOIN cb_obs_5m o ON s.bond_id = o.bond_id AND c.trade_date = o.trade_date
    """)

    con.execute(f"""
        CREATE TEMP TABLE cb_matrix_tick AS
        SELECT
            s.symbol,
            'cb' AS asset_type,
            c.trade_date,
            'tick' AS period,
            CASE
                WHEN s.eff_list_dt IS NOT NULL AND c.trade_date < s.eff_list_dt THEN 'not_listed'
                WHEN s.eff_delist_dt IS NOT NULL AND c.trade_date > s.eff_delist_dt THEN 'delisted'
                ELSE 'out_of_history_range'
            END AS status,
            0 AS bar_count,
            NULL::INTEGER AS expected_bars,
            FALSE AS volume_gt0,
            FALSE AS amount_present,
            'none' AS source,
            'none' AS provenance_class,
            CASE
                WHEN s.eff_list_dt IS NOT NULL AND c.trade_date < s.eff_list_dt THEN 'before_list_date'
                WHEN s.eff_delist_dt IS NOT NULL AND c.trade_date > s.eff_delist_dt THEN 'after_delist_date'
                ELSE 'exceeds_qmt_broker_1m_tick_window_no_study_l1_book'
            END AS reason_code,
            '{UPDATED_AT}' AS updated_at
        FROM cb_span s
        CROSS JOIN cal c
    """)

    # Union all and write sorted ZSTD parquet
    out_parquet = str(OUT_DIR / "coverage_matrix_v0.parquet").replace("\\", "/")
    print("Writing coverage_matrix_v0.parquet...")
    con.execute(f"""
        COPY (
            SELECT * FROM stock_matrix_1m
            UNION ALL SELECT * FROM cb_matrix_1d
            UNION ALL SELECT * FROM cb_matrix_1m
            UNION ALL SELECT * FROM cb_matrix_5m
            UNION ALL SELECT * FROM cb_matrix_tick
            ORDER BY asset_type, period, symbol, trade_date
        ) TO '{out_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000)
    """)

    # Hard assertion on holdout cutoff
    max_dt, total_rows = con.execute(
        f"SELECT max(trade_date), count(*) FROM read_parquet('{out_parquet}')"
    ).fetchone()
    assert str(max_dt) < CUTOFF, f"HOLDOUT VIOLATION: max_dt={max_dt}"
    size_mb = (OUT_DIR / "coverage_matrix_v0.parquet").stat().st_size / (1024 * 1024)
    print(f"Wrote {out_parquet}: {total_rows:,} rows, {size_mb:.2f} MiB, max_date={max_dt}")

    # Summary rollup by asset_type x period x status
    summary_df = con.execute(f"""
        SELECT
            asset_type, period, status,
            count(*) AS cells,
            count(DISTINCT symbol) AS symbols
        FROM read_parquet('{out_parquet}')
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 4 DESC
    """).df()
    summary_df.to_csv(OUT_DIR / "coverage_summary_v0.csv", index=False, encoding="utf-8-sig")

    by_year_df = con.execute(f"""
        SELECT
            asset_type, period, extract(year FROM trade_date)::INTEGER AS year, status,
            count(*) AS cells
        FROM read_parquet('{out_parquet}')
        GROUP BY 1, 2, 3, 4
        ORDER BY 1, 2, 3, 5 DESC
    """).df()
    by_year_df.to_csv(OUT_DIR / "coverage_summary_by_year_v0.csv", index=False, encoding="utf-8-sig")

    meta = {
        "updated_at": UPDATED_AT,
        "holdout_cutoff": CUTOFF,
        "max_trade_date_verified": str(max_dt),
        "total_cells": int(total_rows),
        "file_size_mib": round(size_mb, 2),
        "calendar_days": int(cal_cnt),
        "stock_symbols": int(con.execute("SELECT count(*) FROM stock_span").fetchone()[0]),
        "cb_symbols": int(cb_n),
    }
    (OUT_DIR / "coverage_summary_v0.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== COVERAGE SUMMARY v0 ===")
    print(summary_df.to_string())


if __name__ == "__main__":
    main()

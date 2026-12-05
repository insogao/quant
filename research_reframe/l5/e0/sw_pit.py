"""Point-in-time Shenwan Level-1 industry ETL from official StockClassifyUse_stock.xls.

Pure-Python OLE2 / BIFF8 reader (zero extra dependencies beyond stdlib + polars)
so it runs cleanly in the existing D:\\quant\\.venv environment.

Hard rules:
- Point-in-time lookup uses strictly `start_date <= date` (join_asof backward).
- Days with no classification interval on or before `date` remain NULL (missing).
- Never backfill from future intervals or current snapshots.
"""
from __future__ import annotations

import datetime as dt
import struct
from pathlib import Path
from typing import Any

import polars as pl

from ...dataset import OUT

DEFAULT_XLS = OUT / "data_gap" / "samples" / "StockClassifyUse_stock.xls"
DEFAULT_PARQUET = OUT / "data" / "sw_industry_pit.parquet"
HOLDOUT_START = dt.date(2026, 10, 1)


# ---------------------------------------------------------------------------
# Minimal pure-Python OLE2 Compound Document + BIFF8 (.xls) reader
# ---------------------------------------------------------------------------

def _extract_ole2_workbook(data: bytes) -> bytes:
    """Extract the 'Workbook' or 'Book' stream from an OLE2 Compound Binary File."""
    if data[:8] != b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise ValueError("Not a valid OLE2 Compound Binary (.xls) file")

    sector_shift = struct.unpack_from("<H", data, 30)[0]
    mini_sector_shift = struct.unpack_from("<H", data, 32)[0]
    sector_size = 1 << sector_shift
    mini_sector_size = 1 << mini_sector_shift

    num_fat_sectors = struct.unpack_from("<I", data, 44)[0]
    first_dir_sector = struct.unpack_from("<I", data, 48)[0]
    mini_cutoff = struct.unpack_from("<I", data, 56)[0]
    first_minifat_sector = struct.unpack_from("<I", data, 60)[0]
    num_minifat_sectors = struct.unpack_from("<I", data, 64)[0]
    first_difat_sector = struct.unpack_from("<I", data, 68)[0]
    num_difat_sectors = struct.unpack_from("<I", data, 72)[0]

    def read_sector(sec_id: int) -> bytes:
        off = (sec_id + 1) * sector_size
        return data[off : off + sector_size]

    # Collect FAT sector IDs from header DIFAT (109 entries) + extra DIFAT chain
    fat_sids: list[int] = [
        sid
        for sid in struct.unpack_from("<109I", data, 76)
        if sid < 0xFFFFFFFC
    ]
    difat_sid = first_difat_sector
    for _ in range(num_difat_sectors):
        if difat_sid >= 0xFFFFFFFC:
            break
        sec = read_sector(difat_sid)
        entries_per = sector_size // 4 - 1
        vals = struct.unpack_from(f"<{entries_per + 1}I", sec, 0)
        fat_sids.extend(sid for sid in vals[:-1] if sid < 0xFFFFFFFC)
        difat_sid = vals[-1]
    fat_sids = fat_sids[:num_fat_sectors]

    # Build FAT table
    fat: list[int] = []
    entries_per_sec = sector_size // 4
    for sid in fat_sids:
        fat.extend(struct.unpack_from(f"<{entries_per_sec}I", read_sector(sid), 0))

    def read_chain(start_sid: int, size: int | None = None) -> bytes:
        chunks: list[bytes] = []
        sid = start_sid
        seen: set[int] = set()
        while sid < 0xFFFFFFFC:
            if sid in seen:
                raise ValueError(f"Cycle detected in OLE2 FAT chain at sector {sid}")
            seen.add(sid)
            chunks.append(read_sector(sid))
            sid = fat[sid]
        raw = b"".join(chunks)
        return raw if size is None else raw[:size]

    dir_bytes = read_chain(first_dir_sector)
    # Parse directory entries (128 bytes each)
    root_start = None
    root_size = 0
    wb_entry = None
    for off in range(0, len(dir_bytes), 128):
        entry = dir_bytes[off : off + 128]
        if len(entry) < 128:
            break
        name_len = struct.unpack_from("<H", entry, 64)[0]
        obj_type = entry[66]
        if obj_type == 0 or name_len < 2:
            continue
        name = entry[: name_len - 2].decode("utf-16-le", errors="ignore")
        start_sec = struct.unpack_from("<I", entry, 116)[0]
        stream_size = struct.unpack_from("<Q", entry, 120)[0] & 0xFFFFFFFF
        if obj_type == 5:  # Root Entry
            root_start = start_sec
            root_size = stream_size
        elif name.lower() in ("workbook", "book"):
            wb_entry = (start_sec, stream_size)

    if wb_entry is None:
        raise ValueError("No Workbook/Book stream found in OLE2 file")

    start_sec, stream_size = wb_entry
    if stream_size >= mini_cutoff:
        return read_chain(start_sec, stream_size)

    # Mini-stream fallback (small workbooks)
    if root_start is None:
        raise ValueError("Missing Root Entry for mini-stream")
    mini_stream = read_chain(root_start, root_size)
    minifat_bytes = read_chain(first_minifat_sector)[: num_minifat_sectors * sector_size]
    minifat = struct.unpack(f"<{len(minifat_bytes) // 4}I", minifat_bytes)
    chunks = []
    sid = start_sec
    while sid < 0xFFFFFFFC:
        off = sid * mini_sector_size
        chunks.append(mini_stream[off : off + mini_sector_size])
        sid = minifat[sid]
    return b"".join(chunks)[:stream_size]


def _decode_rk(rk: int) -> float | int:
    """Decode an Excel BIFF8 4-byte RK numeric value."""
    if rk & 0x02:
        val: float | int = struct.unpack("<i", struct.pack("<I", rk & 0xFFFFFFFC))[0] >> 2
    else:
        val = struct.unpack("<d", b"\x00\x00\x00\x00" + struct.pack("<I", rk & 0xFFFFFFFC))[0]
    if rk & 0x01:
        val = val / 100.0
    return val


def _parse_sst(records: list[bytes]) -> list[str]:
    """Parse BIFF8 SST record plus any immediately following CONTINUE records."""
    # Concatenate into (chunk, boundary) awareness because strings split across CONTINUE
    # carry a 1-byte encoding flag at the start of the continuation chunk.
    idx = 0
    pos = 8  # skip cstTotal (4) and cstUnique (4)
    total_unique = struct.unpack_from("<I", records[0], 4)[0]

    def read_bytes(n: int) -> bytes:
        nonlocal idx, pos
        out = bytearray()
        while len(out) < n:
            avail = len(records[idx]) - pos
            if avail == 0:
                idx += 1
                pos = 0
                continue
            take = min(n - len(out), avail)
            out.extend(records[idx][pos : pos + take])
            pos += take
        return bytes(out)

    strings: list[str] = []
    for _ in range(total_unique):
        if pos == len(records[idx]):
            idx += 1
            pos = 0
        cch = struct.unpack("<H", read_bytes(2))[0]
        flags = read_bytes(1)[0]
        is_utf16 = bool(flags & 0x01)
        has_ext = bool(flags & 0x04)
        has_rt = bool(flags & 0x08)
        rt_runs = struct.unpack("<H", read_bytes(2))[0] if has_rt else 0
        ext_len = struct.unpack("<I", read_bytes(4))[0] if has_ext else 0

        chars_left = cch
        parts: list[str] = []
        while chars_left > 0:
            if pos == len(records[idx]):
                idx += 1
                pos = 0
                # Continuation of string characters begins with a 1-byte compression flag
                is_utf16 = bool(records[idx][pos] & 0x01)
                pos += 1
            avail_bytes = len(records[idx]) - pos
            if is_utf16:
                take_chars = min(chars_left, avail_bytes // 2)
                raw = records[idx][pos : pos + take_chars * 2]
                pos += take_chars * 2
                parts.append(raw.decode("utf-16-le"))
            else:
                take_chars = min(chars_left, avail_bytes)
                raw = records[idx][pos : pos + take_chars]
                pos += take_chars
                parts.append(raw.decode("latin-1"))
            chars_left -= take_chars
        if rt_runs:
            read_bytes(rt_runs * 4)
        if ext_len:
            read_bytes(ext_len)
        strings.append("".join(parts))
    return strings


def _iter_biff_records(stream: bytes):
    pos = 0
    n = len(stream)
    while pos + 4 <= n:
        rec_id, rec_len = struct.unpack_from("<HH", stream, pos)
        pos += 4
        payload = stream[pos : pos + rec_len]
        pos += rec_len
        yield rec_id, payload


def _excel_serial_to_datetime(serial: float, date1904: bool = False) -> dt.datetime:
    """Convert Excel serial date number to naive datetime (matching xlrd/pandas)."""
    if date1904:
        base = dt.datetime(1904, 1, 1)
        days = serial
    else:
        # Excel 1900 leap-year bug: serial 60 is fictitious 1900-02-29
        base = dt.datetime(1899, 12, 30) if serial >= 60 else dt.datetime(1899, 12, 31)
        days = serial
    whole_days = int(days)
    frac = days - whole_days
    seconds = int(round(frac * 86400))
    return base + dt.timedelta(days=whole_days, seconds=seconds)


def _is_date_format_code(fmt_id: int, custom_fmts: dict[int, str]) -> bool:
    if (14 <= fmt_id <= 22) or (45 <= fmt_id <= 47):
        return True
    fmt = custom_fmts.get(fmt_id, "").lower()
    if not fmt:
        return False
    # Strip quoted literals and bracket tags like [$-409]
    cleaned = []
    in_q = False
    in_b = False
    for ch in fmt:
        if ch == '"':
            in_q = not in_q
        elif not in_q and ch == "[":
            in_b = True
        elif not in_q and ch == "]":
            in_b = False
        elif not in_q and not in_b:
            cleaned.append(ch)
    s = "".join(cleaned)
    return any(tok in s for tok in ("yy", "mm", "dd", "hh"))


def read_xls_first_sheet(path: Path | str) -> list[list[Any]]:
    """Read the first worksheet of a BIFF8 .xls file into a list of row lists."""
    stream = _extract_ole2_workbook(Path(path).read_bytes())

    # Pass 1: Workbook globals (DATE1904, FORMAT, XF, SST, BOUNDSHEET)
    date1904 = False
    custom_fmts: dict[int, str] = {}
    xf_fmt_ids: list[int] = []
    sst: list[str] = []
    sheet_offsets: list[int] = []

    recs = list(_iter_biff_records(stream))
    i = 0
    while i < len(recs):
        rid, payload = recs[i]
        if rid == 0x000A:  # EOF of workbook globals
            break
        elif rid == 0x0022:  # DATEMODE
            date1904 = struct.unpack_from("<H", payload, 0)[0] == 1
        elif rid == 0x041E:  # FORMAT
            fmt_id, cch = struct.unpack_from("<HH", payload, 0)
            flags = payload[4]
            if flags & 0x01:
                fmt_str = payload[5 : 5 + cch * 2].decode("utf-16-le", errors="ignore")
            else:
                fmt_str = payload[5 : 5 + cch].decode("latin-1", errors="ignore")
            custom_fmts[fmt_id] = fmt_str
        elif rid == 0x00E0:  # XF
            xf_fmt_ids.append(struct.unpack_from("<H", payload, 2)[0])
        elif rid == 0x0085:  # BOUNDSHEET
            sheet_offsets.append(struct.unpack_from("<I", payload, 0)[0])
        elif rid == 0x00FC:  # SST
            sst_chunks = [payload]
            while i + 1 < len(recs) and recs[i + 1][0] == 0x003C:  # CONTINUE
                i += 1
                sst_chunks.append(recs[i][1])
            sst = _parse_sst(sst_chunks)
        i += 1

    if not sheet_offsets:
        raise ValueError("No worksheet found in BIFF8 workbook")

    # Pass 2: First worksheet
    cells: dict[tuple[int, int], Any] = {}
    max_row = -1
    max_col = -1
    pos = sheet_offsets[0]
    n = len(stream)
    while pos + 4 <= n:
        rid, rlen = struct.unpack_from("<HH", stream, pos)
        pos += 4
        payload = stream[pos : pos + rlen]
        pos += rlen
        if rid == 0x000A:  # EOF
            break
        elif rid == 0x00FD:  # LABELSST
            r, c, _xf, sst_idx = struct.unpack_from("<HHHI", payload, 0)
            cells[(r, c)] = sst[sst_idx]
            if r > max_row: max_row = r
            if c > max_col: max_col = c
        elif rid == 0x0204:  # LABEL
            r, c, _xf, cch = struct.unpack_from("<HHHH", payload, 0)
            flags = payload[8]
            val = (
                payload[9 : 9 + cch * 2].decode("utf-16-le")
                if (flags & 0x01)
                else payload[9 : 9 + cch].decode("latin-1")
            )
            cells[(r, c)] = val
            if r > max_row: max_row = r
            if c > max_col: max_col = c
        elif rid == 0x0203:  # NUMBER
            r, c, xf, val = struct.unpack_from("<HHHd", payload, 0)
            fmt_id = xf_fmt_ids[xf] if xf < len(xf_fmt_ids) else 0
            if _is_date_format_code(fmt_id, custom_fmts):
                val = _excel_serial_to_datetime(val, date1904)
            cells[(r, c)] = val
            if r > max_row: max_row = r
            if c > max_col: max_col = c
        elif rid == 0x027E:  # RK
            r, c, xf, rk = struct.unpack_from("<HHHI", payload, 0)
            val = _decode_rk(rk)
            fmt_id = xf_fmt_ids[xf] if xf < len(xf_fmt_ids) else 0
            if _is_date_format_code(fmt_id, custom_fmts):
                val = _excel_serial_to_datetime(float(val), date1904)
            cells[(r, c)] = val
            if r > max_row: max_row = r
            if c > max_col: max_col = c
        elif rid == 0x00BD:  # MULRK
            r, c_first = struct.unpack_from("<HH", payload, 0)
            c_last = struct.unpack_from("<H", payload, len(payload) - 2)[0]
            off = 4
            for c in range(c_first, c_last + 1):
                xf, rk = struct.unpack_from("<HI", payload, off)
                off += 6
                val = _decode_rk(rk)
                fmt_id = xf_fmt_ids[xf] if xf < len(xf_fmt_ids) else 0
                if _is_date_format_code(fmt_id, custom_fmts):
                    val = _excel_serial_to_datetime(float(val), date1904)
                cells[(r, c)] = val
            if r > max_row: max_row = r
            if c_last > max_col: max_col = c_last

    rows: list[list[Any]] = []
    for r in range(max_row + 1):
        rows.append([cells.get((r, c)) for c in range(max_col + 1)])
    return rows


# ---------------------------------------------------------------------------
# Shenwan symbol mapping & ETL
# ---------------------------------------------------------------------------

def code_to_panel_symbol(code: str) -> str | None:
    """Map 6-digit A-share code to panel.parquet symbol format (.XSHG/.XSHE/.XBSE)."""
    c = str(code).strip()
    if c.endswith(".0"):
        c = c[:-2]
    c = c.zfill(6)
    if len(c) != 6 or not c.isdigit():
        return None
    # Exclude B-shares (200xxx SZ, 900xxx SH)
    if c.startswith("200") or c.startswith("900"):
        return None
    if c.startswith("6"):
        return f"{c}.XSHG"
    if c.startswith(("0", "3")):
        return f"{c}.XSHE"
    if c.startswith(("92", "43", "83", "87", "82")):
        return f"{c}.XBSE"
    return None


def _parse_date(val: Any) -> dt.date | None:
    if val is None:
        return None
    if isinstance(val, dt.datetime):
        return val.date()
    if isinstance(val, dt.date):
        return val
    s = str(val).strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y/%m/%d", "%Y%m%d"):
        try:
            return dt.datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _parse_datetime_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, dt.datetime):
        return val.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(val, dt.date):
        return val.strftime("%Y-%m-%d 00:00:00")
    s = str(val).strip()
    return s or None


def parse_sw_xls(xls_path: Path | str = DEFAULT_XLS) -> pl.DataFrame:
    """Parse StockClassifyUse_stock.xls into a clean point-in-time interval table."""
    raw_rows = read_xls_first_sheet(xls_path)
    if len(raw_rows) < 2:
        raise RuntimeError(f"Empty Shenwan XLS: {xls_path}")
    header = [str(h).strip() if h is not None else "" for h in raw_rows[0]]
    col_idx = {name: idx for idx, name in enumerate(header)}
    required = ["股票代码", "计入日期", "行业代码", "更新日期"]
    for req in required:
        if req not in col_idx:
            raise ValueError(f"Missing required column {req!r} in {header}")

    i_code = col_idx["股票代码"]
    i_start = col_idx["计入日期"]
    i_ind = col_idx["行业代码"]
    i_upd = col_idx["更新日期"]

    records: list[dict[str, Any]] = []
    for row in raw_rows[1:]:
        raw_code = row[i_code]
        raw_start = row[i_start]
        raw_ind = row[i_ind]
        raw_upd = row[i_upd]
        if raw_code is None or raw_start is None or raw_ind is None:
            continue
        code_s = str(int(raw_code)).zfill(6) if isinstance(raw_code, (int, float)) else str(raw_code).strip().zfill(6)
        ind_s = str(int(raw_ind)).zfill(6) if isinstance(raw_ind, (int, float)) else str(raw_ind).strip()
        start_d = _parse_date(raw_start)
        if start_d is None or len(ind_s) != 6 or not ind_s.isdigit():
            continue
        sym = code_to_panel_symbol(code_s)
        if sym is None:
            continue
        records.append(
            {
                "symbol": sym,
                "code": code_s,
                "start_date": start_d,
                "sw_l1": ind_s[:2] + "0000",
                "sw_l2": ind_s[:4] + "00",
                "sw_l3": ind_s,
                "update_time": _parse_datetime_str(raw_upd),
            }
        )

    df = pl.DataFrame(
        records,
        schema={
            "symbol": pl.Utf8,
            "code": pl.Utf8,
            "start_date": pl.Date,
            "sw_l1": pl.Utf8,
            "sw_l2": pl.Utf8,
            "sw_l3": pl.Utf8,
            "update_time": pl.Utf8,
        },
    )
    # Deterministic deduplication if a stock has multiple entries on the same start_date:
    # sort by (symbol, start_date, update_time, sw_l3) and keep the last record.
    df = (
        df.sort(["symbol", "start_date", "update_time", "sw_l3"], nulls_last=False)
        .unique(subset=["symbol", "start_date"], keep="last", maintain_order=True)
        .sort(["symbol", "start_date"])
    )
    return df


def build_sw_pit_parquet(
    xls_path: Path | str = DEFAULT_XLS,
    out_path: Path | str = DEFAULT_PARQUET,
) -> pl.DataFrame:
    """ETL StockClassifyUse_stock.xls into point-in-time Shenwan industry parquet."""
    df = parse_sw_xls(xls_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out, compression="zstd")
    return df


def attach_sw_l1_pit(
    panel_keys: pl.DataFrame,
    sw_intervals: pl.DataFrame | None = None,
    parquet_path: Path | str = DEFAULT_PARQUET,
) -> pl.DataFrame:
    """Attach point-in-time Shenwan Level-1 industry to (symbol, date) rows.

    Strictly causal: for each (symbol, date), matches the latest interval with
    `start_date <= date`. Rows with no interval on or before `date` get NULL
    (missing) — never backfilled from future intervals or current snapshots.

    Preserves the exact row order of `panel_keys`.
    """
    if sw_intervals is None:
        sw_intervals = pl.read_parquet(parquet_path)

    intervals = (
        sw_intervals.select("symbol", "start_date", "sw_l1")
        .sort(["symbol", "start_date"])
        .unique(subset=["symbol", "start_date"], keep="last", maintain_order=True)
        .sort(["symbol", "start_date"])
    )
    # Polars join_asof requires sorted left & right on join key within groups.
    # Add row index to restore exact input order after join_asof.
    left = (
        panel_keys.select("symbol", "date")
        .with_row_index("_row_idx")
        .sort(["symbol", "date"])
    )
    joined = left.join_asof(
        intervals,
        left_on="date",
        right_on="start_date",
        by="symbol",
        strategy="backward",
        check_sortedness=False,
    )
    # Explicit causality safety guard: matched start_date must never exceed date
    bad = joined.filter(
        pl.col("start_date").is_not_null() & (pl.col("start_date") > pl.col("date"))
    ).height
    if bad > 0:
        raise RuntimeError(f"Look-ahead violation in attach_sw_l1_pit: {bad} rows")

    return joined.sort("_row_idx").select("symbol", "date", "sw_l1")


if __name__ == "__main__":
    df = build_sw_pit_parquet()
    print(f"Wrote {len(df)} intervals ({df['symbol'].n_unique()} symbols, {df['sw_l1'].n_unique()} L1 industries) to {DEFAULT_PARQUET}")

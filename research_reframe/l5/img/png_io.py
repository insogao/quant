"""Minimal stdlib-only 8-bit grayscale PNG writer/reader for visual sample inspection."""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def save_grayscale_png(path: Path | str, img: np.ndarray, scale: int = 1) -> Path:
    """Save a 2D array in [0, 1] float or [0, 255] uint8 as an 8-bit grayscale PNG.

    Optional integer `scale` upsamples via nearest-neighbor for easier visual inspection
    without blurring pixels.
    """
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {arr.shape}")
    if arr.dtype == np.uint8:
        u8 = arr
    else:
        u8 = np.clip(np.rint(np.nan_to_num(arr, nan=0.0) * 255.0), 0, 255).astype(np.uint8)
    if scale > 1:
        u8 = np.repeat(np.repeat(u8, scale, axis=0), scale, axis=1)

    height, width = u8.shape
    raw_rows = b"".join(b"\x00" + u8[r].tobytes() for r in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _png_chunk(b"IEND", b"")
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(png_bytes)
    return out


def read_grayscale_png(path: Path | str) -> np.ndarray:
    """Read back an 8-bit grayscale PNG written by `save_grayscale_png`."""
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG signature")
    pos = 8
    width = height = 0
    idat_parts: list[bytes] = []
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        cdata = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", cdata)
            if bit_depth != 8 or color_type != 0:
                raise ValueError(f"Unsupported PNG format: depth={bit_depth}, color={color_type}")
        elif ctype == b"IDAT":
            idat_parts.append(cdata)
        elif ctype == b"IEND":
            break
    raw = zlib.decompress(b"".join(idat_parts))
    stride = 1 + width
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(height, stride)
    if not np.all(rows[:, 0] == 0):
        raise ValueError("Only filter type 0 is supported")
    return rows[:, 1:].copy()

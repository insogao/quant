"""Generate visual sample PNGs for I5, I20, I60 into research_reframe/l5/img/samples/."""
from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "3")

import json

import numpy as np
import torch

from .config import MAX_ALLOWED_DATE, SAMPLES_DIR, WINDOW_ORDER, WINDOW_SPECS
from .data import load_dense_panel
from .png_io import save_grayscale_png
from .renderer import GPUPanelRenderer


def generate_samples() -> list[dict]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    panel = load_dense_panel(MAX_ALLOWED_DATE)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Pick diverse real stock-day examples strictly <= 2024-12-31:
    # 1) Normal active liquid stock (e.g., 000001.XSHE on a mid-2024 date)
    # 2) Stock with a halted/blank gap inside the window (80% <= valid < 100%)
    # 3) Stock with 一字板 (limit-locked flat bar) inside the window
    manifest: list[dict] = []

    for w_name in WINDOW_ORDER:
        spec = WINDOW_SPECS[w_name]
        renderer = GPUPanelRenderer(panel, spec, device=device)

        # Search on anchor days in 2023-2024 (strictly <= MAX_ALLOWED_DATE)
        d_normal = min(panel.n_days - 20, 1050)
        s_normal = panel.symbol_to_idx.get("000001.XSHE", 0)

        # Find a sample with 1-2 missing/halted days inside [d - W + 1, d]
        cs_val = np.cumsum(panel.valid.astype(np.int32), axis=1)
        win_cnt = cs_val[:, d_normal] - cs_val[:, d_normal - spec.window]
        gap_candidates = np.flatnonzero((win_cnt >= spec.min_valid_days) & (win_cnt < spec.window))
        s_gap = int(gap_candidates[0]) if len(gap_candidates) else s_normal

        # Find a sample with at least one 一字板 day inside [d - W + 1, d]
        cs_yz = np.cumsum(panel.is_yizi.astype(np.int32), axis=1)
        yz_cnt = cs_yz[:, d_normal] - cs_yz[:, d_normal - spec.window]
        yz_candidates = np.flatnonzero((win_cnt >= spec.min_valid_days) & (yz_cnt >= 1))
        s_yizi = int(yz_candidates[0]) if len(yz_candidates) else s_normal

        cases = [
            ("normal", s_normal, d_normal),
            ("with_gap", s_gap, d_normal),
            ("with_yizi", s_yizi, d_normal),
        ]
        s_t = torch.tensor([c[1] for c in cases], dtype=torch.long)
        d_t = torch.tensor([c[2] for c in cases], dtype=torch.long)
        imgs, oks, flags = renderer.render_batch(s_t, d_t, nan_invalid=True)

        for idx, (tag, si, di) in enumerate(cases):
            sym = panel.symbols[si]
            date_str = panel.dates[di].isoformat()
            arr = imgs[idx, 0].cpu().numpy()
            out_native = SAMPLES_DIR / f"{w_name}_{tag}_{sym}_{date_str}.png"
            out_scaled = SAMPLES_DIR / f"{w_name}_{tag}_{sym}_{date_str}_x3.png"
            save_grayscale_png(out_native, arr, scale=1)
            save_grayscale_png(out_scaled, arr, scale=3)
            manifest.append(
                dict(
                    window=w_name,
                    tag=tag,
                    symbol=sym,
                    date=date_str,
                    shape=list(arr.shape),
                    valid_sample=bool(oks[idx].item()),
                    valid_days=int(panel.valid[si, di - spec.window + 1 : di + 1].sum()),
                    yizi_days=int(flags["window_yizi_count"][idx].item()),
                    native_png=str(out_native),
                    scaled_png=str(out_scaled),
                )
            )

    (SAMPLES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(manifest)} sample pairs in {SAMPLES_DIR}")
    for row in manifest:
        print(
            f"  {row['window']:<3s} {row['tag']:<10s} {row['symbol']} {row['date']} "
            f"shape={row['shape']} valid={row['valid_days']}/{WINDOW_SPECS[row['window']].window} "
            f"yizi={row['yizi_days']}"
        )
    return manifest


if __name__ == "__main__":
    generate_samples()

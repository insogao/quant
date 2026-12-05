"""Vectorized GPU candlestick image renderer & 1D-CNN normalized sequence extractor (v1.1).

Follows L5_IMG_PREREG_v1.1.md §3 verbatim:
- Windows: I5 (32x15), I20 (64x60), I60 (96x180), all 3 px/day.
- Causally adjusted OHLC (raw * as-of hfq_factor; missing factor -> invalid/blank).
- Any `suspect_action` inside the window -> entire sample marked invalid (NaN).
- Valid days < 80% -> entire sample marked invalid (NaN).
- Halted / zero-turnover days -> left blank (no price bar, no amount bar, no MA bridging).
- Bottom 1/5 height = turnover (`amount`, 成交额), clipped at in-window 99th percentile
  and scaled to [0, 1] (`min(a, q99) / q99`) so limit-opening spikes do not flatten other bars.
- Limit-locked flat bars (一字板) rendered normally with separate per-day & per-sample flags.
- 1D-CNN control (I20): exact same in-window normalized `[B, 6, W]` (O, H, L, C, MA, amount).
"""
from __future__ import annotations

import numpy as np
import torch

from .config import WindowSpec
from .data import DensePanel


def _normalize_amount_p99(amount: torch.Tensor, valid_b: torch.Tensor) -> torch.Tensor:
    """Normalize valid turnover to [0, 1] using in-window 99th percentile cap (`min(a, q99)/q99`)."""
    bsz, win = amount.shape
    dev = amount.device
    a_pos = torch.where(valid_b, amount.clamp_min(0.0), torch.zeros_like(amount))
    n_valid = valid_b.sum(dim=1).clamp_min(1)  # [B]

    a_for_sort = torch.where(valid_b, a_pos, torch.tensor(-1.0, device=dev, dtype=torch.float32))
    a_desc, _ = torch.sort(a_for_sort, dim=1, descending=True)

    pos_desc = 0.01 * (n_valid.to(torch.float32) - 1.0)
    idx_lo = torch.floor(pos_desc).to(torch.long).clamp(0, win - 1)
    idx_hi = torch.ceil(pos_desc).to(torch.long).clamp(0, win - 1)
    frac = (pos_desc - idx_lo.to(torch.float32)).clamp(0.0, 1.0)

    v_lo = a_desc.gather(1, idx_lo[:, None]).squeeze(1).clamp_min(0.0)
    v_hi = a_desc.gather(1, idx_hi[:, None]).squeeze(1).clamp_min(0.0)
    q99 = v_lo + frac * (v_hi - v_lo)  # [B]

    has_amt = valid_b & (q99[:, None] > 0.0) & (a_pos > 0.0)
    return torch.where(
        has_amt,
        (a_pos / q99[:, None].clamp_min(1e-12)).clamp(0.0, 1.0),
        torch.zeros_like(a_pos),
    )


def _window_price_bounds(
    high_p: torch.Tensor,
    low_p: torch.Tensor,
    ma: torch.Tensor,
    valid_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute in-window `(p_min, p_max, ma_valid)` over valid days (including finite MA)."""
    dev = high_p.device
    ma_valid = valid_b & torch.isfinite(ma)
    neg_inf = torch.tensor(-float("inf"), device=dev, dtype=torch.float32)
    pos_inf = torch.tensor(float("inf"), device=dev, dtype=torch.float32)

    hi_max = torch.where(valid_b, high_p, neg_inf).amax(dim=1)
    ma_max = torch.where(ma_valid, ma, neg_inf).amax(dim=1)
    p_max = torch.maximum(hi_max, ma_max)

    lo_min = torch.where(valid_b, low_p, pos_inf).amin(dim=1)
    ma_min = torch.where(ma_valid, ma, pos_inf).amin(dim=1)
    p_min = torch.minimum(lo_min, ma_min)
    return p_min, p_max, ma_valid


def render_windows(
    open_p: torch.Tensor,
    high_p: torch.Tensor,
    low_p: torch.Tensor,
    close_p: torch.Tensor,
    amount: torch.Tensor,
    ma: torch.Tensor,
    valid: torch.Tensor,
    spec: WindowSpec,
    suspect: torch.Tensor | None = None,
    yizi_dir: torch.Tensor | None = None,
    nan_invalid: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Vectorized GPU/CPU rendering of a batch of OHLC+amount+MA windows."""
    bsz, win = open_p.shape
    if win != spec.window:
        raise ValueError(f"Expected window length {spec.window}, got {win}")
    if spec.px_per_day != 3:
        raise ValueError(f"Expected 3 px/day JKX layout, got {spec.px_per_day}")

    dev = open_p.device
    h_px = spec.height
    w_px = spec.width
    price_h = spec.price_height
    vol_h = spec.vol_height
    vol_start = spec.vol_start_row

    valid_b = valid.to(torch.bool)
    n_valid = valid_b.sum(dim=1)
    has_suspect = suspect.to(torch.bool).any(dim=1) if suspect is not None else torch.zeros(bsz, device=dev, dtype=torch.bool)
    sample_valid = (n_valid >= spec.min_valid_days) & (~has_suspect)

    # Identify 一字板 (limit-locked flat bars)
    day_is_yizi = valid_b & (high_p == low_p)
    if yizi_dir is not None:
        day_yizi_dir = torch.where(day_is_yizi, yizi_dir.to(torch.int8), torch.zeros_like(yizi_dir, dtype=torch.int8))
    else:
        day_yizi_dir = day_is_yizi.to(torch.int8)

    p_min, p_max, ma_valid = _window_price_bounds(high_p, low_p, ma, valid_b)

    span = p_max - p_min
    non_flat = (span > 1e-12) & sample_valid
    window_all_flat = (~non_flat) & sample_valid
    safe_span = torch.where(non_flat, span, torch.ones_like(span))
    scale_p = float(price_h - 1)
    mid_row = float(price_h // 2)

    def _to_row(p: torch.Tensor) -> torch.Tensor:
        raw = torch.where(
            non_flat[:, None],
            torch.round((p_max[:, None] - p) / safe_span[:, None] * scale_p),
            torch.full_like(p, mid_row),
        )
        return raw.clamp(0.0, scale_p).to(torch.long)

    r_o = _to_row(open_p)
    r_h = _to_row(high_p)
    r_l = _to_row(low_p)
    r_c = _to_row(close_p)
    r_ma = _to_row(torch.where(ma_valid, ma, p_min[:, None]))
    r_h_top = torch.minimum(r_h, r_l)
    r_l_bot = torch.maximum(r_h, r_l)

    rows_p = torch.arange(price_h, device=dev, dtype=torch.long)[None, :, None]
    rows_v = torch.arange(vol_h, device=dev, dtype=torch.long)[None, :, None]

    hl_mask = valid_b[:, None, :] & (rows_p >= r_h_top[:, None, :]) & (rows_p <= r_l_bot[:, None, :])

    # Turnover bars in bottom 1/5 (normalized + 99th-percentile clipped)
    a_norm = _normalize_amount_p99(amount, valid_b)
    h_v = torch.where(
        a_norm > 0.0,
        torch.round(a_norm * float(vol_h)).clamp(1.0, float(vol_h)),
        torch.zeros_like(a_norm),
    ).to(torch.long)
    amt_mask = (h_v[:, None, :] > 0) & (rows_v >= (vol_h - h_v[:, None, :]))

    open_mask = valid_b[:, None, :] & (rows_p == r_o[:, None, :])
    close_mask = valid_b[:, None, :] & (rows_p == r_c[:, None, :])
    ma_center = ma_valid[:, None, :] & (rows_p == r_ma[:, None, :])

    left_col = open_mask.to(torch.float32)
    mid_col = torch.maximum(hl_mask.to(torch.float32), ma_center.to(torch.float32))
    right_col = close_mask.to(torch.float32)

    # Connect MA across adjacent valid days ONLY (never interpolate across missing days)
    if win > 1:
        pair_valid = ma_valid[:, :-1] & ma_valid[:, 1:]
        r_ma_f = r_ma.to(torch.float32)
        r_m1 = torch.round((2.0 * r_ma_f[:, :-1] + r_ma_f[:, 1:]) / 3.0).to(torch.long)
        r_m2 = torch.round((r_ma_f[:, :-1] + 2.0 * r_ma_f[:, 1:]) / 3.0).to(torch.long)

        ma_m1 = pair_valid[:, None, :] & (rows_p == r_m1[:, None, :])
        ma_m2 = pair_valid[:, None, :] & (rows_p == r_m2[:, None, :])

        right_col[:, :, :-1] = torch.maximum(right_col[:, :, :-1], ma_m1.to(torch.float32))
        left_col[:, :, 1:] = torch.maximum(left_col[:, :, 1:], ma_m2.to(torch.float32))

    img = torch.zeros((bsz, h_px, w_px), device=dev, dtype=torch.float32)
    img[:, :price_h, 0::3] = left_col
    img[:, :price_h, 1::3] = mid_col
    img[:, :price_h, 2::3] = right_col
    img[:, vol_start:, 1::3] = amt_mask.to(torch.float32)

    if nan_invalid and not bool(sample_valid.all()):
        img = torch.where(sample_valid[:, None, None], img, torch.tensor(float("nan"), device=dev))

    flags = dict(
        day_is_yizi=day_is_yizi,
        day_yizi_dir=day_yizi_dir,
        t_is_yizi=day_is_yizi[:, -1],
        t_yizi_dir=day_yizi_dir[:, -1],
        window_has_yizi=day_is_yizi.any(dim=1),
        window_yizi_count=day_is_yizi.sum(dim=1, dtype=torch.int32),
        window_all_flat=window_all_flat,
    )
    return img.unsqueeze(1), sample_valid, flags


def render_1d_windows(
    open_p: torch.Tensor,
    high_p: torch.Tensor,
    low_p: torch.Tensor,
    close_p: torch.Tensor,
    amount: torch.Tensor,
    ma: torch.Tensor,
    valid: torch.Tensor,
    spec: WindowSpec,
    suspect: torch.Tensor | None = None,
    nan_invalid: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract same-information in-window normalized `[B, 6, W]` sequences for 1D-CNN control.

    Channels (6): normalized [open, high, low, close, ma, p99_clipped_amount] in [0, 1].
    Missing / halted days are 0.0 (matching blank canvas slots, no interpolation).
    """
    bsz, win = open_p.shape
    if win != spec.window:
        raise ValueError(f"Expected window length {spec.window}, got {win}")

    dev = open_p.device
    valid_b = valid.to(torch.bool)
    n_valid = valid_b.sum(dim=1)
    has_suspect = suspect.to(torch.bool).any(dim=1) if suspect is not None else torch.zeros(bsz, device=dev, dtype=torch.bool)
    sample_valid = (n_valid >= spec.min_valid_days) & (~has_suspect)

    p_min, p_max, ma_valid = _window_price_bounds(high_p, low_p, ma, valid_b)
    span = p_max - p_min
    non_flat = (span > 1e-12) & sample_valid
    safe_span = torch.where(non_flat, span, torch.ones_like(span))

    def _norm_p(p: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        val = torch.where(
            non_flat[:, None],
            ((p - p_min[:, None]) / safe_span[:, None]).clamp(0.0, 1.0),
            torch.full_like(p, 0.5),
        )
        return torch.where(m, val, torch.zeros_like(p))

    o_n = _norm_p(open_p, valid_b)
    h_n = _norm_p(high_p, valid_b)
    l_n = _norm_p(low_p, valid_b)
    c_n = _norm_p(close_p, valid_b)
    ma_n = _norm_p(torch.where(ma_valid, ma, p_min[:, None]), ma_valid)
    a_n = _normalize_amount_p99(amount, valid_b)

    seq = torch.stack([o_n, h_n, l_n, c_n, ma_n, a_n], dim=1)  # [B, 6, W]
    if nan_invalid and not bool(sample_valid.all()):
        seq = torch.where(sample_valid[:, None, None], seq, torch.tensor(float("nan"), device=dev))
    return seq, sample_valid


def render_single_window_reference(
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    amount: np.ndarray,
    ma: np.ndarray,
    valid: np.ndarray,
    spec: WindowSpec,
    suspect: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Independent scalar pixel-by-pixel reference renderer for exact unit-test verification."""
    w = spec.window
    h_px, w_px = spec.height, spec.width
    price_h = spec.price_height
    vol_h = spec.vol_height

    valid_b = np.asarray(valid, dtype=bool)
    has_sus = bool(np.any(suspect)) if suspect is not None else False
    if int(valid_b.sum()) < spec.min_valid_days or has_sus:
        return np.full((h_px, w_px), np.nan, dtype=np.float32), False

    ma_valid = valid_b & np.isfinite(ma)
    p_vals_hi = list(high_p[valid_b].astype(np.float64))
    p_vals_lo = list(low_p[valid_b].astype(np.float64))
    if np.any(ma_valid):
        p_vals_hi.extend(ma[ma_valid].astype(np.float64))
        p_vals_lo.extend(ma[ma_valid].astype(np.float64))
    p_max = max(p_vals_hi)
    p_min = min(p_vals_lo)
    span = p_max - p_min

    def to_row(val: float) -> int:
        if span <= 1e-12:
            return price_h // 2
        r = int(np.rint((p_max - float(val)) / span * (price_h - 1)))
        return max(0, min(price_h - 1, r))

    valid_amts = np.maximum(amount[valid_b].astype(np.float64), 0.0)
    q99 = float(np.quantile(valid_amts, 0.99)) if len(valid_amts) else 0.0
    img = np.zeros((h_px, w_px), dtype=np.float32)

    r_ma_arr = [to_row(ma[j]) if ma_valid[j] else -1 for j in range(w)]

    for j in range(w):
        if not valid_b[j]:
            continue
        ro = to_row(open_p[j])
        rh = to_row(high_p[j])
        rl = to_row(low_p[j])
        rc = to_row(close_p[j])
        top_r, bot_r = min(rh, rl), max(rh, rl)

        hv = 0
        if q99 > 0.0 and amount[j] > 0.0:
            a_norm = min(float(amount[j]) / q99, 1.0)
            hv = int(np.rint(a_norm * vol_h))
            hv = max(1, min(vol_h, hv))

        c_l, c_m, c_r = 3 * j, 3 * j + 1, 3 * j + 2
        img[ro, c_l] = 1.0
        for r in range(top_r, bot_r + 1):
            img[r, c_m] = 1.0
        img[rc, c_r] = 1.0
        if ma_valid[j]:
            img[r_ma_arr[j], c_m] = 1.0
        if hv > 0:
            for r in range(h_px - hv, h_px):
                img[r, c_m] = 1.0

    for j in range(w - 1):
        if ma_valid[j] and ma_valid[j + 1]:
            r1 = int(np.rint((2.0 * r_ma_arr[j] + r_ma_arr[j + 1]) / 3.0))
            r2 = int(np.rint((r_ma_arr[j] + 2.0 * r_ma_arr[j + 1]) / 3.0))
            img[r1, 3 * j + 2] = 1.0
            img[r2, 3 * (j + 1)] = 1.0

    return img, True


class GPUPanelRenderer:
    """GPU-resident daily OHLC + turnover panel for zero-I/O on-the-fly batch rendering."""

    def __init__(self, panel: DensePanel, spec: WindowSpec, device: torch.device | str = "cuda"):
        self.spec = spec
        self.device = torch.device(device)
        self.n_symbols = panel.n_symbols
        self.n_days = panel.n_days
        self.pad_col = panel.n_days

        def _pad_to_dev(arr: np.ndarray, fill: float | int | bool) -> torch.Tensor:
            t = torch.full((self.n_symbols, self.n_days + 1), fill, dtype=torch.from_numpy(arr).dtype)
            t[:, : self.n_days] = torch.from_numpy(arr)
            return t.to(self.device, non_blocking=False)

        self.adj_open = _pad_to_dev(panel.adj_open, 0.0)
        self.adj_high = _pad_to_dev(panel.adj_high, 0.0)
        self.adj_low = _pad_to_dev(panel.adj_low, 0.0)
        self.adj_close = _pad_to_dev(panel.adj_close, 0.0)
        self.amount = _pad_to_dev(panel.amount, 0.0)
        self.ma = _pad_to_dev(panel.ma(spec.window), float("nan"))
        self.valid = _pad_to_dev(panel.valid, False)
        self.suspect = _pad_to_dev(panel.suspect, False)
        self.yizi_dir = _pad_to_dev(panel.yizi_dir, 0)
        self.offsets = torch.arange(-spec.window + 1, 1, device=self.device, dtype=torch.long)

    def _gather(
        self,
        sym_idx: torch.Tensor,
        day_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        s = sym_idx.to(device=self.device, dtype=torch.long, non_blocking=True)
        d = day_idx.to(device=self.device, dtype=torch.long, non_blocking=True)

        win_days = d[:, None] + self.offsets[None, :]  # [B, W], strictly <= d
        in_bounds = (win_days >= 0) & (win_days < self.n_days)
        safe_days = torch.where(in_bounds, win_days, self.pad_col)
        s_exp = s[:, None].expand(-1, self.spec.window)

        o = self.adj_open[s_exp, safe_days]
        h = self.adj_high[s_exp, safe_days]
        l = self.adj_low[s_exp, safe_days]
        c = self.adj_close[s_exp, safe_days]
        a = self.amount[s_exp, safe_days]
        m = self.ma[s_exp, safe_days]
        val = self.valid[s_exp, safe_days] & in_bounds
        sus = self.suspect[s_exp, safe_days] & in_bounds
        yd = self.yizi_dir[s_exp, safe_days]
        return o, h, l, c, a, m, val, sus, yd

    @torch.no_grad()
    def render_batch(
        self,
        sym_idx: torch.Tensor,
        day_idx: torch.Tensor,
        nan_invalid: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Render a batch of `(sym_idx, day_idx)` pairs directly on `self.device`."""
        o, h, l, c, a, m, val, sus, yd = self._gather(sym_idx, day_idx)
        return render_windows(o, h, l, c, a, m, val, self.spec, suspect=sus, yizi_dir=yd, nan_invalid=nan_invalid)

    @torch.no_grad()
    def render_1d_batch(
        self,
        sym_idx: torch.Tensor,
        day_idx: torch.Tensor,
        nan_invalid: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract normalized `[B, 6, W]` sequences directly on `self.device` for 1D-CNN control."""
        o, h, l, c, a, m, val, sus, _ = self._gather(sym_idx, day_idx)
        return render_1d_windows(o, h, l, c, a, m, val, self.spec, suspect=sus, nan_invalid=nan_invalid)

"""E063b label audit: what the loss actually sees (horizon, alignment with features at t, per-day standardisation).

Rebuilds y_hold_resid5 independently from the G2 inputs:
  log(open_{t+6}/open_{t+1}) = log_ret_oc[t+1] + sum_{d=t+2..t+5} log_ret_cc[d] + log_ret_co[t+6]   (no suspension in between)
then demeans over the day's label set, and compares it to the stored label fed by _build_day_tensors.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from research_reframe.l7.adapt.train import _build_day_tensors
from research_reframe.l7.adapt.v03.run_unit import ROOT, make_panel


def audit(world: str = "W1", panel_idx: int = 0) -> dict:
    pan = make_panel({"world": world, "panel": panel_idx})
    g, ctx, y, lm = pan["g2_daily"], pan["g2_context_mask"], pan["y_hold_resid5"], pan["loss_mask"]
    cc, co, oc = g[:, :, 0].astype(np.float64), g[:, :, 1].astype(np.float64), g[:, :, 2].astype(np.float64)
    T = pan["T"]
    diffs, n_cmp = [], 0
    for t in range(pan["warmup_days"], T - 6):
        m = lm[t].copy()
        full = m & ctx[t + 1 : t + 7].all(0)  # no suspension inside the window -> identity holds exactly
        if full.sum() < 10:
            continue
        r = oc[t + 1] + cc[t + 2 : t + 6].sum(0) + co[t + 6]
        # stored label is demeaned over ALL label stocks of the day; rebuild the same mean from the stored values
        rec = r[full] - (r[full] - y[t, full]).mean()
        diffs.append(np.abs(rec - y[t, full]).max())
        n_cmp += int(full.sum())
    # worked example
    t = pan["t_split"] - 20
    b = _build_day_tensors(pan, t, torch.device("cpu"))
    idx = b["idx"]
    j = int(np.flatnonzero(b["loss_mask"].numpy())[0])
    i = int(idx[j])
    dates = pan["dates"]
    yv = b["y"][b["loss_mask"]].numpy()
    z = (b["y"].numpy()[j] - yv.mean()) / yv.std(ddof=1)
    r_i = oc[t + 1, i] + cc[t + 2 : t + 6, i].sum() + co[t + 6, i]
    ex = {
        "world": world, "panel": panel_idx, "stock_index": i, "t_index": t, "t_date": str(dates[t]),
        "feature_window": [str(dates[t - 249]), str(dates[t])], "feature_last_bar": "close of t (g2_daily[t])",
        "label_window": f"open {dates[t + 1]} -> open {dates[t + 6]} (5 trading days, entry next open)",
        "label_end_idx": int(pan["label_end_idx"][t]),
        "raw_open_to_open_logret": round(float(r_i), 6), "stored_y_demeaned": round(float(y[t, i]), 6),
        "day_label_mean_removed": round(float(r_i - y[t, i]), 6),
        "listnet_z": round(float(np.clip(z, -4, 4)), 4), "n_label_stocks_day": int(len(yv)), "n_context_stocks_day": int(len(idx)),
    }
    return {"max_abs_rebuild_diff": float(np.max(diffs)), "n_days_checked": len(diffs), "n_rows_checked": n_cmp,
            "train_last_day_rule": "t < t_split - purge(6) so label_end = t+6 < t_split", "worked_example": ex,
            "listnet": "target = softmax(clamp((y - mean)/std(ddof=1), -4, 4) / 1.0) over loss_mask; pred = log_softmax(mu / 1.0); "
                       "no per-day scale on mu; mean over days in the accumulation window"}


if __name__ == "__main__":
    out = {w: audit(w, 0) for w in ("W1", "W3", "W8")}
    (ROOT / "e063b").mkdir(parents=True, exist_ok=True)
    (ROOT / "e063b" / "label_audit.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))

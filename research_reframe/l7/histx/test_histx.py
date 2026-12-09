"""Unit tests for L7 HISTX (`data_histx.py`, `overlays.py`, `study_histx.py`) — pure synthetic data."""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import numpy as np
import pandas as pd

from research_reframe.common.exec_v2 import EXEC_V2_DEFAULT, ExecV2Config, run_exec_v2_ledger
from research_reframe.common.ledger import LoserExitPolicy
from research_reframe.common.test_exec_v2 import _make_synthetic_market
from research_reframe.l7.histx.data_histx import resolve_histx_paths
from research_reframe.l7.histx.overlays import (
    build_price_floor_mask,
    compute_p1_trade_level_coprimary,
    estimate_blinded_mde80,
    fit_markov_mask_params,
    make_p1_placebo_day_end_fn,
    make_p1a_hooks,
    make_p1b_hooks,
    simulate_persistent_markov_mask,
)


def test_no_hardcoded_windows_paths_in_histx(tmp_path: Path) -> None:
    histx_dir = Path(__file__).resolve().parent
    for fname in ("data_histx.py", "overlays.py", "study_histx.py"):
        src = (histx_dir / fname).read_text(encoding="utf-8")
        code_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith("#")]
        bad = [ln for ln in code_lines if re.search(r"(?<![A-Za-z])[A-Za-z]:[/\\]", ln)]
        assert bad == [], f"Hardcoded Windows drive path in {fname}: {bad}"

    resolved = resolve_histx_paths(tmp_path)
    for k, v in resolved.items():
        if k == "prereg_histx":
            assert v.name == "PREREG_HISTX.md"
        else:
            assert tmp_path in v.parents or v == tmp_path, f"{k}={v} not under {tmp_path}"


def test_p1a_structural_stop_no_clamp_and_buffer_persistence() -> None:
    syms = ["600001.XSHG", "600002.XSHG"]
    dates, sid, a = _make_synthetic_market(20, syms, base_px=10.0)
    # Set wide unclamped S_p1a_adj = 8.50 (15% below entry=10.0, proving NO 3% clamp!)
    aux = {"S_p1a_adj": np.full((20, 2), 8.50, dtype=np.float64), "vol20_tercile": np.ones((20, 2), dtype=np.int8)}
    # On day 2 (i=2), stock 0 drops to 9.40 (-6%, below -3% but ABOVE S=8.50) -> MUST NOT trigger!
    a["close"][2, 0] = 9.40
    # Stock 0 survives review at i=6 (buffer-retained), then on i=8 closes at 8.40 (< 8.50) -> triggers i=8, sells open(i=9)!
    a["close"][8, 0] = 8.40
    a["open"][9, 0] = 8.45
    a["reference_close"][9, 0] = 8.40

    sigs = {d: [0, 1] for d in dates}
    sg_map = {d.normalize(): {0: 1, 1: 1} for d in dates}
    pol = LoserExitPolicy(m=2, h=5, exit_mode="percentile", exit_q=0.30, capital=2e5)
    init_fn, exit_fn = make_p1a_hooks()
    cfg = ExecV2Config(overlay_cooldown_days=5, record_positions=True)
    _, st = run_exec_v2_ledger((dates, sid, a), sigs, sg_map, pol, cfg=cfg, aux=aux, overlay_init_fn=init_fn, overlay_exit_fn=exit_fn)
    pos_df = st["positions_df"]
    p0 = pos_df[pos_df["symbol"] == "600001.XSHG"].iloc[0]
    assert int(p0["entry_i"]) == 1
    assert int(p0["exit_i"]) == 9  # Persisted past i=6 review, sold at open(9) after close(8) < 8.50!
    assert p0["exit_reason"] == "overlay:p1a_stop"


def test_p1b_norise_m3_and_suspension_deferral() -> None:
    syms = ["600001.XSHG", "600002.XSHG"]
    dates, sid, a = _make_synthetic_market(15, syms, base_px=10.0)
    # Stock 0: enters i=1 (day 1), t+3 is i=3 -> suspended on i=3 & i=4 (amount=0), resumes i=5 with close=9.90 <= 10.0 -> sells open(i=6)!
    a["amount"][3:5, 0] = 0.0
    a["close"][5, 0] = 9.90
    # Stock 1: enters i=1, t+3 is i=3 with close=10.50 > 10.0 -> passes check, does NOT exit via P1b!
    a["close"][3, 1] = 10.50

    sigs = {d: [0, 1] for d in dates}
    sg_map = {d.normalize(): {0: 1, 1: 1} for d in dates}
    pol = LoserExitPolicy(m=2, h=5, exit_mode="percentile", exit_q=0.30, capital=2e5)
    init_fn, exit_fn = make_p1b_hooks(m_days=3)
    cfg = ExecV2Config(overlay_cooldown_days=5, record_positions=True)
    _, st = run_exec_v2_ledger((dates, sid, a), sigs, sg_map, pol, cfg=cfg, overlay_init_fn=init_fn, overlay_exit_fn=exit_fn)
    pos_df = st["positions_df"]
    ov_exits = pos_df[pos_df["touched_by_overlay"]]
    assert len(ov_exits) == 1
    assert ov_exits.iloc[0]["symbol"] == "600001.XSHG"
    assert int(ov_exits.iloc[0]["exit_i"]) == 6
    assert ov_exits.iloc[0]["exit_reason"] == "overlay:p1b_m3"


def test_markov_placebo_matches_persistence_not_iid() -> None:
    T, S = 120, 60
    dates = pd.bdate_range("2015-01-05", periods=T)
    real_mask = np.zeros((T, S), dtype=np.uint8)
    # Persistent excluded cohort: stocks 0..5 excluded for entire 120 days (99%+ persistence)
    real_mask[:, :6] = 1
    signals = {d: list(range(S)) for d in dates}
    aux = {
        "mcap_proxy_decile": np.zeros((T, S), dtype=np.int8),
        "vol20_tercile": np.ones((T, S), dtype=np.int8),
    }
    params = fit_markov_mask_params(real_mask, signals, dates, aux)
    sim = simulate_persistent_markov_mask(params, aux, seed=42)
    # Day-to-day stay probability P(mask[t+1]==1 | mask[t]==1) must be high (> 0.90), NOT i.i.d. (~0.10)!
    prev1 = sim[:-1] == 1
    assert prev1.sum() > 20
    stay_prob = float((sim[1:][prev1] == 1).mean())
    assert stay_prob > 0.90, f"Markov placebo persistence too low: {stay_prob:.3f}"


def test_p1_loser_placebo_only_picks_losing_positions() -> None:
    syms = ["600001.XSHG", "600002.XSHG", "600003.XSHG"]
    dates, sid, a = _make_synthetic_market(10, syms, base_px=10.0)
    # Only stock 2 is at a loss on day i=2 (close=9.50 < 10.0); stocks 0 & 1 are winners (close=10.50)
    a["close"][2, 0] = 10.50
    a["close"][2, 1] = 10.50
    a["close"][2, 2] = 9.50
    aux = {"vol20_tercile": np.ones((10, 3), dtype=np.int8)}
    pos_map = {
        j: {"entry_i": 1, "entry_fill_adj": 10.0, "overlay_active": True, "overlay_pending_exit": False, "pending_exit": False}
        for j in range(3)
    }
    fn = make_p1_placebo_day_end_fn({2: {(1, 1): 1}}, seed=99, losers_only=True)
    picked = fn(2, pos_map, a, aux)
    assert len(picked) == 1 and picked[0][0] == 2


def test_blinded_mde80_invariant_to_mean_shift() -> None:
    rng = np.random.default_rng(7)
    draws = [rng.normal(loc=0.0, scale=0.001, size=2000) for _ in range(10)]
    shifted = [d + 0.005 for d in draws]  # huge +120%/yr mean shift must have ZERO effect on blinded MDE!
    m1 = estimate_blinded_mde80(draws)
    m2 = estimate_blinded_mde80(shifted)
    assert m1["mde80_pp_yr"] == m2["mde80_pp_yr"]
    assert m1["mde80_ir"] == m2["mde80_ir"]


def test_placebo_block_sharding_bit_identical_and_aggregate_only(tmp_path: Path) -> None:
    """Verify HISTX `--placebo-block i/N` + `--aggregate-only` is bit-identical to an unsharded run."""
    import json
    from research_reframe.l7.histx.study_histx import (
        PLACEBO_FAMILIES,
        SEED_HISTX,
        _run_placebo_family_checkpointed,
        aggregate_histx_from_checkpoints,
        merge_placebo_family_ckpts,
        parse_placebo_block,
        placebo_block_draw_indices,
    )

    def _synth_worker(args: tuple[str, list[int]]) -> list[tuple[int, float, float, np.ndarray]]:
        _name, seeds = args
        out = []
        for sd in seeds:
            r = np.random.default_rng(sd)
            diff = r.normal(0.0, 0.001, size=120).astype(np.float32)
            d_pp = float(np.mean(diff) * 242.0 * 100.0)
            mdd = float(-abs(r.normal(0.15, 0.02)))
            out.append((sd, d_pp, mdd, diff))
        return out

    n_draws = 12
    seed_base = SEED_HISTX + 10000

    # 1. Unsharded run (0..11)
    unsh_dir = tmp_path / "unsharded"
    res_unsh = _run_placebo_family_checkpointed(
        unsh_dir / "placebo_ckpts" / "placebo_P1a.json",
        n_draws, seed_base, _synth_worker, ("P1a",), workers=1,
    )

    # 2. Sharded run across 3 blocks (0/3, 1/3, 2/3) under Kaggle-style subdirs
    sh_dir = tmp_path / "sharded"
    for spec in ("0/3", "1/3", "2/3"):
        bi, nb = parse_placebo_block(spec)
        idxs = placebo_block_draw_indices(n_draws, bi, nb)
        ckpt_p = sh_dir / "_kaggle" / f"quant-e056-s{bi}" / "out" / "placebo_ckpts" / f"placebo_P1a_b{bi}of{nb}.json"
        _run_placebo_family_checkpointed(
            ckpt_p, n_draws, seed_base, _synth_worker, ("P1a",), workers=1,
            draw_indices=idxs, block_meta=(bi, nb),
        )

    res_merged = merge_placebo_family_ckpts(sh_dir, "P1a", n_draws, seed_base)
    assert np.array_equal(res_unsh["delta_logg_draws"], res_merged["delta_logg_draws"])
    assert len(res_unsh["sample_diffs"]) == len(res_merged["sample_diffs"]) == n_draws
    for v1, v2 in zip(res_unsh["sample_diffs"], res_merged["sample_diffs"]):
        assert np.array_equal(v1, v2)
    assert estimate_blinded_mde80(res_unsh["sample_diffs"]) == estimate_blinded_mde80(res_merged["sample_diffs"])

    # 3. Full `--aggregate-only` over all 6 families + synthetic stage1/3a/3b checkpoints
    for nm, _kind, s_off in PLACEBO_FAMILIES:
        if nm == "P1a":
            continue
        for spec in ("0/3", "1/3", "2/3"):
            bi, nb = parse_placebo_block(spec)
            idxs = placebo_block_draw_indices(n_draws, bi, nb)
            ckpt_p = sh_dir / "_kaggle" / f"quant-e056-s{bi}" / "out" / "placebo_ckpts" / f"placebo_{nm}_b{bi}of{nb}.json"
            _run_placebo_family_checkpointed(
                ckpt_p, n_draws, SEED_HISTX + s_off, _synth_worker, (nm,), workers=1,
                draw_indices=idxs, block_meta=(bi, nb),
            )

    prim_stub = {
        "summary": {"annual_turnover": 5.0, "total_fee": 1000.0, "mdd_pct": -15.0},
        "delta_mdd_pp": -0.5,
        "daily_full": {"delta_logg_pp": 1.2, "hac_t": 2.1, "p_joint": 0.02},
        "daily_ex2015": {"delta_logg_pp": 1.1, "hac_t": 1.8, "p_joint": 0.04},
        "size_vol_alpha": {"alpha_pp_yr": 1.0, "alpha_hac_t": 1.7, "beta_microcap_minus_univ": 0.0, "beta_vol_low_minus_high": 0.0},
        "lens_vwap5_delta_pp": 0.8,
        "lens_nl50_delta_pp": 0.7,
        "trade_level_coprimary": {"p_1sided": 0.03},
    }
    rep_stub = {
        "full": {"delta_logg_pp": 0.5, "hac_t": 0.8},
        "ex_bse": {"delta_logg_pp": 0.5, "hac_t": 0.8},
        "ex_2024_09_11": {"delta_logg_pp": 0.4, "hac_t": 0.7},
        "vwap5_delta_pp": 0.3,
        "nl50_delta_pp": 0.2,
        "pass_rule5_no_reversal": True,
    }
    p_shard = sh_dir / "_kaggle" / "quant-e056-s9" / "out"
    p_shard.mkdir(parents=True, exist_ok=True)
    (p_shard / "stage1_discovery_primaries.json").write_text(
        json.dumps({"score_start": "2013-04-01", "base": {"mdd_pct": -15.5}, "benchmarks": {}, "primaries": {p: prim_stub for p in ("P1a", "P1b", "P2", "P3")}}),
        encoding="utf-8",
    )
    (p_shard / "stage3a_secondary.json").write_text(json.dumps({"secondary_surface_rw": []}), encoding="utf-8")
    (p_shard / "stage3b_replication.json").write_text(
        json.dumps({"replication_2022_2024": {p: rep_stub for p in ("P1a", "P1b", "P2", "P3")}}),
        encoding="utf-8",
    )
    fake_paths = {"prereg_histx": tmp_path / "nonexistent_prereg.md"}
    summ = aggregate_histx_from_checkpoints(fake_paths, sh_dir, n_placebo=n_draws, b_boot=100)
    assert (sh_dir / "stage3_histx_summary.json").exists()
    assert (sh_dir / "REPORT_HISTX.md").exists()
    assert summ["placebos"]["P1a"]["n_draws"] == n_draws
    assert summ["mde80"]["P1a"] == estimate_blinded_mde80(res_unsh["sample_diffs"], alpha_holm_first=0.05 / 4.0, lag=10)


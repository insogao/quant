"""run_preds_v11: claim-based sharding, fold order, argument guards (synthetic; no data, no GPU)."""
from __future__ import annotations

import json

import pytest

from research_reframe.l7.v1_converge import run_preds_v11 as V


def test_leg_and_ckpt_names():
    assert V.leg_name("nn", "G") == "N_V11_G" and V.leg_name("lgbm", "GB6") == "L_V11_GB6"
    assert V.ckpt_name(20261205, 46, "2024-10-08") == "s20261205_f046_2024-10-08.npz"  # same pattern as N_V1 checkpoints


def test_plan_order_largest_first_and_bounds():
    assert V.plan_order(47, 0, 47)[:3] == [46, 45, 44] and V.plan_order(47, 0, 47)[-1] == 0
    assert V.plan_order(47, 10, 13) == [12, 11, 10]


def test_claims_exclusive_until_stale(tmp_path):
    st = V.LocalDirStore(tmp_path)
    rel = "_claims/N_V11_G/s1_f000_x.npz.claim.json"
    assert V.try_claim(st, rel, "a", stale_hours=4, now=1000.0, confirm_wait=0)
    assert not V.try_claim(st, rel, "b", stale_hours=4, now=1000.0 + 3600, confirm_wait=0)  # fresh claim by a
    assert V.try_claim(st, rel, "a", stale_hours=4, now=1000.0 + 3600, confirm_wait=0)  # a may re-claim its own
    assert V.try_claim(st, rel, "b", stale_hours=4, now=1000.0 + 5 * 3600, confirm_wait=0)  # stale -> b takes it
    assert json.loads(st.read_text(rel))["vm_tag"] == "b"


def test_store_put_get_roundtrip(tmp_path):
    st = V.LocalDirStore(tmp_path / "remote")
    src = tmp_path / "x.npz"
    src.write_bytes(b"abc")
    st.put(src, "_ckpt_N_V11_G/x.npz")
    assert st.exists("_ckpt_N_V11_G/x.npz") and not st.exists("_ckpt_N_V11_G/y.npz")
    dst = tmp_path / "local" / "x.npz"
    assert st.get("_ckpt_N_V11_G/x.npz", dst) and dst.read_bytes() == b"abc"
    assert not list((tmp_path / "remote").rglob("*.part"))


def test_make_store_kinds(tmp_path):
    assert isinstance(V.make_store(str(tmp_path)), V.LocalDirStore)
    assert isinstance(V.make_store("gdA:quant_colab/results/V11"), V.RcloneStore)
    assert V.make_store(None) is None


def test_parse_guards_and_defaults():
    with pytest.raises(SystemExit):
        V.parse(["--model", "nn", "--arm", "base"])  # base arm = N_V1 itself, never re-trained
    a = V.parse(["--model", "nn", "--arm", "G"])
    assert a.seeds == list(V.NN_SEEDS) and a.micro_days == 4 and a.amp_dtype == "bf16"
    assert V.parse(["--model", "lgbm", "--arm", "B6"]).seeds == list(V.LGBM_SEEDS)
    assert V.parse(["--gate-f046"]).gate_f046

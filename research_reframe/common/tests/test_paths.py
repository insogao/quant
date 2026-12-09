"""common/paths.py: unset QUANT_DATA_ROOT keeps every patched root bit-identical to the old literal;
set, every patched root moves to the new tree. Runs each case in a fresh interpreter."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PROBE = r"""
import json
from research_reframe.common import config as c
from research_reframe.l7.diag import config as dg
from research_reframe.l7.alloc import config as al
from research_reframe.l7.roles import config as ro
from cb_research.prem import config as pc
from research_reframe.common import data as cd
print(json.dumps({"common.QUANT_ROOT": str(c.QUANT_ROOT), "common.PANEL_PATH": str(c.PANEL_PATH), "common.SW_PIT_PATH": str(c.SW_PIT_PATH),
                  "common.INDEX_DAILY_DIR": str(c.INDEX_DAILY_DIR), "data.DAILY_EXT_PATH": str(cd.DAILY_EXT_PATH),
                  "diag.QUANT_ROOT": str(dg.QUANT_ROOT), "alloc.QUANT_ROOT": str(al.QUANT_ROOT), "roles.QUANT_ROOT": str(ro.QUANT_ROOT),
                  "prem.QUANT_ROOT": str(pc.QUANT_ROOT)}))
"""


def _probe(env_root: str | None) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "QUANT_DATA_ROOT"}
    if env_root is not None:
        env["QUANT_DATA_ROOT"] = env_root
    out = subprocess.run([sys.executable, "-c", PROBE], cwd=str(REPO), env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_unset_is_bit_identical_to_legacy_literals():
    r = _probe(None)
    assert r["common.QUANT_ROOT"] == r"D:\quant"
    assert r["common.PANEL_PATH"] == r"D:\quant\research_reframe\data\panel.parquet"
    assert r["common.SW_PIT_PATH"] == r"D:\quant\research_reframe\data\sw_industry_pit.parquet"
    assert r["common.INDEX_DAILY_DIR"] == r"D:\quant\cb_quant_db\data\parquet\index_daily\source=pytdxdata"
    assert r["data.DAILY_EXT_PATH"] == r"D:\quant\research_reframe\data\daily_ext_2011_2019.parquet"
    for k in ("diag", "alloc", "roles", "prem"):
        assert r[f"{k}.QUANT_ROOT"] == r"D:\quant"


def test_env_relocates_every_patched_root(tmp_path):
    root = str(tmp_path / "quant")
    r = _probe(root)
    for k, v in r.items():
        assert v.startswith(root), (k, v)


def test_p0_common_out_follows_root():
    env = {k: v for k, v in os.environ.items() if k != "QUANT_DATA_ROOT"}
    code = "import sys; sys.path.insert(0, r'%s'); import importlib.util as u; s=u.spec_from_file_location('p0c', r'%s'); m=u.module_from_spec(s); s.loader.exec_module(m); print(m.OUT)" % (
        REPO / "research_reframe" / "p0", REPO / "research_reframe" / "p0" / "common.py")
    out = subprocess.run([sys.executable, "-c", code], cwd=str(REPO), env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == r"D:\quant\research_reframe"

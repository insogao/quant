"""Single root resolver so every study runs unchanged locally, on Colab or on Kaggle.

`QUANT_DATA_ROOT` (env var) points at a tree with the same layout as `D:\\quant` (e.g. the Drive mirror
`MyDrive/quant_colab/_mirror/tree` pulled to `/content/quant`). Unset -> the local default, so local
behaviour is bit-identical. Modules that already derive paths from `Path(__file__)` need no change.
"""
from __future__ import annotations

import os
from pathlib import Path

LOCAL_QUANT_ROOT: Path = Path(r"D:\quant")
ENV_VAR = "QUANT_DATA_ROOT"


def quant_root() -> Path:
    v = os.environ.get(ENV_VAR, "").strip()
    return Path(v) if v else LOCAL_QUANT_ROOT


__all__ = ["LOCAL_QUANT_ROOT", "ENV_VAR", "quant_root"]

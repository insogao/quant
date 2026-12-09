"""Unit tests for configurable P0_RSS_LIMIT_GIB in research_reframe/p0/common.py."""
from __future__ import annotations

import importlib

import pytest


def test_rss_limit_default_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("P0_RSS_LIMIT_GIB", raising=False)
    import research_reframe.p0.common as p0_common

    importlib.reload(p0_common)
    assert p0_common.resolve_rss_limit_bytes() == pytest.approx(3.9 * 2**30)
    assert p0_common.RSS_LIMIT == pytest.approx(3.9 * 2**30)


def test_rss_limit_env_override_honoured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("P0_RSS_LIMIT_GIB", "10")
    import research_reframe.p0.common as p0_common

    importlib.reload(p0_common)
    assert p0_common.resolve_rss_limit_bytes() == pytest.approx(10.0 * 2**30)
    assert p0_common.RSS_LIMIT == pytest.approx(10.0 * 2**30)

"""Resource monitoring & memory guardrails reusing `l4.engineering_v2.resources`.

Re-exports `tree_memory`, `enforce_tree_limit`, and `Monitor` (RSS + `nvidia-smi` + CUDA peak
memory) without duplicating the sampler. CPU-only callers pay zero PyTorch import overhead
because `l4.engineering_v2.resources` defers `import torch` until `Monitor` is entered.
"""
from __future__ import annotations

from typing import Any

from ..l4.engineering_v2.resources import Monitor, enforce_tree_limit, tree_memory
from .config import MAX_TREE_RSS_GIB, MIN_FREE_RAM_GIB

__all__ = [
    "Monitor",
    "enforce_tree_limit",
    "tree_memory",
    "tree_rss_gib",
    "available_ram_gib",
    "check_memory_headroom",
]


def tree_rss_gib() -> float:
    """Current process-tree RSS in GiB (via `l4.engineering_v2.resources.tree_memory`)."""
    return float(tree_memory()["tree_rss"]) / (2**30)


def available_ram_gib() -> float:
    """Current system available RAM in GiB (via `l4.engineering_v2.resources.tree_memory`)."""
    return float(tree_memory()["available"]) / (2**30)


def check_memory_headroom(
    label: str = "",
    *,
    max_tree_rss_gib: float = MAX_TREE_RSS_GIB,
    min_free_ram_gib: float = MIN_FREE_RAM_GIB,
) -> dict[str, Any]:
    """Assert process-tree RSS <= `max_tree_rss_gib` and system free RAM >= `min_free_ram_gib`."""
    mem = tree_memory()
    rss = mem["tree_rss"] / (2**30)
    avail = mem["available"] / (2**30)
    if rss > max_tree_rss_gib:
        raise MemoryError(
            f"Process-tree RSS limit exceeded ({label}): {rss:.2f} GiB > {max_tree_rss_gib:.1f} GiB"
        )
    if avail < min_free_ram_gib:
        raise MemoryError(
            f"System available RAM below floor ({label}): {avail:.2f} GiB < {min_free_ram_gib:.1f} GiB"
        )
    return {
        "label": label,
        "tree_rss_gib": round(rss, 3),
        "available_ram_gib": round(avail, 3),
        "processes": int(mem["processes"]),
    }

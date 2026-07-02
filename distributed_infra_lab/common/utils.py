"""
Miscellaneous helpers: pretty-print, timing, data generation.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np


# ── data generation ────────────────────────────────────────────────────


def make_rank_tensors(world_size: int, n: int,
                      base: int = 1) -> dict[int, np.ndarray]:
    """Create deterministic per-rank tensors for demo / test.

    Rank ``i`` gets a tensor filled with ``(base + i)``.
    Example (base=1, 4 ranks, length=8)::

        rank 0 → [1, 1, 1, …]
        rank 1 → [2, 2, 2, …]
        rank 2 → [3, 3, 3, …]
        rank 3 → [4, 4, 4, …]
    """
    return {r: np.full(n, base + r, dtype=np.float32)
            for r in range(world_size)}


def make_random_tensors(world_size: int, n: int,
                        seed: int = 42) -> dict[int, np.ndarray]:
    """Create random per-rank tensors for benchmarking.

    Each rank gets an independent random normal array.
    """
    rng = np.random.default_rng(seed)
    return {r: rng.normal(loc=0, scale=1, size=n).astype(np.float32)
            for r in range(world_size)}


# ── timing ─────────────────────────────────────────────────────────────


class Timer:
    """Simple context-manager timer."""

    def __init__(self, label: str = ""):
        self.label = label
        self.elapsed: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args: Any):
        self.elapsed = time.perf_counter() - self._start
        if self.label:
            print(f"  [{self.label}] {self.elapsed*1000:.2f} ms")


# ── pretty print ───────────────────────────────────────────────────────


def fmt(x: np.ndarray, decimals: int = 1) -> str:
    """Short array string for console output."""
    with np.printoptions(precision=decimals, suppress=True, linewidth=120):
        return str(x)

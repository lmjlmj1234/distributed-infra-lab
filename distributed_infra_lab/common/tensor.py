"""
Tensor utilities: split, chunk, and slice operations.

We use raw numpy arrays — no NCCL, no torch.distributed, no real GPUs.
Everything is a local simulation for demonstrating data-flow semantics.
"""

from __future__ import annotations

import numpy as np


def split_tensor(tensor: np.ndarray, num_chunks: int) -> list[np.ndarray]:
    """Split a 1-D tensor into ``num_chunks`` contiguous chunks.

    If the tensor cannot be evenly divided, the last chunk gets the remainder.
    This mirrors the way Ring AllReduce partitions gradients across ranks.
    """
    chunk_size = len(tensor) // num_chunks
    remainder = len(tensor) % num_chunks
    chunks: list[np.ndarray] = []
    start = 0
    for i in range(num_chunks):
        extra = 1 if i < remainder else 0
        end = start + chunk_size + extra
        chunks.append(tensor[start:end].copy())
        start = end
    return chunks


def merge_chunks(chunks: list[np.ndarray]) -> np.ndarray:
    """Concatenate a list of 1-D chunks back into a single tensor."""
    return np.concatenate(chunks)


def assert_allclose(a: np.ndarray, b: np.ndarray, rtol: float = 1e-5, label: str = "") -> None:
    """Assert two arrays are element-wise close (used in tests & demos)."""
    assert a.shape == b.shape, f"{label}: shape mismatch {a.shape} vs {b.shape}"
    assert np.allclose(a, b, rtol=rtol), (
        f"{label}: values differ\n  expected {b}\n  got      {a}"
    )

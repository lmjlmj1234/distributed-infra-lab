"""
Simulated GPU rank.

Each ``SimRank`` holds a local tensor, knows its neighbours in the ring,
and supports send / recv / reduce operations in simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


ReduceOp = Callable[[np.ndarray, np.ndarray], np.ndarray]


def sum_reduce(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise addition — the most common reduce operation."""
    return a + b


@dataclass
class SimRank:
    """Simulates one GPU rank in a distributed group.

    Attributes
    ----------
    rank_id : int
        Unique identifier (0 … world_size - 1).
    world_size : int
        Total number of ranks in the group.
    tensor : np.ndarray
        The local tensor stored on this rank.
    """

    rank_id: int
    world_size: int
    tensor: np.ndarray = field(repr=False)

    # ── ring topology helpers ──────────────────────────────────────────

    @property
    def left(self) -> int:
        """Predecessor in the ring."""
        return (self.rank_id - 1) % self.world_size

    @property
    def right(self) -> int:
        """Successor in the ring."""
        return (self.rank_id + 1) % self.world_size

    # ── simulated communication primitives ─────────────────────────────

    def send(self, chunk: np.ndarray, dst: int, tag: str = "") -> np.ndarray:
        """Simulate sending a chunk to ``dst``.

        In reality this would be a CUDA memcpy / NCCL send.
        Here we just return a *copy* so the caller can assign it wherever.
        """
        if tag:
            print(f"    [rank {self.rank_id}] send chunk to rank {dst}  [{tag}]")
        else:
            print(f"    [rank {self.rank_id}] send chunk to rank {dst}")
        return chunk.copy()

    def recv(self, src: int, chunk_len: int, tag: str = "") -> np.ndarray:
        """Simulate receiving a chunk from ``src``.

        Returns a fresh zero-initialised array — the caller will overwrite it.
        In a real system the data arrives via NCCL.
        """
        if tag:
            print(f"    [rank {self.rank_id}] recv chunk from rank {src}  [{tag}]")
        else:
            print(f"    [rank {self.rank_id}] recv chunk from rank {src}")
        return np.zeros(chunk_len, dtype=self.tensor.dtype)

    def reduce(self, local: np.ndarray, incoming: np.ndarray,
               op: ReduceOp = sum_reduce) -> np.ndarray:
        """Element-wise reduction (default: sum)."""
        return op(local, incoming)

    def sendrecv(self, send_chunk: np.ndarray, dst: int,
                 recv_src: int, recv_len: int) -> np.ndarray:
        """Simulate a simultaneous send+recv (as NCCL's ``sendrecv``).

        Returns the received chunk.
        """
        self.send(send_chunk, dst)
        return self.recv(recv_src, recv_len)

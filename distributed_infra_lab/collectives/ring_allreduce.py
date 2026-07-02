"""
Ring AllReduce — the foundational gradient-synchronisation primitive.

Algorithm sketch
----------------
1. **Scatter-reduce** (``world_size - 1`` steps):
   Each rank sends one chunk rightward and receives one chunk from the left,
   performing an element-wise reduction on the received chunk.
   After this phase, each rank holds the *fully reduced* values for exactly
   one chunk.

2. **All-gather** (``world_size - 1`` steps):
   Each rank takes its fully-reduced chunk as its "owned" piece.
   Chunks are forwarded around the ring so that every rank ends up with
   all W reduced chunks.

Reference
---------
"Bandwidth optimal all-reduce algorithms for clusters of GPUs"
  — https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl/
"""

from __future__ import annotations

import numpy as np

from distributed_infra_lab.common.rank import SimRank
from distributed_infra_lab.common.tensor import split_tensor, merge_chunks
from distributed_infra_lab.collectives.allgather import allgather


def ring_allreduce(ranks: list[SimRank], verbose: bool = True) -> list[np.ndarray]:
    """Run a full Ring AllReduce across a list of simulated ranks.

    Parameters
    ----------
    ranks : list[SimRank]
        Each rank holds its local tensor in ``.tensor``.
    verbose : bool
        Print per-step diagnostics.

    Returns
    -------
    list[np.ndarray]
        Per-rank tensors after all-reduce (all identical).
    """
    W = len(ranks)
    assert W >= 2, "need at least 2 ranks"
    assert len(ranks[0].tensor) % W == 0, "tensor must be evenly divisible"

    chunk_len = len(ranks[0].tensor) // W

    # ──────────────────────────────────────────────────────────────────
    # Split each rank's tensor into W equal-sized chunks.
    # ──────────────────────────────────────────────────────────────────
    chunks = [split_tensor(r.tensor, W) for r in ranks]

    if verbose:
        print("=" * 60)
        print("Phase 1: Scatter-Reduce")
        print("=" * 60)

    # ══════════════════════════════════════════════════════════════════
    # Phase 1: scatter-reduce  (W-1 steps)
    # ══════════════════════════════════════════════════════════════════
    #
    # At step ``s`` (0-indexed), rank ``r``:
    #   send chunk at index ``(r - s) % W``  to rank ``(r + 1) % W``
    #   recv into chunk at index ``(r - s - 1) % W`` from rank ``(r - 1) % W``
    #   reduce (add) the incoming data into that chunk slot
    #
    # After W-1 steps, rank ``r`` has the fully-reduced values in chunk
    # at index ``(r + 1) % W``.

    for step in range(W - 1):
        if verbose:
            print(f"\n--- step {step + 1} ---")

        sends: list[tuple[int, np.ndarray]] = [None] * W
        recvs: list[tuple[int, int]] = [None] * W

        for r in range(W):
            send_idx = (r - step) % W
            recv_idx = (r - step - 1) % W
            dst = (r + 1) % W
            src = (r - 1) % W

            sends[r] = (dst, chunks[r][send_idx].copy())
            recvs[r] = (src, recv_idx)

            if verbose:
                print(f"    rank {r}: send chunk[{send_idx}] → rank {dst}; "
                      f"recv chunk[{recv_idx}] ← rank {src}")

        for r in range(W):
            _, recv_idx = recvs[r]
            src, _ = recvs[r]
            incoming = sends[src][1]
            chunks[r][recv_idx] = ranks[r].reduce(chunks[r][recv_idx], incoming)
            if verbose:
                print(f"    rank {r}: reduce chunk[{recv_idx}] += incoming → "
                       f"{chunks[r][recv_idx]}")

    # Extract each rank's fully-reduced chunk.
    # After scatter-reduce, rank ``r`` has the complete result in chunk
    # ``(r + 1) % W`` (the chunk it received + reduced last).
    owned_chunks: list[np.ndarray] = []
    for r in range(W):
        reduced_idx = (r + 1) % W
        owned_chunks.append(chunks[r][reduced_idx].copy())
        if verbose:
            print(f"\n  >> rank {r} now holds fully-reduced chunk[{reduced_idx}]: "
                  f"{owned_chunks[r]}")

    # Reorder so that ``allgather_chunks[r]`` == the reduced values for
    # original tensor-slice ``r``.  After scatter-reduce, rank 0 has the
    # reduced values for slice 1, rank 3 has them for slice 0, etc.
    # Rotate right by 1 to fix the shift.
    allgather_chunks = [owned_chunks[(r - 1) % W] for r in range(W)]

    # ══════════════════════════════════════════════════════════════════
    # Phase 2: all-gather  (W-1 steps)
    # ══════════════════════════════════════════════════════════════════
    #
    # Each rank contributes its owned (fully-reduced) chunk.
    # After all-gather, every rank has all W reduced chunks.

    if verbose:
        print(f"\n  >> All-gather starting — each rank contributes one chunk:")
        for r in range(W):
            print(f"       rank {r} contributes chunk[{r}]: {allgather_chunks[r]}")

    gathered = allgather(allgather_chunks, verbose=verbose)

    return gathered

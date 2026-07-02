"""
All-Gather: the second half of Ring AllReduce.

Each rank holds one data chunk.  After all-gather, every rank holds every chunk.

This is the complement of Reduce-Scatter::

    AllReduce = ReduceScatter → AllGather
"""

from __future__ import annotations

import numpy as np

from distributed_infra_lab.common.tensor import merge_chunks


def allgather(chunks: list[np.ndarray], verbose: bool = True) -> list[np.ndarray]:
    """Run a ring all-gather across ranks.

    Parameters
    ----------
    chunks : list[np.ndarray]
        ``chunks[r]`` is the local data on rank ``r`` (already a single chunk).
    verbose : bool
        Print per-step diagnostics.

    Returns
    -------
    list[np.ndarray]
        ``result[r]`` is the *full* gathered tensor on rank ``r`` (all
        ranks get identical data).
    """
    W = len(chunks)
    assert W >= 2

    chunk_len = len(chunks[0])
    assert all(len(c) == chunk_len for c in chunks)

    # Each rank maintains a buffer of W slots; initially only its own slot is set.
    bufs: list[list[np.ndarray | None]] = [[None] * W for _ in range(W)]
    for r in range(W):
        bufs[r][r] = chunks[r].copy()

    if verbose:
        print("=" * 60)
        print("All-Gather")
        print("=" * 60)
        for r in range(W):
            print(f"  rank {r} starts with chunk[{r}]: {chunks[r]}")

    for step in range(W - 1):
        if verbose:
            print(f"\n--- step {step + 1} ---")

        sends: list[tuple[int, np.ndarray]] = [None] * W
        recvs: list[tuple[int, int]] = [None] * W

        for r in range(W):
            send_idx = (r - step) % W   # which slot we forward this step
            dst = (r + 1) % W
            src = (r - 1) % W

            send_chunk = bufs[r][send_idx].copy()  # forward the chunk at send_idx
            sends[r] = (dst, send_chunk)

            # The slot we fill is the one our left neighbour forwarded
            recv_slot = (r - step - 1) % W
            recvs[r] = (src, recv_slot)

            if verbose:
                print(f"    rank {r}: send chunk[{send_idx}] → rank {dst}; "
                      f"recv into slot [{recv_slot}] ← rank {src}")

        # Deliver
        for r in range(W):
            src, slot = recvs[r]
            bufs[r][slot] = sends[src][1].copy()
            if verbose:
                print(f"    rank {r}: slot[{slot}] = chunk of rank {src} → "
                       f"{bufs[r][slot]}")

    # Stitch full tensors.
    result = [merge_chunks([bufs[r][i] for i in range(W)]) for r in range(W)]

    if verbose:
        print("\n" + "-" * 60)
        for r in range(W):
            print(f"  rank {r} full tensor: {result[r]}")
        print("-" * 60)

    return result

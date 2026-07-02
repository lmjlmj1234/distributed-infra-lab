"""
Reduce-Scatter: the first half of Ring AllReduce.

Each rank begins with a full tensor.  After reduce-scatter, each rank holds
*one chunk* that is the element-wise sum of all ranks' corresponding chunks.

This is useful on its own: e.g. before a local all-gather for AllReduce, or
as a pre-processing step in distributed training before a local gradient
clipping / update.
"""

from __future__ import annotations

import numpy as np

from distributed_infra_lab.common.rank import SimRank
from distributed_infra_lab.common.tensor import split_tensor, merge_chunks


def reduce_scatter(ranks: list[SimRank], verbose: bool = True) -> list[np.ndarray]:
    """Run the scatter-reduce phase of Ring AllReduce in isolation.

    Parameters
    ----------
    ranks : list[SimRank]
        Each rank holds its local tensor in ``.tensor``.
    verbose : bool
        Print per-step diagnostics.

    Returns
    -------
    list[np.ndarray]
        ``result[r]`` is the reduced chunk owned by rank ``r`` after
        scatter-reduce.  The full reduced tensor can be obtained by
        ``merge_chunks(result)``.
    """
    W = len(ranks)
    assert W >= 2

    chunk_len = len(ranks[0].tensor) // W
    assert chunk_len >= 1

    chunks = [split_tensor(r.tensor, W) for r in ranks]

    if verbose:
        print("=" * 60)
        print("Reduce-Scatter (scatter-reduce phase)")
        print("=" * 60)
        for r in range(W):
            print(f"  rank {r} initial chunks: {[c.tolist() for c in chunks[r]]}")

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

        # Deliver: the data each rank receives is what its left neighbour sent.
        for r in range(W):
            src, _ = recvs[r]
            _, recv_idx = recvs[r]
            incoming = sends[src][1]  # data from left neighbour
            chunks[r][recv_idx] = ranks[r].reduce(chunks[r][recv_idx], incoming)
            if verbose:
                print(f"    rank {r}: reduce chunk[{recv_idx}] → "
                       f"{chunks[r][recv_idx]}")

    # Each rank now has the fully-reduced chunk at index ``(r + 1) % W``.
    # Re-organise so ``result[r]`` holds the reduced chunk for original
    # tensor-slice ``r``.  Then ``merge_chunks(result)`` yields the full
    # reduced tensor.
    result = [None] * W
    for r in range(W):
        fully_reduced_idx = (r + 1) % W
        result[fully_reduced_idx] = chunks[r][fully_reduced_idx].copy()

    if verbose:
        print("\n" + "-" * 60)
        for r in range(W):
            print(f"  rank {r} reduced chunk[{r}]: {result[r]}")
        full = merge_chunks(result)
        print(f"\n  Full reduce result: {full}")
        print("-" * 60)

    return result

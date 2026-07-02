#!/usr/bin/env python3
"""
Demo: Reduce-Scatter

Each rank reduces its chunk so that after reduce-scatter::

    result[0] ⊕ result[1] ⊕ result[2] ⊕ result[3] == full reduce result

(where ⊕ means concatenation).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from distributed_infra_lab.common.rank import SimRank
from distributed_infra_lab.common.tensor import merge_chunks
from distributed_infra_lab.collectives.reduce_scatter import reduce_scatter


def main():
    W = 4
    N = 8
    tensors = {r: np.full(N, r + 1, dtype=np.float32) for r in range(W)}

    print("Initial tensors:")
    for r in range(W):
        print(f"  rank {r}: {tensors[r]}")

    ranks = [SimRank(rank_id=r, world_size=W, tensor=tensors[r])
             for r in range(W)]

    reduced_chunks = reduce_scatter(ranks, verbose=True)

    # Verify: concatenating all reduced chunks should = full all-reduce result
    print("\n\nVerification:")
    full_reduce = merge_chunks(reduced_chunks)
    expected = np.full(N, sum(range(1, W + 1)), dtype=np.float32)
    ok = np.allclose(full_reduce, expected)
    print(f"  Concatenated chunks: {full_reduce}")
    print(f"  Expected (full sum): {expected}")
    print(f"  Match: {'✓' if ok else '✗'}")
    if not ok:
        sys.exit(1)

    print("\n  Per-rank reduced chunks:")
    for r in range(W):
        print(f"    rank {r} owns chunk[{r}]: {reduced_chunks[r]}")

    print("\n✓ Reduce-Scatter correct.")


if __name__ == "__main__":
    main()

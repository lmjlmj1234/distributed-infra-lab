#!/usr/bin/env python3
"""
Demo: Ring AllReduce

Shows how 4 simulated ranks synchronise their tensors via a ring topology.
Expected final value on every rank: [10, 10, 10, 10, 10, 10, 10, 10]
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from distributed_infra_lab.common.rank import SimRank
from distributed_infra_lab.collectives.ring_allreduce import ring_allreduce


def main():
    W = 4
    N = 8
    # rank i gets a tensor filled with (i+1)
    tensors = {r: np.full(N, r + 1, dtype=np.float32) for r in range(W)}

    print("Initial tensors:")
    for r in range(W):
        print(f"  rank {r}: {tensors[r]}")

    ranks = [SimRank(rank_id=r, world_size=W, tensor=tensors[r])
             for r in range(W)]

    result = ring_allreduce(ranks, verbose=True)

    print("\n\nVerification:")
    expected = np.full(N, sum(range(1, W + 1)), dtype=np.float32)
    all_ok = True
    for r in range(W):
        ok = np.allclose(result[r], expected)
        all_ok = all_ok and ok
        print(f"  rank {r}: {result[r]}  {'✓' if ok else '✗'}")

    if all_ok:
        print("\n✓ Ring AllReduce correct — every rank sees the global sum.")
    else:
        print("\n✗ Mismatch detected.")
        sys.exit(1)


if __name__ == "__main__":
    main()

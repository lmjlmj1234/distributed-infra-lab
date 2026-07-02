"""
Simple micro-benchmarks for simulated collectives.

Measures wall-clock time for ring-allreduce vs a naive all-reduce (all-to-all
send followed by local reduce).  This is NOT a real benchmark — latencies are
dominated by Python overhead, not actual bandwidth.  It serves to illustrate
*why* ring topologies matter: O(N) per-rank communication vs O(N * W) for
naive approaches.
"""

from __future__ import annotations

import numpy as np

from distributed_infra_lab.common.rank import SimRank
from distributed_infra_lab.common.utils import make_random_tensors, Timer
from distributed_infra_lab.collectives.ring_allreduce import ring_allreduce


def naive_allreduce(ranks: list[SimRank]) -> list[np.ndarray]:
    """Naive all-reduce: each rank broadcasts to all others, then reduces.

    This sends W * (W-1) messages — O(N * W) total data per rank.
    """
    W = len(ranks)
    gathered = [r.tensor.copy() for r in ranks]

    # All-gather via naive broadcast
    for r in range(W):
        for dst in range(W):
            if dst != r:
                # In simulation we just copy data
                gathered[dst] = gathered[dst] + ranks[r].tensor

    return gathered


def run_benchmark():
    print("=" * 60)
    print("Benchmark: Ring AllReduce vs Naive AllReduce")
    print("=" * 60)

    for W in [2, 4, 8]:
        for N in [64, 256, 1024]:
            tensors = make_random_tensors(W, N, seed=42)
            ranks = [SimRank(rank_id=r, world_size=W,
                              tensor=tensors[r]) for r in range(W)]

            # Warmup
            ring_allreduce(ranks, verbose=False)
            ranks2 = [SimRank(rank_id=r, world_size=W,
                               tensor=tensors[r].copy()) for r in range(W)]
            naive_allreduce(ranks2)

            # Benchmark ring
            ranks3 = [SimRank(rank_id=r, world_size=W,
                               tensor=tensors[r].copy()) for r in range(W)]
            with Timer(f"ring  W={W} N={N}") as t1:
                ring_allreduce(ranks3, verbose=False)
            ring_time = t1.elapsed

            # Benchmark naive
            ranks4 = [SimRank(rank_id=r, world_size=W,
                               tensor=tensors[r].copy()) for r in range(W)]
            with Timer(f"naive W={W} N={N}") as t2:
                naive_allreduce(ranks4)
            naive_time = t2.elapsed

            ratio = naive_time / max(ring_time, 1e-9)
            print(f"  W={W:2d} N={N:4d}: ring={ring_time*1000:.3f}ms  "
                  f"naive={naive_time*1000:.3f}ms  ratio={ratio:.1f}x")

    print("\n✓ Benchmark complete.")

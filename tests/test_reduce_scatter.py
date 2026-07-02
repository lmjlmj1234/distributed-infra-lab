"""Tests for Reduce-Scatter."""

import numpy as np
import pytest

from distributed_infra_lab.common.rank import SimRank
from distributed_infra_lab.common.tensor import merge_chunks
from distributed_infra_lab.collectives.reduce_scatter import reduce_scatter


def _make_ranks(W: int, N: int) -> list[SimRank]:
    tensors = {r: np.full(N, r + 1, dtype=np.float32) for r in range(W)}
    return [SimRank(rank_id=r, world_size=W, tensor=tensors[r])
            for r in range(W)]


class TestReduceScatter:
    def test_2_ranks(self):
        ranks = _make_ranks(2, 8)
        chunks = reduce_scatter(ranks, verbose=False)
        assert len(chunks) == 2
        assert len(chunks[0]) == 4
        assert len(chunks[1]) == 4

        # Each rank should own one chunk; concatenated = full reduce
        full = merge_chunks(chunks)
        expected = np.full(8, 1 + 2, dtype=np.float32)
        assert np.allclose(full, expected)

    def test_4_ranks(self):
        ranks = _make_ranks(4, 8)
        chunks = reduce_scatter(ranks, verbose=False)
        full = merge_chunks(chunks)
        expected = np.full(8, 1 + 2 + 3 + 4, dtype=np.float32)
        assert np.allclose(full, expected)

    def test_concatenated_equals_full_reduce(self):
        W, N = 8, 16
        ranks = _make_ranks(W, N)
        chunks = reduce_scatter(ranks, verbose=False)
        full = merge_chunks(chunks)
        expected = np.full(N, sum(range(1, W + 1)), dtype=np.float32)
        assert np.allclose(full, expected)

    def test_chunk_sizes(self):
        W = 4
        ranks = _make_ranks(W, 8)
        chunks = reduce_scatter(ranks, verbose=False)
        for r in range(W):
            assert len(chunks[r]) == 8 // W

    def test_random_values(self):
        W, N = 4, 8
        rng = np.random.default_rng(7)
        tensors = {r: rng.normal(size=N).astype(np.float32)
                   for r in range(W)}
        ranks = [SimRank(rank_id=r, world_size=W, tensor=tensors[r])
                 for r in range(W)]
        chunks = reduce_scatter(ranks, verbose=False)
        full = merge_chunks(chunks)
        expected = sum(tensors[r] for r in range(W))
        assert np.allclose(full, expected)

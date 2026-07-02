"""Tests for Ring AllReduce."""

import numpy as np
import pytest

from distributed_infra_lab.common.rank import SimRank
from distributed_infra_lab.collectives.ring_allreduce import ring_allreduce


def _make_ranks(W: int, N: int) -> list[SimRank]:
    tensors = {r: np.full(N, r + 1, dtype=np.float32) for r in range(W)}
    return [SimRank(rank_id=r, world_size=W, tensor=tensors[r])
            for r in range(W)]


class TestRingAllReduce:
    def test_2_ranks(self):
        ranks = _make_ranks(2, 8)
        result = ring_allreduce(ranks, verbose=False)
        expected = np.full(8, 1 + 2, dtype=np.float32)
        assert all(np.allclose(r, expected) for r in result)

    def test_4_ranks(self):
        ranks = _make_ranks(4, 8)
        result = ring_allreduce(ranks, verbose=False)
        expected = np.full(8, 1 + 2 + 3 + 4, dtype=np.float32)
        assert all(np.allclose(r, expected) for r in result)

    def test_8_ranks_large_tensor(self):
        W, N = 8, 1024
        ranks = _make_ranks(W, N)
        result = ring_allreduce(ranks, verbose=False)
        expected = np.full(N, sum(range(1, W + 1)), dtype=np.float32)
        assert all(np.allclose(r, expected) for r in result)

    def test_all_ranks_identical(self):
        ranks = _make_ranks(4, 16)
        result = ring_allreduce(ranks, verbose=False)
        for r in result[1:]:
            assert np.allclose(result[0], r)

    def test_non_uniform_values(self):
        """Test with different values per position, not constant fill."""
        W, N = 4, 8
        rng = np.random.default_rng(42)
        tensors = {r: rng.normal(size=N).astype(np.float32)
                   for r in range(W)}
        ranks = [SimRank(rank_id=r, world_size=W, tensor=tensors[r])
                 for r in range(W)]
        result = ring_allreduce(ranks, verbose=False)

        expected = sum(tensors[r] for r in range(W))
        for r in range(W):
            assert np.allclose(result[r], expected)

    def test_raises_on_single_rank(self):
        with pytest.raises(AssertionError):
            rank = SimRank(rank_id=0, world_size=1,
                           tensor=np.array([1.0, 2.0]))
            ring_allreduce([rank], verbose=False)

"""Tests for All-Gather."""

import numpy as np

from distributed_infra_lab.collectives.allgather import allgather


class TestAllGather:
    def test_2_ranks(self):
        chunks = [np.array([1.0]), np.array([2.0])]
        result = allgather(chunks, verbose=False)
        expected = np.array([1.0, 2.0])
        assert all(np.allclose(r, expected) for r in result)

    def test_4_ranks(self):
        chunks = [np.full(2, r + 1, dtype=np.float32) for r in range(4)]
        result = allgather(chunks, verbose=False)
        expected = np.concatenate(chunks)
        assert all(np.allclose(r, expected) for r in result)

    def test_all_ranks_identical_output(self):
        chunks = [np.full(4, r + 1, dtype=np.float32) for r in range(8)]
        result = allgather(chunks, verbose=False)
        for r in result[1:]:
            assert np.allclose(result[0], r)

    def test_variable_chunk_values(self):
        chunks = [np.array([i * 10.0]) for i in range(4)]
        result = allgather(chunks, verbose=False)
        expected = np.array([0.0, 10.0, 20.0, 30.0])
        assert all(np.allclose(r, expected) for r in result)

    def test_output_shape(self):
        chunks = [np.full(2, float(i), dtype=np.float32) for i in range(6)]
        result = allgather(chunks, verbose=False)
        for r in result:
            assert r.shape == (12,)

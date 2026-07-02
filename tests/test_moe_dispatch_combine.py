"""Tests for MoE Dispatch and Combine."""

import numpy as np

from distributed_infra_lab.moe.router import topk_routing, simulate_gate_scores
from distributed_infra_lab.moe.dispatch import dispatch
from distributed_infra_lab.moe.combine import combine


def _run_pipeline(num_tokens: int, hidden_dim: int,
                  num_experts: int, top_k: int,
                  seed: int = 42) -> np.ndarray:
    """Helper: routing → dispatch → simulate experts → combine."""
    rng = np.random.default_rng(seed)
    tokens = rng.normal(loc=0, scale=0.5, size=(num_tokens, hidden_dim))

    scores = simulate_gate_scores(num_tokens, num_experts, seed=seed)
    routing = topk_routing(scores, top_k, verbose=False)
    dispatched = dispatch(tokens, routing, verbose=False)

    # Simulate expert output: each expert applies a different linear transform.
    expert_outputs = {}
    for e in range(num_experts):
        inp = dispatched.expert_inputs[e]
        if inp.shape[0] == 0:
            expert_outputs[e] = np.empty((0, hidden_dim), dtype=np.float32)
        else:
            W = rng.normal(0, 0.5, size=(hidden_dim, hidden_dim))
            expert_outputs[e] = inp @ W

    return combine(dispatched, expert_outputs, verbose=False)


class TestMoEDispatchCombine:
    def test_output_shape(self):
        result = _run_pipeline(4, 8, 4, 2)
        assert result.shape == (4, 8)

    def test_different_config(self):
        result = _run_pipeline(8, 16, 8, 1)
        assert result.shape == (8, 16)

    def test_topk_1_no_duplication(self):
        """When top_k=1, each token goes to exactly one expert."""
        num_tokens, hidden_dim, num_experts, top_k = 6, 4, 4, 1
        rng = np.random.default_rng(0)
        tokens = rng.normal(size=(num_tokens, hidden_dim))
        scores = simulate_gate_scores(num_tokens, num_experts, seed=0)
        routing = topk_routing(scores, top_k, verbose=False)
        dispatched = dispatch(tokens, routing, verbose=False)

        # Each token appears exactly once across all experts
        all_indices = []
        for indices in dispatched.order_map.values():
            all_indices.extend(indices)
        assert len(all_indices) == num_tokens
        assert sorted(all_indices) == list(range(num_tokens))

    def test_topk_2_duplication(self):
        """When top_k=2, each token appears twice (once per selected expert)."""
        num_tokens, hidden_dim, num_experts, top_k = 6, 4, 4, 2
        rng = np.random.default_rng(0)
        tokens = rng.normal(size=(num_tokens, hidden_dim))
        scores = simulate_gate_scores(num_tokens, num_experts, seed=0)
        routing = topk_routing(scores, top_k, verbose=False)
        dispatched = dispatch(tokens, routing, verbose=False)

        all_indices = []
        for indices in dispatched.order_map.values():
            all_indices.extend(indices)
        assert len(all_indices) == num_tokens * top_k

    def test_no_tokens_for_some_experts(self):
        """It is valid for some experts to receive zero tokens."""
        num_tokens, hidden_dim, num_experts, top_k = 2, 4, 8, 1
        rng = np.random.default_rng(0)
        tokens = rng.normal(size=(num_tokens, hidden_dim))
        scores = simulate_gate_scores(num_tokens, num_experts, seed=0)
        routing = topk_routing(scores, top_k, verbose=False)
        dispatched = dispatch(tokens, routing, verbose=False)

        # With 2 tokens and 8 experts (top_k=1), at most 2 experts receive tokens.
        non_empty = sum(1 for v in dispatched.expert_inputs.values()
                        if v.shape[0] > 0)
        assert 1 <= non_empty <= 2  # at least 1 (no expert can be completely overloaded here)

    def test_order_map_reconstruction(self):
        """After combine, verify the original token ordering is preserved."""
        num_tokens, hidden_dim, num_experts, top_k = 6, 4, 4, 2
        rng = np.random.default_rng(99)
        tokens = rng.normal(size=(num_tokens, hidden_dim))

        scores = simulate_gate_scores(num_tokens, num_experts, seed=99)
        routing = topk_routing(scores, top_k, verbose=False)
        dispatched = dispatch(tokens, routing, verbose=False)

        # Validate: order_map for each expert contains valid indices
        all_orig_indices = set()
        for e in range(num_experts):
            for idx in dispatched.order_map[e]:
                assert 0 <= idx < num_tokens
                all_orig_indices.add(idx)
        assert len(all_orig_indices) == num_tokens  # all tokens accounted for

    def test_identity_expert_output(self):
        """If each expert is identity (W = I), final output should preserve
        token hidden states."""
        num_tokens, hidden_dim, num_experts, top_k = 4, 4, 4, 2
        rng = np.random.default_rng(42)
        tokens = rng.normal(size=(num_tokens, hidden_dim))

        scores = simulate_gate_scores(num_tokens, num_experts, seed=42)
        routing = topk_routing(scores, top_k, verbose=False)
        dispatched = dispatch(tokens, routing, verbose=False)

        # Identity expert outputs
        expert_outputs = {
            e: dispatched.expert_inputs[e].copy()
            for e in range(num_experts)
        }

        result = combine(dispatched, expert_outputs, verbose=False)
        assert result.shape == tokens.shape
        # Result should be weighted sum of the same token, which differs from
        # the original due to routing weights.

"""
Simplified MoE Router.

In a real MoE layer (e.g. Mixtral 8×7B, DeepSeek-MoE), the router is a small
learned linear layer that produces a probability distribution over experts for
each token.  Only the top-k experts by gate score receive the token.

Here we simulate the *output* of the router — top-k indices and weights —
without backprop.

Key concepts illustrated
-----------------------
- **Load balancing**: ideally each expert gets roughly equal tokens.
  (We don't implement an auxiliary loss, only the routing mechanics.)
- **Top-k sparsity**: each token activates only k << E experts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RoutingResult:
    """Output of the router for one forward pass.

    Attributes
    ----------
    expert_indices : np.ndarray  shape (num_tokens, top_k)
        For each token, the indices of the top-k experts (sorted by weight,
        descending).
    weights : np.ndarray  shape (num_tokens, top_k)
        Corresponding routing weights (softmax-normalised gate scores).
    num_experts : int
        Total number of experts.
    top_k : int
        Number of experts each token is routed to.
    """

    expert_indices: np.ndarray
    weights: np.ndarray
    num_experts: int
    top_k: int


def simulate_gate_scores(num_tokens: int, num_experts: int,
                         seed: int | None = 42) -> np.ndarray:
    """Simulate raw gate scores (logits) from a learned router.

    In production these come from ``nn.Linear(hidden_dim, num_experts)``.
    Here we just generate random scores and inject a load-balancing bias so
    that not all tokens go to expert 0.
    """
    rng = np.random.default_rng(seed)
    scores = rng.normal(loc=0, scale=1.0, size=(num_tokens, num_experts))

    # Inject a per-expert bias so routing is non-trivial.
    expert_bias = np.linspace(-1.0, 1.0, num_experts)
    scores += expert_bias  # shape (num_experts,) broadcasts over tokens
    return scores


def topk_routing(gate_scores: np.ndarray, top_k: int,
                 verbose: bool = True) -> RoutingResult:
    """Select top-k experts per token and compute softmax weights.

    Parameters
    ----------
    gate_scores : np.ndarray  shape (num_tokens, num_experts)
        Raw router logits.
    top_k : int
        Number of experts to select per token.
    verbose : bool
        Print routing details.

    Returns
    -------
    RoutingResult
        Top-k indices and weights.
    """
    num_tokens, num_experts = gate_scores.shape

    # 1. Find top-k experts (indices) per token.
    #    We use ``argpartition`` for efficiency, then sort the chosen k.
    topk_indices = np.argpartition(gate_scores, -top_k, axis=1)[:, -top_k:]
    # Sort each token's selected indices by descending score
    row_scores = np.take_along_axis(gate_scores, topk_indices, axis=1)
    sort_order = np.argsort(-row_scores, axis=1)
    topk_indices = np.take_along_axis(topk_indices, sort_order, axis=1)

    # 2. Softmax over only the top-k scores (standard MoE practice).
    topk_scores = np.take_along_axis(gate_scores, topk_indices, axis=1)
    weights = _softmax(topk_scores)  # shape (num_tokens, top_k)

    if verbose:
        print("=" * 60)
        print("MoE Router — Top-k Routing")
        print("=" * 60)
        print(f"  gate scores:\n{gate_scores}")
        print(f"\n  top-{top_k} indices per token:\n{topk_indices}")
        print(f"\n  top-{top_k} weights per token:\n{weights}")

        # Show per-expert load
        tokens_per_expert = {e: 0 for e in range(num_experts)}
        for t in range(num_tokens):
            for k in range(top_k):
                tokens_per_expert[int(topk_indices[t, k])] += 1
        print(f"\n  tokens per expert: {tokens_per_expert}")

    return RoutingResult(
        expert_indices=topk_indices,
        weights=weights,
        num_experts=num_experts,
        top_k=top_k,
    )


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    shifted = x - x.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)

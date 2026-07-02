"""
MoE Combine — merging expert outputs back into the original token ordering.

For each token, the MoE combine step:
1. Collects outputs from all experts that processed this token.
2. Weights each contribution by the corresponding router weight.
3. Sums the weighted contributions to produce the final token hidden state.

Important
---------
The ``order_map`` is essential because experts receive tokens in a
potentially shuffled order.  Without it, we would not know which expert
output corresponds to which original batch index.
"""

from __future__ import annotations

import numpy as np

from .dispatch import DispatchResult
from .router import RoutingResult


def combine(dispatch_result: DispatchResult,
            expert_outputs: dict[int, np.ndarray],
            verbose: bool = True) -> np.ndarray:
    """Combine expert outputs back into original token order.

    Parameters
    ----------
    dispatch_result : DispatchResult
        Contains the order_map and routing information from the dispatch step.
    expert_outputs : dict[int, np.ndarray]
        ``expert_outputs[e]`` = output hidden states from expert ``e``,
        shape ``(num_tokens_for_expert_e, hidden_dim)``.
    verbose : bool
        Print combine details.

    Returns
    -------
    np.ndarray  shape (num_tokens, hidden_dim)
        Combined output in original token order.
    """
    routing: RoutingResult | None = dispatch_result.routing
    assert routing is not None, "dispatch_result must contain routing info"

    num_experts = routing.num_experts
    top_k = routing.top_k
    weights = routing.weights  # (num_tokens, top_k)
    expert_indices = routing.expert_indices  # (num_tokens, top_k)

    # Determine num_tokens and hidden_dim from any non-empty expert output.
    # If all experts are empty, return an empty array.
    non_empty = [eo for eo in expert_outputs.values() if eo.shape[0] > 0]
    if not non_empty:
        # Infer hidden_dim from the dispatch result inputs
        for inp in dispatch_result.expert_inputs.values():
            if inp.shape[0] > 0:
                hidden_dim = inp.shape[1]
                break
        else:
            return np.empty((0, 0))
        return np.empty((0, hidden_dim), dtype=np.float32)

    hidden_dim = non_empty[0].shape[1]
    num_tokens = expert_indices.shape[0]

    # Build: for each expert, map local-index → original-token-index.
    order_map = dispatch_result.order_map
    # Also build: for each expert, map original-token-index → list of (local_idx, weight)
    # This is an alternative view that makes combine easier.
    #
    # For each original token t, we know which experts it was sent to
    # (expert_indices[t]) and their weights (weights[t]).
    # We also know, for each expert e, which original tokens it received
    # (order_map[e]) and in what order.
    #
    # So to compute combined[t]:
    #   for each k in top_k:
    #       e = expert_indices[t, k]
    #       w = weights[t, k]
    #       Find the position of t in order_map[e] to index into expert_outputs[e].
    #       combined[t] += w * expert_outputs[e][pos]

    combined = np.zeros((num_tokens, hidden_dim), dtype=np.float32)

    # Build a reverse lookup: expert → {original_token: local_position}
    expert_lookup: dict[int, dict[int, int]] = {}
    for e in range(num_experts):
        lookup: dict[int, int] = {}
        for local_pos, orig_t in enumerate(order_map[e]):
            lookup[orig_t] = local_pos
        expert_lookup[e] = lookup

    if verbose:
        print("=" * 60)
        print("MoE Combine")
        print("=" * 60)

    for t in range(num_tokens):
        contributors: list[tuple[int, float]] = []
        for k in range(top_k):
            e = int(expert_indices[t, k])
            w = weights[t, k]
            local_pos = expert_lookup[e].get(t)
            if local_pos is not None and expert_outputs[e].shape[0] > 0:
                combined[t] += w * expert_outputs[e][local_pos]
                contributors.append((e, float(w)))

        if verbose:
            expert_str = ", ".join(f"expert {e} (w={w:.3f})"
                                    for e, w in contributors)
            print(f"  token {t}: combined from [{expert_str}]")

    if verbose:
        print(f"\n  Output shape: {combined.shape} (expected [{num_tokens}, {hidden_dim}])")
        print(f"  Combined output:\n{combined}")
        print("=" * 60)

    return combined

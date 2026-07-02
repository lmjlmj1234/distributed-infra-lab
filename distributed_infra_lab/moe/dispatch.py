"""
MoE Dispatch — routing tokens to the correct experts.

Key concept
-----------
In a distributed MoE system, each expert lives on one (or multiple) GPUs.
When the router decides which tokens go to which experts, we must physically
move the token hidden states to the GPU that hosts the target expert.

This "dispatch" operation is an all-to-all communication pattern — unlike
broadcast or all-reduce, each rank sends different data to different peers.

We also build an ``order_map`` so that after expert computation we can
reconstruct the original token ordering (see ``combine.py``).

Terminology
-----------
- **Expert capacity**: max tokens an expert can process in one batch
  (we don't enforce capacity in this simplified version).
- **order_map**: for each expert, a list mapping local-expert-token-index back
  to original-batch-token-index.  Critical for the combine step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .router import RoutingResult


@dataclass
class DispatchResult:
    """Result of dispatching tokens to experts.

    Attributes
    ----------
    expert_inputs : dict[int, np.ndarray]
        ``expert_inputs[e]`` = token hidden states routed to expert ``e``,
        shape ``(num_tokens_for_expert_e, hidden_dim)``.
    order_map : dict[int, list[int]]
        ``order_map[e]`` = original batch indices of tokens sent to expert ``e``.
        Length equals ``len(expert_inputs[e])``.
    routing : RoutingResult
        The routing decisions used for dispatch.
    """

    expert_inputs: dict[int, np.ndarray] = field(default_factory=dict)
    order_map: dict[int, list[int]] = field(default_factory=dict)
    routing: RoutingResult | None = None


def dispatch(tokens: np.ndarray,
             routing: RoutingResult,
             verbose: bool = True) -> DispatchResult:
    """Dispatch tokens to experts based on routing decisions.

    Parameters
    ----------
    tokens : np.ndarray  shape (num_tokens, hidden_dim)
        Input token hidden states.
    routing : RoutingResult
        Top-k routing decisions from :func:`topk_routing`.
    verbose : bool
        Print dispatch details.

    Returns
    -------
    DispatchResult
        Per-expert inputs and the order map.
    """
    num_tokens, hidden_dim = tokens.shape
    expert_indices = routing.expert_indices
    weights = routing.weights
    num_experts = routing.num_experts
    top_k = routing.top_k

    # Build per-expert input list and order map.
    expert_inputs: dict[int, list[np.ndarray]] = {e: [] for e in range(num_experts)}
    order_map: dict[int, list[int]] = {e: [] for e in range(num_experts)}

    for t in range(num_tokens):
        for k in range(top_k):
            e = int(expert_indices[t, k])
            expert_inputs[e].append(tokens[t])  # send the full token hidden state
            order_map[e].append(t)  # remember where this token came from

    # Convert lists to stacked arrays.
    result = DispatchResult(routing=routing)
    for e in range(num_experts):
        if expert_inputs[e]:
            result.expert_inputs[e] = np.stack(expert_inputs[e], axis=0)
        else:
            result.expert_inputs[e] = np.empty((0, hidden_dim), dtype=tokens.dtype)
        result.order_map[e] = order_map[e]

    if verbose:
        print("\n" + "=" * 60)
        print("MoE Dispatch")
        print("=" * 60)
        for e in range(num_experts):
            n = result.expert_inputs[e].shape[0]
            info = f"  expert {e}: {n} token(s)"
            if n > 0:
                info += f", batch indices {result.order_map[e]}"
            print(info)
        print(f"\n  order_map (for combine): {result.order_map}")
        print("=" * 60)

    return result
